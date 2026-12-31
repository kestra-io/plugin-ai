package io.kestra.plugin.ai.tool;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.time.Duration;
import java.util.Arrays;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;
import java.util.regex.Pattern;
import java.util.stream.Collectors;

import org.apache.commons.lang3.StringUtils;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.annotation.JsonDeserialize;

import io.kestra.core.contexts.KestraContext;
import io.kestra.core.exceptions.IllegalVariableEvaluationException;
import io.kestra.core.models.annotations.Example;
import io.kestra.core.models.annotations.Plugin;
import io.kestra.core.models.annotations.PluginProperty;
import io.kestra.core.models.property.Property;
import io.kestra.core.models.tasks.Output;
import io.kestra.core.models.tasks.RunnableTask;
import io.kestra.core.models.tasks.RunnableTaskException;
import io.kestra.core.models.tasks.Task;
import io.kestra.core.models.tasks.runners.TaskRunner;
import io.kestra.core.runners.RunContext;
import io.kestra.core.serializers.JacksonMapper;
import io.kestra.core.utils.MapUtils;
import io.kestra.plugin.ai.domain.ToolProvider;
import io.kestra.plugin.ai.tool.internal.PrintedLines;
import io.kestra.plugin.scripts.exec.AbstractExecScript;
import io.kestra.plugin.scripts.exec.scripts.models.ScriptOutput;

import dev.langchain4j.agent.tool.ToolExecutionRequest;
import dev.langchain4j.agent.tool.ToolSpecification;
import dev.langchain4j.exception.ToolExecutionException;
import dev.langchain4j.model.chat.request.json.JsonObjectSchema;
import dev.langchain4j.service.tool.ToolExecutor;
import io.swagger.v3.oas.annotations.media.Schema;
import jakarta.validation.Valid;
import lombok.AccessLevel;
import lombok.AllArgsConstructor;
import lombok.Builder;
import lombok.Getter;
import lombok.NoArgsConstructor;
import lombok.experimental.SuperBuilder;

@Getter
@SuperBuilder
@NoArgsConstructor
@AllArgsConstructor
@Plugin(
    examples = {
        @Example(
            title = "Let an agent compute an exact result in any available language",
            full = true,
            code = """
                id: agent_with_script_tool
                namespace: company.ai

                inputs:
                  - id: question
                    type: STRING
                    defaults: "What is the standard deviation of 12, 18, 25, 31 and 47?"

                tasks:
                  - id: agent
                    type: io.kestra.plugin.ai.agent.AIAgent
                    provider:
                      type: io.kestra.plugin.ai.provider.GoogleGemini
                      apiKey: "{{ secret('GEMINI_API_KEY') }}"
                      modelName: gemini-3.5-flash-lite
                    systemMessage: Always run code to compute numeric answers.
                    prompt: "{{ inputs.question }}"
                    tools:
                      - type: io.kestra.plugin.ai.tool.Script
                """
        ),
        @Example(
            title = "Restrict the agent to Python with a fixed image",
            full = true,
            code = """
                id: python_only_agent
                namespace: company.ai

                tasks:
                  - id: agent
                    type: io.kestra.plugin.ai.agent.AIAgent
                    provider:
                      type: io.kestra.plugin.ai.provider.GoogleGemini
                      apiKey: "{{ secret('GEMINI_API_KEY') }}"
                      modelName: gemini-3.5-flash-lite
                    prompt: |
                      Load https://huggingface.co/datasets/kestra/datasets/raw/main/csv/orders.csv
                      and return the five `product_id` values with the highest summed `total`.
                    tools:
                      - type: io.kestra.plugin.ai.tool.Script
                        languages:
                          - PYTHON
                        containerImage: ghcr.io/kestra-io/pydata:latest
                        timeout: PT5M
                """
        ),
        @Example(
            title = "Create a report on Kubernetes and return it as an output file",
            full = true,
            code = """
                id: kubernetes_report_agent
                namespace: company.ai

                tasks:
                  - id: agent
                    type: io.kestra.plugin.ai.agent.AIAgent
                    provider:
                      type: io.kestra.plugin.ai.provider.GoogleGemini
                      apiKey: "{{ secret('GEMINI_API_KEY') }}"
                      modelName: gemini-3.5-flash-lite
                    prompt: |
                      Load https://huggingface.co/datasets/kestra/datasets/raw/main/csv/orders.csv
                      and write the total per product to report.csv.
                      Then read report.csv in a second script and check that the totals are correct.
                    outputFiles:
                      - report.csv
                    tools:
                      - type: io.kestra.plugin.ai.tool.Script
                        languages:
                          - PYTHON
                        containerImage: python:3.13-slim
                        taskRunner:
                          type: io.kestra.plugin.ee.kubernetes.runner.Kubernetes
                          namespace: kestra-sandbox
                          syncWorkingDirectory: true # required to get the created files back
                """
        ),
    }
)
@JsonDeserialize
@Schema(
    title = "Let the agent write and run scripts",
    description = """
        Exposes one tool named `script`, so an agent can only have one Script tool. The agent sends a language and the code, which runs with the matching Kestra script plugin, in a Docker container by default. The default task runner needs a Docker daemon on the worker.
        Files in the working directory are kept between calls, installed packages are not. With the Kubernetes task runner, set `syncWorkingDirectory: true` to get created files back.
        Pebble expressions in the code are never evaluated. A failing script is reported to the agent, which can fix it and retry."""
)
public class Script extends ToolProvider {
    private static final String TOOL_NAME = "script";
    private static final String TOOL_DESCRIPTION = """
        Runs a script and returns its exit code and the last 100 lines it printed, errors included. Available languages: %s.
        Print the values you need, and keep the output short.
        Each call starts fresh: variables, installed packages and files in /tmp are lost. Only files saved with a relative path, such as report.csv, are kept for the next call.""";

    private static final String LANGUAGE = "language";
    private static final String SCRIPT = "script";
    private static final String CONTAINER_IMAGE = "containerImage";

    // the task runner renders the image again with Pebble, so an image coming from the model or an input must not contain an expression
    private static final Pattern IMAGE_NAME = Pattern.compile("[a-zA-Z0-9][a-zA-Z0-9._:/@-]*");

    @Schema(
        title = "Languages the agent can use",
        description = "Each language needs its script plugin, for example `plugin-script-python` for `PYTHON`. Defaults to all the languages whose plugin is installed.",
        example = "[\"PYTHON\", \"NODE\"]"
    )
    @PluginProperty(group = "main")
    private Property<List<Language>> languages;

    @Schema(
        title = "Container image",
        description = "Image used for every script. It requires `languages` to have a single entry. When not set, the agent can choose an image, and the default image of the language is used otherwise.",
        example = "python:3.13-slim"
    )
    @PluginProperty(group = "execution")
    private Property<String> containerImage;

    @Schema(
        title = "Task runner",
        description = "Where the scripts run. The agent cannot change it. Defaults to the Docker task runner. The Process task runner runs the code directly on the worker, without isolation.",
        example = "{type: \"io.kestra.plugin.scripts.runner.docker.Docker\"}"
    )
    @PluginProperty(group = "execution")
    @Valid
    private TaskRunner<?> taskRunner;

    @Schema(
        title = "Maximum duration of one script",
        description = "The script is stopped after this duration, which includes pulling the image, and the agent is told about it. Defaults to 10 minutes.",
        example = "PT5M"
    )
    @PluginProperty(group = "execution")
    @Builder.Default
    private Property<Duration> timeout = Property.ofValue(Duration.ofMinutes(10));

    @Getter(AccessLevel.NONE)
    private final transient AtomicReference<AbstractExecScript> runningTask = new AtomicReference<>();
    @Getter(AccessLevel.NONE)
    private final transient AtomicBoolean isKilled = new AtomicBoolean();

    @Override
    public Map<ToolSpecification, ToolExecutor> tool(RunContext runContext, Map<String, Object> additionalVariables) throws IllegalVariableEvaluationException {
        var rLanguages = availableLanguages(runContext.render(languages).asList(Language.class, additionalVariables));
        var rContainerImage = runContext.render(containerImage).as(String.class, additionalVariables).orElse(null);
        var rTimeout = runContext.render(timeout).as(Duration.class, additionalVariables).orElse(Duration.ofMinutes(10));

        if (rContainerImage != null && rLanguages.size() > 1) {
            throw new IllegalArgumentException("The `containerImage` of the Script tool is used for every script. Set `languages` to a single language to use it.");
        }

        if (rContainerImage != null && !IMAGE_NAME.matcher(rContainerImage).matches()) {
            throw new IllegalArgumentException("The `containerImage` of the Script tool is not a valid image name. Use a name such as `python:3.13-slim`.");
        }

        var languageNames = rLanguages.stream().map(Language::name).toList();
        var parameters = JsonObjectSchema.builder()
            .addEnumProperty(LANGUAGE, languageNames, "Language of the script")
            .addStringProperty(SCRIPT, "Source code to run")
            .required(LANGUAGE, SCRIPT);
        if (rContainerImage == null) {
            parameters.addStringProperty(CONTAINER_IMAGE, "Container image to use instead of the default image of the language. Only set it when the script needs it.");
        }

        var specification = ToolSpecification.builder()
            .name(TOOL_NAME)
            .description(TOOL_DESCRIPTION.formatted(String.join(", ", languageNames)))
            .parameters(parameters.build())
            .build();
        return Map.of(specification, new ScriptToolExecutor(runContext, rLanguages, rContainerImage, rTimeout));
    }

    @Override
    public void kill() {
        isKilled.set(true);
        var task = runningTask.get();
        if (task != null) {
            try {
                task.kill();
            } catch (Exception ignored) {
                // best effort, kill() must not throw
            }
        }
    }

    private static List<Language> availableLanguages(List<Language> requested) {
        if (requested.isEmpty()) {
            var installed = Arrays.stream(Language.values()).filter(Language::isInstalled).toList();
            if (installed.isEmpty()) {
                throw new IllegalStateException("The Script tool needs at least one script plugin, for example `plugin-script-python`, and none is installed.");
            }
            return installed;
        }

        var missing = requested.stream().filter(language -> !language.isInstalled()).map(Language::pluginName).collect(Collectors.joining(", "));
        if (!missing.isEmpty()) {
            throw new IllegalArgumentException("The `languages` of the Script tool need plugins that are not installed: %s.".formatted(missing));
        }
        return requested.stream().distinct().toList();
    }

    @AllArgsConstructor
    public enum Language {
        PYTHON("python", ".py", "python %s"),
        NODE("node", ".js", "node %s"),
        SHELL("shell", ".sh", "/bin/sh %s"),
        R("r", ".R", "Rscript %s"),
        GO("go", ".go", "go run %s"),
        RUBY("ruby", ".rb", "ruby %s"),
        POWERSHELL("powershell", ".ps1", "& ./%s");

        private final String id;
        private final String extension;
        private final String command;

        private String taskType() {
            return "io.kestra.plugin.scripts.%s.Commands".formatted(id);
        }

        private String pluginName() {
            return "plugin-script-%s".formatted(id);
        }

        private boolean isInstalled() {
            return KestraContext.getContext().getPluginRegistry().findClassByIdentifier(taskType()) != null;
        }
    }

    @AllArgsConstructor
    private class ScriptToolExecutor implements ToolExecutor {
        private final RunContext runContext;
        private final List<Language> languages;
        private final String fixedImage;
        private final Duration timeout;

        @Override
        public String execute(ToolExecutionRequest toolExecutionRequest, Object memoryId) {
            runContext.logger().debug("Tool execution request: {}", toolExecutionRequest);
            try {
                var arguments = MapUtils.emptyOnNull(JacksonMapper.toMap(toolExecutionRequest.arguments()));

                var language = languages.stream().filter(l -> l.name().equals(arguments.get(LANGUAGE))).findFirst().orElse(null);
                if (language == null) {
                    return "The script was not run: `language` must be one of %s.".formatted(languages);
                }
                if (!(arguments.get(SCRIPT) instanceof String script) || script.isBlank()) {
                    return "The script was not run: `script` must contain the source code to run.";
                }

                var requestedImage = arguments.get(CONTAINER_IMAGE) instanceof String image ? StringUtils.trimToNull(image) : null;
                if (fixedImage != null && requestedImage != null) {
                    runContext.logger().warn("Ignoring the container image sent by the model: the flow sets it to '{}'.", fixedImage);
                    requestedImage = null;
                }
                if (requestedImage != null && !IMAGE_NAME.matcher(requestedImage).matches()) {
                    return "The script was not run: `containerImage` is not a valid image name.";
                }

                return runScript(language, script, requestedImage);
            } catch (Exception e) {
                if (e instanceof InterruptedException) {
                    Thread.currentThread().interrupt();
                }
                throw new ToolExecutionException(e);
            }
        }

        private String runScript(Language language, String script, String requestedImage) throws Exception {
            // the code goes through a file and not through a task property, because Pebble renders the properties
            var file = runContext.workingDir().createTempFile(script.getBytes(StandardCharsets.UTF_8), language.extension);
            try {
                var task = buildTask(language, runContext.workingDir().path().relativize(file).toString(), requestedImage);
                runningTask.set(task);
                if (isKilled.get()) {
                    throw new IllegalStateException("The agent was killed.");
                }

                return JacksonMapper.ofJson().writeValueAsString(result(runWithTimeout(task)));
            } catch (TimeoutException e) {
                return failure(null, "The script was stopped because it ran for more than %s.".formatted(timeout));
            } catch (Exception e) {
                var cause = e instanceof ExecutionException && e.getCause() instanceof Exception wrapped ? wrapped : e;
                if (isKilled.get() || cause instanceof InterruptedException) {
                    throw cause;
                }
                if (cause instanceof RunnableTaskException scriptFailure) {
                    return failure(scriptFailure.getOutput(), scriptFailure.getCause() == null ? scriptFailure.getMessage() : scriptFailure.getCause().getMessage());
                }
                if (requestedImage != null) {
                    runContext.logger().warn("The script could not run with the image '{}' chosen by the model.", requestedImage, cause);
                    return failure(null, "The script could not run with the image '%s': %s".formatted(requestedImage, cause.getMessage()));
                }
                throw cause;
            } finally {
                runningTask.set(null);
                Files.deleteIfExists(file);
            }
        }

        private Output runWithTimeout(AbstractExecScript task) throws Exception {
            try (var executor = Executors.newSingleThreadExecutor()) {
                var execution = executor.submit(() -> ((RunnableTask<?>) task).run(runContext));
                try {
                    return execution.get(timeout.toMillis(), TimeUnit.MILLISECONDS);
                } catch (TimeoutException | InterruptedException e) {
                    // kill() does nothing while the image is pulled, the interrupt stops the runner in that phase too
                    task.kill();
                    execution.cancel(true);
                    throw e;
                }
            }
        }

        private AbstractExecScript buildTask(Language language, String file, String requestedImage) {
            var properties = new HashMap<String, Object>();
            properties.put("id", TOOL_NAME);
            properties.put("type", language.taskType());
            properties.put("commands", List.of(language.command.formatted(file)));
            if (fixedImage != null || requestedImage != null) {
                properties.put(CONTAINER_IMAGE, fixedImage != null ? fixedImage : requestedImage);
            }
            if (taskRunner != null) {
                properties.put("taskRunner", JacksonMapper.toMap(taskRunner));
            }
            return (AbstractExecScript) JacksonMapper.ofJson().convertValue(properties, Task.class);
        }

        // the other outputs would mislead the model: `outputFiles` is empty even when the script saved files
        private Map<String, Object> result(Output output) {
            var result = new LinkedHashMap<String, Object>();
            if (output instanceof ScriptOutput scriptOutput) {
                result.put("exitCode", scriptOutput.getExitCode());
                var lastLines = StringUtils.defaultString(scriptOutput.getLogTail());
                result.put("lastPrintedLines", PrintedLines.of(scriptOutput));

                var lineCount = scriptOutput.getStdOutLineCount() + scriptOutput.getStdErrLineCount();
                if (lineCount > StringUtils.countMatches(lastLines, '\n') + 1 || lastLines.length() > PrintedLines.MAX_LENGTH) {
                    result.put("note", "Only the end of the output is shown, the script printed %d lines. Save long output to a file and read it in parts.".formatted(lineCount));
                }
            }
            return result;
        }

        private String failure(Output output, String error) throws JsonProcessingException {
            var result = result(output);
            result.put("error", error);
            return JacksonMapper.ofJson().writeValueAsString(result);
        }
    }
}
