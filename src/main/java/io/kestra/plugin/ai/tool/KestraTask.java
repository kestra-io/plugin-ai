package io.kestra.plugin.ai.tool;

import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.regex.Pattern;
import java.util.stream.Collectors;

import org.apache.commons.lang3.StringUtils;

import com.fasterxml.jackson.databind.annotation.JsonDeserialize;

import io.kestra.core.exceptions.IllegalVariableEvaluationException;
import io.kestra.core.models.annotations.Example;
import io.kestra.core.models.annotations.Plugin;
import io.kestra.core.models.tasks.Output;
import io.kestra.core.models.tasks.RunnableTask;
import io.kestra.core.models.tasks.Task;
import io.kestra.core.runners.DefaultRunContext;
import io.kestra.core.runners.RunContext;
import io.kestra.core.serializers.JacksonMapper;
import io.kestra.core.utils.ListUtils;
import io.kestra.core.utils.MapUtils;
import io.kestra.plugin.ai.domain.ToolProvider;
import io.kestra.plugin.ai.tool.internal.JsonObjectSchemaTranslator;
import io.kestra.plugin.ai.tool.internal.PrintedLines;
import io.kestra.plugin.scripts.exec.scripts.models.ScriptOutput;

import dev.langchain4j.agent.tool.ToolExecutionRequest;
import dev.langchain4j.agent.tool.ToolSpecification;
import dev.langchain4j.exception.ToolExecutionException;
import dev.langchain4j.service.tool.ToolExecutor;
import io.swagger.v3.oas.annotations.media.Schema;
import jakarta.validation.constraints.NotNull;
import lombok.AllArgsConstructor;
import lombok.Getter;
import lombok.NoArgsConstructor;
import lombok.experimental.SuperBuilder;
import io.kestra.core.models.annotations.PluginProperty;

@Getter
@SuperBuilder
@NoArgsConstructor
@AllArgsConstructor
@Plugin(
    examples = {
        @Example(
            title = "Call a Kestra runnable task as a tool, letting the agent set the `message` property for you",
            full = true,
            code = {
                """
                        id: call_a_kestra_task
                        namespace: company.ai

                        tasks:
                          - id: agent
                            type: io.kestra.plugin.ai.agent.AIAgent
                            provider:
                              type: io.kestra.plugin.ai.provider.GoogleGemini
                              modelName: gemini-3.5-flash-lite
                              apiKey: "{{ secret('GEMINI_API_KEY') }}"
                            tools:
                              - type: io.kestra.plugin.ai.tool.KestraTask
                                tasks:
                                  - id: log
                                    type: io.kestra.plugin.core.log.Log
                                    message: "..." # This is a placeholder; the agent will fill it.
                            prompt: "Log the following message: 'Hello World!'"
                        """
            }
        ),
    }
)
@JsonDeserialize
@Schema(
    title = "Expose Kestra runnable tasks as tools",
    description = """
        Creates one tool per runnable task named `kestra_task_<taskId>`. The task `description` is sent to the agent as the tool description. Properties you set stay fixed; set a property to `...` (or `["..."]` for a list) to let the agent supply it. Unset required properties are also requested from the agent, and any other argument it sends is ignored. The task is not run when an argument sent by the agent contains a Pebble expression. For script tasks, the last printed lines are returned too, up to 100 lines and 16,384 characters. `anyOf` schemas are flattened to a single branch because many models do not support `anyOf`; the generated schema appears in debug logs."""
)
public class KestraTask extends ToolProvider {
    // This placeholder would be used in the flow definition to denote a property that the LLM must set.
    private static final String LLM_PLACEHOLDER = "...";
    private static final String LLM_LIST_PLACEHOLDER = "[\"...\"]";

    // a rendered expression could read secrets, and lists are parsed as JSON before rendering, so escaped characters count too
    private static final Pattern PEBBLE_EXPRESSION = Pattern.compile("(\\{|\\\\+u007b)([{%#]|\\\\+u00(7b|25|23))", Pattern.CASE_INSENSITIVE);

    private static final String DEFAULT_TOOL_DESCRIPTION = "This tool allows you to call a Kestra task. A Kestra task will respond with its output, which is a map of key/value pairs.";

    @Schema(
        title = "Kestra runnable tasks",
        description = "Runnable tasks exposed to the LLM as callable tools, one tool per task, named after each task's `id`. No default: this property is required.",
        example = "[{id: \"http_request\", type: \"io.kestra.plugin.core.http.Request\", uri: \"https://api.example.com/status\"}]"
    )
    @NotNull
    @PluginProperty(group = "main")
    private List<Task> tasks;

    @Override
    public Map<ToolSpecification, ToolExecutor> tool(RunContext runContext, Map<String, Object> additionalVariables) throws IllegalVariableEvaluationException {
        var defaultRunContext = (DefaultRunContext) runContext;
        var jsonSchemaGenerator = defaultRunContext.services().jsonSchemaGenerator();

        Map<ToolSpecification, ToolExecutor> tools = new HashMap<>();
        for (Task task : tasks) {
            // First, check that the task is a runnable task.
            if (!(task instanceof RunnableTask)) {
                throw new IllegalArgumentException("The KestraTask tool is only capable of calling runnable tasks but '" + task.getId() + "' is not a runnable task.");
            }

            var schemaAnnotation = Optional.ofNullable(task.getClass().getAnnotation(Schema.class));
            if (schemaAnnotation.isEmpty() && StringUtils.isBlank(task.getDescription())) {
                runContext.logger()
                    .warn("The task {} has no description, so the LLM may not understand what is its purpose; you may need to explicitly describe it in the prompt.", task.getId());
            }
            var description = schemaAnnotation.map(s -> s.title()).orElse(null);
            var schema = jsonSchemaGenerator.properties(Task.class, task.getClass());
            var taskProperties = JacksonMapper.toMap(task);

            // we will remove from the schema what's already set as taskProperties
            removeAlreadySet(schema, taskProperties);
            // then transform the schema as a Langchain4J schema
            var parameters = JsonObjectSchemaTranslator.fromOpenAPISchema(schema, description);
            runContext.logger().debug("Generated JSON schema:\n{}", parameters);

            var toolSpecification = ToolSpecification.builder()
                .name("kestra_task_" + task.getId())
                .description(StringUtils.defaultIfBlank(task.getDescription(), DEFAULT_TOOL_DESCRIPTION))
                .parameters(parameters)
                .build();
            runContext.logger().debug("Tool specification: {}", toolSpecification);
            var toolExecutor = new KestraTaskToolExecutor((RunnableTask<?>) task, runContext, parameters.properties().keySet());
            tools.put(toolSpecification, toolExecutor);
        }

        return tools;
    }

    @SuppressWarnings("unchecked")
    void removeAlreadySet(Map<String, Object> schema, Map<String, Object> taskProperties) {
        var properties = (Map<String, Object>) schema.get("properties");
        var required = (List<String>) schema.get("required");

        var requiredFields = ListUtils.emptyOnNull(required);

        // Only expose a field to the LLM if it's a "..." placeholder (agent must fill it) or if it's
        // unset AND required (mandatory fields the user forgot to set must still be asked of the agent).
        // Unset optional fields are hidden to prevent the LLM from hallucinating values for them.
        properties = MapUtils.emptyOnNull(properties).entrySet().stream()
            .filter(entry -> {
                var key = entry.getKey();
                if (!taskProperties.containsKey(key)) {
                    return requiredFields.contains(key);
                }
                return isPlaceholder(taskProperties.get(key));
            })
            // LinkedHashMap keeps the schema generator's property order, a HashMap would hand the model the parameters in hash order
            .collect(Collectors.toMap(Map.Entry::getKey, Map.Entry::getValue, (first, second) -> first, LinkedHashMap::new));
        schema.put("properties", properties);

        required = requiredFields.stream()
            .filter(entry -> !taskProperties.containsKey(entry) || isPlaceholder(taskProperties.get(entry)))
            .toList();
        schema.put("required", required);
    }

    private static boolean isPlaceholder(Object value) {
        // a dynamic list property is serialized as a JSON string, a static one as a list
        return LLM_PLACEHOLDER.equals(value) || LLM_LIST_PLACEHOLDER.equals(value) || List.of(LLM_PLACEHOLDER).equals(value);
    }

    static class KestraTaskToolExecutor implements ToolExecutor {
        private final RunnableTask<?> task;
        private final RunContext runContext;
        private final Set<String> parameterNames;

        KestraTaskToolExecutor(RunnableTask<?> task, RunContext runContext, Set<String> parameterNames) {
            this.task = task;
            this.runContext = runContext;
            this.parameterNames = parameterNames;
        }

        @Override
        public String execute(ToolExecutionRequest toolExecutionRequest, Object memoryId) {
            runContext.logger().debug("Tool execution request: {}", toolExecutionRequest);
            try {
                Map<String, Object> taskProperties = JacksonMapper.toMap(task);
                // a placeholder the model does not fill must not reach the task as a value
                taskProperties.values().removeIf(KestraTask::isPlaceholder);
                Map<String, Object> arguments = MapUtils.emptyOnNull(JacksonMapper.toMap(toolExecutionRequest.arguments()));
                for (var argument : arguments.entrySet()) {
                    var name = argument.getKey();
                    var value = argument.getValue();
                    if (!parameterNames.contains(name)) {
                        // models can send arguments that are not in the schema, applying them would override what the flow sets
                        runContext.logger().warn("Ignoring the argument '{}' sent by the model: it is not a parameter of the tool '{}'.", name, toolExecutionRequest.name());
                    } else if (value != null) {
                        if (PEBBLE_EXPRESSION.matcher(JacksonMapper.ofJson().writeValueAsString(value)).find()) {
                            runContext.logger().warn("The tool '{}' was not run: the argument '{}' sent by the model contains a Pebble expression.", toolExecutionRequest.name(), name);
                            // returned instead of thrown, a tool exception fails the agent
                            return "The task was not run because the argument '%s' contains a Pebble expression. Call the tool again without '{{', '{%%' or '{#'.".formatted(name);
                        }
                        taskProperties.put(name, value);
                    }
                }
                RunnableTask<?> runnable = JacksonMapper.ofJson().convertValue(taskProperties, task.getClass());
                Output output = runnable.run(runContext);
                if (output != null) {
                    Map<String, Object> outputMap = output.toMap();
                    if (output instanceof ScriptOutput scriptOutput && StringUtils.isNotBlank(scriptOutput.getLogTail())) {
                        // not part of toMap(), it is kept out of the execution outputs
                        outputMap.put("lastPrintedLines", PrintedLines.of(scriptOutput));
                    }
                    if (!MapUtils.isEmpty(outputMap)) {
                        return JacksonMapper.ofJson().writeValueAsString(outputMap);
                    }
                }

                // we return Success here so when a task has no output but reply successfully, the LLM knows it and didn't re-call the task
                return "Success";
            } catch (Exception e) {
                // TODO we may instead send the error to the LLM so it can decide to retry it or not
                throw new ToolExecutionException(e);
            }
        }
    }
}
