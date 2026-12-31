package io.kestra.plugin.ai.tool;

import java.nio.file.Files;
import java.time.Duration;
import java.util.List;
import java.util.Map;
import java.util.concurrent.FutureTask;
import java.util.concurrent.TimeUnit;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Execution;
import org.junit.jupiter.api.parallel.ExecutionMode;
import org.junit.jupiter.api.parallel.ResourceLock;

import com.github.tomakehurst.wiremock.WireMockServer;

import io.kestra.core.junit.annotations.KestraTest;
import io.kestra.core.models.property.Property;
import io.kestra.core.models.tasks.Task;
import io.kestra.core.runners.RunContext;
import io.kestra.core.runners.RunContextFactory;
import io.kestra.core.serializers.JacksonMapper;
import io.kestra.core.utils.TestsUtils;
import io.kestra.plugin.ai.agent.AIAgent;
import io.kestra.plugin.core.log.Log;
import io.kestra.plugin.core.runner.Process;

import dev.langchain4j.agent.tool.ToolExecutionRequest;
import dev.langchain4j.agent.tool.ToolSpecification;
import dev.langchain4j.exception.ToolExecutionException;
import dev.langchain4j.model.chat.request.json.JsonEnumSchema;
import dev.langchain4j.service.tool.ToolExecutor;
import jakarta.inject.Inject;

import static com.github.tomakehurst.wiremock.client.WireMock.okJson;
import static com.github.tomakehurst.wiremock.client.WireMock.post;
import static com.github.tomakehurst.wiremock.core.WireMockConfiguration.options;
import static com.github.tomakehurst.wiremock.stubbing.Scenario.STARTED;
import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

@Execution(ExecutionMode.SAME_THREAD)
@ResourceLock("kestra-h2-flyway")
@KestraTest
class ScriptTest {
    @Inject
    private RunContextFactory runContextFactory;

    @Test
    void shouldOnlyOfferTheLanguagesWhosePluginIsInstalled() throws Exception {
        var specification = toolOf(Script.builder().build(), runContext()).getKey();

        assertThat(specification.name()).isEqualTo("script");
        assertThat(languagesOf(specification)).containsExactly("PYTHON", "NODE", "SHELL");
        assertThat(specification.description()).contains("Available languages: PYTHON, NODE, SHELL.");
        assertThat(specification.parameters().properties()).containsKey("containerImage");
    }

    @Test
    void shouldNotLetTheModelChooseTheImageWhenTheFlowSetsIt() throws Exception {
        var tool = Script.builder().languages(Property.ofValue(List.of(Script.Language.SHELL))).containerImage(Property.ofValue("ubuntu")).build();

        var specification = toolOf(tool, runContext()).getKey();

        assertThat(languagesOf(specification)).containsExactly("SHELL");
        assertThat(specification.parameters().properties()).doesNotContainKey("containerImage");
    }

    @Test
    void shouldRejectAnInvalidConfiguration() {
        var missingPlugin = Script.builder().languages(Property.ofValue(List.of(Script.Language.SHELL, Script.Language.RUBY))).build();
        assertThatThrownBy(() -> toolOf(missingPlugin, runContext()))
            .isInstanceOf(IllegalArgumentException.class)
            .hasMessageContaining("plugin-script-ruby")
            .hasMessageNotContaining("plugin-script-shell");

        var imageForSeveralLanguages = Script.builder().containerImage(Property.ofValue("ubuntu")).build();
        assertThatThrownBy(() -> toolOf(imageForSeveralLanguages, runContext()))
            .isInstanceOf(IllegalArgumentException.class)
            .hasMessageContaining("Set `languages` to a single language");

        var expressionFromAnInput = Script.builder()
            .languages(Property.ofValue(List.of(Script.Language.SHELL)))
            .containerImage(Property.ofExpression("{{ image }}"))
            .build();
        assertThatThrownBy(() -> expressionFromAnInput.tool(runContext(), Map.of("image", "{{ secret('TOKEN') }}")))
            .isInstanceOf(IllegalArgumentException.class)
            .hasMessageContaining("not a valid image name");
    }

    @Test
    void shouldNotEvaluatePebbleExpressionsInTheScript() throws Exception {
        var code = "echo '{{ 1 + 1 }} {% raw %} {% endraw %} {{ flow.id }}'";

        var result = run(onWorker().build(), runContext(), code);

        assertThat(result).containsEntry("lastPrintedLines", "{{ 1 + 1 }} {% raw %} {% endraw %} {{ flow.id }}");
    }

    @Test
    void shouldKeepFilesBetweenCallsInDocker() throws Exception {
        var runContext = runContext();
        var tool = Script.builder().languages(Property.ofValue(List.of(Script.Language.SHELL))).containerImage(Property.ofValue("ubuntu")).build();

        run(tool, runContext, "echo 42 > report.csv");
        var result = run(tool, runContext, "cat report.csv");

        assertThat(result).containsEntry("lastPrintedLines", "42");
        try (var files = Files.list(runContext.workingDir().path())) {
            assertThat(files.filter(Files::isRegularFile).map(file -> file.getFileName().toString())).containsExactly("report.csv");
        }
    }

    @Test
    void shouldReportAFailingScriptWithItsErrorToTheModel() throws Exception {
        var result = run(onWorker().build(), runContext(), "echo reading\ncat missing.csv\nexit 3");

        assertThat(result).containsEntry("exitCode", 3);
        assertThat(result.get("lastPrintedLines")).asString().contains("reading").contains("missing.csv");
        assertThat(result.get("error")).asString().contains("exit code 3");
    }

    @Test
    void shouldKeepTheEndOfALongOutput() throws Exception {
        var result = run(onWorker().build(), runContext(), "printf '%020000d' 0\necho end");

        assertThat(result.get("lastPrintedLines")).asString().hasSize(16_384).endsWith("end");
        assertThat(result.get("note")).asString().contains("Only the end of the output is shown");
    }

    @Test
    void shouldTellTheModelWhenLinesAreMissing() throws Exception {
        var complete = run(onWorker().build(), runContext(), "seq 1 99\necho");
        var cut = run(onWorker().build(), runContext(), "seq 1 101");

        assertThat(complete).doesNotContainKey("note");
        assertThat(cut.get("lastPrintedLines")).asString().startsWith("2\n").endsWith("101");
        assertThat(cut.get("note")).asString().contains("the script printed 101 lines");
    }

    @Test
    void shouldReportAnImageThatDoesNotExistToTheModel() throws Exception {
        var tool = Script.builder().languages(Property.ofValue(List.of(Script.Language.SHELL))).build();

        var result = toolOf(tool, runContext()).getValue().execute(request("SHELL", "echo 1", "ubuntu:does-not-exist"), "memory");

        assertThat(JacksonMapper.toMap(result).get("error")).asString().contains("ubuntu:does-not-exist");
    }

    @Test
    void shouldStopAScriptThatRunsForTooLong() throws Exception {
        var result = run(onWorker().timeout(Property.ofValue(Duration.ofSeconds(1))).build(), runContext(), "exec sleep 60");

        assertThat(result).containsEntry("error", "The script was stopped because it ran for more than PT1S.");
    }

    @Test
    void shouldFailTheAgentWhenItIsKilled() throws Exception {
        var tool = onWorker().build();
        var runContext = runContext();
        var executor = toolOf(tool, runContext).getValue();
        var started = runContext.workingDir().path().resolve("started");

        var execution = new FutureTask<>(() -> executor.execute(request("SHELL", "touch started\nexec sleep 60", null), "memory"));
        var agentThread = Thread.ofVirtual().start(execution);
        while (!Files.exists(started) && !execution.isDone()) {
            Thread.sleep(20);
        }
        assertThat(started).exists();

        // same order as the worker
        tool.kill();
        agentThread.interrupt();

        assertThatThrownBy(() -> execution.get(20, TimeUnit.SECONDS)).hasCauseInstanceOf(ToolExecutionException.class);
    }

    @Test
    void shouldReturnTheFilesOfTheScriptAsOutputsOfTheAgent() throws Exception {
        var toolCall = """
            {"id":"1","choices":[{"index":0,"finish_reason":"tool_calls","message":{"role":"assistant","tool_calls":[
              {"id":"call","type":"function","function":{"name":"script","arguments":"{\\"language\\":\\"SHELL\\",\\"script\\":\\"echo 42 > report.csv\\"}"}}]}}]}""";
        var answer = """
            {"id":"2","choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"done"}}]}""";
        var model = new WireMockServer(options().dynamicPort());
        model.start();
        try {
            model.stubFor(post("/chat/completions").inScenario("agent").whenScenarioStateIs(STARTED).willReturn(okJson(toolCall)).willSetStateTo("called"));
            model.stubFor(post("/chat/completions").inScenario("agent").whenScenarioStateIs("called").willReturn(okJson(answer)));
            var agent = (AIAgent) JacksonMapper.ofYaml().readValue("""
                id: agent
                type: io.kestra.plugin.ai.agent.AIAgent
                provider:
                  type: io.kestra.plugin.ai.provider.OpenAI
                  apiKey: test
                  modelName: test
                  baseUrl: %s
                prompt: Create report.csv
                outputFiles:
                  - report.csv
                tools:
                  - type: io.kestra.plugin.ai.tool.Script
                    languages:
                      - SHELL
                    taskRunner:
                      type: io.kestra.plugin.core.runner.Process
                """.formatted(model.baseUrl()), Task.class);

            var output = agent.run(TestsUtils.mockRunContext(runContextFactory, agent, Map.of()));

            assertThat(output.getTextOutput()).isEqualTo("done");
            assertThat(output.getOutputFiles()).containsOnlyKeys("report.csv");
        } finally {
            model.stop();
        }
    }

    @Test
    void shouldNotRunAScriptWithInvalidArguments() throws Exception {
        var runContext = runContext();
        var executor = toolOf(onWorker().build(), runContext).getValue();

        assertThat(executor.execute(request("PYTHON", "touch ran", null), "memory")).contains("`language` must be one of [SHELL]");
        assertThat(executor.execute(request("SHELL", " ", null), "memory")).contains("`script` must contain the source code");
        for (var image : List.of("{{ secret('TOKEN') }}", "ubuntu {% if true %}", "--privileged")) {
            assertThat(executor.execute(request("SHELL", "touch ran", image), "memory")).as(image).contains("not a valid image name");
        }

        assertThat(runContext.workingDir().path().resolve("ran")).doesNotExist();
    }

    private RunContext runContext() {
        var agent = Log.builder().id("agent").type(Log.class.getName()).message("test").build();
        return TestsUtils.mockRunContext(runContextFactory, agent, Map.of());
    }

    private static Script.ScriptBuilder<?, ?> onWorker() {
        return Script.builder().languages(Property.ofValue(List.of(Script.Language.SHELL))).taskRunner(Process.instance());
    }

    private static Map<String, Object> run(Script tool, RunContext runContext, String code) throws Exception {
        return JacksonMapper.toMap(toolOf(tool, runContext).getValue().execute(request("SHELL", code, null), "memory"));
    }

    private static ToolExecutionRequest request(String language, String script, String image) {
        try {
            var arguments = image == null ? Map.of("language", language, "script", script) : Map.of("language", language, "script", script, "containerImage", image);
            return ToolExecutionRequest.builder().id("1").name("script").arguments(JacksonMapper.ofJson().writeValueAsString(arguments)).build();
        } catch (Exception e) {
            throw new IllegalStateException("Unable to serialize the arguments.", e);
        }
    }

    private static List<String> languagesOf(ToolSpecification specification) {
        return ((JsonEnumSchema) specification.parameters().properties().get("language")).enumValues();
    }

    private static Map.Entry<ToolSpecification, ToolExecutor> toolOf(Script tool, RunContext runContext) throws Exception {
        return tool.tool(runContext, Map.of()).entrySet().iterator().next();
    }
}
