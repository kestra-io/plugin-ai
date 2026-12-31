package io.kestra.plugin.ai.tool;

import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Execution;
import org.junit.jupiter.api.parallel.ExecutionMode;
import org.junit.jupiter.api.parallel.ResourceLock;

import io.kestra.core.junit.annotations.KestraTest;
import io.kestra.core.models.property.Property;
import io.kestra.core.models.tasks.RunnableTask;
import io.kestra.core.models.tasks.Task;
import io.kestra.core.runners.RunContext;
import io.kestra.core.runners.RunContextFactory;
import io.kestra.core.serializers.JacksonMapper;
import io.kestra.plugin.core.log.Log;
import io.kestra.plugin.kestra.logs.Fetch;
import io.kestra.plugin.scripts.exec.scripts.models.ScriptOutput;

import dev.langchain4j.agent.tool.ToolExecutionRequest;
import dev.langchain4j.agent.tool.ToolSpecification;
import dev.langchain4j.service.tool.ToolExecutor;
import jakarta.inject.Inject;
import lombok.NoArgsConstructor;
import lombok.experimental.SuperBuilder;

import static org.assertj.core.api.Assertions.assertThat;

@Execution(ExecutionMode.SAME_THREAD)
@ResourceLock("kestra-h2-flyway")
@KestraTest
class KestraTaskToolTest {
    @Inject
    private RunContextFactory runContextFactory;

    @Test
    void shouldIgnoreArgumentsThatAreNotToolParameters() throws Exception {
        var task = KestraTaskTest.MyAwesomeTask.builder().id("awesome").type(KestraTaskTest.MyAwesomeTask.class.getName())
            .number(Property.ofValue(8))
            .string(Property.ofValue("..."))
            .message(KestraTaskTest.MyAwesomeTask.Message.builder().key("flowKey").value("flowValue").build())
            .build();
        var tool = toolOf(task);

        assertThat(tool.getKey().parameters().properties()).containsOnlyKeys("string");

        tool.getValue().execute(
            ToolExecutionRequest.builder().id("1").name("kestra_task_awesome")
                .arguments("{\"string\":\"Hello World\",\"number\":99,\"optional\":\"unset in the flow\",\"message\":{\"value\":\"modelValue\"}}")
                .build(),
            "memory"
        );

        assertThat(KestraTaskTest.MyAwesomeTask.spy).isEqualTo("8-Hello World-null-[flowKey:flowValue]");
    }

    @Test
    void shouldNotPassAPlaceholderTheModelDidNotFillToTheTask() throws Exception {
        for (var placeholder : List.of("...", "[\"...\"]")) {
            var task = KestraTaskTest.MyAwesomeTask.builder().id("awesome").type(KestraTaskTest.MyAwesomeTask.class.getName())
                .number(Property.ofValue(8))
                .string(Property.ofValue("fixed"))
                .optional(Property.ofValue(placeholder))
                .message(KestraTaskTest.MyAwesomeTask.Message.builder().key("k").value("v").build())
                .build();

            toolOf(task).getValue().execute(ToolExecutionRequest.builder().id("1").name("kestra_task_awesome").arguments("{\"optional\":null}").build(), "memory");

            assertThat(KestraTaskTest.MyAwesomeTask.spy).as(placeholder).isEqualTo("8-fixed-null-[k:v]");
        }
    }

    @Test
    void shouldAskTheModelToFillAPlaceholderInAList() throws Exception {
        var specification = toolOf(
            Fetch.builder().id("fetch").type(Fetch.class.getName()).tasksId(Property.ofValue(List.of("..."))).build()
        ).getKey();

        assertThat(specification.parameters().properties()).containsKey("tasksId");
    }

    @Test
    void shouldUseTheTaskDescriptionAsToolDescription() throws Exception {
        var described = toolOf(Log.builder().id("log").type(Log.class.getName()).description("Write a line to the audit log.").message("...").build());
        var undescribed = toolOf(Log.builder().id("log").type(Log.class.getName()).message("...").build());

        assertThat(described.getKey().description()).isEqualTo("Write a line to the audit log.");
        assertThat(undescribed.getKey().description()).startsWith("This tool allows you to call a Kestra task.");
    }

    @Test
    void shouldNotRunTheTaskWhenAnArgumentContainsAPebbleExpression() throws Exception {
        var arguments = List.of(
            "\"{{ secret('TOKEN') }}\"",
            "\"{% if true %}{% endif %}\"",
            "[\"echo {{ secret('TOKEN') }}\"]",
            "{\"nested\":{\"key\":\"{{ secret('TOKEN') }}\"}}",
            // a list sent as a string: the escaped braces are only decoded when the property is rendered
            "\"[\\\"\\\\u007b\\\\u007B secret('TOKEN') }}\\\"]\"",
            "\"[\\\"{\\\\u0025 if true %}\\\"]\""
        );

        for (var argument : arguments) {
            KestraTaskTest.MyAwesomeTask.spy = null;

            assertThat(executeWithString(argument)).as(argument).startsWith("The task was not run because the argument 'string' contains a Pebble expression.");
            assertThat(KestraTaskTest.MyAwesomeTask.spy).as(argument).isNull();
        }
    }

    @Test
    void shouldAcceptBracesThatAreNotAPebbleExpression() throws Exception {
        executeWithString("\"awk '{print $1}' && echo ${HOME}\"");

        assertThat(KestraTaskTest.MyAwesomeTask.spy).isEqualTo("8-awk '{print $1}' && echo ${HOME}-null-[k:v]");
    }

    @Test
    void shouldReturnWhatTheCommandsPrintedToTheModel() throws Exception {
        var result = toolOf(PrintingTask.builder().id("shell").type(PrintingTask.class.getName()).build()).getValue().execute(
            ToolExecutionRequest.builder().id("1").name("kestra_task_shell").arguments("{}").build(),
            "memory"
        );

        assertThat(JacksonMapper.toMap(result)).containsEntry("lastPrintedLines", "hello").containsEntry("exitCode", 0);
    }

    private String executeWithString(String jsonValue) throws Exception {
        var task = KestraTaskTest.MyAwesomeTask.builder().id("awesome").type(KestraTaskTest.MyAwesomeTask.class.getName())
            .number(Property.ofValue(8))
            .string(Property.ofValue("..."))
            .message(KestraTaskTest.MyAwesomeTask.Message.builder().key("k").value("v").build())
            .build();
        return toolOf(task).getValue().execute(
            ToolExecutionRequest.builder().id("1").name("kestra_task_awesome").arguments("{\"string\":%s}".formatted(jsonValue)).build(),
            "memory"
        );
    }

    private Map.Entry<ToolSpecification, ToolExecutor> toolOf(Task task) throws Exception {
        return KestraTask.builder().tasks(List.of(task)).build().tool(runContextFactory.of(), Map.of()).entrySet().iterator().next();
    }

    @SuperBuilder
    @NoArgsConstructor
    public static class PrintingTask extends Task implements RunnableTask<ScriptOutput> {
        @Override
        public ScriptOutput run(RunContext runContext) {
            return ScriptOutput.builder().exitCode(0).logTail("hello").build();
        }
    }
}
