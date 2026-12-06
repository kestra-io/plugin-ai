package io.kestra.plugin.ai.memory;

import java.util.Map;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Execution;
import org.junit.jupiter.api.parallel.ExecutionMode;
import org.junit.jupiter.api.parallel.ResourceLock;

import io.kestra.core.context.TestRunContextFactory;
import io.kestra.core.junit.annotations.KestraTest;
import io.kestra.core.models.property.Property;
import io.kestra.core.runners.RunContext;
import io.kestra.core.utils.IdUtils;
import io.kestra.plugin.ai.ContainerTest;
import io.kestra.plugin.ai.domain.ChatConfiguration;
import io.kestra.plugin.ai.domain.MemoryProvider.Drop;
import io.kestra.plugin.ai.provider.Ollama;
import io.kestra.plugin.ai.rag.ChatCompletion;

import dev.langchain4j.data.message.UserMessage;
import dev.langchain4j.memory.ChatMemory;
import jakarta.inject.Inject;

import static org.assertj.core.api.Assertions.assertThat;

@Execution(ExecutionMode.SAME_THREAD)
@ResourceLock("kestra-h2-flyway")
@KestraTest
class KestraKVStoreTest extends ContainerTest {
    @Inject
    private TestRunContextFactory runContextFactory;

    @Test
    void testMemory() throws Exception {
        RunContext runContext = runContextFactory.of(
            "io.kestra.plugin.ai.memory", Map.of(
                "modelName", "tinydolphin",
                "embeddingModelName", "chroma/all-minilm-l6-v2-f32",
                "endpoint", ollamaEndpoint,
                "labels", Map.of("system", Map.of("correlationId", IdUtils.create()))
            )
        );

        var rag = ChatCompletion.builder()
            .chatProvider(
                Ollama.builder()
                    .type(Ollama.class.getName())
                    .modelName(Property.ofExpression("{{ modelName }}"))
                    .endpoint(Property.ofExpression("{{ endpoint }}"))
                    .build()
            )
            .embeddingProvider(
                Ollama.builder()
                    .type(Ollama.class.getName())
                    .modelName(Property.ofExpression("{{ embeddingModelName }}"))
                    .endpoint(Property.ofExpression("{{ endpoint }}"))
                    .build()
            )
            .embeddings(io.kestra.plugin.ai.embeddings.KestraKVStore.builder().build())
            .memory(KestraKVStore.builder().build())
            .prompt(Property.ofValue("Hello, my name is John"))
            // Use a low temperature and a fixed seed so the completion would be more deterministic
            .chatConfiguration(ChatConfiguration.builder().temperature(Property.ofValue(0.1)).seed(Property.ofValue(123456789)).build())
            .build();

        var ragOutput = rag.run(runContext);
        assertThat(ragOutput.getTextOutput()).isNotNull();

        // call it a second time, it should use the memory
        rag = ChatCompletion.builder()
            .chatProvider(
                Ollama.builder()
                    .type(Ollama.class.getName())
                    .modelName(Property.ofExpression("{{ modelName }}"))
                    .endpoint(Property.ofExpression("{{ endpoint }}"))
                    .build()
            )
            .embeddingProvider(
                Ollama.builder()
                    .type(Ollama.class.getName())
                    .modelName(Property.ofExpression("{{ embeddingModelName }}"))
                    .endpoint(Property.ofExpression("{{ endpoint }}"))
                    .build()
            )
            .embeddings(io.kestra.plugin.ai.embeddings.KestraKVStore.builder().build())
            .memory(KestraKVStore.builder().build())
            .prompt(Property.ofValue("What's my name?"))
            // Use a low temperature and a fixed seed so the completion would be more deterministic
            .chatConfiguration(ChatConfiguration.builder().temperature(Property.ofValue(0.1)).seed(Property.ofValue(123456789)).build())
            .build();

        ragOutput = rag.run(runContext);
        assertThat(ragOutput.getTextOutput()).isNotNull();
        assertThat(ragOutput.getTextOutput()).contains("John");
    }

    @Test
    void overlappingRunsKeepTheirOwnMemory() throws Exception {
        var memory = KestraKVStore.builder().memoryId(Property.ofExpression("{{ conv }}")).build();
        RunContext rcA = runContextFactory.of("io.kestra.plugin.ai.memory", Map.of("conv", "conv-a-" + IdUtils.create()));
        RunContext rcB = runContextFactory.of("io.kestra.plugin.ai.memory", Map.of("conv", "conv-b-" + IdUtils.create()));

        ChatMemory a = memory.chatMemory(rcA);
        ChatMemory b = memory.chatMemory(rcB);
        a.add(UserMessage.from("I am Alice"));
        b.add(UserMessage.from("I am Bob"));
        memory.close(rcA, a);
        memory.close(rcB, b);

        assertThat(memory.chatMemory(rcA).messages().toString()).contains("Alice").doesNotContain("Bob");
        assertThat(memory.chatMemory(rcB).messages().toString()).contains("Bob").doesNotContain("Alice");
    }

    @Test
    void runFailingBeforeLoadingMemoryDoesNotSaveAnotherRunsMemory() throws Exception {
        var memory = KestraKVStore.builder().memoryId(Property.ofExpression("{{ conv }}")).build();
        RunContext rcA = runContextFactory.of("io.kestra.plugin.ai.memory", Map.of("conv", "conv-a-" + IdUtils.create()));
        RunContext rcB = runContextFactory.of("io.kestra.plugin.ai.memory", Map.of("conv", "conv-b-" + IdUtils.create()));

        ChatMemory a = memory.chatMemory(rcA);
        a.add(UserMessage.from("I am Alice"));
        memory.close(rcA, a);
        memory.close(rcB, null);

        assertThat(memory.chatMemory(rcB).messages()).isEmpty();
    }

    @Test
    void dropAfterTaskRunStillLoadsPreviousMessages() throws Exception {
        RunContext runContext = seededConversation();
        var memory = KestraKVStore.builder()
            .memoryId(Property.ofExpression("{{ conv }}"))
            .drop(Property.ofValue(Drop.AFTER_TASKRUN))
            .build();

        ChatMemory loaded = memory.chatMemory(runContext);
        assertThat(loaded.messages().toString()).contains("My name is John");

        // the conversation is dropped once the task is done
        memory.close(runContext, loaded);
        assertThat(KestraKVStore.builder().memoryId(Property.ofExpression("{{ conv }}")).build().chatMemory(runContext).messages()).isEmpty();
    }

    @Test
    void dropBeforeTaskRunStartsWithEmptyMemory() throws Exception {
        RunContext runContext = seededConversation();
        var memory = KestraKVStore.builder()
            .memoryId(Property.ofExpression("{{ conv }}"))
            .drop(Property.ofValue(Drop.BEFORE_TASKRUN))
            .build();

        ChatMemory loaded = memory.chatMemory(runContext);
        assertThat(loaded.messages()).isEmpty();

        // the new conversation is kept after the task
        loaded.add(UserMessage.from("My name is Jane"));
        memory.close(runContext, loaded);
        assertThat(KestraKVStore.builder().memoryId(Property.ofExpression("{{ conv }}")).build().chatMemory(runContext).messages().toString())
            .contains("Jane")
            .doesNotContain("John");
    }

    private RunContext seededConversation() throws Exception {
        RunContext runContext = runContextFactory.of("io.kestra.plugin.ai.memory", Map.of("conv", "conv-" + IdUtils.create()));
        var memory = KestraKVStore.builder().memoryId(Property.ofExpression("{{ conv }}")).build();
        ChatMemory chatMemory = memory.chatMemory(runContext);
        chatMemory.add(UserMessage.from("My name is John"));
        memory.close(runContext, chatMemory);
        return runContext;
    }
}
