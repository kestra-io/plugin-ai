package io.kestra.plugin.ai.completion;

import java.time.Duration;
import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.ResourceLock;

import io.kestra.core.context.TestRunContextFactory;
import io.kestra.core.junit.annotations.KestraTest;
import io.kestra.core.models.property.Property;
import io.kestra.core.runners.RunContext;
import io.kestra.plugin.ai.domain.ChatConfiguration;
import io.kestra.plugin.ai.domain.GuardrailRule;
import io.kestra.plugin.ai.domain.Guardrails;
import io.kestra.plugin.ai.provider.Ollama;

import dev.langchain4j.data.message.AiMessage;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.chat.listener.ChatModelListener;
import dev.langchain4j.model.chat.request.ChatRequest;
import dev.langchain4j.model.chat.response.ChatResponse;
import dev.langchain4j.model.output.FinishReason;
import dev.langchain4j.model.output.TokenUsage;
import jakarta.inject.Inject;

import static org.assertj.core.api.Assertions.assertThat;

@ResourceLock("kestra-h2-flyway")
@KestraTest
class OutputGuardrailTokenUsageTest {
    @Inject
    private TestRunContextFactory runContextFactory;

    @Test
    void classificationKeepsTokenUsageWhenOutputGuardrailIsViolated() throws Exception {
        var runContext = runContextFactory.of("namespace", Map.of());
        var task = Classification.builder()
            .prompt(Property.ofValue("Is this good?"))
            .classes(Property.ofValue(List.of("positive", "negative")))
            .provider(fixedResponseProvider("SECRET"))
            .guardrails(rejectAnyResponse())
            .build();

        var output = task.run(runContext);

        assertThat(output.isGuardrailViolated()).isTrue();
        assertTokenUsage(output.getTokenUsage());
        assertThat(output.getFinishReason()).isEqualTo(FinishReason.STOP);
        assertThat(runContext.metrics()).anyMatch(metric -> metric.getName().equals("total.token.count") && ((Number) metric.getValue()).doubleValue() == 15);
    }

    @Test
    void jsonStructuredExtractionKeepsTokenUsageWhenOutputGuardrailIsViolated() throws Exception {
        var runContext = runContextFactory.of("namespace", Map.of());
        var task = JSONStructuredExtraction.builder()
            .prompt(Property.ofValue("My name is John"))
            .schemaName(Property.ofValue("Person"))
            .jsonFields(Property.ofValue(List.of("name")))
            .provider(fixedResponseProvider("{\"name\": \"SECRET\"}"))
            .guardrails(rejectAnyResponse())
            .build();

        var output = task.run(runContext);

        assertThat(output.isGuardrailViolated()).isTrue();
        assertTokenUsage(output.getTokenUsage());
        assertThat(output.getFinishReason()).isEqualTo(FinishReason.STOP);
        assertThat(runContext.metrics()).anyMatch(metric -> metric.getName().equals("total.token.count") && ((Number) metric.getValue()).doubleValue() == 15);
    }

    private static void assertTokenUsage(io.kestra.plugin.ai.domain.TokenUsage tokenUsage) {
        assertThat(tokenUsage).isNotNull();
        assertThat(tokenUsage.getInputTokenCount()).isEqualTo(10);
        assertThat(tokenUsage.getOutputTokenCount()).isEqualTo(5);
        assertThat(tokenUsage.getTotalTokenCount()).isEqualTo(15);
    }

    private static Guardrails rejectAnyResponse() {
        return Guardrails.builder()
            .output(List.of(
                GuardrailRule.builder()
                    .expression("{{ response.length < 1 }}")
                    .message("Response must be empty")
                    .build()
            ))
            .build();
    }

    private static Ollama fixedResponseProvider(String text) {
        ChatModel model = new ChatModel() {
            @Override
            public ChatResponse doChat(ChatRequest request) {
                return ChatResponse.builder()
                    .aiMessage(AiMessage.from(text))
                    .tokenUsage(new TokenUsage(10, 5))
                    .finishReason(FinishReason.STOP)
                    .modelName("stub-model")
                    .build();
            }
        };

        return new Ollama() {
            @Override
            public ChatModel chatModel(RunContext runContext, ChatConfiguration configuration, Duration timeout, List<ChatModelListener> additionalListeners) {
                return model;
            }
        };
    }
}
