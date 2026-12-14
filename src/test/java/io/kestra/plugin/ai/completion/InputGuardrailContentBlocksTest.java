package io.kestra.plugin.ai.completion;

import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.ResourceLock;

import io.kestra.core.context.TestRunContextFactory;
import io.kestra.core.junit.annotations.KestraTest;
import io.kestra.core.models.property.Property;
import io.kestra.core.runners.RunContext;
import io.kestra.plugin.ai.domain.ChatConfiguration;
import io.kestra.plugin.ai.domain.ChatMessage;
import io.kestra.plugin.ai.domain.ChatMessageType;
import io.kestra.plugin.ai.domain.GuardrailRule;
import io.kestra.plugin.ai.domain.Guardrails;
import io.kestra.plugin.ai.domain.ModelProvider;

import dev.langchain4j.data.message.AiMessage;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.chat.request.ChatRequest;
import dev.langchain4j.model.chat.response.ChatResponse;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.image.ImageModel;
import dev.langchain4j.model.output.FinishReason;
import dev.langchain4j.model.output.TokenUsage;
import jakarta.inject.Inject;
import lombok.NoArgsConstructor;
import lombok.experimental.SuperBuilder;

import static org.assertj.core.api.Assertions.assertThat;

@ResourceLock("kestra-h2-flyway")
@KestraTest
class InputGuardrailContentBlocksTest {
    @Inject
    private TestRunContextFactory runContextFactory;

    private static Guardrails lengthGuardrail() {
        return Guardrails.builder()
            .input(List.of(GuardrailRule.builder().expression("{{ message | length < 10000 }}").message("Prompt is too long.").build()))
            .build();
    }

    private static Guardrails shortPromptGuardrail() {
        return Guardrails.builder()
            .input(List.of(GuardrailRule.builder().expression("{{ message | length < 10 }}").message("Prompt is too long.").build()))
            .build();
    }

    private static Guardrails textRequiredGuardrail() {
        return Guardrails.builder()
            .input(List.of(GuardrailRule.builder().expression("{{ message | length > 0 }}").message("Text is required.").build()))
            .build();
    }

    private static ChatMessage.ContentBlock text(String t) {
        return ChatMessage.ContentBlock.builder().type(ChatMessage.ContentBlock.Type.TEXT).text(t).build();
    }

    @Test
    void classificationWithContentBlocksAndInputGuardrail() throws Exception {
        RunContext runContext = runContextFactory.of(Map.of());

        var task = Classification.builder()
            .provider(FixedAnswerProvider.builder().type(FixedAnswerProvider.class.getName()).modelName(Property.ofValue("fake")).build())
            .classes(Property.ofValue(List.of("positive", "negative")))
            .contentBlocks(Property.ofValue(List.of(text("I love this product"))))
            .guardrails(lengthGuardrail())
            .build();

        var output = task.run(runContext);

        assertThat(output.isGuardrailViolated()).isFalse();
        assertThat(output.getClassification()).isEqualTo("positive");
    }

    @Test
    void chatCompletionWithMultiBlockUserMessageAndInputGuardrail() throws Exception {
        RunContext runContext = runContextFactory.of(Map.of());

        var task = ChatCompletion.builder()
            .provider(FixedAnswerProvider.builder().type(FixedAnswerProvider.class.getName()).modelName(Property.ofValue("fake")).build())
            .messages(Property.ofValue(List.of(
                ChatMessage.builder().type(ChatMessageType.USER).contentBlocks(List.of(text("Describe the attached report."), text("Report body: revenue grew 4 percent."))).build()
            )))
            .guardrails(lengthGuardrail())
            .build();

        var output = task.run(runContext);

        assertThat(output.isGuardrailViolated()).isFalse();
        assertThat(output.getTextOutput()).isEqualTo("positive");
    }

    @Test
    void classificationInputGuardrailSeesContentBlocksText() throws Exception {
        RunContext runContext = runContextFactory.of(Map.of());

        var task = Classification.builder()
            .provider(FixedAnswerProvider.builder().type(FixedAnswerProvider.class.getName()).modelName(Property.ofValue("fake")).build())
            .classes(Property.ofValue(List.of("positive", "negative")))
            .contentBlocks(Property.ofValue(List.of(text("I love this product"))))
            .guardrails(shortPromptGuardrail())
            .build();

        var output = task.run(runContext);

        assertThat(output.isGuardrailViolated()).isTrue();
        assertThat(output.getGuardrailViolationMessage()).isEqualTo("Input guardrail: Prompt is too long.");
    }

    @Test
    void jsonStructuredExtractionWithContentBlocksAndInputGuardrail() throws Exception {
        RunContext runContext = runContextFactory.of(Map.of());

        var task = JSONStructuredExtraction.builder()
            .provider(FixedAnswerProvider.builder().type(FixedAnswerProvider.class.getName()).modelName(Property.ofValue("fake")).build())
            .schemaName(Property.ofValue("person"))
            .jsonFields(Property.ofValue(List.of("name")))
            .contentBlocks(Property.ofValue(List.of(text("Hello, my name is Alice."))))
            .guardrails(lengthGuardrail())
            .build();

        var output = task.run(runContext);

        assertThat(output.isGuardrailViolated()).isFalse();
    }

    @Test
    void chatCompletionInputGuardrailSeesAllTextBlocks() throws Exception {
        RunContext runContext = runContextFactory.of(Map.of());

        var task = ChatCompletion.builder()
            .provider(FixedAnswerProvider.builder().type(FixedAnswerProvider.class.getName()).modelName(Property.ofValue("fake")).build())
            .messages(Property.ofValue(List.of(
                ChatMessage.builder().type(ChatMessageType.USER).contentBlocks(List.of(text("Describe the attached report."), text("Report body: revenue grew 4 percent."))).build()
            )))
            .guardrails(shortPromptGuardrail())
            .build();

        var output = task.run(runContext);

        assertThat(output.isGuardrailViolated()).isTrue();
        assertThat(output.getGuardrailViolationMessage()).contains("Prompt is too long.");
    }

    @Test
    void classificationInputGuardrailCannotSeePdfBlocksText() throws Exception {
        RunContext runContext = runContextFactory.of(Map.of());

        var task = Classification.builder()
            .provider(FixedAnswerProvider.builder().type(FixedAnswerProvider.class.getName()).modelName(Property.ofValue("fake")).build())
            .classes(Property.ofValue(List.of("positive", "negative")))
            .contentBlocks(Property.ofValue(List.of(
                ChatMessage.ContentBlock.builder().type(ChatMessage.ContentBlock.Type.PDF).uri("kestra:///docs/report.pdf").build()
            )))
            .guardrails(textRequiredGuardrail())
            .build();

        var output = task.run(runContext);

        assertThat(output.isGuardrailViolated()).isTrue();
        assertThat(output.getGuardrailViolationMessage()).isEqualTo("Input guardrail: Text is required.");
    }

    @SuperBuilder
    @NoArgsConstructor
    public static class FixedAnswerProvider extends ModelProvider {
        @Override
        public ChatModel chatModel(RunContext runContext, ChatConfiguration configuration) {
            return new ChatModel() {
                @Override
                public ChatResponse doChat(ChatRequest request) {
                    return ChatResponse.builder()
                        .aiMessage(AiMessage.from("positive"))
                        .tokenUsage(new TokenUsage(10, 1))
                        .finishReason(FinishReason.STOP)
                        .build();
                }
            };
        }

        @Override
        public ImageModel imageModel(RunContext runContext) {
            throw new UnsupportedOperationException();
        }

        @Override
        public EmbeddingModel embeddingModel(RunContext runContext) {
            throw new UnsupportedOperationException();
        }
    }
}
