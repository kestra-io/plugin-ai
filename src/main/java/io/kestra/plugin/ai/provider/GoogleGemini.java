package io.kestra.plugin.ai.provider;

import java.time.Duration;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.regex.Pattern;

import com.fasterxml.jackson.databind.annotation.JsonDeserialize;

import io.kestra.core.exceptions.IllegalVariableEvaluationException;
import io.kestra.core.models.annotations.Example;
import io.kestra.core.models.annotations.Plugin;
import io.kestra.core.models.property.Property;
import io.kestra.core.runners.RunContext;
import io.kestra.plugin.ai.domain.ChatConfiguration;
import io.kestra.plugin.ai.domain.ModelProvider;

import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.chat.listener.ChatModelListener;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.googleai.GeminiThinkingConfig;
import dev.langchain4j.model.googleai.GoogleAiEmbeddingModel;
import dev.langchain4j.model.googleai.GoogleAiGeminiChatModel;
import dev.langchain4j.model.image.ImageModel;
import io.swagger.v3.oas.annotations.media.Schema;
import lombok.AllArgsConstructor;
import lombok.Builder;
import lombok.Getter;
import lombok.NoArgsConstructor;
import lombok.experimental.SuperBuilder;
import io.kestra.core.models.annotations.PluginProperty;

@Getter
@SuperBuilder
@NoArgsConstructor
@AllArgsConstructor
@JsonDeserialize
@Schema(
    title = "Use Google Gemini models",
    description = """
        Supports Gemini chat and embeddings (image generation is not currently supported). Tools do not support JSON Schema `anyOf`, and tools cannot be combined with responseFormat; configure either but not both.

        Thinking models (e.g. gemini-3.5-flash) attach a `thought_signature` to every function-call part. \
        This provider automatically captures those signatures (`returnThinking` defaults to `true`) and re-attaches \
        them to the conversation history for every follow-up request (`sendThinking` is always enabled), preventing \
        the `400 INVALID_ARGUMENT – Function call is missing a thought_signature` error.

        In addition, on Gemini 2.x models thinking is disabled by default (`thinkingBudget = 0`) to reduce \
        token usage, unless `thinkingEnabled: true` or `thinkingBudgetTokens > 0` is explicitly set. \
        Gemini 3 models cannot have thinking turned off, so no thinking budget is sent for them by default \
        and the model applies its own; set `thinkingBudgetTokens` to cap it."""
)
@Plugin(
    examples = {
        @Example(
            title = "Chat completion with Google Gemini",
            full = true,
            code = {
                """
                    id: chat_completion
                    namespace: company.ai

                    inputs:
                      - id: prompt
                        type: STRING

                    tasks:
                      - id: chat_completion
                        type: io.kestra.plugin.ai.completion.ChatCompletion
                        provider:
                          type: io.kestra.plugin.ai.provider.GoogleGemini
                          apiKey: "{{ secret('GOOGLE_API_KEY') }}"
                          modelName: gemini-3.5-flash-lite
                        configuration:
                          thinkingEnabled: true
                          thinkingBudgetTokens: 1024
                          returnThinking: true
                        messages:
                          - type: SYSTEM
                            content: You are a helpful assistant, answer concisely, avoid overly casual language or unnecessary verbosity.
                          - type: USER
                            content: "{{ inputs.prompt }}"
                    """
            }
        ),
        @Example(
            title = "Chat completion with Google Gemini with a local base URL + PEM certificates",
            full = true,
            code = {
                """
                    id: chat_completion
                    namespace: company.ai

                    inputs:
                      - id: prompt
                        type: STRING

                    tasks:
                      - id: chat_completion
                        type: io.kestra.plugin.ai.completion.ChatCompletion
                        provider:
                          type: io.kestra.plugin.ai.provider.GoogleGemini
                          modelName: gemini-3.5-flash-lite
                          clientPem: "{{ secret('CLIENT_PEM') }}"
                          caPem: "{{ secret('CA_PEM') }}"
                          baseUrl: "https://internal.gemini.company.com/endpoint"
                        configuration:
                          thinkingEnabled: true
                          thinkingBudgetTokens: 1024
                          returnThinking: true
                        messages:
                          - type: SYSTEM
                            content: You are a helpful assistant, answer concisely, avoid overly casual language or unnecessary verbosity.
                          - type: USER
                            content: "{{ inputs.prompt }}"
                    """
            }
        )
    },
    aliases = "io.kestra.plugin.langchain4j.provider.GoogleGemini"
)
public class GoogleGemini extends ModelProvider {
    private static final Pattern GEMINI_MAJOR_VERSION = Pattern.compile("gemini-(\\d+)");

    @Schema(
        title = "API Key",
        description = "Google AI Studio API key used to authenticate requests. Store it as a Kestra secret rather than inline. Required unless certificate-based authentication is configured through `clientPem`, optionally with `caPem`.",
        example = "{{ secret('GEMINI_API_KEY') }}"
    )
    @PluginProperty(secret = true, group = "connection")
    private Property<String> apiKey;

    @Schema(
        title = "Embedding model configuration",
        description = "Settings applied when this provider is used to generate embeddings rather than chat completions. Not set by default, in which case the Gemini client defaults apply.",
        example = "{taskType: \"RETRIEVAL_DOCUMENT\", outputDimensionality: 768}"
    )
    @PluginProperty(group = "advanced")
    private EmbeddingModelConfiguration embeddingModelConfiguration;

    @Override
    public ChatModel chatModel(RunContext runContext, ChatConfiguration configuration) throws IllegalVariableEvaluationException {
        return chatModel(runContext, configuration, Duration.ofSeconds(120), Collections.emptyList());
    }

    @Override
    public ChatModel chatModel(RunContext runContext, ChatConfiguration configuration, Duration timeout, List<ChatModelListener> additionalListeners) throws IllegalVariableEvaluationException {
        var allListeners = new ArrayList<ChatModelListener>();
        allListeners.add(new TimingChatModelListener());
        allListeners.addAll(additionalListeners);

        var rApiKey = resolveAuth(runContext);
        GoogleAiGeminiChatModel.GoogleAiGeminiChatModelBuilder chatModelBuilder = GoogleAiGeminiChatModel.builder()
            .modelName(runContext.render(this.getModelName()).as(String.class).orElseThrow())
            .temperature(runContext.render(configuration.getTemperature()).as(Double.class).orElse(null))
            .topK(runContext.render(configuration.getTopK()).as(Integer.class).orElse(null))
            .topP(runContext.render(configuration.getTopP()).as(Double.class).orElse(null))
            .seed(runContext.render(configuration.getSeed()).as(Integer.class).orElse(null))
            .logRequests(runContext.render(configuration.getLogRequests()).as(Boolean.class).orElse(false))
            .logResponses(runContext.render(configuration.getLogResponses()).as(Boolean.class).orElse(false))
            .logger(runContext.logger())
            .responseFormat(configuration.computeResponseFormat(runContext))
            .listeners(allListeners)
            .thinkingConfig(getThinkingConfig(configuration, runContext))
            // Default returnThinking to true so that thought_signatures on function-call parts
            // are captured into AiMessage.attributes("thinking_signature").  Without this,
            // the signature is silently dropped and every subsequent tool-call request fails
            // with 400 INVALID_ARGUMENT on native thinking models (e.g. gemini-3.5-flash).
            .returnThinking(runContext.render(configuration.getReturnThinking()).as(Boolean.class).orElse(true))
            // Always re-attach the captured signature when rebuilding the conversation history
            // for follow-up requests.  This is a no-op for models that never produce signatures.
            .sendThinking(true)
            .maxOutputTokens(runContext.render(configuration.getMaxToken()).as(Integer.class).orElse(null))
            .timeout(timeout);

        if (rApiKey != null) {
            chatModelBuilder.apiKey(rApiKey);
        }

        var httpClientBuilder = buildHttpClientBuilder(runContext);
        if (httpClientBuilder != null) {
            chatModelBuilder.httpClientBuilder(httpClientBuilder);
        }

        String rBaseUrl = runContext.render(this.baseUrl).as(String.class).orElse(null);
        if (rBaseUrl != null) {
            chatModelBuilder.baseUrl(rBaseUrl);
        }

        return chatModelBuilder.build();
    }

    @Override
    public ImageModel imageModel(RunContext runContext) {
        throw new UnsupportedOperationException("Gemini is currently not supported for image generation.");
    }

    @Override
    public EmbeddingModel embeddingModel(RunContext runContext) throws IllegalVariableEvaluationException {
        var rApiKey = resolveAuth(runContext);
        GoogleAiEmbeddingModel.GoogleAiEmbeddingModelBuilder builder = GoogleAiEmbeddingModel.builder()
            .modelName(runContext.render(this.getModelName()).as(String.class).orElseThrow())
            .logger(runContext.logger());

        if (rApiKey != null) {
            builder.apiKey(rApiKey);
        }

        if (embeddingModelConfiguration != null) {
            builder
                .titleMetadataKey(runContext.render(this.embeddingModelConfiguration.titleMetadataKey).as(String.class).orElse(null))
                .taskType(runContext.render(this.embeddingModelConfiguration.taskType).as(GoogleAiEmbeddingModel.TaskType.class).orElse(null))
                .maxRetries(runContext.render(this.embeddingModelConfiguration.maxRetries).as(Integer.class).orElse(null))
                .outputDimensionality(runContext.render(this.embeddingModelConfiguration.outputDimensionality).as(Integer.class).orElse(null))
                .timeout(runContext.render(this.embeddingModelConfiguration.timeout).as(Duration.class).orElse(null));
        }

        var httpClientBuilder = buildHttpClientBuilder(runContext);
        if (httpClientBuilder != null) {
            builder.httpClientBuilder(httpClientBuilder);
        }

        return builder.build();
    }

    String resolveAuth(RunContext runContext) throws IllegalVariableEvaluationException {
        var rApiKey = runContext.render(this.apiKey).as(String.class).orElse(null);
        var rClientPem = runContext.render(this.getClientPem()).as(String.class).orElse(null);

        if (rApiKey == null && rClientPem == null) {
            throw new IllegalArgumentException(
                "GoogleGemini requires either `apiKey` or `clientPem` (optionally with `caPem`) for certificate-based authentication."
            );
        }

        return rApiKey;
    }

    GeminiThinkingConfig getThinkingConfig(final ChatConfiguration configuration, final RunContext runContext) throws IllegalVariableEvaluationException {
        var enabled = runContext.render(configuration.getThinkingEnabled()).as(Boolean.class).orElse(false);
        var maxTokens = runContext.render(configuration.getThinkingBudgetTokens()).as(Integer.class).orElse(null);

        if (!enabled && maxTokens == null) {
            // Gemini 2.x thinking models turn thinking on when no budget is given, so we pin the budget
            // to 0 to keep token usage down.
            // Gemini 3 models cannot have thinking turned off: they reject `thinkingBudget: 0` with
            // 400 INVALID_ARGUMENT.  For those, send no thinking configuration at all and let the model
            // apply its own default.  Thought signatures are still handled: `returnThinking` captures
            // them and `sendThinking` re-attaches them on follow-up requests.
            if (thinkingCannotBeDisabled(runContext)) {
                return null;
            }
            maxTokens = 0;
        }

        return GeminiThinkingConfig.builder()
            .includeThoughts(enabled)
            .thinkingBudget(maxTokens)
            .build();
    }

    /**
     * Gemini 3 and later are thinking-only models: they reject a `thinkingBudget` of 0.
     * Model names that don't carry a recognisable Gemini version are treated as pre-3.
     */
    private boolean thinkingCannotBeDisabled(final RunContext runContext) throws IllegalVariableEvaluationException {
        var rModelName = runContext.render(this.getModelName()).as(String.class).orElse("");
        var matcher = GEMINI_MAJOR_VERSION.matcher(rModelName);
        return matcher.find() && Integer.parseInt(matcher.group(1)) >= 3;
    }

    @Getter
    @Builder
    private static class EmbeddingModelConfiguration {
        @Schema(
            title = "Document title metadata key",
            description = "Metadata key whose value is passed to the model as the document's title, which improves retrieval quality by giving the document context. Not set by default.",
            example = "title"
        )
        @PluginProperty(group = "connection")
        private Property<String> titleMetadataKey;

        @Schema(
            title = "Embedding task type",
            description = "Downstream use the embeddings are optimized for, such as `RETRIEVAL_DOCUMENT`, `RETRIEVAL_QUERY`, `SEMANTIC_SIMILARITY` or `CLASSIFICATION`. Use the matching pair at ingestion and query time. Not set by default, in which case the Gemini default applies.",
            example = "RETRIEVAL_DOCUMENT"
        )
        private Property<GoogleAiEmbeddingModel.TaskType> taskType;

        @Schema(
            title = "Maximum retries",
            description = "Number of times a failed embedding request is retried before the task fails. Not set by default, in which case the Gemini client default applies.",
            example = "3"
        )
        @PluginProperty(group = "execution")
        private Property<Integer> maxRetries;

        @Schema(
            title = "Request timeout",
            description = "Maximum time to wait for each embedding request. Not set by default, in which case the Gemini client default applies.",
            example = "PT60S"
        )
        @PluginProperty(group = "execution")
        private Property<Duration> timeout;

        @Schema(
            title = "Output embedding size",
            description = "Length the embedding vectors are truncated to, which trades a little accuracy for smaller storage. It must match the dimensionality already used in the embedding store. Not set by default (the model's full dimensionality).",
            example = "768"
        )
        @PluginProperty(group = "advanced")
        private Property<Integer> outputDimensionality;
    }
}
