package io.kestra.plugin.ai.provider;

import java.time.Duration;
import java.util.Map;

import com.fasterxml.jackson.databind.annotation.JsonDeserialize;

import io.kestra.core.exceptions.IllegalVariableEvaluationException;
import io.kestra.core.models.annotations.Example;
import io.kestra.core.models.annotations.Plugin;
import io.kestra.core.models.property.Property;
import io.kestra.core.runners.RunContext;
import io.kestra.plugin.ai.domain.ChatConfiguration;
import io.kestra.plugin.ai.domain.ModelProvider;

import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.chat.request.ResponseFormatType;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.image.ImageModel;
import dev.langchain4j.model.localai.LocalAiEmbeddingModel;
import dev.langchain4j.model.openai.OpenAiChatModel;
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
@JsonDeserialize
@Schema(
    title = "Use LocalAI OpenAI-compatible server",
    description = "Targets a self-hosted LocalAI instance via its OpenAI-compatible API for chat/embeddings/images. Set `baseUrl` if your server is not on the default. `topK` is forwarded as `top_k` when configured."
)
@Plugin(
    examples = {
        @Example(
            title = "Chat completion with LocalAI",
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
                          type: io.kestra.plugin.ai.provider.LocalAI
                          modelName: gemma-3-1b-it
                          baseUrl: http://localhost:8080/v1
                        messages:
                          - type: SYSTEM
                            content: You are a helpful assistant, answer concisely, avoid overly casual language or unnecessary verbosity.
                          - type: USER
                            content: "{{ inputs.prompt }}"
                    """
            }
        )
    },
    aliases = "io.kestra.plugin.langchain4j.provider.LocalAI"
)
public class LocalAI extends ModelProvider {

    @Schema(
        title = "API base URL",
        description = "Base URL of the LocalAI server's OpenAI-compatible API. No default: this property is required.",
        example = "http://localhost:8080/v1"
    )
    @NotNull
    @PluginProperty(group = "main")
    private Property<String> baseUrl;

    @Override
    public ChatModel chatModel(RunContext runContext, ChatConfiguration configuration) throws IllegalVariableEvaluationException {
        return chatModel(runContext, configuration, Duration.ofSeconds(120));
    }

    @Override
    public ChatModel chatModel(RunContext runContext, ChatConfiguration configuration, Duration timeout) throws IllegalVariableEvaluationException {
        var rTopK = runContext.render(configuration.getTopK()).as(Integer.class).orElse(null);

        if (configuration.computeResponseFormat(runContext).type() == ResponseFormatType.JSON) {
            throw new IllegalArgumentException(
                "LocalAI does not support a JSON response format: remove configuration.responseFormat or set its type to TEXT. "
                    + "For JSON mode, use the OpenAI provider with baseUrl set to your LocalAI OpenAI-compatible endpoint."
            );
        }
        var chatModelBuilder = OpenAiChatModel.builder()
            .modelName(runContext.render(this.getModelName()).as(String.class).orElseThrow())
            .baseUrl(runContext.render(this.baseUrl).as(String.class).orElseThrow()) // for local, it is required
            .apiKey("not-needed")
            .temperature(runContext.render(configuration.getTemperature()).as(Double.class).orElse(0.7)) // keep the LocalAiChatModel default
            .topP(runContext.render(configuration.getTopP()).as(Double.class).orElse(null))
            .seed(runContext.render(configuration.getSeed()).as(Integer.class).orElse(null))
            .logRequests(runContext.render(configuration.getLogRequests()).as(Boolean.class).orElse(false))
            .logResponses(runContext.render(configuration.getLogResponses()).as(Boolean.class).orElse(false))
            .maxTokens(runContext.render(configuration.getMaxToken()).as(Integer.class).orElse(null))
            .timeout(timeout);

        if (rTopK != null) {
            chatModelBuilder.customParameters(Map.of("top_k", rTopK));
        }

        var httpClientBuilder = buildHttpClientBuilder(runContext);
        if (httpClientBuilder != null) {
            chatModelBuilder.httpClientBuilder(httpClientBuilder);
        }

        return chatModelBuilder.build();
    }

    @Override
    public ImageModel imageModel(RunContext runContext) {
        throw new UnsupportedOperationException("LocalAI is currently not supported for image generation.");
    }

    @Override
    public EmbeddingModel embeddingModel(RunContext runContext) throws IllegalVariableEvaluationException {
        rejectProxy(runContext, "LocalAI", "the underlying client cannot route requests through a proxy.");
        return LocalAiEmbeddingModel.builder()
            .modelName(runContext.render(this.getModelName()).as(String.class).orElseThrow())
            .baseUrl(runContext.render(this.baseUrl).as(String.class).orElseThrow()) // for local, it is required
            .build();

    }
}
