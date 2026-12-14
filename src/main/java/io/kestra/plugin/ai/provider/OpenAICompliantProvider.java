package io.kestra.plugin.ai.provider;

import java.time.Duration;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

import com.fasterxml.jackson.databind.annotation.JsonDeserialize;

import io.kestra.core.exceptions.IllegalVariableEvaluationException;
import io.kestra.core.models.annotations.PluginProperty;
import io.kestra.core.models.property.Property;
import io.kestra.core.runners.RunContext;
import io.kestra.plugin.ai.domain.ChatConfiguration;
import io.kestra.plugin.ai.domain.ModelProvider;

import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.chat.listener.ChatModelListener;
import dev.langchain4j.model.chat.request.ResponseFormat;
import dev.langchain4j.model.chat.request.ResponseFormatType;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.image.ImageModel;
import dev.langchain4j.model.openai.OpenAiChatModel;
import dev.langchain4j.model.openai.OpenAiEmbeddingModel;
import dev.langchain4j.model.openai.OpenAiImageModel;
import io.swagger.v3.oas.annotations.media.Schema;
import jakarta.validation.constraints.NotNull;
import lombok.AllArgsConstructor;
import lombok.Getter;
import lombok.NoArgsConstructor;
import lombok.experimental.SuperBuilder;

import static dev.langchain4j.model.chat.Capability.RESPONSE_FORMAT_JSON_SCHEMA;

@Getter
@SuperBuilder
@NoArgsConstructor
@AllArgsConstructor
@JsonDeserialize
public abstract class OpenAICompliantProvider extends ModelProvider {
    @Schema(
        title = "API Key",
        description = "API key used to authenticate against the provider. Store it as a Kestra secret rather than inline. No default: this property is required.",
        example = "{{ secret('OPENAI_API_KEY') }}"
    )
    @NotNull
    @PluginProperty(secret = true, group = "main")
    private Property<String> apiKey;

    @Override
    public ChatModel chatModel(RunContext runContext, ChatConfiguration configuration) throws IllegalVariableEvaluationException {
        return chatModel(runContext, configuration, Duration.ofSeconds(120));
    }

    @Override
    public ChatModel chatModel(RunContext runContext, ChatConfiguration configuration, Duration timeout) throws IllegalVariableEvaluationException {
        return chatModel(runContext, configuration, timeout, Collections.emptyList());
    }

    /**
     * Resolves the API key to use when building models.
     */
    protected final String resolveApiKey(RunContext runContext) throws IllegalVariableEvaluationException {
        return runContext.render(this.getApiKey()).as(String.class).orElseThrow();
    }

    @Override
    public ChatModel chatModel(RunContext runContext, ChatConfiguration configuration, Duration timeout, List<ChatModelListener> additionalListeners)
        throws IllegalVariableEvaluationException {
        if (configuration.getTopK() != null) {
            throw new IllegalArgumentException("OpenAI models do not support setting the topK parameter.");
        }

        var allListeners = new ArrayList<ChatModelListener>();
        allListeners.add(new TimingChatModelListener());
        allListeners.addAll(additionalListeners);

        ResponseFormat responseFormat = configuration.computeResponseFormat(runContext);
        OpenAiChatModel.OpenAiChatModelBuilder chatModelBuilder = OpenAiChatModel.builder()
            .modelName(runContext.render(this.getModelName()).as(String.class).orElseThrow())
            .baseUrl(runContext.render(getBaseUrl()).as(String.class).orElseThrow())
            .apiKey(resolveApiKey(runContext))
            .temperature(runContext.render(configuration.getTemperature()).as(Double.class).orElse(null))
            .topP(runContext.render(configuration.getTopP()).as(Double.class).orElse(null))
            .logRequests(runContext.render(configuration.getLogRequests()).as(Boolean.class).orElse(false))
            .seed(runContext.render(configuration.getSeed()).as(Integer.class).orElse(null))
            .logResponses(runContext.render(configuration.getLogResponses()).as(Boolean.class).orElse(false))
            .logger(runContext.logger())
            .responseFormat(responseFormat)
            .returnThinking(runContext.render(configuration.getReturnThinking()).as(Boolean.class).orElse(null))
            .listeners(allListeners)
            .timeout(timeout)
            .maxCompletionTokens(runContext.render(configuration.getMaxToken()).as(Integer.class).orElse(null));

        if (
            responseFormat.type() == ResponseFormatType.JSON
                && configuration.computeStrictJsonMode(runContext)
        ) {
            chatModelBuilder
                .supportedCapabilities(RESPONSE_FORMAT_JSON_SCHEMA)
                .strictJsonSchema(true);
        }

        var httpClientBuilder = buildHttpClientBuilder(runContext);
        if (httpClientBuilder != null) {
            chatModelBuilder.httpClientBuilder(httpClientBuilder);
        }

        return chatModelBuilder.build();
    }

    @Override
    public ImageModel imageModel(RunContext runContext) throws IllegalVariableEvaluationException {
        var imageModelBuilder = OpenAiImageModel.builder()
            .modelName(runContext.render(this.getModelName()).as(String.class).orElseThrow())
            .apiKey(resolveApiKey(runContext))
            .baseUrl(runContext.render(getBaseUrl()).as(String.class).orElseThrow());

        var httpClientBuilder = buildHttpClientBuilder(runContext);
        if (httpClientBuilder != null) {
            imageModelBuilder.httpClientBuilder(httpClientBuilder);
        }

        return imageModelBuilder.build();
    }

    @Override
    public EmbeddingModel embeddingModel(RunContext runContext) throws IllegalVariableEvaluationException {
        var embeddingModelBuilder = OpenAiEmbeddingModel.builder()
            .modelName(runContext.render(this.getModelName()).as(String.class).orElseThrow())
            .apiKey(resolveApiKey(runContext))
            .baseUrl(runContext.render(getBaseUrl()).as(String.class).orElseThrow());

        var httpClientBuilder = buildHttpClientBuilder(runContext);
        if (httpClientBuilder != null) {
            embeddingModelBuilder.httpClientBuilder(httpClientBuilder);
        }

        return embeddingModelBuilder.build();
    }
}
