package io.kestra.plugin.ai.provider;

import java.time.Duration;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

import com.fasterxml.jackson.databind.annotation.JsonDeserialize;

import io.kestra.core.exceptions.IllegalVariableEvaluationException;
import io.kestra.core.models.annotations.Example;
import io.kestra.core.models.annotations.Plugin;
import io.kestra.core.models.property.Property;
import io.kestra.core.runners.RunContext;
import io.kestra.plugin.ai.domain.ChatConfiguration;
import io.kestra.plugin.ai.domain.ModelProvider;

import dev.langchain4j.model.chat.listener.ChatModelListener;
import dev.langchain4j.community.model.zhipu.ZhipuAiChatModel;
import dev.langchain4j.community.model.zhipu.ZhipuAiEmbeddingModel;
import dev.langchain4j.community.model.zhipu.ZhipuAiImageModel;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.image.ImageModel;
import io.swagger.v3.oas.annotations.media.Schema;
import jakarta.validation.constraints.NotNull;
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
    title = "Use ZhiPu AI models",
    description = "Calls ZhiPu’s OpenAI-compatible chat/embedding/image APIs with API key and model name. Supports stop tokens, retry count, and max tokens per request."
)
@Plugin(
    examples = {
        @Example(
            title = "Chat completion with ZhiPu AI",
            full = true,
            code = """
                id: chat_completion
                namespace: company.ai

                inputs:
                  - id: prompt
                    type: STRING

                tasks:
                  - id: chat_completion
                    type: io.kestra.plugin.ai.completion.ChatCompletion
                    provider:
                      type: io.kestra.plugin.ai.provider.ZhiPuAI
                      apiKey: "{{ secret('ZHIPU_API_KEY') }}"
                      modelName: glm-4.5-flash
                    messages:
                      - type: SYSTEM
                        content: You are a helpful assistant, answer concisely, avoid overly casual language or unnecessary verbosity.
                      - type: USER
                        content: "{{ inputs.prompt }}"
                """
        )
    }
)
public class ZhiPuAI extends ModelProvider {
    private static final String BASE_URL = "https://open.bigmodel.cn/";

    @Schema(
        title = "API Key",
        description = "ZhiPu AI API key used to authenticate requests. Store it as a Kestra secret rather than inline. No default: this property is required.",
        example = "{{ secret('ZHIPU_API_KEY') }}"
    )
    @NotNull
    @PluginProperty(secret = true, group = "main")
    private Property<String> apiKey;

    @Schema(
        title = "API base URL",
        description = "Base URL of the ZhiPu AI API. Defaults to `https://open.bigmodel.cn/`.",
        example = "https://open.bigmodel.cn/"
    )
    @NotNull
    @Builder.Default
    @PluginProperty(group = "main")
    private Property<String> baseUrl = Property.ofValue(BASE_URL);

    @Schema(
        title = "Stop sequences",
        description = "Strings that stop generation as soon as the model is about to produce one of them. The stop sequence itself is not included in the output. Not set by default (no stop sequence).",
        example = "[\"\\n\\nUser:\", \"END\"]"
    )
    @PluginProperty(group = "advanced")
    private Property<List<String>> stops;

    @Schema(
        title = "Maximum retries",
        description = "Number of times a failed request is retried before the task fails. Defaults to `3`.",
        example = "3"
    )
    @PluginProperty(group = "execution")
    private Property<Integer> maxRetries;

    @Schema(
        title = "Maximum output tokens",
        description = """
            Maximum number of tokens returned by a single request. Ignored when `configuration.maxToken` is set. \
            Defaults to `512`.""",
        example = "512"
    )
    @PluginProperty(group = "execution")
    private Property<Integer> maxToken;

    @Override
    public ChatModel chatModel(RunContext runContext, ChatConfiguration configuration) throws IllegalVariableEvaluationException {
        return chatModel(runContext, configuration, Duration.ofSeconds(120), Collections.emptyList());
    }

    @Override
    public ChatModel chatModel(RunContext runContext, ChatConfiguration configuration, Duration timeout) throws IllegalVariableEvaluationException {
        return chatModel(runContext, configuration, timeout, Collections.emptyList());
    }

    @Override
    public ChatModel chatModel(RunContext runContext, ChatConfiguration configuration, Duration timeout, List<ChatModelListener> additionalListeners) throws IllegalVariableEvaluationException {
        if (configuration.getTopK() != null) {
            throw new IllegalArgumentException("ZhiPu AI models do not support setting the topK parameter.");
        }

        if (configuration.getSeed() != null) {
            throw new IllegalArgumentException("ZhiPu AI  models do not support setting the seed.");
        }

        if (configuration.getResponseFormat() != null) {
            throw new IllegalVariableEvaluationException("ZhiPu AI  models do not support configuring the response format.");
        }

        var allListeners = new ArrayList<ChatModelListener>();
        allListeners.add(new TimingChatModelListener());
        allListeners.addAll(additionalListeners);

        var rProviderMaxToken = runContext.render(this.maxToken).as(Integer.class).orElse(512);
        var rMaxToken = runContext.render(configuration.getMaxToken()).as(Integer.class).orElse(rProviderMaxToken);

        rejectProxy(runContext, "ZhiPuAI", "the underlying client cannot route requests through a proxy.");
        return ZhipuAiChatModel.builder()
            .baseUrl(runContext.render(baseUrl).as(String.class).orElse(BASE_URL))
            .apiKey(runContext.render(this.apiKey).as(String.class).orElseThrow())
            .model(runContext.render(this.getModelName()).as(String.class).orElseThrow())
            .topP(runContext.render(configuration.getTopP()).as(Double.class).orElse(null))
            .logRequests(runContext.render(configuration.getLogRequests()).as(Boolean.class).orElse(false))
            .logResponses(runContext.render(configuration.getLogResponses()).as(Boolean.class).orElse(false))
            .temperature(runContext.render(configuration.getTemperature()).as(Double.class).orElse(0.7))
            .stops(runContext.render(this.stops).asList(String.class))
            .maxRetries(runContext.render(this.maxRetries).as(Integer.class).orElse(3))
            .maxToken(rMaxToken)
            .readTimeout(timeout)
            .listeners(allListeners)
            .build();
    }

    @Override
    public ImageModel imageModel(RunContext runContext) throws IllegalVariableEvaluationException {
        rejectProxy(runContext, "ZhiPuAI", "the underlying client cannot route requests through a proxy.");
        return ZhipuAiImageModel.builder()
            .model(runContext.render(this.getModelName()).as(String.class).orElseThrow())
            .apiKey(runContext.render(this.apiKey).as(String.class).orElseThrow())
            .baseUrl(runContext.render(baseUrl).as(String.class).orElse(null))
            .build();
    }

    @Override
    public EmbeddingModel embeddingModel(RunContext runContext) throws IllegalVariableEvaluationException {
        rejectProxy(runContext, "ZhiPuAI", "the underlying client cannot route requests through a proxy.");
        return ZhipuAiEmbeddingModel.builder()
            .model(runContext.render(this.getModelName()).as(String.class).orElseThrow())
            .apiKey(runContext.render(this.apiKey).as(String.class).orElseThrow())
            .baseUrl(runContext.render(baseUrl).as(String.class).orElse(null))
            .build();
    }
}
