package io.kestra.plugin.ai.provider;

import java.net.Proxy;
import java.net.URI;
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

import dev.langchain4j.model.bedrock.BedrockChatModel;
import dev.langchain4j.model.bedrock.BedrockChatRequestParameters;
import dev.langchain4j.model.bedrock.BedrockCohereEmbeddingModel;
import dev.langchain4j.model.bedrock.BedrockTitanEmbeddingModel;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.chat.listener.ChatModelListener;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.image.ImageModel;
import io.swagger.v3.oas.annotations.media.Schema;
import jakarta.validation.constraints.NotNull;
import lombok.AllArgsConstructor;
import lombok.Builder;
import lombok.Getter;
import lombok.NoArgsConstructor;
import lombok.experimental.SuperBuilder;
import software.amazon.awssdk.auth.credentials.AwsBasicCredentials;
import software.amazon.awssdk.core.client.config.ClientOverrideConfiguration;
import software.amazon.awssdk.http.apache5.Apache5HttpClient;
import software.amazon.awssdk.http.apache5.ProxyConfiguration;
import software.amazon.awssdk.auth.credentials.StaticCredentialsProvider;
import software.amazon.awssdk.services.bedrockruntime.BedrockRuntimeClient;
import io.kestra.core.models.annotations.PluginProperty;

@Getter
@SuperBuilder
@NoArgsConstructor
@AllArgsConstructor
@JsonDeserialize
@Schema(
    title = "Use Amazon Bedrock models",
    description = "Invokes Bedrock-hosted chat/embedding models with AWS credentials. Supports standard AWS region/auth settings; ensure model IDs match your Bedrock region and account access. `seed` and `topK` are not supported."
)
@Plugin(
    examples = {
        @Example(
            title = "Chat completion with Amazon Bedrock",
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
                          type: io.kestra.plugin.ai.provider.AmazonBedrock
                          accessKeyId: "{{ secret('AWS_ACCESS_KEY') }}"
                          secretAccessKey: "{{ secret('AWS_SECRET_KEY') }}"
                          modelName: anthropic.claude-3-sonnet-20240229-v1:0
                          thinkingBudgetTokens: 1024
                        messages:
                          - type: SYSTEM
                            content: You are a helpful assistant, answer concisely, avoid overly casual language or unnecessary verbosity.
                          - type: USER
                            content: "{{ inputs.prompt }}"
                    """
            }
        )
    },
    aliases = "io.kestra.plugin.langchain4j.provider.AmazonBedrock"
)
public class AmazonBedrock extends ModelProvider {

    @Schema(
        title = "AWS Access Key ID",
        description = "AWS access key ID used to sign Bedrock requests. Store it as a Kestra secret rather than inline. No default: this property is required.",
        example = "{{ secret('AWS_ACCESS_KEY_ID') }}"
    )
    @NotNull
    @PluginProperty(secret = true, group = "main")
    private Property<String> accessKeyId;

    @Schema(
        title = "AWS Secret Access Key",
        description = "AWS secret access key paired with `accessKeyId`. Store it as a Kestra secret rather than inline. No default: this property is required.",
        example = "{{ secret('AWS_SECRET_ACCESS_KEY') }}"
    )
    @NotNull
    @PluginProperty(secret = true, group = "main")
    private Property<String> secretAccessKey;

    @Schema(
        title = "Amazon Bedrock Embedding Model Type",
        description = "Family of the Bedrock embedding model, which selects the request/response format used for embeddings. One of `COHERE` or `TITAN`. Defaults to `COHERE`. Ignored for chat and image models.",
        example = "TITAN"
    )
    @NotNull
    @Builder.Default
    @PluginProperty(group = "main")
    private Property<AmazonBedrockEmbeddingModelType> modelType = Property.ofValue(AmazonBedrockEmbeddingModelType.COHERE);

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
        if (configuration.getSeed() != null) {
            throw new IllegalArgumentException("Amazon Bedrock models do not support setting the seed.");
        }
        if (configuration.getTopK() != null) {
            throw new IllegalArgumentException("Amazon Bedrock models do not support setting the topK parameter.");
        }

        var allListeners = new ArrayList<ChatModelListener>();
        allListeners.add(new TimingChatModelListener());
        allListeners.addAll(additionalListeners);

        var awsAccessKeyId = runContext.render(this.accessKeyId).as(String.class).orElseThrow(() -> new IllegalVariableEvaluationException("AWS Access Key ID cannot be null"));
        var awsSecretAccessKey = runContext.render(this.secretAccessKey).as(String.class).orElseThrow(() -> new IllegalVariableEvaluationException("AWS Secret Access Key cannot be null"));
        var thinkingBudgetTokens = runContext.render(configuration.getThinkingBudgetTokens()).as(Integer.class).orElse(null);
        var maxToken = runContext.render(configuration.getMaxToken()).as(Integer.class).orElse(null);
        if (thinkingBudgetTokens != null && maxToken != null && thinkingBudgetTokens >= maxToken) {
            throw new IllegalArgumentException(
                "`maxToken` must be greater than `thinkingBudgetTokens` when extended thinking is enabled on Amazon Bedrock. "
                    + "Thinking budget is " + thinkingBudgetTokens + " but max tokens is " + maxToken
                    + ". Set `configuration.maxToken` above `configuration.thinkingBudgetTokens`."
            );
        }

        var credentials = AwsBasicCredentials.create(awsAccessKeyId, awsSecretAccessKey);
        var credentialsProvider = StaticCredentialsProvider.create(credentials);

        return BedrockChatModel.builder()
            .client(runtimeClient(runContext, credentialsProvider, timeout))
            // The AWS client already retries transient errors within the timeout: retrying here would multiply it.
            .maxRetries(0)
            .modelId(runContext.render(this.getModelName()).as(String.class).orElseThrow())
            .defaultRequestParameters(
                BedrockChatRequestParameters.builder()
                    .topP(runContext.render(configuration.getTopP()).as(Double.class).orElse(null))
                    .temperature(runContext.render(configuration.getTemperature()).as(Double.class).orElse(null))
                    .responseFormat(configuration.computeResponseFormat(runContext))
                    .enableReasoning(thinkingBudgetTokens)
                    .maxOutputTokens(maxToken)
                    .build()
            )
            .logRequests(runContext.render(configuration.getLogRequests()).as(Boolean.class).orElse(false))
            .logResponses(runContext.render(configuration.getLogResponses()).as(Boolean.class).orElse(false))
            .logger(runContext.logger())
            .returnThinking(runContext.render(configuration.getReturnThinking()).as(Boolean.class).orElse(null))
            .listeners(allListeners)
            .build();
    }

    @Override
    public ImageModel imageModel(RunContext runContext) throws IllegalVariableEvaluationException {
        throw new UnsupportedOperationException("Amazon Bedrock is currently not supported for image generation.");
    }

    @Override
    public EmbeddingModel embeddingModel(RunContext runContext) throws IllegalVariableEvaluationException {
        var modelType = runContext.render(this.modelType).as(AmazonBedrockEmbeddingModelType.class).orElseThrow();
        var modelName = runContext.render(this.getModelName()).as(String.class).orElseThrow();
        var bedrockRuntimeClient = runtimeClient(
            runContext,
            StaticCredentialsProvider.create(
                AwsBasicCredentials.create(
                    runContext.render(this.accessKeyId).as(String.class).orElseThrow(),
                    runContext.render(this.secretAccessKey).as(String.class).orElseThrow()
                )
            ),
            null
        );

        if (modelType == AmazonBedrockEmbeddingModelType.COHERE) {
            return BedrockCohereEmbeddingModel.builder()
                .client(bedrockRuntimeClient)
                .model(modelName)
                .build();
        } else if (modelType == AmazonBedrockEmbeddingModelType.TITAN) {
            return BedrockTitanEmbeddingModel.builder()
                .client(bedrockRuntimeClient)
                .model(modelName)
                .build();
        } else {
            throw new UnsupportedOperationException("Amazon Bedrock is currently not supported for embedding models.");
        }
    }

    // The client is injected, so langchain4j's timeout never applies: set it as the AWS apiCallTimeout.
    private BedrockRuntimeClient runtimeClient(RunContext runContext, StaticCredentialsProvider credentialsProvider, Duration timeout) throws IllegalVariableEvaluationException {
        var builder = BedrockRuntimeClient.builder().credentialsProvider(credentialsProvider);
        if (timeout != null) {
            builder.overrideConfiguration(ClientOverrideConfiguration.builder().apiCallTimeout(timeout).build());
        }

        var rProxy = renderProxy(runContext);
        if (rProxy != null) {
            if (rProxy.type() == Proxy.Type.SOCKS) {
                throw new IllegalArgumentException("`proxy.type: SOCKS` is not supported by provider AmazonBedrock: the AWS HTTP client only supports HTTP proxies. Use an HTTP proxy, or remove `proxy`.");
            }

            var proxyConfiguration = ProxyConfiguration.builder()
                .endpoint(URI.create("http://" + rProxy.host() + ":" + rProxy.port()));
            if (rProxy.hasCredentials()) {
                proxyConfiguration.username(rProxy.username()).password(rProxy.password());
            }
            builder.httpClientBuilder(Apache5HttpClient.builder().proxyConfiguration(proxyConfiguration.build()));
        }

        return builder.build();
    }

    enum AmazonBedrockEmbeddingModelType {
        COHERE,
        TITAN,
    }
}
