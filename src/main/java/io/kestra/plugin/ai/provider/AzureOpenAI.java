package io.kestra.plugin.ai.provider;

import java.net.InetSocketAddress;
import java.net.Proxy;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

import org.apache.commons.lang3.StringUtils;

import com.azure.core.credential.TokenCredential;
import com.azure.core.http.ProxyOptions;
import com.azure.identity.ClientSecretCredentialBuilder;
import com.azure.identity.DefaultAzureCredentialBuilder;
import com.fasterxml.jackson.databind.annotation.JsonDeserialize;

import io.kestra.core.exceptions.IllegalVariableEvaluationException;
import io.kestra.core.models.annotations.Example;
import io.kestra.core.models.annotations.Plugin;
import io.kestra.core.models.property.Property;
import io.kestra.core.runners.RunContext;
import io.kestra.plugin.ai.domain.ChatConfiguration;
import io.kestra.plugin.ai.domain.ModelProvider;

import dev.langchain4j.model.azure.AzureOpenAiChatModel;
import dev.langchain4j.model.azure.AzureOpenAiEmbeddingModel;
import dev.langchain4j.model.azure.AzureOpenAiImageModel;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.chat.listener.ChatModelListener;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.image.ImageModel;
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
    title = "Use Azure OpenAI deployments",
    description = "Targets Azure-hosted OpenAI models via the resource endpoint and deployment name. Supports API key or AAD client credentials; set `apiVersion` when required by the deployment."
)
@Plugin(
    examples = {
        @Example(
            title = "Chat completion with Azure OpenAI",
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
                          type: io.kestra.plugin.ai.provider.AzureOpenAI
                          apiKey: "{{ secret('AZURE_API_KEY') }}"
                          endpoint: https://your-resource.openai.azure.com/
                          modelName: gpt-4o-mini
                        messages:
                          - type: SYSTEM
                            content: You are a helpful assistant, answer concisely, avoid overly casual language or unnecessary verbosity.
                          - type: USER
                            content: "{{ inputs.prompt }}"
                    """
            }
        )
    },
    aliases = "io.kestra.plugin.langchain4j.provider.AzureOpenAI"
)
public class AzureOpenAI extends ModelProvider {

    @Schema(
        title = "API Key",
        description = "Azure OpenAI API key. Provide either this key or the `tenantId`/`clientId`/`clientSecret` trio for Entra ID authentication; the API key takes precedence when both are set. Store it as a Kestra secret rather than inline.",
        example = "{{ secret('AZURE_OPENAI_API_KEY') }}"
    )
    @PluginProperty(secret = true, group = "connection")
    private Property<String> apiKey;

    @Schema(
        title = "API endpoint",
        description = "Azure OpenAI resource endpoint, in the form `https://{resource}.openai.azure.com/`. No default: this property is required.",
        example = "https://my-resource.openai.azure.com/"
    )
    @NotNull
    @PluginProperty(group = "main")
    private Property<String> endpoint;

    @Schema(
        title = "API version",
        description = "Azure OpenAI REST API version to call. Not set by default, in which case the Azure SDK's latest supported version is used.",
        example = "2024-10-21"
    )
    @PluginProperty(group = "advanced")
    private Property<String> serviceVersion;

    @Schema(
        title = "Tenant ID",
        description = "Microsoft Entra ID tenant used for service-principal authentication. Required together with `clientId` and `clientSecret` when `apiKey` is not set.",
        example = "72f988bf-86f1-41af-91ab-2d7cd011db47"
    )
    @PluginProperty(group = "connection")
    private Property<String> tenantId;

    @Schema(
        title = "Client ID",
        description = "Microsoft Entra ID application (client) ID used for service-principal authentication. Required together with `tenantId` and `clientSecret` when `apiKey` is not set.",
        example = "00001111-aaaa-2222-bbbb-3333cccc4444"
    )
    @PluginProperty(group = "connection")
    private Property<String> clientId;

    @Schema(
        title = "Client secret",
        description = "Microsoft Entra ID application client secret used for service-principal authentication. Required together with `tenantId` and `clientId` when `apiKey` is not set. Store it as a Kestra secret rather than inline.",
        example = "{{ secret('AZURE_CLIENT_SECRET') }}"
    )
    @PluginProperty(secret = true, group = "connection")
    private Property<String> clientSecret;

    @Override
    public ChatModel chatModel(RunContext runContext, ChatConfiguration configuration) throws IllegalVariableEvaluationException {
        return chatModel(runContext, configuration, Duration.ofSeconds(120), Collections.emptyList());
    }

    @Override
    public ChatModel chatModel(RunContext runContext, ChatConfiguration configuration, Duration timeout, List<ChatModelListener> additionalListeners) throws IllegalVariableEvaluationException {
        if (configuration.getTopK() != null) {
            throw new IllegalArgumentException("Azure OpenAI models do not support setting the topK");
        }

        var allListeners = new ArrayList<ChatModelListener>();
        allListeners.add(new TimingChatModelListener());
        allListeners.addAll(additionalListeners);

        var seed = runContext.render(configuration.getSeed()).as(Integer.class).orElse(null);

        var apiKey = runContext.render(this.apiKey).as(String.class).orElse(null);
        var tenantId = runContext.render(this.tenantId).as(String.class).orElse(null);
        var clientId = runContext.render(this.clientId).as(String.class).orElse(null);
        var clientSecret = runContext.render(this.clientSecret).as(String.class).orElse(null);
        var logRequestAndResponses = runContext.render(configuration.getLogRequests()).as(Boolean.class).orElse(false) ||
            runContext.render(configuration.getLogResponses()).as(Boolean.class).orElse(false);

        AzureOpenAiChatModel.Builder defaultBuilder = AzureOpenAiChatModel.builder()
            .deploymentName(runContext.render(this.getModelName()).as(String.class).orElseThrow())
            .endpoint(runContext.render(this.getEndpoint()).as(String.class).orElseThrow())
            .serviceVersion(runContext.render(this.getServiceVersion()).as(String.class).orElse(null))
            .temperature(runContext.render(configuration.getTemperature()).as(Double.class).orElse(null))
            .topP(runContext.render(configuration.getTopP()).as(Double.class).orElse(null))
            .seed(seed != null ? seed.longValue() : null)
            .logRequestsAndResponses(logRequestAndResponses)
            .responseFormat(configuration.computeResponseFormat(runContext))
            .listeners(allListeners)
            .maxCompletionTokens(runContext.render(configuration.getMaxToken()).as(Integer.class).orElse(null))
            .timeout(timeout);

        var rProxyOptions = proxyOptions(runContext);
        if (rProxyOptions != null) {
            defaultBuilder.proxyOptions(rProxyOptions);
        }

        if (apiKey != null) {
            return defaultBuilder
                .apiKey(apiKey)
                .build();
        } else if (tenantId != null && clientId != null && clientSecret != null) {
            return defaultBuilder
                .tokenCredential(credentials(runContext, tenantId, clientId, clientSecret))
                .build();
        } else {
            throw new IllegalArgumentException("You need to set an API Key or a tenantId, clientId and clientSecret");
        }
    }

    @Override
    public ImageModel imageModel(RunContext runContext) throws IllegalVariableEvaluationException {
        var apiKey = runContext.render(this.apiKey).as(String.class).orElse(null);
        var tenantId = runContext.render(this.tenantId).as(String.class).orElse(null);
        var clientId = runContext.render(this.clientId).as(String.class).orElse(null);
        var clientSecret = runContext.render(this.clientSecret).as(String.class).orElse(null);

        var builder = AzureOpenAiImageModel.builder()
            .deploymentName(runContext.render(this.getModelName()).as(String.class).orElseThrow())
            .endpoint(runContext.render(this.getEndpoint()).as(String.class).orElseThrow())
            .serviceVersion(runContext.render(this.getServiceVersion()).as(String.class).orElse(null));

        var rProxyOptions = proxyOptions(runContext);
        if (rProxyOptions != null) {
            builder.proxyOptions(rProxyOptions);
        }

        if (apiKey != null) {
            return builder.apiKey(apiKey).build();
        } else if (tenantId != null && clientId != null && clientSecret != null) {
            return builder.tokenCredential(credentials(runContext, tenantId, clientId, clientSecret)).build();
        } else {
            throw new IllegalArgumentException("You need to set an API Key or a tenantId, clientId and clientSecret");
        }
    }

    @Override
    public EmbeddingModel embeddingModel(RunContext runContext) throws IllegalVariableEvaluationException {
        var apiKey = runContext.render(this.apiKey).as(String.class).orElse(null);
        var tenantId = runContext.render(this.tenantId).as(String.class).orElse(null);
        var clientId = runContext.render(this.clientId).as(String.class).orElse(null);
        var clientSecret = runContext.render(this.clientSecret).as(String.class).orElse(null);

        var builder = AzureOpenAiEmbeddingModel.builder()
            .deploymentName(runContext.render(this.getModelName()).as(String.class).orElseThrow())
            .endpoint(runContext.render(this.getEndpoint()).as(String.class).orElseThrow())
            .serviceVersion(runContext.render(this.getServiceVersion()).as(String.class).orElse(null));

        var rProxyOptions = proxyOptions(runContext);
        if (rProxyOptions != null) {
            builder.proxyOptions(rProxyOptions);
        }

        if (apiKey != null) {
            return builder.apiKey(apiKey).build();
        }
        return builder.tokenCredential(credentials(runContext, tenantId, clientId, clientSecret)).build();
    }

    private ProxyOptions proxyOptions(RunContext runContext) throws IllegalVariableEvaluationException {
        var rProxy = renderProxy(runContext);
        if (rProxy == null) {
            return null;
        }

        var type = rProxy.type() == Proxy.Type.SOCKS ? ProxyOptions.Type.SOCKS5 : ProxyOptions.Type.HTTP;
        var options = new ProxyOptions(type, new InetSocketAddress(rProxy.host(), rProxy.port()));
        if (rProxy.hasCredentials()) {
            options.setCredentials(rProxy.username(), rProxy.password());
        }
        return options;
    }

    private TokenCredential credentials(RunContext runContext, String tenantId, String clientId, String clientSecret) throws IllegalVariableEvaluationException {
        var rProxyOptions = proxyOptions(runContext);

        if (StringUtils.isNotBlank(tenantId) && StringUtils.isNotBlank(clientId) && StringUtils.isNotBlank(clientSecret)) {
            runContext.logger().info("Authentication is using Client Secret Credentials");
            var builder = new ClientSecretCredentialBuilder()
                .clientId(clientId)
                .tenantId(tenantId)
                .clientSecret(clientSecret);
            if (rProxyOptions != null) {
                builder.proxyOptions(rProxyOptions);
            }
            return builder.build();
        }

        runContext.logger().info("Authentication is using Default Azure Credentials");
        var builder = new DefaultAzureCredentialBuilder().tenantId(tenantId);
        if (rProxyOptions != null) {
            builder.proxyOptions(rProxyOptions);
        }
        return builder.build();
    }
}
