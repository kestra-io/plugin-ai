package io.kestra.plugin.ai.provider;

import java.net.InetSocketAddress;
import java.net.Proxy;
import java.net.ProxySelector;
import java.net.http.HttpClient;
import java.time.Duration;

import com.fasterxml.jackson.databind.annotation.JsonDeserialize;
import com.ibm.watsonx.ai.core.auth.ibmcloud.IBMCloudAuthenticator;

import io.kestra.core.exceptions.IllegalVariableEvaluationException;
import io.kestra.core.models.annotations.Example;
import io.kestra.core.models.annotations.Plugin;
import io.kestra.core.models.property.Property;
import io.kestra.core.runners.RunContext;
import io.kestra.plugin.ai.domain.ChatConfiguration;
import io.kestra.plugin.ai.domain.ModelProvider;

import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.image.ImageModel;
import dev.langchain4j.model.watsonx.WatsonxChatModel;
import dev.langchain4j.model.watsonx.WatsonxEmbeddingModel;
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
    title = "Use IBM watsonx.ai models",
    description = "Calls IBM watsonx.ai chat/embedding endpoints with API key and project ID. Ensure the selected model ID is available in the configured project. `topK` is not supported."
)
@Plugin(
    examples = {
        @Example(
            title = "Chat completion with Watsonx AI",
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
                      type: io.kestra.plugin.ai.provider.WatsonxAI
                      apiKey: "{{ secret('WATSONX_API_KEY') }}"
                      projectId: "{{ secret('WATSONX_PROJECT_ID') }}"
                      modelName: ibm/granite-3-3-8b-instruct
                      baseUrl : "https://api.eu-de.dataplatform.cloud.ibm.com/wx"
                    messages:
                      - type: SYSTEM
                        content: You are a helpful assistant, answer concisely, avoid overly casual language or unnecessary verbosity.
                      - type: USER
                        content: "{{ inputs.prompt }}"
                """
        )
    }
)
public class WatsonxAI extends ModelProvider {
    @Schema(
        title = "API Key",
        description = "IBM Cloud API key used to authenticate against watsonx.ai. Store it as a Kestra secret rather than inline. No default: this property is required.",
        example = "{{ secret('WATSONX_API_KEY') }}"
    )
    @NotNull
    @PluginProperty(secret = true, group = "main")
    private Property<String> apiKey;

    @Schema(
        title = "Project ID",
        description = "Identifier of the watsonx.ai project the model runs under. No default: this property is required.",
        example = "12ac4cf1-252f-424b-b52d-5cdd9814987f"
    )
    @NotNull
    @PluginProperty(group = "main")
    private Property<String> projectId;

    @Override
    public ChatModel chatModel(RunContext runContext, ChatConfiguration configuration) throws IllegalVariableEvaluationException {
        return chatModel(runContext, configuration, null);
    }

    // The base class routes the four-argument overload here, so this is the one that has to apply the task timeout.
    @Override
    public ChatModel chatModel(RunContext runContext, ChatConfiguration configuration, Duration timeout) throws IllegalVariableEvaluationException {
        if (configuration.getTopK() != null) {
            throw new IllegalArgumentException("WatsonxAI does not support the topK parameter: remove configuration.topK.");
        }

        var builder = WatsonxChatModel.builder()
            .timeout(timeout)
            .baseUrl(runContext.render(this.baseUrl).as(String.class).orElse(null))
            .projectId(runContext.render(this.projectId).as(String.class).orElseThrow())
            .modelName(runContext.render(this.getModelName()).as(String.class).orElse("ibm/granite-3-3-8b-instruct"))
            .temperature(runContext.render(configuration.getTemperature()).as(Double.class).orElse(0.7))
            .topP(runContext.render(configuration.getTopP()).as(Double.class).orElse(null))
            .seed(runContext.render(configuration.getSeed()).as(Integer.class).orElse(null))
            .logRequests(runContext.render(configuration.getLogRequests()).as(Boolean.class).orElse(false))
            .logResponses(runContext.render(configuration.getLogResponses()).as(Boolean.class).orElse(false))
            .maxOutputTokens(runContext.render(configuration.getMaxToken()).as(Integer.class).orElse(null))
            .responseFormat(configuration.computeResponseFormatOrNull(runContext));

        var httpClient = proxiedHttpClient(runContext);
        if (httpClient != null) {
            builder.httpClient(httpClient).authenticator(authenticator(runContext, httpClient));
        } else {
            builder.apiKey(runContext.render(this.apiKey).as(String.class).orElseThrow());
        }

        return builder.build();
    }

    @Override
    public ImageModel imageModel(RunContext runContext) throws IllegalVariableEvaluationException {
        throw new UnsupportedOperationException("Watsonx is currently not supported for image generation.");
    }

    @Override
    public EmbeddingModel embeddingModel(RunContext runContext) throws IllegalVariableEvaluationException {
        var builder = WatsonxEmbeddingModel.builder()
            .baseUrl(runContext.render(this.baseUrl).as(String.class).orElse(null))
            .projectId(runContext.render(this.projectId).as(String.class).orElseThrow())
            .modelName(runContext.render(this.getModelName()).as(String.class).orElseThrow());

        var httpClient = proxiedHttpClient(runContext);
        if (httpClient != null) {
            builder.httpClient(httpClient).authenticator(authenticator(runContext, httpClient));
        } else {
            builder.apiKey(runContext.render(this.apiKey).as(String.class).orElseThrow());
        }

        return builder.build();
    }

    // `apiKey(..)` builds the IAM authenticator immediately, before `httpClient(..)` is applied: the token call would bypass the proxy.
    IBMCloudAuthenticator authenticator(RunContext runContext, HttpClient httpClient) throws IllegalVariableEvaluationException {
        return IBMCloudAuthenticator.builder()
            .apiKey(runContext.render(this.apiKey).as(String.class).orElseThrow())
            .httpClient(httpClient)
            .build();
    }

    // The watsonx builder only accepts a JDK HttpClient, which cannot send Basic proxy credentials on an HTTPS CONNECT,
    // and both the API and the IAM token endpoint are HTTPS.
    private HttpClient proxiedHttpClient(RunContext runContext) throws IllegalVariableEvaluationException {
        var rProxy = renderProxy(runContext);
        if (rProxy == null) {
            return null;
        }
        if (rProxy.type() == Proxy.Type.SOCKS) {
            throw new IllegalArgumentException("`proxy.type: SOCKS` is not supported by provider WatsonxAI. Use an HTTP proxy, or remove `proxy`.");
        }
        if (rProxy.hasCredentials()) {
            throw new IllegalArgumentException(
                "Proxy authentication (`proxy.username` and `proxy.password`) is not supported by provider WatsonxAI: the JDK HTTP client used by watsonx.ai cannot authenticate to a proxy for HTTPS targets. " +
                    "Use a proxy without credentials, or remove `proxy`."
            );
        }

        return HttpClient.newBuilder().proxy(ProxySelector.of(new InetSocketAddress(rProxy.host(), rProxy.port()))).build();
    }
}
