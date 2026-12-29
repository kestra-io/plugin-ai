package io.kestra.plugin.ai.provider;

import java.io.IOException;
import java.net.InetSocketAddress;
import java.net.Proxy;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

import org.apache.commons.lang3.Strings;

import com.fasterxml.jackson.databind.annotation.JsonDeserialize;
import com.oracle.bmc.ClientConfiguration;
import com.oracle.bmc.Region;
import com.oracle.bmc.auth.AuthenticationDetailsProvider;
import com.oracle.bmc.auth.ConfigFileAuthenticationDetailsProvider;
import com.oracle.bmc.generativeaiinference.GenerativeAiInferenceClient;
import com.oracle.bmc.http.ClientConfigurator;
import com.oracle.bmc.http.client.ProxyConfiguration;
import com.oracle.bmc.http.client.StandardClientProperties;

import io.kestra.core.exceptions.IllegalVariableEvaluationException;
import io.kestra.core.models.annotations.Example;
import io.kestra.core.models.annotations.Plugin;
import io.kestra.core.models.annotations.PluginProperty;
import io.kestra.core.models.property.Property;
import io.kestra.core.runners.RunContext;
import io.kestra.plugin.ai.domain.ChatConfiguration;
import io.kestra.plugin.ai.domain.ModelProvider;

import dev.langchain4j.community.model.oracle.oci.genai.OciGenAiChatModel;
import dev.langchain4j.community.model.oracle.oci.genai.OciGenAiCohereChatModel;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.chat.listener.ChatModelListener;
import dev.langchain4j.model.chat.request.ChatRequestParameters;
import dev.langchain4j.model.chat.request.ResponseFormatType;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.image.ImageModel;
import io.swagger.v3.oas.annotations.media.Schema;
import jakarta.validation.constraints.NotNull;
import lombok.AllArgsConstructor;
import lombok.Getter;
import lombok.NoArgsConstructor;
import lombok.experimental.SuperBuilder;

@Getter
@SuperBuilder
@NoArgsConstructor
@AllArgsConstructor
@JsonDeserialize
@Schema(
    title = "Use OCI Generative AI models",
    description = "Calls Oracle Cloud GenAI chat/embedding models with compartment OCID and region. Auth is handled via OCI SDK provider (config file or instance principals). Ensure the model is permitted in the chosen compartment."
)
@Plugin(
    examples = {
        @Example(
            title = "Chat completion with OciGenAI",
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
                          type: io.kestra.plugin.ai.provider.OciGenAI
                          region: "{{ secret('OCI_GENAI_MODEL_REGION_PROPERTY') }}"
                          compartmentId: "{{ secret('OCI_GENAI_COMPARTMENT_ID_PROPERTY') }}"
                          authProvider: "{{ secret('OCI_GENAI_CONFIG_PROFILE_PROPERTY') }}"
                          modelName: cohere.command-r-plus
                        messages:
                          - type: SYSTEM
                            content: You are a helpful assistant, answer concisely, avoid overly casual language or unnecessary verbosity.
                          - type: USER
                            content: "{{ inputs.prompt }}"
                    """
            }
        )
    }
)
public class OciGenAI extends ModelProvider {

    private static final String DEFAULT = "DEFAULT";

    @Schema(
        title = "Compartment OCID",
        description = "OCID of the OCI compartment holding the generative AI model. No default: this property is required.",
        example = "ocid1.compartment.oc1..aaaaaaaa1b2c3d4e5f6g7h8i9j0k"
    )
    @NotNull
    @PluginProperty(group = "main")
    private Property<String> compartmentId;

    @Schema(
        title = "OCI region",
        description = "OCI region the client connects to, which must offer the OCI Generative AI service. No default: this property is required.",
        example = "us-chicago-1"
    )
    @NotNull
    @PluginProperty(group = "main")
    private Property<String> region;

    @Schema(
        title = "OCI config profile name",
        description = "Name of the profile in your OCI config file used to authenticate the SDK client. Defaults to `DEFAULT`.",
        example = "DEFAULT"
    )
    @PluginProperty(group = "connection")
    private Property<String> authProvider;

    @Override
    public ChatModel chatModel(RunContext runContext, ChatConfiguration configuration) throws IllegalVariableEvaluationException {
        return chatModel(runContext, configuration, Duration.ofSeconds(120), Collections.emptyList());
    }

    @Override
    public ChatModel chatModel(RunContext runContext, ChatConfiguration configuration, Duration timeout, List<ChatModelListener> additionalListeners) throws IllegalVariableEvaluationException {
        var listeners = chatModelListeners(runContext, configuration, additionalListeners);
        var rModelName = runContext.render(this.getModelName()).as(String.class).orElseThrow();

        if (Strings.CI.contains(rModelName, "cohere")) {
            return buildCohereChatModel(runContext, configuration, rModelName, listeners, timeout);
        }

        return buildGenAiChatModel(runContext, configuration, rModelName, listeners, timeout);
    }

    @Override
    public ImageModel imageModel(RunContext runContext) {
        throw new UnsupportedOperationException("OciGenAI is currently not supported for image generation.");
    }

    @Override
    public EmbeddingModel embeddingModel(RunContext runContext) throws IllegalVariableEvaluationException {
        throw new UnsupportedOperationException("OciGenAI is currently not supported for embeddings.");
    }

    // The OCI GenAI builders have no logRequests/logResponses options, so logging is done through a listener.
    private List<ChatModelListener> chatModelListeners(RunContext runContext, ChatConfiguration configuration, List<ChatModelListener> additionalListeners) throws IllegalVariableEvaluationException {
        var listeners = new ArrayList<ChatModelListener>();
        listeners.add(new TimingChatModelListener());

        var rLogRequests = runContext.render(configuration.getLogRequests()).as(Boolean.class).orElse(false);
        var rLogResponses = runContext.render(configuration.getLogResponses()).as(Boolean.class).orElse(false);

        if (rLogRequests || rLogResponses) {
            listeners.add(new LoggingChatModelListener(runContext.logger(), rLogRequests, rLogResponses));
        }

        listeners.addAll(additionalListeners);
        return listeners;
    }

    private AuthenticationDetailsProvider createAuthProvider(final RunContext runContext) throws IllegalVariableEvaluationException {
        var configProfile = runContext.render(this.getAuthProvider()).as(String.class).orElse(DEFAULT);

        try {
            return new ConfigFileAuthenticationDetailsProvider(configProfile);
        } catch (final IOException e) {
            throw new RuntimeException("Error when setting up auth provider.", e);
        }
    }

    private GenerativeAiInferenceClient genAiClient(RunContext runContext, Duration timeout) throws IllegalVariableEvaluationException {
        var builder = GenerativeAiInferenceClient.builder()
            .region(Region.fromRegionCodeOrId(runContext.render(this.getRegion()).as(String.class).orElseThrow()));

        if (timeout != null) {
            builder.configuration(ClientConfiguration.builder()
                .readTimeoutMillis(Math.toIntExact(timeout.toMillis()))
                .build());
        }

        var rProxy = renderProxy(runContext);

        if (rProxy != null) {
            if (rProxy.type() == Proxy.Type.SOCKS) {
                throw new IllegalArgumentException("`proxy.type: SOCKS` is not supported by provider OciGenAI: the OCI HTTP client only supports HTTP proxies. Use an HTTP proxy, or remove `proxy`.");
            }

            var proxyConfiguration = ProxyConfiguration.builder()
                .proxy(new Proxy(Proxy.Type.HTTP, new InetSocketAddress(rProxy.host(), rProxy.port())));

            if (rProxy.hasCredentials()) {
                proxyConfiguration.username(rProxy.username()).password(rProxy.password().toCharArray());
            }

            var configuration = proxyConfiguration.build();

            ClientConfigurator configurator = clientBuilder ->
                clientBuilder.property(StandardClientProperties.PROXY, configuration);

            builder.clientConfigurator(configurator);
        }

        return builder.build(createAuthProvider(runContext));
    }

    private ChatModel buildGenAiChatModel(RunContext runContext, ChatConfiguration configuration, String modelName, List<ChatModelListener> listeners, Duration timeout) throws IllegalVariableEvaluationException {
        var rResponseFormat = configuration.computeResponseFormatOrNull(runContext);

        if (rResponseFormat != null && rResponseFormat.type() == ResponseFormatType.JSON) {
            throw new IllegalArgumentException(
                "Generic OCI GenAI models do not support JSON response format. Use a Cohere model or remove configuration.responseFormat."
            );
        }

        var builder = OciGenAiChatModel.builder()
            .modelName(modelName)
            .compartmentId(runContext.render(this.getCompartmentId()).as(String.class).orElseThrow())
            .region(Region.fromRegionCodeOrId(runContext.render(this.getRegion()).as(String.class).orElseThrow()))
            .listeners(listeners)
            .temperature(runContext.render(configuration.getTemperature()).as(Double.class).orElse(null))
            .topP(runContext.render(configuration.getTopP()).as(Double.class).orElse(null))
            .topK(runContext.render(configuration.getTopK()).as(Integer.class).orElse(null))
            .seed(runContext.render(configuration.getSeed()).as(Integer.class).orElse(null))
            .maxTokens(runContext.render(configuration.getMaxToken()).as(Integer.class).orElse(null))
            .defaultRequestParameters(ChatRequestParameters.builder()
                .responseFormat(rResponseFormat)
                .build());

        builder.genAiClient(genAiClient(runContext, timeout));

        return builder.build();
    }

    private ChatModel buildCohereChatModel(RunContext runContext, ChatConfiguration configuration, String modelName, List<ChatModelListener> listeners, Duration timeout) throws IllegalVariableEvaluationException {
        var builder = OciGenAiCohereChatModel.builder()
            .modelName(modelName)
            .compartmentId(runContext.render(this.getCompartmentId()).as(String.class).orElseThrow())
            .region(Region.fromRegionCodeOrId(runContext.render(this.getRegion()).as(String.class).orElseThrow()))
            .listeners(listeners)
            .temperature(runContext.render(configuration.getTemperature()).as(Double.class).orElse(null))
            .topP(runContext.render(configuration.getTopP()).as(Double.class).orElse(null))
            .topK(runContext.render(configuration.getTopK()).as(Integer.class).orElse(null))
            .seed(runContext.render(configuration.getSeed()).as(Integer.class).orElse(null))
            .maxTokens(runContext.render(configuration.getMaxToken()).as(Integer.class).orElse(null))
            .defaultRequestParameters(ChatRequestParameters.builder()
                .responseFormat(configuration.computeResponseFormatOrNull(runContext))
                .build());

        builder.genAiClient(genAiClient(runContext, timeout));

        return builder.build();
    }
}
