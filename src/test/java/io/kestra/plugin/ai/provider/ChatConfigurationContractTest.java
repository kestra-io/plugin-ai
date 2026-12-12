package io.kestra.plugin.ai.provider;

import java.util.Map;
import java.util.function.Function;
import java.util.stream.Stream;

import com.github.tomakehurst.wiremock.WireMockServer;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

import io.kestra.core.context.TestRunContextFactory;
import io.kestra.core.junit.annotations.KestraTest;
import io.kestra.core.models.property.Property;
import io.kestra.plugin.ai.domain.ChatConfiguration;
import io.kestra.plugin.ai.langdock.LangdockModelFamily;

import jakarta.inject.Inject;

import static com.github.tomakehurst.wiremock.client.WireMock.*;
import static com.github.tomakehurst.wiremock.core.WireMockConfiguration.wireMockConfig;
import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

@KestraTest
class ChatConfigurationContractTest {

    private static final Property<String> API_KEY = Property.ofValue("test-key");
    private static final Property<String> MODEL_NAME = Property.ofValue("test-model");

    private static final String OPENAI_COMPLETION_JSON = """
        {
          "id": "chatcmpl-test",
          "object": "chat.completion",
          "created": 1700000000,
          "model": "test-model",
          "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "contract-ok"},
            "finish_reason": "stop"
          }],
          "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
        }
        """;

    private static final String ANTHROPIC_MESSAGE_JSON = """
        {
          "id": "msg-test",
          "type": "message",
          "role": "assistant",
          "content": [{"type": "text", "text": "contract-ok"}],
          "model": "test-model",
          "stop_reason": "end_turn",
          "stop_sequence": null,
          "usage": {"input_tokens": 1, "output_tokens": 1}
        }
        """;

    @Inject
    private TestRunContextFactory runContextFactory;

    private WireMockServer wireMock;

    /**
     * One provider under test: its display name, the base path its endpoint lives under
     * (the chat path is {@code basePath + "/chat/completions"}), and a factory taking a base URL.
     * Adding a provider to the contract is a single {@code new ProviderCase(...)} line below.
     */
    record ProviderCase(String name, String basePath, Function<String, OpenAICompliantProvider> factory) {
        @Override
        public String toString() {
            return name;
        }

        String chatPath() {
            return basePath + "/chat/completions";
        }
    }

    static Stream<ProviderCase> openAiCompatibleProviders() {
        return Stream.of(
            new ProviderCase("openai", "/v1", url -> OpenAI.builder().type(OpenAI.class.getName()).apiKey(API_KEY).modelName(MODEL_NAME).baseUrl(Property.ofValue(url)).build()),
            new ProviderCase("cohere", "/v1", url -> Cohere.builder().type(Cohere.class.getName()).apiKey(API_KEY).modelName(MODEL_NAME).baseUrl(Property.ofValue(url)).build()),
            new ProviderCase("deepseek", "/v1", url -> DeepSeek.builder().type(DeepSeek.class.getName()).apiKey(API_KEY).modelName(MODEL_NAME).baseUrl(Property.ofValue(url)).build()),
            new ProviderCase("huawei", "/v1", url -> HuaweiMaaS.builder().type(HuaweiMaaS.class.getName()).apiKey(API_KEY).modelName(MODEL_NAME).baseUrl(Property.ofValue(url)).build()),
            new ProviderCase("huggingface", "/v1", url -> HuggingFace.builder().type(HuggingFace.class.getName()).apiKey(API_KEY).modelName(MODEL_NAME).baseUrl(Property.ofValue(url)).build()),
            new ProviderCase("xai", "/v1", url -> XAI.builder().type(XAI.class.getName()).apiKey(API_KEY).modelName(MODEL_NAME).baseUrl(Property.ofValue(url)).build()),
            new ProviderCase("dockerModel", "/engines/v1", url -> DockerModel.builder().type(DockerModel.class.getName()).apiKey(API_KEY).modelName(MODEL_NAME).baseUrl(Property.ofValue(url)).build())
        );
    }

    @BeforeEach
    void startWireMock() {
        wireMock = new WireMockServer(wireMockConfig().dynamicPort());
        wireMock.start();
    }

    @AfterEach
    void stopWireMock() {
        wireMock.stop();
    }

    @ParameterizedTest
    @MethodSource("openAiCompatibleProviders")
    void shouldForwardCommonConfiguration(ProviderCase provider) throws Exception {
        var chatPath = provider.chatPath();
        wireMock.stubFor(post(urlEqualTo(chatPath)).willReturn(okJson(OPENAI_COMPLETION_JSON)));

        var model = provider.factory().apply(wireMock.baseUrl() + provider.basePath())
            .chatModel(runContextFactory.of(Map.of()), commonConfiguration());

        assertThat(model.chat("Hello")).isEqualTo("contract-ok");

        wireMock.verify(
            postRequestedFor(urlEqualTo(chatPath))
                .withRequestBody(matchingJsonPath("$.temperature", equalTo("0.4")))
                .withRequestBody(matchingJsonPath("$.top_p", equalTo("0.8")))
                .withRequestBody(matchingJsonPath("$.seed", equalTo("42")))
                .withRequestBody(matchingJsonPath("$.max_completion_tokens", equalTo("256")))
        );
    }

    @ParameterizedTest
    @MethodSource("openAiCompatibleProviders")
    void shouldRejectUnsupportedTopK(ProviderCase provider) {
        var configuration = ChatConfiguration.builder()
            .topK(Property.ofValue(10))
            .build();

        assertThatThrownBy(() -> provider.factory().apply(wireMock.baseUrl() + provider.basePath())
            .chatModel(runContextFactory.of(Map.of()), configuration))
            .isInstanceOf(IllegalArgumentException.class)
            .hasMessageContaining("do not support setting the topK");
    }

    @Test
    void shouldForwardCommonConfigurationForLangdockOpenAiRoute() throws Exception {
        var basePath = "/api/public/openai/eu/v1";
        var chatPath = basePath + "/chat/completions";
        wireMock.stubFor(post(urlEqualTo(chatPath)).willReturn(okJson(OPENAI_COMPLETION_JSON)));

        var provider = Langdock.builder()
            .type(Langdock.class.getName())
            .apiKey(API_KEY)
            .modelName(MODEL_NAME)
            .baseUrl(Property.ofValue(wireMock.baseUrl() + basePath))
            .modelFamily(Property.ofValue(LangdockModelFamily.OPENAI))
            .build();

        var model = provider.chatModel(runContextFactory.of(Map.of()), commonConfiguration());

        assertThat(model.chat("Hello")).isEqualTo("contract-ok");

        wireMock.verify(
            postRequestedFor(urlEqualTo(chatPath))
                .withRequestBody(matchingJsonPath("$.temperature", equalTo("0.4")))
                .withRequestBody(matchingJsonPath("$.top_p", equalTo("0.8")))
                .withRequestBody(matchingJsonPath("$.seed", equalTo("42")))
                .withRequestBody(matchingJsonPath("$.max_completion_tokens", equalTo("256")))
                .withHeader("Authorization", equalTo("Bearer test-key"))
        );
    }

    @Test
    void shouldForwardCommonConfigurationForLangdockAnthropicRoute() throws Exception {
        var basePath = "/api/public/anthropic/eu/v1";
        var messagesPath = basePath + "/messages";
        wireMock.stubFor(post(urlEqualTo(messagesPath)).willReturn(okJson(ANTHROPIC_MESSAGE_JSON)));

        // Anthropic has no seed, but supports topK
        var configuration = ChatConfiguration.builder()
            .temperature(Property.ofValue(0.4))
            .topP(Property.ofValue(0.8))
            .topK(Property.ofValue(10))
            .maxToken(Property.ofValue(256))
            .build();

        var provider = Langdock.builder()
            .type(Langdock.class.getName())
            .apiKey(API_KEY)
            .modelName(MODEL_NAME)
            .baseUrl(Property.ofValue(wireMock.baseUrl() + basePath))
            .modelFamily(Property.ofValue(LangdockModelFamily.ANTHROPIC))
            .build();

        var model = provider.chatModel(runContextFactory.of(Map.of()), configuration);

        assertThat(model.chat("Hello")).isEqualTo("contract-ok");

        wireMock.verify(
            postRequestedFor(urlEqualTo(messagesPath))
                .withRequestBody(matchingJsonPath("$.temperature", equalTo("0.4")))
                .withRequestBody(matchingJsonPath("$.top_p", equalTo("0.8")))
                .withRequestBody(matchingJsonPath("$.top_k", equalTo("10")))
                .withRequestBody(matchingJsonPath("$.max_tokens", equalTo("256")))
                .withHeader("Authorization", equalTo("Bearer test-key"))
        );
    }

    private static ChatConfiguration commonConfiguration() {
        return ChatConfiguration.builder()
            .temperature(Property.ofValue(0.4))
            .topP(Property.ofValue(0.8))
            .seed(Property.ofValue(42))
            .maxToken(Property.ofValue(256))
            .build();
    }
}
