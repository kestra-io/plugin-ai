
package io.kestra.plugin.ai.provider;

import java.util.Map;
import java.util.stream.Stream;

import com.github.tomakehurst.wiremock.WireMockServer;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

import io.kestra.core.context.TestRunContextFactory;
import io.kestra.core.junit.annotations.KestraTest;
import io.kestra.core.models.property.Property;
import io.kestra.plugin.ai.domain.ChatConfiguration;
import io.kestra.plugin.ai.langdock.LangdockModelFamily;

import dev.langchain4j.model.openai.OpenAiChatModel;
import jakarta.inject.Inject;

import static com.github.tomakehurst.wiremock.client.WireMock.*;
import static com.github.tomakehurst.wiremock.core.WireMockConfiguration.wireMockConfig;
import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

@KestraTest
class ChatConfigurationContractTest {

    @Inject
    private TestRunContextFactory runContextFactory;

    static Stream<String> openAiCompatibleProviders() {
        return Stream.of(
                "openai",
                "cohere",
                "deepseek",
                "huawei",
                "huggingface",
                "xai",
                "dockerModel");
    }

    @ParameterizedTest
    @MethodSource("openAiCompatibleProviders")
    void shouldForwardCommonConfiguration(String providerName) throws Exception {
        var wireMock = new WireMockServer(wireMockConfig().dynamicPort());

        try {
            wireMock.start();

            wireMock.stubFor(
                    post(urlEqualTo(providerName.equals("dockerModel")
                            ? "/engines/v1/chat/completions"
                            : "/v1/chat/completions"))
                            .willReturn(okJson("""
                                    {
                                      "id": "chatcmpl-test",
                                      "object": "chat.completion",
                                      "created": 1700000000,
                                      "model": "test-model",
                                      "choices": [{
                                        "index": 0,
                                        "message": {
                                          "role": "assistant",
                                          "content": "contract-ok"
                                        },
                                        "finish_reason": "stop"
                                      }],
                                      "usage": {
                                        "prompt_tokens": 1,
                                        "completion_tokens": 1,
                                        "total_tokens": 2
                                      }
                                    }
                                    """)));

            var configuration = ChatConfiguration.builder()
                    .temperature(Property.ofValue(0.4))
                    .topP(Property.ofValue(0.8))
                    .seed(Property.ofValue(42))
                    .maxToken(Property.ofValue(256))
                    .build();

            var provider = createProvider(
                    providerName,
                    wireMock.baseUrl() + (providerName.equals("dockerModel") ? "/engines/v1" : "/v1"));

            var model = (OpenAiChatModel) provider.chatModel(
                    runContextFactory.of(Map.of()),
                    configuration);

            assertThat(model.chat("Hello")).isEqualTo("contract-ok");

            wireMock.verify(
                    postRequestedFor(urlEqualTo(providerName.equals("dockerModel")
                            ? "/engines/v1/chat/completions"
                            : "/v1/chat/completions"))
                            .withRequestBody(matchingJsonPath("$.temperature", equalTo("0.4")))
                            .withRequestBody(matchingJsonPath("$.top_p", equalTo("0.8")))
                            .withRequestBody(matchingJsonPath("$.seed", equalTo("42")))
                            .withRequestBody(matchingJsonPath("$.max_completion_tokens", equalTo("256"))));
        } finally {
            wireMock.stop();
        }
    }

    @ParameterizedTest
    @MethodSource("openAiCompatibleProviders")
    void shouldRejectUnsupportedTopK(String providerName) throws Exception {
        var configuration = ChatConfiguration.builder()
                .topK(Property.ofValue(10))
                .build();

        assertThatThrownBy(() -> createProvider(providerName, null)
                .chatModel(runContextFactory.of(Map.of()), configuration))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("do not support setting the topK");
    }

    @org.junit.jupiter.api.Test
    void shouldForwardCommonConfigurationForLangdockOpenAiRoute() throws Exception {
        var wireMock = new WireMockServer(wireMockConfig().dynamicPort());

        try {
            wireMock.start();

            wireMock.stubFor(
                    post(urlEqualTo("/api/public/openai/eu/v1/chat/completions"))
                            .willReturn(okJson("""
                                    {
                                      "id": "chatcmpl-test",
                                      "object": "chat.completion",
                                      "created": 1700000000,
                                      "model": "test-model",
                                      "choices": [{
                                        "index": 0,
                                        "message": {
                                          "role": "assistant",
                                          "content": "contract-ok"
                                        },
                                        "finish_reason": "stop"
                                      }],
                                      "usage": {
                                        "prompt_tokens": 1,
                                        "completion_tokens": 1,
                                        "total_tokens": 2
                                      }
                                    }
                                    """)));

            var configuration = ChatConfiguration.builder()
                    .temperature(Property.ofValue(0.4))
                    .topP(Property.ofValue(0.8))
                    .seed(Property.ofValue(42))
                    .maxToken(Property.ofValue(256))
                    .build();

            var provider = Langdock.builder()
                    .type(Langdock.class.getName())
                    .apiKey(Property.ofValue("test-key"))
                    .modelName(Property.ofValue("test-model"))
                    .baseUrl(Property.ofValue(wireMock.baseUrl() + "/api/public/openai/eu/v1"))
                    .modelFamily(Property.ofValue(LangdockModelFamily.OPENAI))
                    .build();

            var model = provider.chatModel(
                    runContextFactory.of(Map.of()),
                    configuration);

            assertThat(model.chat("Hello")).isEqualTo("contract-ok");

            wireMock.verify(
                    postRequestedFor(urlEqualTo("/api/public/openai/eu/v1/chat/completions"))
                            .withRequestBody(matchingJsonPath("$.temperature", equalTo("0.4")))
                            .withRequestBody(matchingJsonPath("$.top_p", equalTo("0.8")))
                            .withRequestBody(matchingJsonPath("$.seed", equalTo("42")))
                            .withRequestBody(matchingJsonPath("$.max_completion_tokens", equalTo("256")))
                            .withHeader("Authorization", equalTo("Bearer test-key")));
        } finally {
            wireMock.stop();
        }
    }

    @org.junit.jupiter.api.Test
    void shouldForwardCommonConfigurationForLangdockAnthropicRoute() throws Exception {
        var wireMock = new WireMockServer(wireMockConfig().dynamicPort());

        try {
            wireMock.start();

            wireMock.stubFor(
                    post(urlEqualTo("/api/public/anthropic/eu/v1/messages"))
                            .willReturn(okJson("""
                                    {
                                      "id": "msg-test",
                                      "type": "message",
                                      "role": "assistant",
                                      "content": [{
                                        "type": "text",
                                        "text": "contract-ok"
                                      }],
                                      "model": "test-model",
                                      "stop_reason": "end_turn",
                                      "stop_sequence": null,
                                      "usage": {
                                        "input_tokens": 1,
                                        "output_tokens": 1
                                      }
                                    }
                                    """)));

            var configuration = ChatConfiguration.builder()
                    .temperature(Property.ofValue(0.4))
                    .topP(Property.ofValue(0.8))
                    .topK(Property.ofValue(10))
                    .maxToken(Property.ofValue(256))
                    .build();

            var provider = Langdock.builder()
                    .type(Langdock.class.getName())
                    .apiKey(Property.ofValue("test-key"))
                    .modelName(Property.ofValue("test-model"))
                    .baseUrl(Property.ofValue(
                            wireMock.baseUrl() + "/api/public/anthropic/eu/v1"))
                    .modelFamily(Property.ofValue(LangdockModelFamily.ANTHROPIC))
                    .build();

            var model = provider.chatModel(
                    runContextFactory.of(Map.of()),
                    configuration);

            assertThat(model.chat("Hello")).isEqualTo("contract-ok");

            wireMock.verify(
                    postRequestedFor(urlEqualTo("/api/public/anthropic/eu/v1/messages"))
                            .withRequestBody(matchingJsonPath("$.temperature", equalTo("0.4")))
                            .withRequestBody(matchingJsonPath("$.top_p", equalTo("0.8")))
                            .withRequestBody(matchingJsonPath("$.top_k", equalTo("10")))
                            .withRequestBody(matchingJsonPath("$.max_tokens", equalTo("256")))
                            .withHeader("Authorization", equalTo("Bearer test-key")));
        } finally {
            wireMock.stop();
        }
    }

    private OpenAICompliantProvider createProvider(String name, String baseUrl) {
        var url = Property.ofValue(
                baseUrl == null ? "http://localhost:1234/v1" : baseUrl);
        var apiKey = Property.ofValue("test-key");
        var modelName = Property.ofValue("test-model");

        return switch (name) {
            case "openai" -> OpenAI.builder()
                    .type(OpenAI.class.getName())
                    .apiKey(apiKey).modelName(modelName).baseUrl(url).build();

            case "cohere" -> Cohere.builder()
                    .type(Cohere.class.getName())
                    .apiKey(apiKey).modelName(modelName).baseUrl(url).build();

            case "deepseek" -> DeepSeek.builder()
                    .type(DeepSeek.class.getName())
                    .apiKey(apiKey).modelName(modelName).baseUrl(url).build();

            case "huawei" -> HuaweiMaaS.builder()
                    .type(HuaweiMaaS.class.getName())
                    .apiKey(apiKey).modelName(modelName).baseUrl(url).build();

            case "huggingface" -> HuggingFace.builder()
                    .type(HuggingFace.class.getName())
                    .apiKey(apiKey).modelName(modelName).baseUrl(url).build();

            case "xai" -> XAI.builder()
                    .type(XAI.class.getName())
                    .apiKey(apiKey).modelName(modelName).baseUrl(url).build();

            case "dockerModel" -> DockerModel.builder()
                    .type(DockerModel.class.getName())
                    .apiKey(apiKey).modelName(modelName).baseUrl(url).build();

            default -> throw new IllegalArgumentException("Unknown provider: " + name);
        };
    }
}
