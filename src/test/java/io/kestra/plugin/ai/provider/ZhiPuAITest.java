package io.kestra.plugin.ai.provider;

import java.time.Duration;
import java.util.Collections;
import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.RegisterExtension;
import org.junit.jupiter.api.parallel.ResourceLock;

import com.github.tomakehurst.wiremock.junit5.WireMockExtension;

import io.kestra.core.context.TestRunContextFactory;
import io.kestra.core.junit.annotations.KestraTest;
import io.kestra.core.models.property.Property;
import io.kestra.plugin.ai.completion.ChatCompletion;
import io.kestra.plugin.ai.domain.ChatConfiguration;
import io.kestra.plugin.ai.domain.ChatMessage;
import io.kestra.plugin.ai.domain.ChatMessageType;

import jakarta.inject.Inject;

import static com.github.tomakehurst.wiremock.client.WireMock.*;
import static com.github.tomakehurst.wiremock.core.WireMockConfiguration.wireMockConfig;
import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

@ResourceLock("kestra-h2-flyway")
@KestraTest
class ZhiPuAITest {

    @Inject
    private TestRunContextFactory runContextFactory;

    @RegisterExtension
    static WireMockExtension wireMock = WireMockExtension.newInstance()
        .options(wireMockConfig().dynamicPort())
        .build();

    private static final String CHAT_RESPONSE = """
        {
          "id": "chatcmpl-zhipu-test",
          "created": 1700000000,
          "model": "glm-4",
          "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "Hello John"},
            "finish_reason": "stop"
          }],
          "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13}
        }""";

    @BeforeEach
    void stubChatCompletions() {
        wireMock.stubFor(
            post(urlPathMatching(".*/chat/completions"))
                .willReturn(okJson(CHAT_RESPONSE))
        );
    }

    @Test
    void chatCompletion_shouldSendConfigurationMaxTokenAsMaxTokens() throws Exception {
        var task = ChatCompletion.builder()
            .messages(Property.ofValue(List.of(ChatMessage.builder().type(ChatMessageType.USER).content("Hello, my name is John").build())))
            .configuration(ChatConfiguration.builder().maxToken(Property.ofValue(42)).build())
            .provider(zhiPuAI().build())
            .build();

        var output = task.run(runContextFactory.of(Map.of()));

        assertThat(output.getTextOutput()).contains("John");
        wireMock.verify(
            postRequestedFor(urlPathMatching(".*/chat/completions"))
                .withRequestBody(matchingJsonPath("$.max_tokens", equalTo("42")))
        );
    }

    @Test
    void chatCompletion_shouldKeepProviderMaxTokenWhenConfigurationMaxTokenIsNotSet() throws Exception {
        var task = ChatCompletion.builder()
            .messages(Property.ofValue(List.of(ChatMessage.builder().type(ChatMessageType.USER).content("Hello, my name is John").build())))
            .provider(zhiPuAI().maxToken(Property.ofValue(64)).build())
            .build();

        task.run(runContextFactory.of(Map.of()));

        wireMock.verify(
            postRequestedFor(urlPathMatching(".*/chat/completions"))
                .withRequestBody(matchingJsonPath("$.max_tokens", equalTo("64")))
        );
    }

    @Test
    void chatModel_shouldApplyTimeout() throws Exception {
        wireMock.stubFor(
            post(urlPathMatching(".*/chat/completions"))
                .willReturn(okJson(CHAT_RESPONSE).withFixedDelay(3000))
        );

        var model = zhiPuAI()
            .maxRetries(Property.ofValue(0))
            .build()
            .chatModel(runContextFactory.of(Map.of()), ChatConfiguration.builder().build(), Duration.ofMillis(500), Collections.emptyList());

        assertThatThrownBy(() -> model.chat("Hello"))
            .hasStackTraceContaining("timed out");
    }

    @Test
    void chatModel_threeArgumentOverload_shouldApplyTimeout() throws Exception {
        wireMock.stubFor(
            post(urlPathMatching(".*/chat/completions"))
                .willReturn(okJson(CHAT_RESPONSE).withFixedDelay(3000))
        );

        var model = zhiPuAI()
            .maxRetries(Property.ofValue(0))
            .build()
            .chatModel(runContextFactory.of(Map.of()), ChatConfiguration.builder().build(), Duration.ofMillis(500));

        assertThatThrownBy(() -> model.chat("Hello"))
            .hasStackTraceContaining("timed out");
    }

    private ZhiPuAI.ZhiPuAIBuilder<?, ?> zhiPuAI() {
        return ZhiPuAI.builder()
            .type(ZhiPuAI.class.getName())
            .apiKey(Property.ofValue("test-id.test-secret-0123456789abcdef"))
            .modelName(Property.ofValue("glm-4"))
            .baseUrl(Property.ofValue("http://localhost:" + wireMock.getPort() + "/"));
    }
}
