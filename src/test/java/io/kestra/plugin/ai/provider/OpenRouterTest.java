package io.kestra.plugin.ai.provider;

import java.util.Map;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.RegisterExtension;
import org.junit.jupiter.api.parallel.ResourceLock;

import com.github.tomakehurst.wiremock.junit5.WireMockExtension;

import io.kestra.core.context.TestRunContextFactory;
import io.kestra.core.junit.annotations.KestraTest;
import io.kestra.core.models.property.Property;
import io.kestra.plugin.ai.domain.ChatConfiguration;

import jakarta.inject.Inject;

import static com.github.tomakehurst.wiremock.client.WireMock.equalTo;
import static com.github.tomakehurst.wiremock.client.WireMock.matchingJsonPath;
import static com.github.tomakehurst.wiremock.client.WireMock.okJson;
import static com.github.tomakehurst.wiremock.client.WireMock.post;
import static com.github.tomakehurst.wiremock.client.WireMock.postRequestedFor;
import static com.github.tomakehurst.wiremock.client.WireMock.urlPathMatching;
import static com.github.tomakehurst.wiremock.core.WireMockConfiguration.wireMockConfig;
import static org.assertj.core.api.Assertions.assertThat;

@ResourceLock("kestra-h2-flyway")
@KestraTest
class OpenRouterTest {

    private static final String RESPONSE = """
        {
          "id": "chatcmpl-1",
          "object": "chat.completion",
          "model": "test-model",
          "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Hello John"}}],
          "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13}
        }""";

    @Inject
    private TestRunContextFactory runContextFactory;

    @RegisterExtension
    static WireMockExtension wireMock = WireMockExtension.newInstance()
        .options(wireMockConfig().dynamicPort())
        .build();

    @Test
    void chatModel_shouldForwardTopK() throws Exception {
        wireMock.stubFor(post(urlPathMatching(".*/chat/completions")).willReturn(okJson(RESPONSE)));

        var provider = OpenRouter.builder()
            .type(OpenRouter.class.getName())
            .modelName(Property.ofValue("openai/gpt-4o-mini"))
            .apiKey(Property.ofValue("test-key"))
            .baseUrl(Property.ofValue("http://localhost:" + wireMock.getPort() + "/v1"))
            .build();

        var configuration = ChatConfiguration.builder()
            .topK(Property.ofValue(40))
            .build();

        var model = provider.chatModel(runContextFactory.of(Map.of()), configuration);

        assertThat(model.chat("Hello")).isEqualTo("Hello John");
        wireMock.verify(
            postRequestedFor(urlPathMatching(".*/chat/completions"))
                .withRequestBody(matchingJsonPath("$.top_k", equalTo("40")))
        );
    }
}
