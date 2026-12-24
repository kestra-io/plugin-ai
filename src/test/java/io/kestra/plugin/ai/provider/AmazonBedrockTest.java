package io.kestra.plugin.ai.provider;

import java.time.Duration;
import java.util.Collections;
import java.util.Map;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.RegisterExtension;
import org.junit.jupiter.api.parallel.ResourceLock;

import com.github.tomakehurst.wiremock.junit5.WireMockExtension;

import io.kestra.core.context.TestRunContextFactory;
import io.kestra.core.junit.annotations.KestraTest;
import io.kestra.core.models.property.Property;
import io.kestra.plugin.ai.domain.ChatConfiguration;

import dev.langchain4j.model.chat.ChatModel;
import jakarta.inject.Inject;

import static com.github.tomakehurst.wiremock.client.WireMock.*;
import static com.github.tomakehurst.wiremock.core.WireMockConfiguration.wireMockConfig;
import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

@ResourceLock("kestra-h2-flyway")
@KestraTest
class AmazonBedrockTest {
    @Inject
    private TestRunContextFactory runContextFactory;

    @RegisterExtension
    static WireMockExtension wireMock = WireMockExtension.newInstance()
        .options(wireMockConfig().dynamicPort())
        .build();

    private static final int SLOW_ANSWER_DELAY_MS = 10_000;

    // A valid Converse answer, so that without a timeout the call would simply succeed after the delay.
    private static final String CONVERSE_RESPONSE = """
        {
          "output": {"message": {"role": "assistant", "content": [{"text": "Hello John"}]}},
          "stopReason": "end_turn",
          "usage": {"inputTokens": 10, "outputTokens": 3, "totalTokens": 13},
          "metrics": {"latencyMs": 3000}
        }""";

    private AmazonBedrock provider() {
        return AmazonBedrock.builder()
            .type(AmazonBedrock.class.getName())
            .accessKeyId(Property.ofValue("test-key"))
            .secretAccessKey(Property.ofValue("test-secret"))
            .modelName(Property.ofValue("us.anthropic.claude-3-7-sonnet-20250219-v1:0"))
            .build();
    }

    @Test
    void chatModel_shouldRejectThinkingBudgetEqualToMaxToken() {
        var configuration = ChatConfiguration.builder()
            .thinkingBudgetTokens(Property.ofValue(2048))
            .maxToken(Property.ofValue(2048))
            .build();

        assertThatThrownBy(() -> provider().chatModel(runContextFactory.of(Map.of()), configuration))
            .isInstanceOf(IllegalArgumentException.class)
            .hasMessageContaining("`maxToken` must be greater than `thinkingBudgetTokens`");
    }

    @Test
    void chatModel_shouldAcceptThinkingBudgetBelowMaxToken() throws Exception {
        var configuration = ChatConfiguration.builder()
            .thinkingBudgetTokens(Property.ofValue(1024))
            .maxToken(Property.ofValue(2048))
            .build();

        // the AWS client resolves a region at build time; no network call is made
        var previousRegion = System.getProperty("aws.region");
        System.setProperty("aws.region", "us-east-1");
        try {
            assertThat(provider().chatModel(runContextFactory.of(Map.of()), configuration)).isNotNull();
        } finally {
            if (previousRegion == null) {
                System.clearProperty("aws.region");
            } else {
                System.setProperty("aws.region", previousRegion);
            }
        }
    }

    @Test
    void chatModel_shouldApplyTimeout() throws Exception {
        stubSlowConverse();

        var model = withLocalBedrock(() -> provider().chatModel(runContextFactory.of(Map.of()), ChatConfiguration.builder().build(), Duration.ofMillis(500), Collections.emptyList()));

        assertTimesOutBeforeTheAnswer(model);
    }

    @Test
    void chatModel_threeArgumentOverload_shouldApplyTimeout() throws Exception {
        stubSlowConverse();

        var model = withLocalBedrock(() -> provider().chatModel(runContextFactory.of(Map.of()), ChatConfiguration.builder().build(), Duration.ofMillis(500)));

        assertTimesOutBeforeTheAnswer(model);
    }

    @Test
    void chatModel_shouldAnswerWithinTimeout() throws Exception {
        wireMock.stubFor(post(urlPathMatching("/model/.*/converse")).willReturn(okJson(CONVERSE_RESPONSE)));

        var model = withLocalBedrock(() -> provider().chatModel(runContextFactory.of(Map.of()), ChatConfiguration.builder().build(), Duration.ofSeconds(30), Collections.emptyList()));

        assertThat(model.chat("Hello")).isEqualTo("Hello John");
    }

    // The stub answers after 10 s. Each attempt has to be cut by the AWS timeout: langchain4j retries the call twice,
    // so the whole chat takes a few seconds, but it never waits for the answer.
    private static void assertTimesOutBeforeTheAnswer(ChatModel model) {
        var start = System.nanoTime();
        assertThatThrownBy(() -> model.chat("Hello"))
            .hasStackTraceContaining("ApiCallTimeoutException");
        assertThat(Duration.ofNanos(System.nanoTime() - start)).isLessThan(Duration.ofMillis(SLOW_ANSWER_DELAY_MS));
    }

    private void stubSlowConverse() {
        wireMock.stubFor(post(urlPathMatching("/model/.*/converse")).willReturn(okJson(CONVERSE_RESPONSE).withFixedDelay(SLOW_ANSWER_DELAY_MS)));
    }

    // The AWS client reads its region and endpoint override when it is built, so they only need to be set around the build.
    private ChatModel withLocalBedrock(ModelSupplier supplier) throws Exception {
        var previousRegion = System.getProperty("aws.region");
        var previousEndpoint = System.getProperty("aws.endpointUrl");
        System.setProperty("aws.region", "us-east-1");
        System.setProperty("aws.endpointUrl", wireMock.baseUrl());
        try {
            return supplier.get();
        } finally {
            restore("aws.region", previousRegion);
            restore("aws.endpointUrl", previousEndpoint);
        }
    }

    private static void restore(String key, String previous) {
        if (previous == null) {
            System.clearProperty(key);
        } else {
            System.setProperty(key, previous);
        }
    }

    @FunctionalInterface
    private interface ModelSupplier {
        ChatModel get() throws Exception;
    }
}
