package io.kestra.plugin.ai.provider;

import java.time.Duration;
import java.util.List;
import java.util.Map;
import java.util.Optional;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.ResourceLock;

import io.kestra.core.context.TestRunContextFactory;
import io.kestra.core.junit.annotations.KestraTest;
import io.kestra.core.models.property.Property;
import io.kestra.plugin.ai.domain.ChatConfiguration;

import dev.langchain4j.model.chat.listener.ChatModelListener;
import jakarta.inject.Inject;
import software.amazon.awssdk.core.SdkClient;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

@ResourceLock("kestra-h2-flyway")
@KestraTest
class AmazonBedrockTest {
    @Inject
    private TestRunContextFactory runContextFactory;

    private AmazonBedrock provider() {
        return AmazonBedrock.builder()
            .type(AmazonBedrock.class.getName())
            .accessKeyId(Property.ofValue("test-key"))
            .secretAccessKey(Property.ofValue("test-secret"))
            .modelName(Property.ofValue("us.anthropic.claude-3-7-sonnet-20250219-v1:0"))
            .build();
    }

    @Test
    void chatModel_shouldApplyTaskTimeout() throws Exception {
        var timeout = Duration.ofMillis(500);
        var previousRegion = System.getProperty("aws.region");
        System.setProperty("aws.region", "us-east-1");
        try {
            var model = provider().chatModel(
                runContextFactory.of(Map.of()),
                ChatConfiguration.empty(),
                timeout,
                List.<ChatModelListener>of()
            );

            // BedrockChatModel.timeout() is ignored when a client is injected.
            // The AWS client's apiCallTimeout is what aborts the Converse call.
            assertThat(apiCallTimeout(model)).contains(timeout);
        } finally {
            if (previousRegion == null) {
                System.clearProperty("aws.region");
            } else {
                System.setProperty("aws.region", previousRegion);
            }
        }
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

    private static Optional<Duration> apiCallTimeout(Object model) throws Exception {
        var field = model.getClass().getDeclaredField("client");
        field.setAccessible(true);
        var client = (SdkClient) field.get(model);
        return client.serviceClientConfiguration().overrideConfiguration().apiCallTimeout();
    }
}
