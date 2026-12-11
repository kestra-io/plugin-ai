package io.kestra.plugin.ai.provider;

import java.time.Duration;
import java.util.Map;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.ResourceLock;

import io.kestra.core.context.TestRunContextFactory;
import io.kestra.core.junit.annotations.KestraTest;
import io.kestra.core.models.property.Property;
import io.kestra.core.runners.RunContext;
import io.kestra.plugin.ai.domain.ChatConfiguration;

import jakarta.inject.Inject;
import software.amazon.awssdk.auth.credentials.AwsBasicCredentials;
import software.amazon.awssdk.auth.credentials.StaticCredentialsProvider;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.spy;
import static org.mockito.Mockito.verify;

@ResourceLock("kestra-h2-flyway")
@KestraTest
class AmazonBedrockTest {
    @Inject
    private TestRunContextFactory runContextFactory;

    private String previousRegion;

    @BeforeEach
    void setAwsRegion() {
        previousRegion = System.getProperty("aws.region");
        System.setProperty("aws.region", "us-east-1");
    }

    @AfterEach
    void restoreAwsRegion() {
        if (previousRegion == null) {
            System.clearProperty("aws.region");
        } else {
            System.setProperty("aws.region", previousRegion);
        }
    }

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
        var bedrock = spy(provider());
        var runContext = runContextFactory.of(Map.of());

        assertThat(bedrock.chatModel(runContext, ChatConfiguration.empty(), timeout)).isNotNull();
        verify(bedrock).runtimeClient(any(RunContext.class), any(StaticCredentialsProvider.class), eq(timeout));

        try (var client = provider().runtimeClient(
            runContext,
            StaticCredentialsProvider.create(AwsBasicCredentials.create("test-key", "test-secret")),
            timeout
        )) {
            // The injected client ignores BedrockChatModel.timeout(), so set apiCallTimeout here.
            assertThat(client.serviceClientConfiguration().overrideConfiguration().apiCallTimeout()).contains(timeout);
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
        assertThat(provider().chatModel(runContextFactory.of(Map.of()), configuration)).isNotNull();
    }
}
