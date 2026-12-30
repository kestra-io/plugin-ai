package io.kestra.plugin.ai.provider;

import java.time.Duration;
import java.util.Collections;
import java.util.Map;

import org.junit.jupiter.api.Test;

import io.kestra.core.context.TestRunContextFactory;
import io.kestra.core.junit.annotations.KestraTest;
import io.kestra.core.models.property.Property;
import io.kestra.plugin.ai.domain.ChatConfiguration;

import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.chat.request.ResponseFormat;
import dev.langchain4j.model.chat.request.ResponseFormatType;
import dev.langchain4j.model.watsonx.WatsonxChatRequestParameters;
import jakarta.inject.Inject;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

@KestraTest
class WatsonxAITest {

    @Inject
    private TestRunContextFactory runContextFactory;

    @Test
    void chatModel_shouldNotCapOutputTokensByDefault() throws Exception {
        var model = chatModel(ChatConfiguration.empty());

        assertThat(model.defaultRequestParameters().maxOutputTokens()).isNull();
    }

    @Test
    void chatModel_shouldHonourMaxTokenAndTopP() throws Exception {
        var configuration = ChatConfiguration.builder()
            .maxToken(Property.ofValue(2048))
            .topP(Property.ofValue(0.5))
            .build();

        var parameters = chatModel(configuration).defaultRequestParameters();

        assertThat(parameters.maxOutputTokens()).isEqualTo(2048);
        assertThat(parameters.topP()).isEqualTo(0.5);
    }

    @Test
    void chatModel_shouldForwardResponseFormat() throws Exception {
        var configuration = ChatConfiguration.builder()
            .responseFormat(ChatConfiguration.ResponseFormat.builder().type(Property.ofValue(ResponseFormatType.JSON)).build())
            .build();

        assertThat(chatModel(configuration).defaultRequestParameters().responseFormat()).isEqualTo(ResponseFormat.JSON);
    }

    @Test
    void chatModel_shouldRejectTopK() {
        var configuration = ChatConfiguration.builder()
            .topK(Property.ofValue(40))
            .build();

        assertThatThrownBy(() -> chatModel(configuration))
            .isInstanceOf(IllegalArgumentException.class)
            .hasMessageContaining("WatsonxAI does not support the topK parameter");
    }

    @Test
    void chatModel_shouldApplyTimeout() throws Exception {
        var model = provider().chatModel(runContextFactory.of(Map.of()), ChatConfiguration.empty(), Duration.ofSeconds(7), Collections.emptyList());

        assertThat(((WatsonxChatRequestParameters) model.defaultRequestParameters()).timeout()).isEqualTo(Duration.ofSeconds(7));
    }

    @Test
    void chatModel_threeArgumentOverload_shouldApplyTimeout() throws Exception {
        var model = provider().chatModel(runContextFactory.of(Map.of()), ChatConfiguration.empty(), Duration.ofSeconds(7));

        assertThat(((WatsonxChatRequestParameters) model.defaultRequestParameters()).timeout()).isEqualTo(Duration.ofSeconds(7));
    }

    // Building the model does not call watsonx.ai.
    private ChatModel chatModel(ChatConfiguration configuration) throws Exception {
        return provider().chatModel(runContextFactory.of(Map.of()), configuration);
    }

    private WatsonxAI provider() {
        return WatsonxAI.builder()
            .type(WatsonxAI.class.getName())
            .modelName(Property.ofValue("ibm/granite-3-3-8b-instruct"))
            .baseUrl(Property.ofValue("https://us-south.ml.cloud.ibm.com"))
            .apiKey(Property.ofValue("test-key"))
            .projectId(Property.ofValue("test-project"))
            .build();
    }
}
