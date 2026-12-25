package io.kestra.plugin.ai.provider;

import java.util.Map;

import org.junit.jupiter.api.Test;

import io.kestra.core.context.TestRunContextFactory;
import io.kestra.core.junit.annotations.KestraTest;
import io.kestra.core.models.property.Property;
import io.kestra.plugin.ai.domain.ChatConfiguration;

import jakarta.inject.Inject;

import static org.assertj.core.api.Assertions.assertThatThrownBy;

@KestraTest
class OpenRouterTest {

    @Inject
    private TestRunContextFactory runContextFactory;

    @Test
    void chatModel_shouldRejectTopK() {
        var provider = OpenRouter.builder()
            .type(OpenRouter.class.getName())
            .modelName(Property.ofValue("openai/gpt-4o-mini"))
            .apiKey(Property.ofValue("test-key"))
            .build();
        var configuration = ChatConfiguration.builder()
            .topK(Property.ofValue(40))
            .build();

        assertThatThrownBy(() -> provider.chatModel(runContextFactory.of(Map.of()), configuration))
            .isInstanceOf(IllegalArgumentException.class)
            .hasMessageContaining("OpenRouter does not support the topK parameter");
    }
}