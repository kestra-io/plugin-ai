
package io.kestra.plugin.ai.tool;

import java.util.Map;

import io.kestra.core.junit.annotations.KestraTest;
import io.kestra.core.models.property.Property;
import io.kestra.core.runners.RunContextFactory;
import io.kestra.plugin.ai.domain.SearchApiEngine;

import jakarta.inject.Inject;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;

@KestraTest
class SearchApiWebSearchTest {

    @Inject
    private RunContextFactory runContextFactory;

    @Test
    void shouldCreateSearchToolWithDefaults() throws Exception {
        var provider = SearchApiWebSearch.builder()
            .apiKey(Property.ofValue("test-api-key"))
            .build();

        var tools = provider.tool(runContextFactory.of(), Map.of());

        assertFalse(tools.isEmpty());
    }

    @Test
    void shouldSupportCustomEngine() throws Exception {
        var provider = SearchApiWebSearch.builder()
            .apiKey(Property.ofValue("test-api-key"))
            .engine(Property.ofValue(SearchApiEngine.BING))
            .build();

        var tools = provider.tool(runContextFactory.of(), Map.of());

        assertFalse(tools.isEmpty());
    }

    @Test
    void shouldRejectMissingApiKey() {
        var provider = SearchApiWebSearch.builder().build();

        assertThrows(
            Exception.class,
            () -> provider.tool(runContextFactory.of(), Map.of())
        );
    }
}
