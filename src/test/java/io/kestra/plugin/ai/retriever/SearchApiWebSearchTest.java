package io.kestra.plugin.ai.retriever;

import io.kestra.core.junit.annotations.KestraTest;
import io.kestra.core.models.property.Property;
import io.kestra.core.runners.RunContextFactory;
import io.kestra.plugin.ai.domain.SearchApiEngine;

import jakarta.inject.Inject;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;

@KestraTest
class SearchApiWebSearchTest {

    @Inject
    private RunContextFactory runContextFactory;

    @Test
    void shouldCreateRetrieverWithDefaults() throws Exception {
        var provider = SearchApiWebSearch.builder()
            .apiKey(Property.ofValue("test-api-key"))
            .build();

        assertNotNull(provider.contentRetriever(runContextFactory.of()));
    }

    @Test
    void shouldSupportCustomEngine() throws Exception {
        var provider = SearchApiWebSearch.builder()
            .apiKey(Property.ofValue("test-api-key"))
            .engine(Property.ofValue(SearchApiEngine.BING))
            .maxResults(Property.ofValue(5))
            .build();

        assertNotNull(provider.contentRetriever(runContextFactory.of()));
    }

    @Test
    void shouldRejectInvalidMaxResults() {
        var provider = SearchApiWebSearch.builder()
            .apiKey(Property.ofValue("test-api-key"))
            .maxResults(Property.ofValue(0))
            .build();

        assertThrows(
            IllegalArgumentException.class,
            () -> provider.contentRetriever(runContextFactory.of())
        );
    }
}
