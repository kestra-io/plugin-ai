package io.kestra.plugin.ai.tool;

import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicReference;

import dev.langchain4j.agent.tool.ToolExecutionRequest;
import dev.langchain4j.service.tool.ToolExecutor;
import dev.langchain4j.web.search.WebSearchEngine;
import dev.langchain4j.web.search.WebSearchInformationResult;
import dev.langchain4j.web.search.WebSearchRequest;
import dev.langchain4j.web.search.WebSearchResults;
import io.kestra.core.junit.annotations.KestraTest;
import io.kestra.core.models.property.Property;
import io.kestra.core.runners.RunContext;
import io.kestra.core.runners.RunContextFactory;
import jakarta.inject.Inject;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyMap;
import static org.mockito.Mockito.doReturn;
import static org.mockito.Mockito.spy;

@KestraTest
class GoogleCustomWebSearchTest {

    @Inject
    private RunContextFactory runContextFactory;

    private RunContext runContext() {
        return runContextFactory.of();
    }

    private GoogleCustomWebSearch provider(Property<Integer> maxResults) throws Exception {
        var provider = spy(
            GoogleCustomWebSearch.builder()
                .apiKey(Property.ofValue("test-api-key"))
                .csi(Property.ofValue("test-csi"))
                .maxResults(maxResults)
                .build()
        );

        doReturn((WebSearchEngine) request ->
            WebSearchResults.from(WebSearchInformationResult.from(0L), List.of())
        )
            .when(provider)
            .createSearchEngine(any(RunContext.class), anyMap());

        return provider;
    }

    private void executeSearch(GoogleCustomWebSearch provider) throws Exception {
        var tools = provider.tool(runContext(), Map.of());
        var entry = tools.entrySet().iterator().next();

        ToolExecutor executor = entry.getValue();

        var request = ToolExecutionRequest.builder()
            .id("test-search")
            .name(entry.getKey().name())
            .arguments("{\"arg0\":\"Kestra\"}")
            .build();

        executor.execute(request, null);
    }

    @Test
    void shouldPreserveGoogleDefaultWhenMaxResultsIsUnset() throws Exception {
        var capturedRequest = new AtomicReference<WebSearchRequest>();
        var provider = provider(null);

        doReturn((WebSearchEngine) request -> {
            capturedRequest.set(request);
            return WebSearchResults.from(
                WebSearchInformationResult.from(0L),
                List.of()
            );
        }).when(provider).createSearchEngine(any(RunContext.class), anyMap());

        executeSearch(provider);

        assertNotNull(capturedRequest.get());
        assertNull(capturedRequest.get().maxResults());
    }

    @Test
    void shouldPassCustomMaxResultsToSearchEngine() throws Exception {
        var capturedRequest = new AtomicReference<WebSearchRequest>();
        var provider = provider(Property.ofValue(5));

        doReturn((WebSearchEngine) request -> {
            capturedRequest.set(request);
            return WebSearchResults.from(
                WebSearchInformationResult.from(0L),
                List.of()
            );
        }).when(provider).createSearchEngine(any(RunContext.class), anyMap());

        executeSearch(provider);

        assertNotNull(capturedRequest.get());
        assertEquals(5, capturedRequest.get().maxResults());
    }

    @Test
    void shouldRenderMaxResultsPebbleExpression() throws Exception {
        var capturedRequest = new AtomicReference<WebSearchRequest>();
        var provider = provider(Property.ofExpression("{{ 7 }}"));

        doReturn((WebSearchEngine) request -> {
            capturedRequest.set(request);
            return WebSearchResults.from(
                WebSearchInformationResult.from(0L),
                List.of()
            );
        }).when(provider).createSearchEngine(any(RunContext.class), anyMap());

        executeSearch(provider);

        assertNotNull(capturedRequest.get());
        assertEquals(7, capturedRequest.get().maxResults());
    }

    @Test
    void shouldRejectMaxResultsBelowMinimum() throws Exception {
        var provider = provider(Property.ofValue(0));

        var exception = assertThrows(
            IllegalArgumentException.class,
            () -> provider.tool(runContext(), Map.of())
        );

        assertTrue(exception.getMessage().contains("between 1 and 10"));
    }

    @Test
    void shouldRejectMaxResultsAboveMaximum() throws Exception {
        var provider = provider(Property.ofValue(11));

        var exception = assertThrows(
            IllegalArgumentException.class,
            () -> provider.tool(runContext(), Map.of())
        );

        assertTrue(exception.getMessage().contains("between 1 and 10"));
    }
}
