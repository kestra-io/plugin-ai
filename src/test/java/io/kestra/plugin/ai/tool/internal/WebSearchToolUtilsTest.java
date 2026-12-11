package io.kestra.plugin.ai.tool.internal;

import java.util.concurrent.atomic.AtomicReference;

import dev.langchain4j.web.search.WebSearchEngine;
import dev.langchain4j.web.search.WebSearchRequest;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class WebSearchToolUtilsTest {

    private static final int MAX_RESULTS = 10;

    @Test
    void shouldAcceptPositiveMaxResults() {
        assertEquals(1, WebSearchToolUtils.checkMaxResults(1, MAX_RESULTS));
        assertEquals(3, WebSearchToolUtils.checkMaxResults(3, MAX_RESULTS));
        assertEquals(10, WebSearchToolUtils.checkMaxResults(10, MAX_RESULTS));
    }

    @Test
    void shouldRejectZeroMaxResults() {
        IllegalArgumentException exception = assertThrows(
            IllegalArgumentException.class,
            () -> WebSearchToolUtils.checkMaxResults(0, MAX_RESULTS)
        );

        assertTrue(exception.getMessage().contains("between 1 and 10"));
    }

    @Test
    void shouldRejectNegativeMaxResults() {
        assertThrows(
            IllegalArgumentException.class,
            () -> WebSearchToolUtils.checkMaxResults(-1, MAX_RESULTS)
        );
    }

    @Test
    void shouldRejectNullMaxResults() {
        assertThrows(
            IllegalArgumentException.class,
            () -> WebSearchToolUtils.checkMaxResults(null, MAX_RESULTS)
        );
    }

    @Test
    void shouldRejectMaxResultsAboveLimit() {
        assertThrows(
            IllegalArgumentException.class,
            () -> WebSearchToolUtils.checkMaxResults(11, MAX_RESULTS)
        );
    }

    @Test
    void shouldForwardCustomMaxResultsToSearchEngine() {
        AtomicReference<WebSearchRequest> capturedRequest = new AtomicReference<>();

        WebSearchEngine searchEngine = request -> {
            capturedRequest.set(request);
            return null;
        };

        WebSearchEngine configuredEngine =
            WebSearchToolUtils.withMaxResults(searchEngine, 7, MAX_RESULTS);

        configuredEngine.search(
            WebSearchRequest.builder()
                .searchTerms("Kestra AI")
                .build()
        );

        assertEquals(7, capturedRequest.get().maxResults());
        assertEquals("Kestra AI", capturedRequest.get().searchTerms());
    }

    @Test
    void shouldRejectInvalidMaxResultsWhenConfiguringEngine() {
        WebSearchEngine searchEngine = request -> null;

        assertThrows(
            IllegalArgumentException.class,
            () -> WebSearchToolUtils.withMaxResults(searchEngine, 0, MAX_RESULTS)
        );
    }

    @Test
    void shouldRejectNullMaxResultsWhenConfiguringEngine() {
        WebSearchEngine searchEngine = request -> null;

        assertThrows(
            IllegalArgumentException.class,
            () -> WebSearchToolUtils.withMaxResults(searchEngine, null, MAX_RESULTS)
        );
    }

    @Test
    void shouldRejectMaxResultsAboveLimitWhenConfiguringEngine() {
        WebSearchEngine searchEngine = request -> null;

        assertThrows(
            IllegalArgumentException.class,
            () -> WebSearchToolUtils.withMaxResults(searchEngine, 11, MAX_RESULTS)
        );
    }
}
