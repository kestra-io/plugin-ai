package io.kestra.plugin.ai.tool.internal;

import java.util.concurrent.atomic.AtomicReference;

import dev.langchain4j.web.search.WebSearchEngine;
import dev.langchain4j.web.search.WebSearchRequest;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class WebSearchToolUtilsTest {

    @Test
    void shouldAcceptPositiveMaxResults() {
        assertEquals(1, WebSearchToolUtils.checkMaxResults(1));
        assertEquals(3, WebSearchToolUtils.checkMaxResults(3));
        assertEquals(10, WebSearchToolUtils.checkMaxResults(10));
    }

    @Test
    void shouldRejectZeroMaxResults() {
        IllegalArgumentException exception = assertThrows(
            IllegalArgumentException.class,
            () -> WebSearchToolUtils.checkMaxResults(0)
        );

        assertTrue(exception.getMessage().contains("greater than or equal to 1"));
    }

    @Test
    void shouldRejectNegativeMaxResults() {
        assertThrows(
            IllegalArgumentException.class,
            () -> WebSearchToolUtils.checkMaxResults(-1)
        );
    }

    @Test
    void shouldRejectNullMaxResults() {
        assertThrows(
            IllegalArgumentException.class,
            () -> WebSearchToolUtils.checkMaxResults(null)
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
            WebSearchToolUtils.withMaxResults(searchEngine, 7);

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
            () -> WebSearchToolUtils.withMaxResults(searchEngine, 0)
        );
    }

    @Test
    void shouldRejectNullMaxResultsWhenConfiguringEngine() {
        WebSearchEngine searchEngine = request -> null;

        assertThrows(
            IllegalArgumentException.class,
            () -> WebSearchToolUtils.withMaxResults(searchEngine, null)
        );
    }
}
