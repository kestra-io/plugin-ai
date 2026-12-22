package io.kestra.plugin.ai.tool.internal;

import dev.langchain4j.web.search.WebSearchResults;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;

class SearchApiWebSearchEngineTest {

    private SearchApiWebSearchEngine engine() {
        return new SearchApiWebSearchEngine(
            null,
            "test-api-key",
            "google",
            null
        );
    }

    @Test
    void shouldHandleMissingOrganicResults() throws Exception {
        WebSearchResults results = engine().parseResponse("""
            {
              "search_information": {
                "total_results": 0
              }
            }
            """);

        assertNotNull(results);
        assertNotNull(results.results());
        assertEquals(0, results.results().size());
    }

    @Test
    void shouldHandleNullOrganicResults() throws Exception {
        WebSearchResults results = engine().parseResponse("""
            {
              "search_information": {
                "total_results": 0
              },
              "organic_results": null
            }
            """);

        assertNotNull(results);
        assertNotNull(results.results());
        assertEquals(0, results.results().size());
    }

    @Test
    void shouldHandleEmptyOrganicResults() throws Exception {
        WebSearchResults results = engine().parseResponse("""
            {
              "organic_results": []
            }
            """);

        assertNotNull(results);
        assertEquals(0, results.results().size());
    }

    @Test
    void shouldParseNormalOrganicResults() throws Exception {
        WebSearchResults results = engine().parseResponse("""
            {
              "search_information": {
                "total_results": 1
              },
              "organic_results": [
                {
                  "title": "Kestra documentation",
                  "link": "https://kestra.io/docs",
                  "snippet": "Documentation for Kestra"
                }
              ]
            }
            """);

        assertNotNull(results);
        assertEquals(1, results.results().size());
    }
}
