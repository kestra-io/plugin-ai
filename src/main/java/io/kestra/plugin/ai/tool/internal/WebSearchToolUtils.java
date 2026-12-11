package io.kestra.plugin.ai.tool.internal;

import dev.langchain4j.web.search.WebSearchEngine;
import dev.langchain4j.web.search.WebSearchRequest;

public final class WebSearchToolUtils {
    private WebSearchToolUtils() {
    }

    public static int checkMaxResults(Integer maxResults, int max) {
        if (maxResults == null || maxResults < 1 || maxResults > max) {
            throw new IllegalArgumentException(
                "`maxResults` must be between 1 and " + max + ", got " + maxResults
            );
        }

        return maxResults;
    }

    public static WebSearchEngine withMaxResults(
        WebSearchEngine searchEngine,
        Integer maxResults,
        int max
    ) {
        var validatedMaxResults = checkMaxResults(maxResults, max);

        return request -> searchEngine.search(
            WebSearchRequest.builder()
                .searchTerms(request.searchTerms())
                .maxResults(validatedMaxResults)
                .language(request.language())
                .geoLocation(request.geoLocation())
                .startPage(request.startPage())
                .startIndex(request.startIndex())
                .safeSearch(request.safeSearch())
                .additionalParams(request.additionalParams())
                .build()
        );
    }
}
