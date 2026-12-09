package io.kestra.plugin.ai.tool.internal;

import dev.langchain4j.web.search.WebSearchEngine;
import dev.langchain4j.web.search.WebSearchRequest;

public final class WebSearchToolUtils {
    private WebSearchToolUtils() {
    }

    public static int checkMaxResults(Integer maxResults) {
        if (maxResults == null || maxResults < 1) {
            throw new IllegalArgumentException(
                "`maxResults` must be greater than or equal to 1, got " + maxResults
            );
        }

        return maxResults;
    }

    public static WebSearchEngine withMaxResults(
        WebSearchEngine searchEngine,
        Integer maxResults
    ) {
        int validatedMaxResults = checkMaxResults(maxResults);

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
