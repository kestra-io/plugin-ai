package io.kestra.plugin.ai.tool.internal;

import java.util.Map;
import java.util.Objects;
import java.util.stream.Collectors;

import dev.langchain4j.community.web.search.searxng.SearXNGWebSearchEngine;
import dev.langchain4j.web.search.WebSearchEngine;
import dev.langchain4j.web.search.WebSearchOrganicResult;
import dev.langchain4j.web.search.WebSearchResults;

public final class SearXNGSearchEngines {
    private SearXNGSearchEngines() {
    }

    public static WebSearchEngine create(String baseUrl, Map<String, Object> parameters) {
        if (baseUrl == null || baseUrl.isBlank()) {
            throw new IllegalArgumentException("`baseUrl` is required for SearXNG web search");
        }

        var engine = SearXNGWebSearchEngine.builder()
            .baseUrl(baseUrl)
            .optionalParams(parameters)
            .build();

        return request -> {
            try {
                var response = engine.search(request);

                return WebSearchResults.from(
                    response.searchInformation(),
                    response.results().stream()
                        .map(SearXNGSearchEngines::withoutNullMetadata)
                        .toList()
                );
            } catch (RuntimeException e) {
                throw new IllegalStateException(
                    "SearXNG search failed for `baseUrl` '" + baseUrl + "'. Check that the instance is reachable and has the `json` output format enabled.",
                    e
                );
            }
        };
    }

    // The library sets missing fields (such as `engines`) to null, which LangChain4j metadata rejects
    private static WebSearchOrganicResult withoutNullMetadata(WebSearchOrganicResult result) {
        var metadata = result.metadata().entrySet().stream()
            .filter(entry -> Objects.nonNull(entry.getValue()))
            .collect(Collectors.toMap(Map.Entry::getKey, Map.Entry::getValue));

        return WebSearchOrganicResult.from(result.title(), result.url(), result.snippet(), result.content(), metadata);
    }
}