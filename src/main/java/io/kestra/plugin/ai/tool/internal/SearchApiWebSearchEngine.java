package io.kestra.plugin.ai.tool.internal;

import java.net.URI;
import java.net.URLEncoder;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.stream.Collectors;

import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;

import io.kestra.core.http.HttpRequest;
import io.kestra.core.http.HttpResponse;
import io.kestra.core.http.client.HttpClient;
import io.kestra.core.http.client.configurations.HttpConfiguration;
import io.kestra.core.http.client.configurations.TimeoutConfiguration;
import io.kestra.core.models.property.Property;
import io.kestra.core.runners.RunContext;
import io.kestra.core.serializers.JacksonMapper;

import dev.langchain4j.web.search.WebSearchEngine;
import dev.langchain4j.web.search.WebSearchInformationResult;
import dev.langchain4j.web.search.WebSearchOrganicResult;
import dev.langchain4j.web.search.WebSearchRequest;
import dev.langchain4j.web.search.WebSearchResults;

public class SearchApiWebSearchEngine implements WebSearchEngine {

    private static final ObjectMapper MAPPER = JacksonMapper.ofJson();
    private static final String BASE_URL = "https://www.searchapi.io/api/v1/search";

    private final RunContext runContext;
    private final String apiKey;
    private final String engine;
    private final Map<String, Object> parameters;

    public SearchApiWebSearchEngine(
            RunContext runContext,
            String apiKey,
            String engine,
            Map<String, Object> parameters) {
        this.runContext = runContext;
        this.apiKey = apiKey;
        this.engine = engine;
        this.parameters = parameters == null ? Map.of() : Map.copyOf(parameters);
    }

    @Override
    public WebSearchResults search(WebSearchRequest request) {
        Map<String, Object> queryParameters = new LinkedHashMap<>(parameters);

        if (request.additionalParams() != null) {
            queryParameters.putAll(request.additionalParams());
        }

        queryParameters.put("engine", engine);
        queryParameters.put("q", request.searchTerms());

        if (request.maxResults() != null) {
            queryParameters.put("num", request.maxResults());
        }

        URI uri = URI.create(BASE_URL + "?" + queryParameters.entrySet().stream()
                .filter(entry -> entry.getValue() != null)
                .map(entry -> encode(entry.getKey()) + "=" + encode(String.valueOf(entry.getValue())))
                .collect(Collectors.joining("&")));

        try (HttpClient httpClient = HttpClient.builder()
                .runContext(runContext)
                .configuration(HttpConfiguration.builder()
                        .timeout(TimeoutConfiguration.builder()
                                .connectTimeout(Property.ofValue(Duration.ofSeconds(10)))
                                .readIdleTimeout(Property.ofValue(Duration.ofSeconds(30)))
                                .build())
                        .build())
                .build()) {

            HttpRequest httpRequest = HttpRequest.builder()
                    .method("GET")
                    .uri(uri)
                    .addHeader("Authorization", "Bearer " + apiKey)
                    .addHeader("Accept", "application/json")
                    .build();

            HttpResponse<String> response = httpClient.request(httpRequest, String.class);
            return parseResponse(response.getBody());
        } catch (Exception e) {
            throw new IllegalStateException("Failed to execute SearchApi web search.", e);
        }
    }

    WebSearchResults parseResponse(String body) throws Exception {
        if (body == null || body.isBlank()) {
            throw new IllegalStateException("SearchApi returned an empty response.");
        }

        Map<String, Object> response = MAPPER.readValue(
                body,
                new TypeReference<Map<String, Object>>() {
                });

        Object organicResultsValue = response.get("organic_results");

        List<?> organicResults = organicResultsValue instanceof List<?> results
                ? results
                : List.of();

        List<WebSearchOrganicResult> results = new ArrayList<>();

        for (Object item : organicResults) {
            if (!(item instanceof Map<?, ?> result)) {
                continue;
            }

            String title = Objects.toString(result.get("title"), "");
            String link = Objects.toString(result.get("link"), "");
            String snippet = Objects.toString(result.get("snippet"), "");

            if (link.isBlank()) {
                continue;
            }

            try {
                results.add(new WebSearchOrganicResult(
                        title,
                        URI.create(link),
                        snippet,
                        null,
                        Map.of()));
            } catch (IllegalArgumentException ignored) {
                // Ignore malformed result URLs.
            }
        }

        Long totalResults = (long) results.size();
        Object informationValue = response.get("search_information");

        if (informationValue instanceof Map<?, ?> information) {
            Object total = information.get("total_results");

            if (total instanceof Number number) {
                totalResults = number.longValue();
            } else if (total != null) {
                try {
                    totalResults = Long.parseLong(String.valueOf(total));
                } catch (NumberFormatException ignored) {
                    // Keep the fallback result count when the API value is invalid.
                }
            }
        }

        return WebSearchResults.from(
                WebSearchInformationResult.from(totalResults),
                results);
    }

    private static String encode(String value) {
        return URLEncoder.encode(value, StandardCharsets.UTF_8);
    }
}
