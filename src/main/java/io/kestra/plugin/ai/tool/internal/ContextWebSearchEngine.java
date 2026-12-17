package io.kestra.plugin.ai.tool.internal;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.net.URI;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Map;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.FutureTask;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.concurrent.atomic.AtomicReference;

import com.fasterxml.jackson.databind.JsonNode;

import io.kestra.core.http.HttpRequest;
import io.kestra.core.http.HttpResponse;
import io.kestra.core.http.client.HttpClient;
import io.kestra.core.http.client.configurations.HttpConfiguration;
import io.kestra.core.http.client.configurations.ProxyConfiguration;
import io.kestra.core.http.client.configurations.TimeoutConfiguration;
import io.kestra.core.models.property.Property;
import io.kestra.core.runners.RunContext;
import io.kestra.core.serializers.JacksonMapper;

import dev.langchain4j.web.search.WebSearchEngine;
import dev.langchain4j.web.search.WebSearchInformationResult;
import dev.langchain4j.web.search.WebSearchOrganicResult;
import dev.langchain4j.web.search.WebSearchRequest;
import dev.langchain4j.web.search.WebSearchResults;

public final class ContextWebSearchEngine implements WebSearchEngine {
    private static final URI ENDPOINT = URI.create("https://api.context.dev/v1/web/search");
    private static final int MAX_RESPONSE_BYTES = 5 * 1024 * 1024;
    private final RunContext runContext;
    private final String apiKey;
    private final int maxResults;
    private final URI endpoint;
    private final ProxyConfiguration proxy;

    public ContextWebSearchEngine(RunContext runContext, String apiKey, int maxResults) {
        this(runContext, apiKey, maxResults, ENDPOINT, null);
    }

    public ContextWebSearchEngine(RunContext runContext, String apiKey, int maxResults, ProxyConfiguration proxy) {
        this(runContext, apiKey, maxResults, ENDPOINT, proxy);
    }

    ContextWebSearchEngine(RunContext runContext, String apiKey, int maxResults, URI endpoint) {
        this(runContext, apiKey, maxResults, endpoint, null);
    }

    private ContextWebSearchEngine(RunContext runContext, String apiKey, int maxResults, URI endpoint, ProxyConfiguration proxy) {
        if (apiKey == null || apiKey.isBlank() || apiKey.chars().anyMatch(value -> value < 33 || value > 126)) {
            throw new IllegalArgumentException("`apiKey` must be a valid Context.dev API key stored as a Kestra secret.");
        }
        if (maxResults < 1 || maxResults > 100) {
            throw new IllegalArgumentException("`maxResults` must be between 1 and 100.");
        }
        this.runContext = runContext;
        this.apiKey = apiKey;
        this.maxResults = maxResults;
        this.endpoint = endpoint;
        this.proxy = proxy;
    }

    @Override
    public WebSearchResults search(WebSearchRequest request) {
        var query = request.searchTerms();
        if (query == null || query.isBlank() || query.codePointCount(0, query.length()) > 500) {
            throw new IllegalArgumentException("Context search queries must contain 1–500 characters.");
        }
        var count = request.maxResults() == null ? maxResults : Math.min(maxResults, request.maxResults());
        if (count < 1) {
            throw new IllegalArgumentException("`maxResults` must be between 1 and 100.");
        }
        var body = Map.<String, Object> of("query", query, "numResults", count, "highlightsOptions", Map.of("enabled", true));
        var response = request(body);
        var status = response.getStatus().getCode();
        if (status != 200) {
            var advice = switch (status) {
                case 400 -> "Check the search query and result limit.";
                case 401, 403 -> "Check the Context.dev API key and account access.";
                case 402 -> "Check the Context.dev account credit balance.";
                case 429 -> "Wait before retrying the search.";
                default -> "Check Context.dev service availability and retry the search.";
            };
            throw new IllegalStateException("Context search returned HTTP " + status + ". " + advice);
        }
        return parse(response.getBody(), count);
    }

    private HttpResponse<byte[]> request(Map<String, Object> body) {
        try (
            var client = HttpClient.builder()
                .runContext(runContext)
                .configuration(
                    HttpConfiguration.builder()
                        .proxy(proxy)
                        .followRedirects(Property.ofValue(false))
                        .allowFailed(Property.ofValue(true))
                        .timeout(
                            TimeoutConfiguration.builder()
                                .connectTimeout(Property.ofValue(Duration.ofSeconds(10)))
                                .readIdleTimeout(Property.ofValue(Duration.ofSeconds(30)))
                                .build()
                        )
                        .build()
                )
                .build()
        ) {
            var exchange = new FutureTask<HttpResponse<byte[]>>(() ->
            {
                var bytes = new AtomicReference<byte[]>();
                var response = client.request(
                    HttpRequest.builder()
                        .method("POST")
                        .uri(endpoint)
                        .addHeader("Authorization", "Bearer " + apiKey)
                        .body(HttpRequest.JsonRequestBody.of(body))
                        .build(),
                    incoming ->
                    {
                        if (incoming.getStatus().getCode() == 200 && incoming.getBody() != null) {
                            try {
                                bytes.set(incoming.getBody().readNBytes(MAX_RESPONSE_BYTES + 1));
                            } catch (IOException exception) {
                                throw new UncheckedIOException(exception);
                            }
                        }
                    }
                );
                return HttpResponse.<byte[]> builder().status(response.getStatus()).body(bytes.get()).build();
            });
            Thread.ofVirtual().start(exchange);
            try {
                return exchange.get(30, TimeUnit.SECONDS);
            } catch (InterruptedException | TimeoutException exception) {
                exchange.cancel(true);
                throw exception;
            }
        } catch (InterruptedException exception) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException("Context search was interrupted. Retry only if the search is still needed.");
        } catch (TimeoutException exception) {
            throw new IllegalStateException("Context search timed out. Retry the search.");
        } catch (Exception exception) {
            var failure = exception instanceof ExecutionException && exception.getCause() != null ? exception.getCause() : exception;
            runContext.logger().warn("Context search request failed: {}", failure.getClass().getSimpleName());
            throw new IllegalStateException("Context search request failed. Check network access and retry the search.");
        }
    }

    private static WebSearchResults parse(byte[] bytes, int count) {
        if (bytes == null || bytes.length == 0 || bytes.length > MAX_RESPONSE_BYTES) {
            throw invalidResponse();
        }
        JsonNode response;
        try {
            response = JacksonMapper.ofJson().readTree(bytes);
        } catch (IOException exception) {
            throw invalidResponse();
        }
        if (
            response == null || !response.path("results").isArray()
                || (response.has("partial") && (!response.get("partial").isBoolean() || response.get("partial").booleanValue()))
        ) {
            throw invalidResponse();
        }
        var results = new ArrayList<WebSearchOrganicResult>();
        for (var item : response.get("results")) {
            if (results.size() == count) {
                break;
            }
            if (!item.path("title").isTextual() || item.get("title").textValue().isBlank() || !item.path("url").isTextual()) {
                throw invalidResponse();
            }
            URI url;
            try {
                url = URI.create(item.get("url").textValue());
            } catch (IllegalArgumentException exception) {
                throw invalidResponse();
            }
            if ((!"http".equalsIgnoreCase(url.getScheme()) && !"https".equalsIgnoreCase(url.getScheme())) || url.getHost() == null || url.getUserInfo() != null) {
                throw invalidResponse();
            }
            results.add(WebSearchOrganicResult.from(item.get("title").textValue(), url, snippet(item), null));
        }
        return WebSearchResults.from(WebSearchInformationResult.from((long) results.size()), results);
    }

    private static String snippet(JsonNode item) {
        var highlights = item.get("highlights");
        if (highlights != null && !highlights.isNull()) {
            if (!highlights.isObject() || !highlights.path("code").isTextual()) {
                throw invalidResponse();
            }
            var passages = highlights.get("highlights");
            if ("SUCCESS".equals(highlights.get("code").textValue()) && passages != null && !passages.isNull()) {
                if (!passages.isArray()) {
                    throw invalidResponse();
                }
                var text = new ArrayList<String>();
                for (var passage : passages) {
                    if (!passage.isTextual()) {
                        throw invalidResponse();
                    }
                    if (!passage.textValue().isBlank()) {
                        text.add(passage.textValue().strip());
                    }
                }
                if (!text.isEmpty()) {
                    return String.join("\n", text);
                }
            }
        }
        var description = item.get("description");
        if (description != null && !description.isNull() && !description.isTextual()) {
            throw invalidResponse();
        }
        return "[Highlights unavailable; search description only.]" + (description != null && description.isTextual() ? " " + description.textValue() : "");
    }

    private static IllegalStateException invalidResponse() {
        return new IllegalStateException("Context returned an invalid or incomplete search response. Retry the search.");
    }
}
