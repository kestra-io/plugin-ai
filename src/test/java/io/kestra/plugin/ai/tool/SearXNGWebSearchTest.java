package io.kestra.plugin.ai.tool;

import java.io.IOException;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.Map;
import java.util.concurrent.atomic.AtomicReference;
import java.util.stream.Collectors;
import java.util.stream.IntStream;

import com.sun.net.httpserver.HttpServer;

import dev.langchain4j.rag.query.Query;
import dev.langchain4j.web.search.WebSearchRequest;
import io.kestra.core.junit.annotations.KestraTest;
import io.kestra.core.models.property.Property;
import io.kestra.core.runners.RunContextFactory;
import jakarta.inject.Inject;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

@KestraTest
class SearXNGWebSearchTest {

    @Inject
    private RunContextFactory runContextFactory;

    private final AtomicReference<String> query = new AtomicReference<>();
    private HttpServer server;
    private String url;

    @BeforeEach
    void startServer() throws IOException {
        var results = IntStream.range(0, 5)
            .mapToObj(i -> """
                {"title":"t%d","url":"https://example.com/%d","content":"c","engine":"e","category":"general"}""".formatted(i, i))
            .collect(Collectors.joining(","));
        var body = ("{\"number_of_results\":5,\"results\":[" + results + "]}").getBytes(StandardCharsets.UTF_8);

        server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        server.createContext("/search", exchange -> {
            query.set(exchange.getRequestURI().getQuery());
            exchange.sendResponseHeaders(200, body.length);
            exchange.getResponseBody().write(body);
            exchange.close();
        });
        server.start();
        url = "http://127.0.0.1:" + server.getAddress().getPort();
    }

    @AfterEach
    void stopServer() {
        server.stop(0);
    }

    @Test
    void shouldLimitToThreeByDefaultAndSendParameters() throws Exception {
        var tool = SearXNGWebSearch.builder()
            .baseUrl(Property.ofExpression("{{ '" + url + "' }}"))
            .parameters(Property.ofValue(Map.of("language", "en")))
            .build();

        var results = tool.createSearchEngine(runContextFactory.of(), Map.of())
            .search(WebSearchRequest.from("kestra"));

        assertEquals(3, results.results().size());
        assertTrue(query.get().contains("language=en"));
        assertTrue(query.get().contains("format=json"));
    }

    @Test
    void shouldLimitRetrieverResults() throws Exception {
        var retriever = io.kestra.plugin.ai.retriever.SearXNGWebSearch.builder()
            .baseUrl(Property.ofValue(url))
            .maxResults(Property.ofValue(2))
            .build();

        var contents = retriever.contentRetriever(runContextFactory.of())
            .retrieve(Query.from("kestra"));

        assertEquals(2, contents.size());
    }

    @Test
    void shouldFailClearlyWhenInstanceIsUnreachable() throws Exception {
        var tool = SearXNGWebSearch.builder()
            .baseUrl(Property.ofValue("http://127.0.0.1:1"))
            .build();
        var engine = tool.createSearchEngine(runContextFactory.of(), Map.of());

        var exception = assertThrows(IllegalStateException.class, () -> engine.search(WebSearchRequest.from("kestra")));

        assertTrue(exception.getMessage().contains("baseUrl"));
    }
}