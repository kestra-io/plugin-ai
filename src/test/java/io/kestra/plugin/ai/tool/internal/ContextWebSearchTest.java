package io.kestra.plugin.ai.tool.internal;

import java.net.URI;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestFactory;
import org.junit.jupiter.api.condition.EnabledIfEnvironmentVariable;
import org.junit.jupiter.api.extension.RegisterExtension;
import org.junit.jupiter.api.parallel.ResourceLock;
import org.mockito.ArgumentCaptor;
import org.slf4j.Logger;

import com.github.tomakehurst.wiremock.WireMockServer;
import com.github.tomakehurst.wiremock.http.Fault;

import io.kestra.core.context.TestRunContextFactory;
import io.kestra.core.junit.annotations.KestraTest;
import io.kestra.core.models.property.Property;
import io.kestra.plugin.ai.MockOpenAI;
import io.kestra.plugin.ai.agent.AIAgent;
import io.kestra.plugin.ai.provider.OpenAI;
import io.kestra.plugin.ai.tool.ContextDevWebSearch;

import dev.langchain4j.web.search.WebSearchRequest;
import jakarta.inject.Inject;

import static com.github.tomakehurst.wiremock.client.WireMock.*;
import static com.github.tomakehurst.wiremock.core.WireMockConfiguration.wireMockConfig;
import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.*;

@ResourceLock("kestra-h2-flyway")
@KestraTest
class ContextWebSearchTest {
    private static final String KEY = "ctxt-test-credential-canary";
    private static final String RESULT = """
        {"title":"Kestra release","url":"https://kestra.io/blogs/release","description":"Description only","highlights":{"code":"SUCCESS","highlights":[" Verified passage "]}}""";

    @RegisterExtension
    static final MockOpenAI llm = new MockOpenAI();

    @Inject
    private TestRunContextFactory runContextFactory;

    @Test
    void sendsHighlightsAndReturnsSourcesThroughTheNativeEngine() throws Exception {
        var server = new WireMockServer(wireMockConfig().dynamicPort());
        try {
            server.start();
            server.stubFor(post("/v1/web/search").willReturn(okJson("{\"results\":[" + String.join(",", RESULT, RESULT, RESULT) + "]}")));
            var engine = engine(server);
            var result = engine.search(WebSearchRequest.from("latest Kestra release", 2));
            assertThat(result.results()).hasSize(2);
            assertThat(result.results().getFirst().snippet()).isEqualTo("Verified passage");
            assertThat(result.results().getFirst().url()).isEqualTo(URI.create("https://kestra.io/blogs/release"));
            assertThat(result.results().getFirst().content()).isNull();
            server.verify(
                postRequestedFor(urlEqualTo("/v1/web/search"))
                    .withHeader("Authorization", equalTo("Bearer " + KEY))
                    .withRequestBody(matchingJsonPath("$.query", equalTo("latest Kestra release")))
                    .withRequestBody(matchingJsonPath("$.numResults", equalTo("2")))
                    .withRequestBody(matchingJsonPath("$.highlightsOptions.enabled", equalTo("true")))
                    .withRequestBody(notContaining("maxCharacters"))
                    .withRequestBody(notContaining(KEY))
            );
        } finally {
            server.stop();
        }
    }

    @Test
    void honorsTheApiMaximumWithoutChangingTheNativeResultCount() throws Exception {
        var server = new WireMockServer(wireMockConfig().dynamicPort());
        try {
            server.start();
            server.stubFor(post("/v1/web/search").willReturn(okJson("{\"results\":[]}")));
            var engine = new ContextWebSearchEngine(runContextFactory.of(Map.of()), KEY, 100, URI.create(server.baseUrl() + "/v1/web/search"));
            engine.search(WebSearchRequest.from("query", 100));
            server.verify(postRequestedFor(urlEqualTo("/v1/web/search")).withRequestBody(matchingJsonPath("$.numResults", equalTo("100"))));
        } finally {
            server.stop();
        }
    }

    @Test
    void logsOnlyTransportExceptionTypeWithoutCredentialsOrCauses() throws Exception {
        var server = new WireMockServer(wireMockConfig().dynamicPort());
        try {
            server.start();
            server.stubFor(post("/v1/web/search").willReturn(aResponse().withFault(Fault.CONNECTION_RESET_BY_PEER)));
            var logger = mock(Logger.class);
            var context = spy(runContextFactory.of(Map.of()));
            doReturn(logger).when(context).logger();
            var engine = new ContextWebSearchEngine(context, KEY, 2, URI.create(server.baseUrl() + "/v1/web/search"));
            assertThatThrownBy(() -> engine.search(WebSearchRequest.from("transport-query-canary", 2)))
                .isInstanceOf(IllegalStateException.class)
                .hasMessage("Context search request failed. Check network access and retry the search.")
                .hasNoCause();
            var diagnostic = ArgumentCaptor.forClass(Object.class);
            verify(logger).warn(eq("Context search request failed: {}"), diagnostic.capture());
            assertThat(diagnostic.getValue()).isInstanceOf(String.class);
            assertThat((String) diagnostic.getValue()).matches("[A-Za-z][A-Za-z0-9_$]*").isNotEqualTo("ExecutionException").doesNotContain(KEY, "transport-query-canary");
        } finally {
            server.stop();
        }
    }

    @TestFactory
    Stream<DynamicTest> neverUsesPassagesFromFailedHighlights() {
        return Stream.of("TIMEOUT", "WEBSITE_NOT_FOUND", "FUTURE_STATUS").map(code -> DynamicTest.dynamicTest("Highlights " + code, () ->
        {
            var server = new WireMockServer(wireMockConfig().dynamicPort());
            try {
                server.start();
                server.stubFor(post("/v1/web/search").willReturn(okJson("{\"results\":[" + RESULT.replace("SUCCESS", code) + "]}")));
                var result = engine(server).search(WebSearchRequest.from("query", 2));
                assertThat(result.results().getFirst().snippet()).contains("Highlights unavailable", "Description only").doesNotContain("Verified passage");
            } finally {
                server.stop();
            }
        }));
    }

    @Test
    void successfulNullPassagesUseAnExplicitDescription() throws Exception {
        var server = new WireMockServer(wireMockConfig().dynamicPort());
        try {
            server.start();
            server.stubFor(post("/v1/web/search").willReturn(okJson("{\"results\":[" + RESULT.replace("[\" Verified passage \"]", "null") + "]}")));
            var result = engine(server).search(WebSearchRequest.from("query", 2));
            assertThat(result.results().getFirst().snippet()).contains("Highlights unavailable", "Description only");
        } finally {
            server.stop();
        }
    }

    @Test
    void emptyResultsRemainEmpty() throws Exception {
        var server = new WireMockServer(wireMockConfig().dynamicPort());
        try {
            server.start();
            server.stubFor(post("/v1/web/search").willReturn(okJson("{\"results\":[]}")));
            assertThat(engine(server).search(WebSearchRequest.from("query", 2)).results()).isEmpty();
        } finally {
            server.stop();
        }
    }

    static Stream<String> malformedResponses() {
        return Stream.of(
            "", "not-json", "{}", "{\"results\":null}", "{\"results\":{},\"partial\":false}",
            "{\"results\":[],\"partial\":true}", "{\"results\":[],\"partial\":null}",
            "{\"results\":[" + RESULT.replace("\"code\":\"SUCCESS\"", "\"code\":null") + "]}",
            "{\"results\":[" + RESULT.replace("\"code\":\"SUCCESS\"", "\"code\":123") + "]}",
            "{\"results\":[" + RESULT.replace("\"code\":\"SUCCESS\",", "") + "]}",
            "{\"results\":[" + RESULT.replace("https://kestra.io/blogs/release", "https://user:password@kestra.io/release") + "]}"
        );
    }

    @TestFactory
    Stream<DynamicTest> malformedOrPartialResponsesFailWithoutProviderPayloads() {
        return malformedResponses().map(body -> DynamicTest.dynamicTest("Malformed response " + Integer.toUnsignedString(body.hashCode()), () ->
        {
            var server = new WireMockServer(wireMockConfig().dynamicPort());
            try {
                server.start();
                server.stubFor(post("/v1/web/search").willReturn(okJson(body)));
                assertThatThrownBy(() -> engine(server).search(WebSearchRequest.from("query", 2)))
                    .isInstanceOf(IllegalStateException.class).hasNoCause().hasMessageNotContaining(KEY).hasMessageNotContaining(body.isEmpty() ? "password" : body);
            } finally {
                server.stop();
            }
        }));
    }

    @TestFactory
    Stream<DynamicTest> preservesOnlySafeHttpStatusAndAdvice() {
        return Stream.of(401, 402, 403, 429, 500).map(status -> DynamicTest.dynamicTest("HTTP " + status, () ->
        {
            var server = new WireMockServer(wireMockConfig().dynamicPort());
            try {
                server.start();
                server.stubFor(post("/v1/web/search").willReturn(aResponse().withStatus(status).withBody(KEY + " raw provider payload")));
                assertThatThrownBy(() -> engine(server).search(WebSearchRequest.from("query", 2)))
                    .isInstanceOf(IllegalStateException.class).hasNoCause().hasMessageContaining("HTTP " + status).hasMessageNotContaining(KEY).hasMessageNotContaining("raw provider payload");
            } finally {
                server.stop();
            }
        }));
    }

    @Test
    void refusesRedirectsInsteadOfForwardingTheCredential() throws Exception {
        var server = new WireMockServer(wireMockConfig().dynamicPort());
        try {
            server.start();
            server.stubFor(post("/v1/web/search").willReturn(aResponse().withStatus(307).withHeader("Location", server.baseUrl() + "/sink")));
            server.stubFor(any(urlEqualTo("/sink")).willReturn(okJson("{\"results\":[]}")));
            assertThatThrownBy(() -> engine(server).search(WebSearchRequest.from("query", 2))).hasNoCause().hasMessageContaining("HTTP 307");
            server.verify(0, anyRequestedFor(urlEqualTo("/sink")));
        } finally {
            server.stop();
        }
    }

    @Test
    void boundsTheResponseBeforeDeserialization() throws Exception {
        var server = new WireMockServer(wireMockConfig().dynamicPort());
        try {
            server.start();
            server.stubFor(post("/v1/web/search").willReturn(okJson(" ".repeat(5 * 1024 * 1024 + 1))));
            assertThatThrownBy(() -> engine(server).search(WebSearchRequest.from("query", 2))).hasNoCause().hasMessageContaining("response");
        } finally {
            server.stop();
        }
    }

    @Test
    void timesOutAStalledBodyWithoutLeakingTransportCauses() throws Exception {
        var server = new WireMockServer(wireMockConfig().dynamicPort());
        try {
            server.start();
            server.stubFor(post("/v1/web/search").willReturn(okJson("{\"results\":[]}").withChunkedDribbleDelay(1, 31000)));
            assertThatThrownBy(() -> engine(server).search(WebSearchRequest.from("query", 2)))
                .isInstanceOf(IllegalStateException.class).hasNoCause().hasMessageContaining("Context");
        } finally {
            server.stop();
        }
    }

    @Test
    void countsUnicodeCodepointsAndRejectsOverlongQueriesBeforeDispatch() throws Exception {
        var server = new WireMockServer(wireMockConfig().dynamicPort());
        try {
            server.start();
            server.stubFor(post("/v1/web/search").willReturn(okJson("{\"results\":[]}")));
            var engine = engine(server);
            engine.search(WebSearchRequest.from("😀".repeat(500), 2));
            assertThatThrownBy(() -> engine.search(WebSearchRequest.from("😀".repeat(501), 2))).isInstanceOf(IllegalArgumentException.class).hasNoCause();
            server.verify(1, postRequestedFor(urlEqualTo("/v1/web/search")));
        } finally {
            server.stop();
        }
    }

    @TestFactory
    Stream<DynamicTest> rejectsInvalidResultCountsBeforeDispatch() {
        return Stream.of(0, -1, 101).map(count -> DynamicTest.dynamicTest("Result count " + count, () ->
        {
            assertThatThrownBy(() -> new ContextWebSearchEngine(runContextFactory.of(Map.of()), KEY, count)).isInstanceOf(IllegalArgumentException.class).hasNoCause();
        }));
    }

    @TestFactory
    Stream<DynamicTest> rejectsInvalidCredentialsWithoutEchoingThem() {
        return Stream.of("", " ", "line\nbreak", "non-ascii-😀").map(key -> DynamicTest.dynamicTest("Credential case " + Integer.toUnsignedString(key.hashCode()), () ->
        {
            assertThatThrownBy(() -> new ContextWebSearchEngine(runContextFactory.of(Map.of()), key, 3)).isInstanceOf(IllegalArgumentException.class).hasNoCause()
                .hasMessageNotContaining(key.isBlank() ? "credential-canary" : key);
        }));
    }

    @Test
    void masksSecretsInBothProviderRepresentations() {
        assertThat(ContextDevWebSearch.builder().apiKey(Property.ofValue(KEY)).build().toString()).doesNotContain(KEY);
        assertThat(io.kestra.plugin.ai.retriever.ContextDevWebSearch.builder().apiKey(Property.ofValue(KEY)).build().toString()).doesNotContain(KEY);
    }

    @Test
    @EnabledIfEnvironmentVariable(named = "CONTEXT_DEV_API_KEY", matches = ".+")
    void nativeAgentToolUsesRealContextHighlightsWithAScriptedModel() throws Exception {
        llm.callTool("searchWeb", "{\"arg0\":\"site:go.dev/doc effective go concurrency\"}");
        var context = runContextFactory.of(Map.of("contextKey", System.getenv("CONTEXT_DEV_API_KEY")));
        var agent = AIAgent.builder()
            .provider(OpenAI.builder().apiKey(Property.ofValue("mock-model-key")).modelName(Property.ofValue("gpt-4o-mini")).baseUrl(Property.ofValue(llm.baseUrl())).build())
            .tools(List.of(ContextDevWebSearch.builder().apiKey(Property.ofExpression("{{ contextKey }}")).maxResults(Property.ofValue(2)).build()))
            .prompt(Property.ofValue("Search the official Go documentation for concurrency."))
            .build();
        var output = agent.run(context);
        assertThat(output.getToolExecutions()).extracting("requestName").contains("searchWeb");
        assertThat(output.getTextOutput().contains(System.getenv("CONTEXT_DEV_API_KEY"))).as("Context credential is absent from model output").isFalse();
        assertThat(output.getTextOutput()).contains("https://go.dev/").doesNotContain("Highlights unavailable");
    }

    @Test
    @EnabledIfEnvironmentVariable(named = "CONTEXT_DEV_API_KEY", matches = ".+")
    void nativeAgentRetrieverUsesRealContextHighlightsWithAScriptedModel() throws Exception {
        llm.reply(messages -> messages.toString());
        var context = runContextFactory.of(Map.of());
        var agent = AIAgent.builder()
            .provider(OpenAI.builder().apiKey(Property.ofValue("mock-model-key")).modelName(Property.ofValue("gpt-4o-mini")).baseUrl(Property.ofValue(llm.baseUrl())).build())
            .contentRetrievers(
                Property.ofValue(
                    List.of(io.kestra.plugin.ai.retriever.ContextDevWebSearch.builder().apiKey(Property.ofValue(System.getenv("CONTEXT_DEV_API_KEY"))).maxResults(Property.ofValue(2)).build())
                )
            )
            .prompt(Property.ofValue("site:go.dev/doc effective go concurrency"))
            .build();
        var output = agent.run(context);
        assertThat(output.getTextOutput().contains(System.getenv("CONTEXT_DEV_API_KEY"))).as("Context credential is absent from model output").isFalse();
        assertThat(output.getSources()).hasSizeBetween(1, 2);
        for (var source : output.getSources()) {
            assertThat((source.getContent() + source.getMetadata()).contains(System.getenv("CONTEXT_DEV_API_KEY")))
                .as("Context credential is absent from retrieved sources").isFalse();
            assertThat(source.getMetadata()).containsKey("url");
            assertThat(source.getMetadata().get("url")).asString().startsWith("https://go.dev/");
            assertThat(source.getContent()).isNotBlank().doesNotContain("Highlights unavailable");
            assertThat(output.getTextOutput()).contains(source.getContent().lines().findFirst().orElseThrow());
        }
    }

    private ContextWebSearchEngine engine(WireMockServer server) {
        return new ContextWebSearchEngine(runContextFactory.of(Map.of()), KEY, 3, URI.create(server.baseUrl() + "/v1/web/search"));
    }
}
