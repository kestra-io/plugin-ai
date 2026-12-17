package io.kestra.plugin.ai.tool;

import java.net.URI;
import java.util.Map;
import java.util.stream.IntStream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.ResourceLock;

import com.github.tomakehurst.wiremock.WireMockServer;

import io.kestra.core.context.TestRunContextFactory;
import io.kestra.core.junit.annotations.KestraTest;
import io.kestra.core.models.property.Property;
import io.kestra.core.runners.RunContext;
import io.kestra.plugin.ai.tool.internal.ContextWebSearchEngine;
import io.kestra.plugin.ai.tool.internal.ContextWebSearchTestEngine;

import dev.langchain4j.agent.tool.ToolExecutionRequest;
import dev.langchain4j.agent.tool.ToolSpecification;
import jakarta.inject.Inject;

import static com.github.tomakehurst.wiremock.client.WireMock.*;
import static com.github.tomakehurst.wiremock.core.WireMockConfiguration.wireMockConfig;
import static org.assertj.core.api.Assertions.assertThat;

@ResourceLock("kestra-h2-flyway")
@KestraTest
class ContextDevWebSearchTest {
    private static final String KEY = "context-provider-tool-fixture-canary";

    @Inject
    private TestRunContextFactory runContextFactory;

    @Test
    void rendersExpressionsAndExecutesTheNativeToolOverHttp() throws Exception {
        verifyTool(Property.ofExpression("{{ limit }}"), 2);
    }

    @Test
    void requestsExactlyOneResultWhenConfigured() throws Exception {
        verifyTool(Property.ofValue(1), 1);
    }

    @Test
    void executesTheDefaultFiveResultsWithoutLiveCredentials() throws Exception {
        verifyTool(null, 5);
    }

    @Test
    void usesFiveResultsWhenTheRenderedLimitIsEmpty() throws Exception {
        verifyTool(Property.ofValue(null), 5);
    }

    private void verifyTool(Property<Integer> limit, int expectedCount) throws Exception {
        var server = new WireMockServer(wireMockConfig().dynamicPort());
        try {
            server.start();
            var rows = IntStream.range(0, 10).mapToObj(index -> """
                {"title":"Result %d","url":"https://example.com/%d","highlights":{"code":"SUCCESS","highlights":["Verified passage %d"]}}""".formatted(index, index, index)).toList();
            server.stubFor(post("/v1/web/search").willReturn(okJson("{\"results\":[" + String.join(",", rows) + "]}")));
            var builder = ContextDevWebSearch.builder().apiKey(Property.ofExpression("{{ key }}"));
            if (limit != null) {
                builder.maxResults(limit);
            }
            var configured = builder.build();
            var provider = new ContextDevWebSearch(configured.getApiKey(), configured.getMaxResults(), null) {
                @Override
                ContextWebSearchEngine createEngine(RunContext context, String apiKey, int maxResults) {
                    return ContextWebSearchTestEngine.create(context, apiKey, maxResults, URI.create(server.baseUrl() + "/v1/web/search"));
                }
            };
            var tools = provider.tool(runContextFactory.of(Map.of()), Map.of("key", KEY, "limit", 2));
            assertThat(tools.keySet()).extracting(ToolSpecification::name).containsExactly("searchWeb");
            var output = tools.values().iterator().next().execute(ToolExecutionRequest.builder().name("searchWeb").arguments("{\"arg0\":\"native tool query\"}").build(), null);
            assertThat(output.lines().filter(line -> line.startsWith("Source: ")).count()).isEqualTo(expectedCount);
            assertThat(output).contains("Verified passage 0").doesNotContain(KEY, "Highlights unavailable");
            server.verify(
                1, postRequestedFor(urlEqualTo("/v1/web/search"))
                    .withHeader("Authorization", equalTo("Bearer " + KEY))
                    .withRequestBody(matchingJsonPath("$.query", equalTo("native tool query")))
                    .withRequestBody(matchingJsonPath("$.numResults", equalTo(String.valueOf(expectedCount))))
                    .withRequestBody(matchingJsonPath("$.highlightsOptions.enabled", equalTo("true")))
            );
        } finally {
            server.stop();
        }
    }
}
