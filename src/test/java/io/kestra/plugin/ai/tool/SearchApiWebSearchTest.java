
package io.kestra.plugin.ai.tool;

import java.util.Map;

import io.kestra.core.junit.annotations.KestraTest;
import io.kestra.core.models.property.Property;
import io.kestra.core.runners.RunContextFactory;
import io.kestra.plugin.ai.domain.SearchApiEngine;

import jakarta.inject.Inject;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.ResourceLock;

import static org.assertj.core.api.Assertions.assertThat;

@ResourceLock("kestra-h2-flyway")
@KestraTest
class SearchApiWebSearchTest {
    @Inject
    private RunContextFactory runContextFactory;

    @Test
    void tool_givenOnlyApiKey_buildsTool() throws Exception {
        var runContext = runContextFactory.of(Map.of("apiKey", "demo"));
        var tool = SearchApiWebSearch.builder()
                .apiKey(Property.ofExpression("{{ apiKey }}"))
                .build();

        assertThat(tool.tool(runContext, Map.of())).isNotEmpty();
    }

    @Test
    void tool_givenBingEngine_buildsTool() throws Exception {
        var runContext = runContextFactory.of(Map.of("apiKey", "demo"));
        var tool = SearchApiWebSearch.builder()
                .apiKey(Property.ofExpression("{{ apiKey }}"))
                .engine(Property.ofValue(SearchApiEngine.BING))
                .build();

        assertThat(tool.tool(runContext, Map.of())).isNotEmpty();
    }

    @Test
    void tool_givenSearchParameters_buildsTool() throws Exception {
        var runContext = runContextFactory.of(Map.of("apiKey", "demo"));
        var tool = SearchApiWebSearch.builder()
                .apiKey(Property.ofExpression("{{ apiKey }}"))
                .parameters(Property.ofValue(Map.of("hl", "en", "gl", "us")))
                .build();

        assertThat(tool.tool(runContext, Map.of())).isNotEmpty();
    }
}
