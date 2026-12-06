package io.kestra.plugin.ai.retriever;

import java.util.Map;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.ResourceLock;

import io.kestra.core.junit.annotations.KestraTest;
import io.kestra.core.models.property.Property;
import io.kestra.core.runners.RunContextFactory;

import dev.langchain4j.rag.content.retriever.WebSearchContentRetriever;
import jakarta.inject.Inject;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

@ResourceLock("kestra-h2-flyway")
@KestraTest
class SearchApiWebSearchTest {
    @Inject
    private RunContextFactory runContextFactory;

    @Test
    void retriever_givenOnlyApiKey_usesDefaults() throws Exception {
        var runContext = runContextFactory.of(Map.of("apiKey", "demo"));
        var retriever = SearchApiWebSearch.builder()
            .apiKey(Property.ofExpression("{{ apiKey }}"))
            .build();

        assertThat(runContext.render(retriever.getEngine()).as(String.class)).contains("google");
        assertThat(runContext.render(retriever.getMaxResults()).as(Integer.class)).contains(3);
        assertThat(retriever.contentRetriever(runContext)).isInstanceOf(WebSearchContentRetriever.class);
    }

    @Test
    void retriever_givenUnsupportedEngine_failsListingSupportedEngines() {
        var runContext = runContextFactory.of(Map.of("apiKey", "super-secret-key"));
        var retriever = SearchApiWebSearch.builder()
            .apiKey(Property.ofExpression("{{ apiKey }}"))
            .engine(Property.ofValue("altavista"))
            .build();

        assertThatThrownBy(() -> retriever.contentRetriever(runContext))
            .isInstanceOf(IllegalArgumentException.class)
            .hasMessageContaining("altavista")
            .hasMessageContaining("google_news")
            .hasMessageContaining("bing")
            .hasMessageNotContaining("super-secret-key");
    }

    @Test
    void tool_givenOnlyApiKey_buildsTool() throws Exception {
        var runContext = runContextFactory.of(Map.of("apiKey", "demo"));
        var tool = io.kestra.plugin.ai.tool.SearchApiWebSearch.builder()
            .apiKey(Property.ofExpression("{{ apiKey }}"))
            .build();

        assertThat(tool.tool(runContext, Map.of())).isNotEmpty();
    }

    @Test
    void tool_givenUnsupportedEngine_failsListingSupportedEngines() {
        var runContext = runContextFactory.of(Map.of("apiKey", "super-secret-key"));
        var tool = io.kestra.plugin.ai.tool.SearchApiWebSearch.builder()
            .apiKey(Property.ofExpression("{{ apiKey }}"))
            .engine(Property.ofValue("altavista"))
            .build();

        assertThatThrownBy(() -> tool.tool(runContext, Map.of()))
            .isInstanceOf(IllegalArgumentException.class)
            .hasMessageContaining("google_news")
            .hasMessageNotContaining("super-secret-key");
    }
}