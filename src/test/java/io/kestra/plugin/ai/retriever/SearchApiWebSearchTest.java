package io.kestra.plugin.ai.retriever;

import java.util.Map;
import java.util.stream.IntStream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.ResourceLock;

import io.kestra.core.junit.annotations.KestraTest;
import io.kestra.core.models.property.Property;
import io.kestra.core.runners.RunContextFactory;
import io.kestra.plugin.ai.domain.SearchApiEngine;

import dev.langchain4j.rag.content.retriever.ContentRetriever;
import dev.langchain4j.rag.content.Content;
import dev.langchain4j.rag.query.Query;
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

        assertThat(retriever.getEngine()).isEqualTo(Property.ofValue(SearchApiEngine.GOOGLE));
        assertThat(runContext.render(retriever.getMaxResults()).as(Integer.class)).contains(3);
        assertThat(retriever.contentRetriever(runContext)).isInstanceOf(ContentRetriever.class);
    }

    @Test
    void retriever_givenGoogleNewsEngine_buildsRetriever() throws Exception {
        var runContext = runContextFactory.of(Map.of("apiKey", "demo"));
        var retriever = SearchApiWebSearch.builder()
            .apiKey(Property.ofExpression("{{ apiKey }}"))
            .engine(Property.ofValue(SearchApiEngine.GOOGLE_NEWS))
            .build();

        assertThat(retriever.contentRetriever(runContext)).isNotNull();
    }

    @Test
    void retriever_givenZeroMaxResults_throwsException() throws Exception {
        var runContext = runContextFactory.of(Map.of("apiKey", "demo"));
        var retriever = SearchApiWebSearch.builder()
            .apiKey(Property.ofExpression("{{ apiKey }}"))
            .maxResults(Property.ofValue(0))
            .build();

        assertThatThrownBy(() -> retriever.contentRetriever(runContext))
            .isInstanceOf(IllegalArgumentException.class)
            .hasMessage("maxResults must be greater than or equal to 1");
    }

    @Test
    void retriever_givenNegativeMaxResults_throwsException() throws Exception {
        var runContext = runContextFactory.of(Map.of("apiKey", "demo"));
        var retriever = SearchApiWebSearch.builder()
            .apiKey(Property.ofExpression("{{ apiKey }}"))
            .maxResults(Property.ofValue(-1))
            .build();

        assertThatThrownBy(() -> retriever.contentRetriever(runContext))
            .isInstanceOf(IllegalArgumentException.class)
            .hasMessage("maxResults must be greater than or equal to 1");
    }

    @Test
    void retriever_givenSearchParameters_buildsRetriever() throws Exception {
        var runContext = runContextFactory.of(Map.of("apiKey", "demo"));
        var retriever = SearchApiWebSearch.builder()
            .apiKey(Property.ofExpression("{{ apiKey }}"))
            .parameters(Property.ofValue(Map.of("hl", "en", "gl", "us")))
            .build();

        assertThat(retriever.contentRetriever(runContext)).isNotNull();
    }

        @Test
    void limitResults_givenMoreResultsThanMaxResults_returnsOnlyMaxResults() {
        ContentRetriever tenResults = query -> IntStream.rangeClosed(1, 10)
            .mapToObj(i -> Content.from("result " + i))
            .toList();

        var limited = SearchApiWebSearch.limitResults(tenResults, 3);

        assertThat(limited.retrieve(Query.from("kestra"))).hasSize(3);
    }

    @Test
    void retriever_givenMaxResultsAboveTen_throwsException() throws Exception {
        var runContext = runContextFactory.of(Map.of("apiKey", "demo"));
        var retriever = SearchApiWebSearch.builder()
            .apiKey(Property.ofExpression("{{ apiKey }}"))
            .maxResults(Property.ofValue(11))
            .build();

        assertThatThrownBy(() -> retriever.contentRetriever(runContext))
            .isInstanceOf(IllegalArgumentException.class)
            .hasMessage("maxResults must be less than or equal to 10");
    }
}
