package io.kestra.plugin.ai.retriever;

import java.io.IOException;
import java.util.Map;

import com.fasterxml.jackson.databind.annotation.JsonDeserialize;

import io.kestra.core.exceptions.IllegalVariableEvaluationException;
import io.kestra.core.models.annotations.Plugin;
import io.kestra.core.models.annotations.PluginProperty;
import io.kestra.core.models.property.Property;
import io.kestra.core.plugins.serdes.PluginDeserializer;
import io.kestra.core.runners.RunContext;
import io.kestra.plugin.ai.domain.ContentRetrieverProvider;
import io.kestra.plugin.ai.domain.SearchApiEngine;
import io.kestra.plugin.ai.tool.internal.SearchApiWebSearchEngine;

import dev.langchain4j.rag.content.retriever.ContentRetriever;
import dev.langchain4j.rag.content.retriever.WebSearchContentRetriever;
import io.swagger.v3.oas.annotations.media.Schema;
import jakarta.validation.constraints.Min;
import jakarta.validation.constraints.NotNull;
import lombok.AllArgsConstructor;
import lombok.Builder;
import lombok.Getter;
import lombok.NoArgsConstructor;
import lombok.experimental.SuperBuilder;

@Getter
@SuperBuilder
@NoArgsConstructor
@AllArgsConstructor
@JsonDeserialize(using = PluginDeserializer.class)
@Schema(
    title = "Retrieve web results with SearchApi",
    description = "Uses SearchApi to retrieve web search results for RAG. Missing or null organic results are treated as an empty result list."
)
@Plugin
public class SearchApiWebSearch extends ContentRetrieverProvider {

    @Schema(
        title = "API key",
        description = "SearchApi API key. Store it as a Kestra secret.",
        example = "{{ secret('SEARCHAPI_API_KEY') }}"
    )
    @NotNull
    @PluginProperty(secret = true, group = "main")
    private Property<String> apiKey;

    @Schema(
        title = "Search engine",
        description = "SearchApi engine to use. Defaults to GOOGLE."
    )
    @Builder.Default
    @PluginProperty(group = "main")
    private Property<SearchApiEngine> engine = Property.ofValue(SearchApiEngine.GOOGLE);

    @Schema(
        title = "Maximum results",
        description = "Maximum number of search results. Defaults to 3."
    )
    @Builder.Default
    @PluginProperty(group = "main")
    private Property<@Min(1) Integer> maxResults = Property.ofValue(3);

    @Schema(
        title = "Additional search parameters",
        description = "Optional SearchApi query parameters."
    )
    @PluginProperty
    private Property<Map<String, Object>> parameters;

    @Override
    @SuppressWarnings("unchecked")
    public ContentRetriever contentRetriever(RunContext runContext)
        throws IllegalVariableEvaluationException, IOException {

        String rApiKey = runContext.render(this.apiKey)
            .as(String.class)
            .orElseThrow(() -> new IllegalArgumentException("'apiKey' is required for SearchApi."));

        SearchApiEngine rEngine = runContext.render(this.engine)
            .as(SearchApiEngine.class)
            .orElse(SearchApiEngine.GOOGLE);

        Integer rMaxResults = runContext.render(this.maxResults)
            .as(Integer.class)
            .orElse(3);

        if (rMaxResults < 1) {
            throw new IllegalArgumentException("maxResults must be greater than or equal to 1");
        }

        Map<String, Object> rParameters = this.parameters == null
            ? Map.of()
            : (Map<String, Object>) runContext.render(this.parameters)
                .as((Class<Map<String, Object>>) (Class<?>) Map.class)
                .orElse(Map.of());

        var searchEngine = new SearchApiWebSearchEngine(
            runContext,
            rApiKey,
            rEngine.getValue(),
            rParameters
        );

        return WebSearchContentRetriever.builder()
            .webSearchEngine(searchEngine)
            .maxResults(rMaxResults)
            .build();
    }
}
