package io.kestra.plugin.ai.tool;

import java.util.Map;

import com.fasterxml.jackson.databind.annotation.JsonDeserialize;

import io.kestra.core.exceptions.IllegalVariableEvaluationException;
import io.kestra.core.models.annotations.Plugin;
import io.kestra.core.models.annotations.PluginProperty;
import io.kestra.core.models.property.Property;
import io.kestra.core.runners.RunContext;
import io.kestra.plugin.ai.domain.SearchApiEngine;
import io.kestra.plugin.ai.domain.ToolProvider;
import io.kestra.plugin.ai.tool.internal.SearchApiWebSearchEngine;

import dev.langchain4j.agent.tool.ToolSpecification;
import dev.langchain4j.service.tool.ToolExecutor;
import dev.langchain4j.web.search.WebSearchEngine;
import dev.langchain4j.web.search.WebSearchTool;
import io.swagger.v3.oas.annotations.media.Schema;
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
@JsonDeserialize
@Plugin
@Schema(
    title = "Search the web with SearchApi",
    description = "Runs web searches through SearchApi and returns results to an AI agent. Missing or null organic results are handled as empty results."
)
public class SearchApiWebSearch extends ToolProvider {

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
    private Property<SearchApiEngine> engine =
        Property.ofValue(SearchApiEngine.GOOGLE);

    @Schema(
        title = "Additional search parameters",
        description = "Optional SearchApi query parameters."
    )
    @PluginProperty
    private Property<Map<String, Object>> parameters;

    @SuppressWarnings("unchecked")
    WebSearchEngine createSearchEngine(
        RunContext runContext,
        Map<String, Object> additionalVariables
    ) throws IllegalVariableEvaluationException {

        String rApiKey = runContext.render(this.apiKey)
            .as(String.class, additionalVariables)
            .orElseThrow(() ->
                new IllegalArgumentException("'apiKey' is required for SearchApi.")
            );

        SearchApiEngine rEngine = runContext.render(this.engine)
            .as(SearchApiEngine.class, additionalVariables)
            .orElse(SearchApiEngine.GOOGLE);

        Map<String, Object> rParameters = this.parameters == null
            ? Map.of()
            : runContext.render(this.parameters)
                .as((Class<Map<String, Object>>) (Class<?>) Map.class, additionalVariables)
                .orElse(Map.of());

        return new SearchApiWebSearchEngine(
            runContext,
            rApiKey,
            rEngine.getValue(),
            rParameters
        );
    }

    @Override
    public Map<ToolSpecification, ToolExecutor> tool(
        RunContext runContext,
        Map<String, Object> additionalVariables
    ) throws IllegalVariableEvaluationException {

        WebSearchEngine searchEngine =
            createSearchEngine(runContext, additionalVariables);

        return extract(new WebSearchTool(searchEngine));
    }
}
