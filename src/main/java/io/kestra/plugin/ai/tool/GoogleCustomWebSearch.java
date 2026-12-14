package io.kestra.plugin.ai.tool;

import java.util.Map;

import com.fasterxml.jackson.databind.annotation.JsonDeserialize;

import io.kestra.core.exceptions.IllegalVariableEvaluationException;
import io.kestra.core.models.annotations.Example;
import io.kestra.core.models.annotations.Plugin;
import io.kestra.core.models.property.Property;
import io.kestra.core.runners.RunContext;
import io.kestra.plugin.ai.domain.ToolProvider;
import io.kestra.plugin.ai.tool.internal.WebSearchToolUtils;

import dev.langchain4j.agent.tool.ToolSpecification;
import dev.langchain4j.service.tool.ToolExecutor;
import dev.langchain4j.web.search.WebSearchEngine;
import dev.langchain4j.web.search.WebSearchTool;
import dev.langchain4j.web.search.google.customsearch.GoogleCustomWebSearchEngine;
import io.swagger.v3.oas.annotations.media.Schema;
import jakarta.validation.constraints.Max;
import jakarta.validation.constraints.Min;
import jakarta.validation.constraints.NotNull;
import lombok.AllArgsConstructor;
import lombok.Getter;
import lombok.NoArgsConstructor;
import lombok.experimental.SuperBuilder;
import io.kestra.core.models.annotations.PluginProperty;

@Getter
@SuperBuilder
@NoArgsConstructor
@AllArgsConstructor
@Plugin(
    examples = {
        @Example(
            title = "Agent using Google Custom Search for web queries",
            full = true,
            code = {
                """
                    id: agent_searching_web
                    namespace: company.ai

                    inputs:
                      - id: prompt
                        type: STRING
                        defaults: What is the latest Kestra release and what new features does it include?

                    tasks:
                      - id: agent
                        type: io.kestra.plugin.ai.agent.AIAgent
                        provider:
                          type: io.kestra.plugin.ai.provider.GoogleGemini
                          apiKey: "{{ secret('GEMINI_API_KEY') }}"
                          modelName: gemini-3.5-flash-lite
                        prompt: "{{ inputs.prompt }}"
                        tools:
                          - type: io.kestra.plugin.ai.tool.GoogleCustomWebSearch
                            apiKey: "{{ secret('GOOGLE_SEARCH_API_KEY') }}"
                            csi: "{{ secret('GOOGLE_SEARCH_CSI') }}"
                            maxResults: 5
                    """
            }
        ),
    },
    aliases = "io.kestra.plugin.langchain4j.tool.GoogleCustomWebSearch"
)
@JsonDeserialize
@Schema(
    title = "Search the web with Google CSE",
    description = """
        Runs queries through Google Custom Search and returns results to the agent. Requires a Google API key and Custom Search Engine ID (`csi`/`cx`); usage is subject to your CSE quotas and filters."""
)
public class GoogleCustomWebSearch extends ToolProvider {
    @Schema(
        title = "Custom Search Engine ID",
        description = "Identifier of the Programmable Search Engine to query, referred to as `cx` in Google's documentation. No default: this property is required.",
        example = "{{ secret('GOOGLE_SEARCH_CSI') }}"
    )
    @NotNull
    @PluginProperty(group = "main")
    private Property<String> csi;

    @Schema(
        title = "API key",
        description = "Google Custom Search JSON API key. Store it as a Kestra secret rather than inline. No default: this property is required.",
        example = "{{ secret('GOOGLE_SEARCH_API_KEY') }}"
    )
    @NotNull
    @PluginProperty(secret = true, group = "main")
    private Property<String> apiKey;

    @Schema(
        title = "Maximum results",
        description = """
            Maximum number of search results returned for each agent search.
            Valid range: 1 to 10. If omitted, Google's default of 1 is preserved.
            """,
        example = "5"
    )
    @PluginProperty(group = "main")
    private Property<@Min(1) @Max(10) Integer> maxResults;

    WebSearchEngine createSearchEngine(RunContext runContext, Map<String, Object> additionalVariables) throws IllegalVariableEvaluationException {
        var rApiKey = runContext.render(this.apiKey)
            .as(String.class, additionalVariables)
            .orElseThrow(() -> new IllegalArgumentException("`apiKey` is required for Google Custom Search"));
        var rCsi = runContext.render(this.csi)
            .as(String.class, additionalVariables)
            .orElseThrow(() -> new IllegalArgumentException("`csi` is required for Google Custom Search"));

        return GoogleCustomWebSearchEngine.builder()
            .apiKey(rApiKey)
            .csi(rCsi)
            .build();
    }

    @Override
    public Map<ToolSpecification, ToolExecutor> tool(RunContext runContext, Map<String, Object> additionalVariables) throws IllegalVariableEvaluationException {
        var searchEngine = createSearchEngine(runContext, additionalVariables);

        // Preserve Google's existing default when maxResults is omitted
        if (this.maxResults == null) {
            return extract(new WebSearchTool(searchEngine));
        }

        var rMaxResults = runContext.render(this.maxResults)
            .as(Integer.class, additionalVariables)
            .orElseThrow(() -> new IllegalArgumentException("`maxResults` could not be resolved to an integer"));

        return extract(new WebSearchTool(WebSearchToolUtils.withMaxResults(searchEngine, rMaxResults, 10)));
    }
}
