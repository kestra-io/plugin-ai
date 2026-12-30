package io.kestra.plugin.ai.tool;

import java.util.Map;

import com.fasterxml.jackson.databind.annotation.JsonDeserialize;

import io.kestra.core.exceptions.IllegalVariableEvaluationException;
import io.kestra.core.models.annotations.Example;
import io.kestra.core.models.annotations.Plugin;
import io.kestra.core.models.annotations.PluginProperty;
import io.kestra.core.models.property.Property;
import io.kestra.core.runners.RunContext;
import io.kestra.plugin.ai.domain.ToolProvider;
import io.kestra.plugin.ai.tool.internal.SearXNGSearchEngines;
import io.kestra.plugin.ai.tool.internal.WebSearchToolUtils;

import dev.langchain4j.agent.tool.ToolSpecification;
import dev.langchain4j.service.tool.ToolExecutor;
import dev.langchain4j.web.search.WebSearchEngine;
import dev.langchain4j.web.search.WebSearchTool;
import io.swagger.v3.oas.annotations.media.Schema;
import jakarta.validation.constraints.Max;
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
@JsonDeserialize
@Schema(
    title = "Search the web with SearXNG",
    description = "Uses a self-hosted SearXNG instance to fetch live results for the agent. The instance must have the `json` output format enabled. Custom authentication headers are not supported."
)
@Plugin(
    examples = {
        @Example(
            full = true,
            title = "Agent searching the web with SearXNG",
            code = """
                id: agent_with_searxng
                namespace: company.ai

                tasks:
                  - id: agent
                    type: io.kestra.plugin.ai.agent.AIAgent
                    provider:
                      type: io.kestra.plugin.ai.provider.GoogleGemini
                      modelName: gemini-3.5-flash-lite
                      apiKey: "{{ secret('GEMINI_API_KEY') }}"
                    tools:
                      - type: io.kestra.plugin.ai.tool.SearXNGWebSearch
                        baseUrl: http://searxng:8080
                        maxResults: 5
                        parameters:
                          language: en
                    prompt: What is the latest Kestra release?
                """
        )
    }
)
public class SearXNGWebSearch extends ToolProvider {
    @Schema(
        title = "SearXNG base URL",
        description = "URL of the SearXNG instance. It must list `json` under `search.formats` in its `settings.yml`.",
        example = "http://searxng:8080"
    )
    @NotNull
    @PluginProperty(group = "main")
    private Property<String> baseUrl;

    @Schema(
        title = "Maximum results",
        description = "Maximum number of results per search, from 1 to 20. Defaults to `3`.",
        example = "5"
    )
    @NotNull
    @Builder.Default
    @PluginProperty(group = "main")
    private Property<@Min(1) @Max(20) Integer> maxResults = Property.ofValue(3);

    @Schema(
        title = "Search parameters",
        description = "Optional SearXNG query parameters such as `language`, `categories` or `engines`.",
        example = "{language: \"en\"}"
    )
    @PluginProperty(group = "advanced")
    private Property<Map<String, Object>> parameters;

    WebSearchEngine createSearchEngine(RunContext runContext, Map<String, Object> additionalVariables) throws IllegalVariableEvaluationException {
        var rBaseUrl = runContext.render(this.baseUrl)
            .as(String.class, additionalVariables)
            .orElse(null);
        Map<String, Object> rParameters = this.parameters == null
            ? Map.of()
            : runContext.render(this.parameters).asMap(String.class, Object.class, additionalVariables);
        var rMaxResults = runContext.render(this.maxResults)
            .as(Integer.class, additionalVariables)
            .orElse(3);

        return WebSearchToolUtils.withMaxResults(SearXNGSearchEngines.create(rBaseUrl, rParameters), rMaxResults, 20);
    }

    @Override
    public Map<ToolSpecification, ToolExecutor> tool(RunContext runContext, Map<String, Object> additionalVariables) throws IllegalVariableEvaluationException {
        return extract(new WebSearchTool(createSearchEngine(runContext, additionalVariables)));
    }
}