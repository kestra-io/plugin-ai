package io.kestra.plugin.ai.tool;

import java.util.Map;

import com.fasterxml.jackson.databind.annotation.JsonDeserialize;

import io.kestra.core.exceptions.IllegalVariableEvaluationException;
import io.kestra.core.http.client.configurations.ProxyConfiguration;
import io.kestra.core.models.annotations.Example;
import io.kestra.core.models.annotations.Plugin;
import io.kestra.core.models.property.Property;
import io.kestra.core.runners.RunContext;
import io.kestra.plugin.ai.http.ApacheHttpClientBuilder;
import io.kestra.plugin.ai.http.ProxySettings;
import io.kestra.plugin.ai.domain.ToolProvider;

import dev.langchain4j.agent.tool.ToolSpecification;
import dev.langchain4j.service.tool.ToolExecutor;
import dev.langchain4j.web.search.WebSearchEngine;
import dev.langchain4j.web.search.WebSearchTool;
import dev.langchain4j.web.search.tavily.TavilyWebSearchEngine;
import io.swagger.v3.oas.annotations.media.Schema;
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
            title = "Agent searching the web using the Tavily API",
            full = true,
            code = {
                """
                    id: research_agent
                    namespace: company.ai

                    inputs:
                      - id: prompt
                        type: STRING
                        defaults: What is the latest Kestra release and what new features does it include? (name 10 new features)

                    tasks:
                      - id: agent
                        type: io.kestra.plugin.ai.agent.AIAgent
                        prompt: "{{ inputs.prompt }}"
                        provider:
                          type: io.kestra.plugin.ai.provider.GoogleGemini
                          modelName: gemini-3.5-flash-lite
                          apiKey: "{{ secret('GEMINI_API_KEY') }}"
                        tools:
                          - type: io.kestra.plugin.ai.tool.TavilyWebSearch
                            apiKey: "{{ secret('TAVILY_API_KEY') }}"
                    """
            }
        ),
    },
    aliases = "io.kestra.plugin.langchain4j.tool.TavilyWebSearch"
)
@JsonDeserialize
@Schema(
    title = "Search the web with Tavily",
    description = """
        Uses Tavily's web search API to fetch live results for the agent. Requires a Tavily API key; queries count against your Tavily quota and follow Tavily relevance settings."""
)
public class TavilyWebSearch extends ToolProvider {
    @Schema(
        title = "Tavily API Key",
        description = "Tavily API key authorizing web-search calls, obtainable from [the Tavily website](https://www.tavily.com/#pricing). Store it as a Kestra secret rather than inline. No default: this property is required.",
        example = "{{ secret('TAVILY_API_KEY') }}"
    )
    @NotNull
    @PluginProperty(secret = true, group = "main")
    private Property<String> apiKey;

    @Schema(
        title = "Proxy configuration",
        description = ProxySettings.DESCRIPTION,
        example = ProxySettings.EXAMPLE
    )
    @PluginProperty(group = "connection")
    private ProxyConfiguration proxy;

    @Override
    public Map<ToolSpecification, ToolExecutor> tool(RunContext runContext, Map<String, Object> additionalVariables) throws IllegalVariableEvaluationException {
        var searchEngineBuilder = TavilyWebSearchEngine.builder()
            .apiKey(runContext.render(this.apiKey).as(String.class, additionalVariables).orElseThrow());

        var httpClientBuilder = ApacheHttpClientBuilder.forProxy(runContext, proxy);
        if (httpClientBuilder != null) {
            searchEngineBuilder.httpClientBuilder(httpClientBuilder);
        }
        final WebSearchEngine searchEngine = searchEngineBuilder.build();

        return extract(new WebSearchTool(searchEngine));
    }
}
