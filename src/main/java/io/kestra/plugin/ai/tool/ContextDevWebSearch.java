package io.kestra.plugin.ai.tool;

import java.util.Map;

import com.fasterxml.jackson.databind.annotation.JsonDeserialize;

import io.kestra.core.exceptions.IllegalVariableEvaluationException;
import io.kestra.core.http.client.configurations.ProxyConfiguration;
import io.kestra.core.models.annotations.Example;
import io.kestra.core.models.annotations.Plugin;
import io.kestra.core.models.annotations.PluginProperty;
import io.kestra.core.models.property.Property;
import io.kestra.core.runners.RunContext;
import io.kestra.plugin.ai.domain.ToolProvider;
import io.kestra.plugin.ai.http.ProxySettings;
import io.kestra.plugin.ai.tool.internal.ContextWebSearchEngine;

import dev.langchain4j.agent.tool.ToolSpecification;
import dev.langchain4j.service.tool.ToolExecutor;
import dev.langchain4j.web.search.WebSearchTool;
import io.swagger.v3.oas.annotations.media.Schema;
import jakarta.validation.constraints.Max;
import jakarta.validation.constraints.Min;
import jakarta.validation.constraints.NotNull;
import lombok.AllArgsConstructor;
import lombok.Builder;
import lombok.Getter;
import lombok.NoArgsConstructor;
import lombok.ToString;
import lombok.experimental.SuperBuilder;

@Getter
@SuperBuilder
@NoArgsConstructor
@AllArgsConstructor
@ToString(callSuper = true)
@JsonDeserialize
@Schema(
    title = "Search the web with Context.dev",
    description = """
        Searches the web with query-relevant Highlights for the agent. Requires a Context.dev API key; searches consume account credits. Unavailable Highlights are explicitly labelled as search descriptions."""
)
@Plugin(
    examples = @Example(
        title = "Search with Context.dev from an agent",
        full = true,
        code = """
            id: research_agent
            namespace: company.ai

            tasks:
              - id: agent
                type: io.kestra.plugin.ai.agent.AIAgent
                prompt: What is the latest Kestra release?
                provider:
                  type: io.kestra.plugin.ai.provider.GoogleGemini
                  modelName: gemini-3.5-flash-lite
                  apiKey: "{{ secret('GEMINI_API_KEY') }}"
                tools:
                  - type: io.kestra.plugin.ai.tool.ContextDevWebSearch
                    apiKey: "{{ secret('CONTEXT_DEV_API_KEY') }}"
            """
    )
)
public class ContextDevWebSearch extends ToolProvider {
    @Schema(
        title = "API Key",
        description = """
            Context.dev API key from [Context.dev](https://www.context.dev/). Required; store it as a Kestra secret.
            """,
        example = "{{ secret('CONTEXT_DEV_API_KEY') }}"
    )
    @NotNull
    @PluginProperty(secret = true, group = "connection")
    @ToString.Exclude
    private Property<String> apiKey;

    @Schema(
        title = "Maximum results",
        description = """
            Maximum requested and returned results, between 1 and 100. Defaults to `5`.
            """,
        example = "3"
    )
    @NotNull
    @Builder.Default
    @PluginProperty(group = "processing")
    private Property<@Min(1) @Max(100) Integer> maxResults = Property.ofValue(5);

    @Schema(
        title = "Proxy configuration",
        description = ProxySettings.DESCRIPTION,
        example = ProxySettings.EXAMPLE
    )
    @PluginProperty(group = "connection")
    @ToString.Exclude
    private ProxyConfiguration proxy;

    @Override
    public Map<ToolSpecification, ToolExecutor> tool(RunContext runContext, Map<String, Object> additionalVariables) throws IllegalVariableEvaluationException {
        var engine = createEngine(
            runContext,
            runContext.render(apiKey).as(String.class, additionalVariables).orElse(null),
            runContext.render(maxResults).as(Integer.class, additionalVariables).orElse(5)
        );
        return extract(new WebSearchTool(engine));
    }

    ContextWebSearchEngine createEngine(RunContext runContext, String apiKey, int maxResults) {
        return new ContextWebSearchEngine(runContext, apiKey, maxResults, proxy);
    }
}
