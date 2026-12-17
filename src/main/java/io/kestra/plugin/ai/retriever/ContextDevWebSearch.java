package io.kestra.plugin.ai.retriever;

import com.fasterxml.jackson.databind.annotation.JsonDeserialize;

import io.kestra.core.exceptions.IllegalVariableEvaluationException;
import io.kestra.core.http.client.configurations.ProxyConfiguration;
import io.kestra.core.models.annotations.Example;
import io.kestra.core.models.annotations.Plugin;
import io.kestra.core.models.annotations.PluginProperty;
import io.kestra.core.models.property.Property;
import io.kestra.core.runners.RunContext;
import io.kestra.plugin.ai.domain.ContentRetrieverProvider;
import io.kestra.plugin.ai.http.ProxySettings;
import io.kestra.plugin.ai.tool.internal.ContextWebSearchEngine;

import dev.langchain4j.rag.content.retriever.ContentRetriever;
import dev.langchain4j.rag.content.retriever.WebSearchContentRetriever;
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
    title = "Retrieve web results with Context.dev",
    description = """
        Retrieves query-relevant Highlights as RAG context. Requires a Context.dev API key; searches consume account credits. Unavailable Highlights are explicitly labelled as search descriptions."""
)
@Plugin(
    examples = @Example(
        title = "Add Context.dev web results to a RAG prompt",
        full = true,
        code = """
            id: web_retrieval
            namespace: company.ai

            tasks:
              - id: chat
                type: io.kestra.plugin.ai.rag.ChatCompletion
                chatProvider:
                  type: io.kestra.plugin.ai.provider.GoogleGemini
                  modelName: gemini-3.5-flash-lite
                  apiKey: "{{ secret('GEMINI_API_KEY') }}"
                contentRetrievers:
                  - type: io.kestra.plugin.ai.retriever.ContextDevWebSearch
                    apiKey: "{{ secret('CONTEXT_DEV_API_KEY') }}"
                prompt: What is the latest Kestra release?
            """
    )
)
public class ContextDevWebSearch extends ContentRetrieverProvider {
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
            Maximum requested and returned results, between 1 and 100. Defaults to `3`.
            """,
        example = "5"
    )
    @NotNull
    @Builder.Default
    @PluginProperty(group = "processing")
    private Property<@Min(1) @Max(100) Integer> maxResults = Property.ofValue(3);

    @Schema(
        title = "Proxy configuration",
        description = ProxySettings.DESCRIPTION,
        example = ProxySettings.EXAMPLE
    )
    @PluginProperty(group = "connection")
    @ToString.Exclude
    private ProxyConfiguration proxy;

    @Override
    public ContentRetriever contentRetriever(RunContext runContext) throws IllegalVariableEvaluationException {
        var rMaxResults = runContext.render(maxResults).as(Integer.class).orElse(3);
        var engine = createEngine(runContext, runContext.render(apiKey).as(String.class).orElse(null), rMaxResults);
        return WebSearchContentRetriever.builder().webSearchEngine(engine).maxResults(rMaxResults).build();
    }

    ContextWebSearchEngine createEngine(RunContext runContext, String apiKey, int maxResults) {
        return new ContextWebSearchEngine(runContext, apiKey, maxResults, proxy);
    }
}
