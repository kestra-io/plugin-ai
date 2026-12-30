package io.kestra.plugin.ai.retriever;

import com.fasterxml.jackson.databind.annotation.JsonDeserialize;

import io.kestra.core.exceptions.IllegalVariableEvaluationException;
import io.kestra.core.http.client.configurations.ProxyConfiguration;
import io.kestra.core.models.annotations.Example;
import io.kestra.core.models.annotations.Plugin;
import io.kestra.core.models.property.Property;
import io.kestra.core.runners.RunContext;
import io.kestra.plugin.ai.http.ApacheHttpClientBuilder;
import io.kestra.plugin.ai.http.ProxySettings;
import io.kestra.plugin.ai.domain.ContentRetrieverProvider;

import dev.langchain4j.rag.content.retriever.ContentRetriever;
import dev.langchain4j.rag.content.retriever.WebSearchContentRetriever;
import dev.langchain4j.web.search.WebSearchEngine;
import dev.langchain4j.web.search.tavily.TavilyWebSearchEngine;
import io.swagger.v3.oas.annotations.media.Schema;
import jakarta.validation.constraints.NotNull;
import lombok.AllArgsConstructor;
import lombok.Builder;
import lombok.Getter;
import lombok.NoArgsConstructor;
import lombok.experimental.SuperBuilder;
import io.kestra.core.models.annotations.PluginProperty;

@Getter
@SuperBuilder
@NoArgsConstructor
@AllArgsConstructor
@JsonDeserialize
@Schema(
    title = "Retrieve web results with Tavily",
    description = "Uses Tavily Search to fetch live web context for RAG. Requires API key; `maxResults` caps returned snippets and defaults to 3. Requests count against Tavily quotas."
)
@Plugin(
    examples = {
        @Example(
            full = true,
            title = "Chat with your data using Retrieval Augmented Generation (RAG) and a WebSearch content retriever. The Chat with RAG retrieves contents from a WebSearch client and provides a response grounded in data rather than hallucinating.",
            code = """
                id: rag
                namespace: company.ai

                tasks:
                  - id: chat_with_rag_and_websearch_content_retriever
                    type: io.kestra.plugin.ai.rag.ChatCompletion
                    chatProvider:
                      type: io.kestra.plugin.ai.provider.GoogleGemini
                      modelName: gemini-3.5-flash-lite
                      apiKey: "{{ secret('GEMINI_API_KEY') }}"
                    contentRetrievers:
                      - type: io.kestra.plugin.ai.retriever.TavilyWebSearch
                        apiKey: "{{ secret('TAVILY_API_KEY') }}"
                    prompt: What is the latest release of Kestra?
                """
        )
    },
    aliases = "io.kestra.plugin.langchain4j.retriever.TavilyWebSearch"
)
public class TavilyWebSearch extends ContentRetrieverProvider {
    @Schema(
        title = "API Key",
        description = "Tavily API key used to authenticate search requests. Store it as a Kestra secret rather than inline. No default: this property is required.",
        example = "{{ secret('TAVILY_API_KEY') }}"
    )
    @NotNull
    @PluginProperty(secret = true, group = "main")
    private Property<String> apiKey;

    @Schema(
        title = "Maximum results",
        description = "Number of search results retrieved for each query. Defaults to `3`.",
        example = "5"
    )
    @NotNull
    @Builder.Default
    @PluginProperty(group = "main")
    private Property<Integer> maxResults = Property.ofValue(3);

    @Schema(
        title = "Proxy configuration",
        description = ProxySettings.DESCRIPTION,
        example = ProxySettings.EXAMPLE
    )
    @PluginProperty(group = "connection")
    private ProxyConfiguration proxy;

    @Override
    public ContentRetriever contentRetriever(RunContext runContext) throws IllegalVariableEvaluationException {
        var searchEngineBuilder = TavilyWebSearchEngine.builder()
            .apiKey(runContext.render(this.apiKey).as(String.class).orElseThrow());

        var httpClientBuilder = ApacheHttpClientBuilder.forProxy(runContext, proxy);
        if (httpClientBuilder != null) {
            searchEngineBuilder.httpClientBuilder(httpClientBuilder);
        }
        final WebSearchEngine searchEngine = searchEngineBuilder.build();
        return WebSearchContentRetriever.builder()
            .webSearchEngine(searchEngine)
            .maxResults(runContext.render(this.maxResults).as(Integer.class).orElse(3))
            .build();
    }
}
