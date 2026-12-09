package io.kestra.plugin.ai.retriever;

import com.fasterxml.jackson.databind.annotation.JsonDeserialize;

import io.kestra.core.exceptions.IllegalVariableEvaluationException;
import io.kestra.core.http.client.configurations.ProxyConfiguration;
import io.kestra.core.models.annotations.Example;
import io.kestra.core.models.annotations.Plugin;
import io.kestra.core.models.property.Property;
import io.kestra.core.runners.RunContext;
import io.kestra.plugin.ai.http.ProxySettings;
import io.kestra.plugin.ai.domain.ContentRetrieverProvider;

import dev.langchain4j.rag.content.retriever.ContentRetriever;
import dev.langchain4j.rag.content.retriever.WebSearchContentRetriever;
import dev.langchain4j.web.search.WebSearchEngine;
import dev.langchain4j.web.search.google.customsearch.GoogleCustomWebSearchEngine;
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
    title = "Retrieve web results with Google Custom Search",
    description = "Uses Google Custom Search (CSE) to fetch web snippets for RAG. Requires API key and CSE ID (`csi`/`cx`); `maxResults` limits returned items (default 3). Requests consume CSE quota."
)
@Plugin(
    examples = {
        @Example(
            full = true,
            title = "RAG chat with a web search content retriever (answers grounded in search results)",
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
                      - type: io.kestra.plugin.ai.retriever.GoogleCustomWebSearch
                        apiKey: "{{ secret('GOOGLE_SEARCH_API_KEY') }}"
                        csi: "{{ secret('GOOGLE_SEARCH_CSI') }}"
                    prompt: What is the latest release of Kestra?
                """
        )
    },
    aliases = "io.kestra.plugin.langchain4j.retriever.GoogleCustomWebSearch"
)
public class GoogleCustomWebSearch extends ContentRetrieverProvider {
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
        description = "Number of search results retrieved for each query. Defaults to `3`.",
        example = "5"
    )
    @NotNull
    @Builder.Default
    @PluginProperty(group = "main")
    private Property<Integer> maxResults = Property.ofValue(3);

    @Schema(
        title = "Proxy configuration",
        description = "Not supported: Google Custom Search cannot route requests through a proxy, so setting `proxy` fails the task instead of connecting directly. Remove it to connect directly."
    )
    @PluginProperty(group = "connection")
    private ProxyConfiguration proxy;

    @Override
    public ContentRetriever contentRetriever(RunContext runContext) throws IllegalVariableEvaluationException {
        ProxySettings.rejectUnsupported(runContext, proxy, "GoogleCustomWebSearch", "the Google Custom Search client cannot route requests through a proxy.");
        final WebSearchEngine searchEngine = GoogleCustomWebSearchEngine.builder()
            .apiKey(runContext.render(this.apiKey).as(String.class).orElseThrow())
            .csi((runContext.render(this.csi).as(String.class).orElseThrow()))
            .build();
        return WebSearchContentRetriever.builder()
            .webSearchEngine(searchEngine)
            .maxResults(runContext.render(this.maxResults).as(Integer.class).orElse(3))
            .build();
    }
}
