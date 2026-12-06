package io.kestra.plugin.ai.retriever;

import com.fasterxml.jackson.databind.annotation.JsonDeserialize;

import io.kestra.core.exceptions.IllegalVariableEvaluationException;
import io.kestra.core.models.annotations.Example;
import io.kestra.core.models.annotations.Plugin;
import io.kestra.core.models.annotations.PluginProperty;
import io.kestra.core.models.property.Property;
import io.kestra.core.runners.RunContext;
import io.kestra.plugin.ai.domain.ContentRetrieverProvider;
import io.kestra.plugin.ai.domain.SearchApiEngines;

import dev.langchain4j.rag.content.retriever.ContentRetriever;
import dev.langchain4j.rag.content.retriever.WebSearchContentRetriever;
import dev.langchain4j.web.search.WebSearchEngine;
import dev.langchain4j.web.search.searchapi.SearchApiWebSearchEngine;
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
@Schema(
    title = "Retrieve web results with SearchApi",
    description = "Uses SearchApi to fetch live web context for RAG from Google, Google News, Bing, Bing News or Baidu. Requires an API key; `engine` defaults to `google` and `maxResults` caps returned snippets and defaults to 3. Requests count against SearchApi quotas."
)
@Plugin(
    examples = {
        @Example(
            full = true,
            title = "Chat with your data using Retrieval Augmented Generation (RAG) and a SearchApi content retriever. The Chat with RAG retrieves news results from SearchApi and provides a response grounded in data rather than hallucinating.",
            code = """
                id: rag_with_searchapi
                namespace: company.ai

                inputs:
                  - id: prompt
                    type: STRING
                    defaults: What is the latest release of Kestra?

                tasks:
                  - id: chat_with_rag_and_searchapi_content_retriever
                    type: io.kestra.plugin.ai.rag.ChatCompletion
                    chatProvider:
                      type: io.kestra.plugin.ai.provider.GoogleGemini
                      modelName: gemini-3.5-flash-lite
                      apiKey: "{{ secret('GEMINI_API_KEY') }}"
                    contentRetrievers:
                      - type: io.kestra.plugin.ai.retriever.SearchApiWebSearch
                        apiKey: "{{ secret('SEARCHAPI_API_KEY') }}"
                        engine: google_news
                        maxResults: 5
                    prompt: "{{ inputs.prompt }}"
                """
        )
    }
)
public class SearchApiWebSearch extends ContentRetrieverProvider {
    @Schema(
        title = "API Key",
        description = "SearchApi API key used to authenticate search requests. Store it as a Kestra secret rather than inline. No default: this property is required.",
        example = "{{ secret('SEARCHAPI_API_KEY') }}"
    )
    @NotNull
    @PluginProperty(secret = true, group = "main")
    private Property<String> apiKey;

    @Schema(
        title = "Search engine",
        description = "SearchApi engine to query. Supported values: `google`, `google_news`, `bing`, `bing_news`, `baidu`. Defaults to `google`.",
        example = "google_news"
    )
    @NotNull
    @Builder.Default
    @PluginProperty(group = "main")
    private Property<String> engine = Property.ofValue(SearchApiEngines.DEFAULT);

    @Schema(
        title = "Maximum results",
        description = "Number of search results retrieved for each query. Defaults to `3`.",
        example = "5"
    )
    @NotNull
    @Builder.Default
    @PluginProperty(group = "main")
    private Property<Integer> maxResults = Property.ofValue(3);

    @Override
    public ContentRetriever contentRetriever(RunContext runContext) throws IllegalVariableEvaluationException {
        final WebSearchEngine searchEngine = SearchApiWebSearchEngine.builder()
            .apiKey(runContext.render(this.apiKey).as(String.class).orElseThrow())
            .engine(SearchApiEngines.validate(runContext.render(this.engine).as(String.class).orElse(SearchApiEngines.DEFAULT)))
            .build();
        return WebSearchContentRetriever.builder()
            .webSearchEngine(searchEngine)
            .maxResults(runContext.render(this.maxResults).as(Integer.class).orElse(3))
            .build();
    }
}