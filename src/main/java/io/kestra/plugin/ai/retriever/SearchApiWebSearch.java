package io.kestra.plugin.ai.retriever;

import java.util.Map;

import com.fasterxml.jackson.databind.annotation.JsonDeserialize;

import io.kestra.core.exceptions.IllegalVariableEvaluationException;
import io.kestra.core.models.annotations.Example;
import io.kestra.core.models.annotations.Plugin;
import io.kestra.core.models.annotations.PluginProperty;
import io.kestra.core.models.property.Property;
import io.kestra.core.runners.RunContext;
import io.kestra.plugin.ai.domain.ContentRetrieverProvider;
import io.kestra.plugin.ai.domain.SearchApiEngine;

import dev.langchain4j.rag.content.retriever.ContentRetriever;
import dev.langchain4j.rag.content.retriever.WebSearchContentRetriever;
import dev.langchain4j.web.search.searchapi.SearchApiWebSearchEngine;
import io.swagger.v3.oas.annotations.media.Schema;
import jakarta.validation.constraints.Min;
import jakarta.validation.constraints.Max;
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
@Schema(title = "Retrieve web results with SearchApi", description = """
        Uses SearchApi to fetch live web context for RAG from Google, Google News, Bing, Bing News or Baidu. Requires an API key; `engine` defaults to `google` and `maxResults` caps returned snippets and defaults to 3. Requests count against SearchApi quotas.
        """)
@Plugin(examples = {
        @Example(full = true, title = "Chat with your data using Retrieval Augmented Generation (RAG) and a SearchApi content retriever. The Chat with RAG retrieves news results from SearchApi and provides a response grounded in data rather than hallucinating.", code = """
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
                        engine: GOOGLE_NEWS
                        maxResults: 5
                        parameters:
                          hl: en
                          gl: us
                    prompt: "{{ inputs.prompt }}"
                """)
})
public class SearchApiWebSearch extends ContentRetrieverProvider {

    @Schema(title = "API Key", description = """
            SearchApi API key used to authenticate search requests. Store it as a Kestra secret rather than inline. No default: this property is required.
            """, example = "{{ secret('SEARCHAPI_API_KEY') }}")
    @NotNull
    @PluginProperty(secret = true, group = "connection")
    private Property<String> apiKey;

    @Schema(title = "Search engine", description = """
            SearchApi engine to query. Supported values: `GOOGLE`, `GOOGLE_NEWS`, `BING`, `BING_NEWS`, `BAIDU`. Defaults to `GOOGLE`.
            """, example = "GOOGLE_NEWS")
    @NotNull
    @Builder.Default
    @PluginProperty(group = "main")
    private Property<SearchApiEngine> engine = Property.ofValue(SearchApiEngine.GOOGLE);

    @Schema(title = "Maximum results", description = """
                Maximum number of results returned by the retriever from a single SearchApi response. Must be between 1 and 10, because one SearchApi page returns about 10 results. Defaults to `3`.
            """, example = "5")
    @NotNull
    @Min(1)
    @Max(10)
    @Builder.Default
    @PluginProperty(group = "main")
    private Property<Integer> maxResults = Property.ofValue(3);

    @Schema(title = "Search parameters", description = """
            Optional SearchApi parameters passed to the selected search engine, such as language (`hl`), country (`gl`) or location. Supported parameters depend on the selected engine.
            """, example = "{hl: \"en\", gl: \"us\"}")
    @PluginProperty(group = "advanced")
    private Property<Map<String, Object>> parameters;

    @Override
    public ContentRetriever contentRetriever(RunContext runContext) throws IllegalVariableEvaluationException {
        var rMaxResults = runContext.render(this.maxResults)
                .as(Integer.class)
                .orElse(3);

        if (rMaxResults < 1) {
            throw new IllegalArgumentException("maxResults must be greater than or equal to 1");
        }
        if (rMaxResults > 10) {
            throw new IllegalArgumentException("maxResults must be less than or equal to 10");
        }

        var searchEngine = SearchApiWebSearchEngine.builder()
                .apiKey(
                        runContext.render(this.apiKey).as(String.class)
                                .orElseThrow(
                                        () -> new IllegalArgumentException(
                                                "SearchApi apiKey rendered to an empty value, check the secret it references")))
                .engine(
                        runContext.render(this.engine)
                                .as(SearchApiEngine.class)
                                .orElse(SearchApiEngine.GOOGLE)
                                .getValue())
                .optionalParameters(
                        this.parameters == null
                                ? Map.of()
                                : runContext.render(this.parameters).asMap(String.class, Object.class))
                .build();

        var delegate = WebSearchContentRetriever.builder()
                .webSearchEngine(searchEngine)
                .maxResults(rMaxResults)
                .build();

        return limitResults(delegate, rMaxResults);
    }

    static ContentRetriever limitResults(ContentRetriever delegate, int limit) {
        return query -> delegate.retrieve(query).stream()
                .limit(limit)
                .toList();
    }

}
