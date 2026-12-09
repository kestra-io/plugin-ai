package io.kestra.plugin.ai.tool;

import java.util.Map;

import com.fasterxml.jackson.databind.annotation.JsonDeserialize;

import io.kestra.core.exceptions.IllegalVariableEvaluationException;
import io.kestra.core.models.annotations.Example;
import io.kestra.core.models.annotations.Plugin;
import io.kestra.core.models.annotations.PluginProperty;
import io.kestra.core.models.property.Property;
import io.kestra.core.runners.RunContext;
import io.kestra.plugin.ai.domain.SearchApiEngine;
import io.kestra.plugin.ai.domain.ToolProvider;

import dev.langchain4j.agent.tool.ToolSpecification;
import dev.langchain4j.service.tool.ToolExecutor;
import dev.langchain4j.web.search.WebSearchTool;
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
@Plugin(examples = {
                @Example(title = "Agent searching the web using the SearchApi API", full = true, code = {
                                """
                                                id: agent_with_searchapi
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
                                                      - type: io.kestra.plugin.ai.tool.SearchApiWebSearch
                                                        apiKey: "{{ secret('SEARCHAPI_API_KEY') }}"
                                                        engine: GOOGLE
                                                        parameters:
                                                          hl: en
                                                          gl: us
                                                """
                }),
})
@JsonDeserialize
@Schema(title = "Search the web with SearchApi", description = """
                Uses SearchApi to fetch live results for the agent from Google, Google News, Bing, Bing News or Baidu. Requires a SearchApi API key; queries count against your SearchApi quota.""")
public class SearchApiWebSearch extends ToolProvider {
        @Schema(title = "SearchApi API Key", description = """
                        SearchApi API key authorizing web-search calls, obtainable from [the SearchApi website](https://www.searchapi.io). Store it as a Kestra secret rather than inline. No default: this property is required.
                        """, example = "{{ secret('SEARCHAPI_API_KEY') }}")
        @NotNull
        @PluginProperty(secret = true, group = "connection")
        private Property<String> apiKey;

        @Schema(title = "Search engine", description = """
                        SearchApi engine to query. Supported values: `GOOGLE`, `GOOGLE_NEWS`, `BING`, `BING_NEWS`, `BAIDU`. Defaults to `GOOGLE`.
                        """, example = "GOOGLE")
        @NotNull
        @Builder.Default
        @PluginProperty(group = "main")
        private Property<SearchApiEngine> engine = Property.ofValue(SearchApiEngine.GOOGLE);

        @Schema(title = "Search parameters", description = """
                        Optional SearchApi parameters passed to the selected search engine, such as language (`hl`), country (`gl`) or location. Supported parameters depend on the selected engine.
                        """, example = "{hl: \"en\", gl: \"us\"}")
        @PluginProperty(group = "advanced")
        private Property<Map<String, Object>> parameters;

        @Override
        public Map<ToolSpecification, ToolExecutor> tool(RunContext runContext, Map<String, Object> additionalVariables)
                        throws IllegalVariableEvaluationException {
                var searchEngine = SearchApiWebSearchEngine.builder()
                                .apiKey(runContext.render(this.apiKey).as(String.class, additionalVariables)
                                                .orElseThrow(() -> new IllegalArgumentException(
                                                                "SearchApi apiKey rendered to an empty value, check the secret it references")))
                                .engine(
                                                runContext.render(this.engine)
                                                                .as(SearchApiEngine.class, additionalVariables)
                                                                .orElse(SearchApiEngine.GOOGLE)
                                                                .getValue())
                                .optionalParameters(
                                                this.parameters == null
                                                                ? Map.of()
                                                                : runContext.render(this.parameters)
                                                                                .asMap(String.class, Object.class,
                                                                                                additionalVariables))
                                .build();

                return extract(new WebSearchTool(searchEngine));
        }
}
