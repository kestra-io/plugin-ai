package io.kestra.plugin.ai.rag;

import java.sql.Connection;
import java.sql.DriverManager;
import java.sql.Statement;
import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfEnvironmentVariable;
import org.junit.jupiter.api.extension.RegisterExtension;
import org.junit.jupiter.api.parallel.ResourceLock;
import org.testcontainers.containers.PostgreSQLContainer;
import org.testcontainers.utility.DockerImageName;

import io.kestra.core.context.TestRunContextFactory;
import io.kestra.core.junit.annotations.KestraTest;
import io.kestra.core.models.property.Property;
import io.kestra.core.runners.RunContext;
import io.kestra.plugin.ai.ContainerTest;
import io.kestra.plugin.ai.MockOpenAI;
import io.kestra.plugin.ai.VertexAITestEnv;
import io.kestra.plugin.ai.domain.ChatConfiguration;
import io.kestra.plugin.ai.embeddings.KestraKVStore;
import io.kestra.plugin.ai.provider.Ollama;
import io.kestra.plugin.ai.provider.OpenAI;
import io.kestra.plugin.ai.retriever.GoogleCustomWebSearch;
import io.kestra.plugin.ai.retriever.TavilyWebSearch;
import io.kestra.plugin.ai.retriever.SearchApiWebSearch;
import io.kestra.plugin.ai.tool.CodeExecution;

import dev.langchain4j.exception.RateLimitException;
import jakarta.inject.Inject;

import static org.assertj.core.api.Assertions.assertThat;
import static org.junit.jupiter.api.Assumptions.abort;

@ResourceLock("kestra-h2-flyway")
@KestraTest
class ChatCompletionTest extends ContainerTest {
    private final String GOOGLE_API_KEY = System.getenv("GOOGLE_API_KEY");
    private final String GOOGLE_CSI = System.getenv("GOOGLE_CSI_KEY");
    private final String TAVILY_API_KEY = System.getenv("TAVILY_API_KEY");
    private final String SEARCHAPI_API_KEY = System.getenv("SEARCHAPI_API_KEY");
    private final String RAPID_API_KEY = System.getenv("RAPID_API_KEY");
    private final String OPENAI_API_KEY = System.getenv("OPENAI_API_KEY");

    @RegisterExtension
    static final MockOpenAI llm = new MockOpenAI();

    @Inject
    private TestRunContextFactory runContextFactory;

    @Test
    void rag() throws Exception {
        RunContext runContext = runContextFactory.of(
            "namespace", Map.of(
                "modelName", "tinydolphin",
                "embeddingModelName", "chroma/all-minilm-l6-v2-f32",
                "endpoint", ollamaEndpoint
            )
        );

        var ingest = IngestDocument.builder()
            .provider(
                Ollama.builder()
                    .type(Ollama.class.getName())
                    .modelName(Property.ofExpression("{{ embeddingModelName }}"))
                    .endpoint(Property.ofExpression("{{ endpoint }}"))
                    .build()
            )
            .embeddings(KestraKVStore.builder().build())
            .fromDocuments(List.of(IngestDocument.InlineDocument.builder().content(Property.ofValue("It rains today")).build()))
            .build();

        IngestDocument.Output ingestOutput = ingest.run(runContext);
        assertThat(ingestOutput.getIngestedDocuments()).isEqualTo(1);

        var rag = ChatCompletion.builder()
            .chatProvider(
                Ollama.builder()
                    .type(Ollama.class.getName())
                    .modelName(Property.ofExpression("{{ modelName }}"))
                    .endpoint(Property.ofExpression("{{ endpoint }}"))
                    .build()
            )
            .embeddingProvider(
                Ollama.builder()
                    .type(Ollama.class.getName())
                    .modelName(Property.ofExpression("{{ embeddingModelName }}"))
                    .endpoint(Property.ofExpression("{{ endpoint }}"))
                    .build()
            )
            .embeddings(KestraKVStore.builder().build())
            .prompt(Property.ofValue("How's the weather today?"))
            // Use a low temperature and a fixed seed so the completion would be more deterministic
            .chatConfiguration(ChatConfiguration.builder().temperature(Property.ofValue(0.1)).seed(Property.ofValue(123456789)).build())
            .build();

        var ragOutput = rag.run(runContext);
        assertThat(ragOutput.getTextOutput()).isNotNull();
        assertThat(ragOutput.getModelName()).isEqualTo("tinydolphin");
    }

    @EnabledIfEnvironmentVariable(named = "GOOGLE_API_KEY", matches = ".*")
    @EnabledIfEnvironmentVariable(named = "GOOGLE_CSI", matches = ".*")
    @Test
    void rag_givenGoogleCustomWebSearch() throws Exception {
        RunContext runContext = runContextFactory.of(
            "namespace", Map.of(
                "modelName", "tinydolphin",
                "embeddingModelName", "chroma/all-minilm-l6-v2-f32",
                "endpoint", ollamaEndpoint,
                "apikey", GOOGLE_API_KEY,
                "csi", GOOGLE_CSI
            )
        );

        var ingest = IngestDocument.builder()
            .provider(
                Ollama.builder()
                    .type(Ollama.class.getName())
                    .modelName(Property.ofExpression("{{ embeddingModelName }}"))
                    .endpoint(Property.ofExpression("{{ endpoint }}"))
                    .build()
            )
            .embeddings(KestraKVStore.builder().build())
            .fromDocuments(List.of(IngestDocument.InlineDocument.builder().content(Property.ofValue("It rains today")).build()))
            .build();

        IngestDocument.Output ingestOutput = ingest.run(runContext);
        assertThat(ingestOutput.getIngestedDocuments()).isEqualTo(1);

        var rag = ChatCompletion.builder()
            .chatProvider(
                Ollama.builder()
                    .type(Ollama.class.getName())
                    .modelName(Property.ofExpression("{{ modelName }}"))
                    .endpoint(Property.ofExpression("{{ endpoint }}"))
                    .build()
            )
            .embeddingProvider(
                Ollama.builder()
                    .type(Ollama.class.getName())
                    .modelName(Property.ofExpression("{{ embeddingModelName }}"))
                    .endpoint(Property.ofExpression("{{ endpoint }}"))
                    .build()
            )
            .embeddings(KestraKVStore.builder().build())
            .prompt(Property.ofValue("How's the weather today?"))
            .contentRetrievers(
                Property.ofValue(
                    List.of(
                        GoogleCustomWebSearch.builder()
                            .csi(Property.ofExpression("{{ csi }}"))
                            .apiKey(Property.ofExpression("{{ apikey }}"))
                            .build()
                    )
                )
            )
            // Use a low temperature and a fixed seed so the completion would be more deterministic
            .chatConfiguration(ChatConfiguration.builder().temperature(Property.ofValue(0.1)).seed(Property.ofValue(123456789)).build())
            .build();

        var ragOutput = rag.run(runContext);
        assertThat(ragOutput.getTextOutput()).isNotNull();
    }

    @EnabledIfEnvironmentVariable(named = "TAVILY_API_KEY", matches = ".*")
    @Test
    void rag_givenTavilyWebSearch() throws Exception {
        RunContext runContext = runContextFactory.of(
            "namespace", Map.of(
                "modelName", "tinydolphin",
                "embeddingModelName", "chroma/all-minilm-l6-v2-f32",
                "endpoint", ollamaEndpoint,
                "apikey", TAVILY_API_KEY
            )
        );

        var ingest = IngestDocument.builder()
            .provider(
                Ollama.builder()
                    .type(Ollama.class.getName())
                    .modelName(Property.ofExpression("{{ embeddingModelName }}"))
                    .endpoint(Property.ofExpression("{{ endpoint }}"))
                    .build()
            )
            .embeddings(KestraKVStore.builder().build())
            .fromDocuments(List.of(IngestDocument.InlineDocument.builder().content(Property.ofValue("It rains today")).build()))
            .build();

        IngestDocument.Output ingestOutput = ingest.run(runContext);
        assertThat(ingestOutput.getIngestedDocuments()).isEqualTo(1);

        var rag = ChatCompletion.builder()
            .chatProvider(
                Ollama.builder()
                    .type(Ollama.class.getName())
                    .modelName(Property.ofExpression("{{ modelName }}"))
                    .endpoint(Property.ofExpression("{{ endpoint }}"))
                    .build()
            )
            .embeddingProvider(
                Ollama.builder()
                    .type(Ollama.class.getName())
                    .modelName(Property.ofExpression("{{ embeddingModelName }}"))
                    .endpoint(Property.ofExpression("{{ endpoint }}"))
                    .build()
            )
            .embeddings(KestraKVStore.builder().build())
            .prompt(Property.ofValue("How's the weather today?"))
            .contentRetrievers(
                Property.ofValue(
                    List.of(
                        TavilyWebSearch.builder()
                            .apiKey(Property.ofExpression("{{ apikey }}"))
                            .build()
                    )
                )
            )
            // Use a low temperature and a fixed seed so the completion would be more deterministic
            .chatConfiguration(ChatConfiguration.builder().temperature(Property.ofValue(0.1)).seed(Property.ofValue(123456789)).build())
            .build();

        var ragOutput = rag.run(runContext);
        assertThat(ragOutput.getTextOutput()).isNotNull();
    }

    @EnabledIfEnvironmentVariable(named = "RAPID_API_KEY", matches = ".*")
    @Test
    void tools_givenJudge0JavaScript() throws Exception {
        RunContext runContext = runContextFactory.of(
            "namespace", Map.of(
                "modelName", "tinydolphin",
                "embeddingModelName", "chroma/all-minilm-l6-v2-f32",
                "endpoint", ollamaEndpoint,
                "apikey", RAPID_API_KEY
            )
        );

        var chat = ChatCompletion.builder()
            .chatProvider(
                Ollama.builder()
                    .type(Ollama.class.getName())
                    .modelName(Property.ofExpression("{{ modelName }}"))
                    .endpoint(Property.ofExpression("{{ endpoint }}"))
                    .build()
            )
            .embeddingProvider(
                Ollama.builder()
                    .type(Ollama.class.getName())
                    .modelName(Property.ofExpression("{{ embeddingModelName }}"))
                    .endpoint(Property.ofExpression("{{ endpoint }}"))
                    .build()
            )
            .embeddings(KestraKVStore.builder().build())
            .prompt(
                Property.ofValue(
                    "Use the JavaScript execution tool to evaluate `21*2`. Return only the number."
                )
            )
            .tools(
                List.of(
                    CodeExecution.builder()
                        .apiKey(Property.ofExpression("{{ apikey }}"))
                        .build()
                )
            )
            // Use a low temperature and a fixed seed so the completion would be more deterministic
            .chatConfiguration(ChatConfiguration.builder().temperature(Property.ofValue(0.1)).seed(Property.ofValue(123456789)).build())
            .build();

        var output = chat.run(runContext);
        assertThat(output.getTextOutput()).isNotNull();
        assertThat(output.getTextOutput().trim()).contains("42");
        assertThat(output.getToolExecutions()).isNotEmpty();
    }

    @EnabledIfEnvironmentVariable(named = VertexAITestEnv.CREDENTIALS_ENV, matches = ".+")
    @Test
    void testVertexAIChatCompletion_givenRAG_shouldReturnsSources() throws Exception {
        // a dedicated KV store, as the other tests fill the default one with embeddings of a different dimension
        RunContext runContext = runContextFactory.of("namespace", Map.of());

        // First ingest some documents
        var ingest = IngestDocument.builder()
            .provider(VertexAITestEnv.embeddingProvider())
            .embeddings(KestraKVStore.builder().kvName(Property.ofValue("vertex-ai-embedding-store")).build())
            .fromDocuments(
                List.of(
                    IngestDocument.InlineDocument.builder()
                        .content(Property.ofValue("Paris is the capital of France with a population of over 2.1 million people"))
                        .build(),
                    IngestDocument.InlineDocument.builder()
                        .content(Property.ofValue("The Eiffel Tower is the most famous landmark in Paris at 330 meters tall"))
                        .build()
                )
            )
            .build();

        try {
            IngestDocument.Output ingestOutput = ingest.run(runContext);
            assertThat(ingestOutput.getIngestedDocuments()).isEqualTo(2);
            var rag = ChatCompletion.builder()
                .chatProvider(VertexAITestEnv.provider(VertexAITestEnv.CHAT_MODEL))
                .embeddingProvider(VertexAITestEnv.embeddingProvider())
                .embeddings(KestraKVStore.builder().kvName(Property.ofValue("vertex-ai-embedding-store")).build())
                .prompt(Property.ofValue("What is the capital of France and how many people live there?"))
                .chatConfiguration(ChatConfiguration.builder().temperature(Property.ofValue(0.1)).seed(Property.ofValue(123456789)).build())
                .build();

            var ragOutput = rag.run(runContext);

            assertThat(ragOutput.getTextOutput()).isNotNull();
            assertThat(ragOutput.getTextOutput()).containsIgnoringCase("Paris");
            assertThat(ragOutput.getSources()).isNotNull();
            assertThat(ragOutput.getSources()).isNotEmpty();

            boolean foundParisSource = ragOutput.getSources().stream()
                .anyMatch(source -> source.getContent().contains("Paris") && source.getContent().contains("capital"));
            assertThat(foundParisSource).isTrue();
            assertThat(ragOutput.getSources().getFirst().getMetadata()).isNotNull();
        } catch (RateLimitException e) {
            abort("Skipped: Vertex AI rate limited (429)");
        }
    }

    @EnabledIfEnvironmentVariable(named = "OPENAI_API_KEY", matches = ".*")
    @Test
    void rag_givenSqlDatabaseRetriever_withPostgres() throws Exception {
        try (PostgreSQLContainer<?> postgres = new PostgreSQLContainer<>(DockerImageName.parse("postgres:16-alpine"))) {
            postgres.start();

            String jdbcUrl = postgres.getJdbcUrl();
            String username = postgres.getUsername();
            String password = postgres.getPassword();

            // Initialize schema and sample data
            try (
                Connection conn = DriverManager.getConnection(jdbcUrl, username, password);
                Statement stmt = conn.createStatement()
            ) {
                stmt.execute("CREATE TABLE customers (id SERIAL PRIMARY KEY, name VARCHAR(255), city VARCHAR(255));");
                stmt.execute("INSERT INTO customers (name, city) VALUES ('Alice', 'Paris'), ('Bob', 'Berlin');");
            }

            RunContext runContext = runContextFactory.of(
                "namespace", Map.of(
                    "jdbcUrl", jdbcUrl,
                    "username", username,
                    "password", password,
                    "apiKey", OPENAI_API_KEY,
                    "modelName", "gpt-4o-mini",
                    "baseUrl", "https://api.openai.com/v1"
                )
            );

            var sqlRetriever = io.kestra.plugin.ai.retriever.SqlDatabaseRetriever.builder()
                .databaseType(Property.ofValue(io.kestra.plugin.ai.retriever.SqlDatabaseRetriever.DatabaseType.POSTGRESQL))
                .jdbcUrl(Property.ofExpression("{{ jdbcUrl }}"))
                .username(Property.ofExpression("{{ username }}"))
                .password(Property.ofExpression("{{ password }}"))
                .provider(
                    OpenAI.builder()
                        .type(OpenAI.class.getName())
                        .apiKey(Property.ofExpression("{{ apiKey }}"))
                        .modelName(Property.ofExpression("{{ modelName }}"))
                        .baseUrl(Property.ofExpression("{{ baseUrl }}"))
                        .build()
                )
                // Use a low temperature and a fixed seed so the completion would be more deterministic
                .configuration(ChatConfiguration.builder().temperature(Property.ofValue(0.1)).seed(Property.ofValue(123456789)).build())
                .build();

            var rag = ChatCompletion.builder()
                .chatProvider(
                    OpenAI.builder()
                        .type(OpenAI.class.getName())
                        .apiKey(Property.ofExpression("{{ apiKey }}"))
                        .modelName(Property.ofExpression("{{ modelName }}"))
                        .baseUrl(Property.ofExpression("{{ baseUrl }}"))
                        .build()
                )
                .prompt(Property.ofValue("List all customers and their cities."))
                .contentRetrievers(Property.ofValue(List.of(sqlRetriever)))
                // Use a low temperature and a fixed seed so the completion would be more deterministic
                .chatConfiguration(ChatConfiguration.builder().temperature(Property.ofValue(0.1)).seed(Property.ofValue(123456789)).build())
                .build();

            try {
                var ragOutput = rag.run(runContext);

                assertThat(ragOutput.getTextOutput()).isNotNull();
                assertThat(ragOutput.getTextOutput()).containsAnyOf("Alice", "Bob");
                assertThat(ragOutput.getTextOutput()).containsAnyOf("Paris", "Berlin");
            } catch (RateLimitException e) {
                abort("Skipped: OpenAI rate limited (429)");
            }

            postgres.stop();
        } catch (RateLimitException e) {
            abort("Skipped: OpenAI rate limited or quota exceeded");
        }
    }

    @Test
    void closesTheEmbeddingStoreAfterChatting() throws Exception {
        var runContext = runContextFactory.of(
            "namespace", Map.of(
                "embeddingModelName", "chroma/all-minilm-l6-v2-f32",
                "endpoint", ollamaEndpoint
            )
        );
        var embeddings = new ClosableEmbeddingStoreProvider();

        ChatCompletion.builder()
            .chatProvider(
                OpenAI.builder()
                    .type(OpenAI.class.getName())
                    .modelName(Property.ofValue("gpt-4o-mini"))
                    .apiKey(Property.ofValue("placeholder"))
                    .baseUrl(Property.ofValue(llm.baseUrl()))
                    .build()
            )
            .embeddingProvider(
                Ollama.builder()
                    .type(Ollama.class.getName())
                    .modelName(Property.ofExpression("{{ embeddingModelName }}"))
                    .endpoint(Property.ofExpression("{{ endpoint }}"))
                    .build()
            )
            .embeddings(embeddings)
            .prompt(Property.ofValue("What is Kestra?"))
            .build()
            .run(runContext);

        assertThat(embeddings.closed).isTrue();
    }

    @org.junit.jupiter.api.condition.EnabledIfEnvironmentVariable(
            named = "SEARCHAPI_API_KEY",
            matches = ".+")
    @Test
    void rag_givenSearchApiWebSearch() throws Exception {
        RunContext runContext = runContextFactory.of(
                "namespace", Map.of(
                        "modelName", "tinydolphin",
                        "embeddingModelName", "chroma/all-minilm-l6-v2-f32",
                        "endpoint", ollamaEndpoint,
                        "apikey", SEARCHAPI_API_KEY));

        var ingest = IngestDocument.builder()
                .provider(
                        Ollama.builder()
                                .type(Ollama.class.getName())
                                .modelName(Property.ofExpression("{{ embeddingModelName }}"))
                                .endpoint(Property.ofExpression("{{ endpoint }}"))
                                .build())
                .embeddings(KestraKVStore.builder().build())
                .fromDocuments(List.of(
                        IngestDocument.InlineDocument.builder()
                                .content(Property.ofValue("Kestra is an open-source orchestration platform."))
                                .build()))
                .build();

        IngestDocument.Output ingestOutput = ingest.run(runContext);
        assertThat(ingestOutput.getIngestedDocuments()).isEqualTo(1);

        var rag = ChatCompletion.builder()
                .chatProvider(
                        Ollama.builder()
                                .type(Ollama.class.getName())
                                .modelName(Property.ofExpression("{{ modelName }}"))
                                .endpoint(Property.ofExpression("{{ endpoint }}"))
                                .build())
                .embeddingProvider(
                        Ollama.builder()
                                .type(Ollama.class.getName())
                                .modelName(Property.ofExpression("{{ embeddingModelName }}"))
                                .endpoint(Property.ofExpression("{{ endpoint }}"))
                                .build())
                .embeddings(KestraKVStore.builder().build())
                .prompt(Property.ofValue("What is the latest Kestra release?"))
                .contentRetrievers(
                        Property.ofValue(List.of(
                                SearchApiWebSearch.builder()
                                        .apiKey(Property.ofExpression("{{ apikey }}"))
                                        .engine(Property.ofValue(
                                                io.kestra.plugin.ai.domain.SearchApiEngine.GOOGLE))
                                        .build())))
                .chatConfiguration(
                        ChatConfiguration.builder()
                                .temperature(Property.ofValue(0.1))
                                .seed(Property.ofValue(123456789))
                                .build())
                .build();

        var ragOutput = rag.run(runContext);
        assertThat(ragOutput.getTextOutput()).isNotNull();
        assertThat(ragOutput.getSources()).isNotEmpty();
    }
}
