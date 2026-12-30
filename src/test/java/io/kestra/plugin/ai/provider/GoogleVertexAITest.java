package io.kestra.plugin.ai.provider;

import java.nio.file.Files;
import java.nio.file.Path;
import java.security.KeyPairGenerator;
import java.time.Duration;
import java.time.Instant;
import java.util.Base64;
import java.util.Date;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.stream.IntStream;

import org.assertj.core.util.introspection.PropertyOrFieldSupport;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfEnvironmentVariable;
import org.junit.jupiter.api.parallel.ResourceLock;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.google.auth.oauth2.AccessToken;
import com.google.auth.oauth2.GoogleCredentials;
import com.google.auth.oauth2.ImpersonatedCredentials;
import com.google.auth.oauth2.ServiceAccountCredentials;
import com.google.genai.types.HttpOptions;

import io.kestra.core.context.TestRunContextFactory;
import io.kestra.core.junit.annotations.KestraTest;
import io.kestra.core.models.property.Property;
import io.kestra.core.models.validations.ModelValidator;
import io.kestra.core.serializers.JacksonMapper;
import io.kestra.plugin.ai.VertexAITestEnv;
import io.kestra.plugin.ai.domain.ChatConfiguration;
import io.kestra.plugin.gcp.shared.CredentialService;

import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.exception.RateLimitException;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.chat.request.ResponseFormatType;
import dev.langchain4j.model.google.genai.GoogleGenAiEmbeddingModel;
import dev.langchain4j.model.google.genai.GoogleGenAiImageModel;
import dev.langchain4j.model.image.ImageModel;
import jakarta.inject.Inject;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.junit.jupiter.api.Assumptions.abort;
import static org.junit.jupiter.api.Assumptions.assumeTrue;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.doReturn;
import static org.mockito.Mockito.spy;

@ResourceLock("kestra-h2-flyway")
@KestraTest
class GoogleVertexAITest {
    @Inject
    private TestRunContextFactory runContextFactory;

    @Inject
    private ModelValidator modelValidator;

    @Test
    void shouldBeValidWithoutEndpoint() {
        var provider = GoogleVertexAI.builder()
            .type(GoogleVertexAI.class.getName())
            .modelName(Property.ofValue("gemini-3.5-flash-lite"))
            .location(Property.ofValue("us-central1"))
            .projectId(Property.ofValue("my-project"))
            .build();

        assertThat(modelValidator.isValid(provider)).isEmpty();
    }

    @Test
    void shouldAcceptLegacyProjectProperty() throws Exception {
        var runContext = runContextFactory.of(Map.of());
        var provider = JacksonMapper.ofJson().convertValue(
            Map.of(
                "type", GoogleVertexAI.class.getName(),
                "modelName", "gemini-3.5-flash-lite",
                "location", "us-central1",
                "project", "my-project"
            ),
            GoogleVertexAI.class
        );

        assertThat(runContext.render(provider.getProjectId()).as(String.class)).contains("my-project");
        assertThat(runContext.render(provider.getScopes()).asList(String.class)).containsExactly("https://www.googleapis.com/auth/cloud-platform");
    }

    @Test
    void shouldPreferProjectIdOverLegacyProjectProperty() throws Exception {
        var runContext = runContextFactory.of(Map.of());
        var provider = JacksonMapper.ofJson().convertValue(
            Map.of(
                "type", GoogleVertexAI.class.getName(),
                "modelName", "gemini-3.5-flash-lite",
                "location", "us-central1",
                "project", "legacy-project",
                "projectId", "my-project"
            ),
            GoogleVertexAI.class
        );

        assertThat(runContext.render(provider.getProjectId()).as(String.class)).contains("my-project");
    }

    @Test
    void connection_shouldUseServiceAccountAndInferProjectId() throws Exception {
        var runContext = runContextFactory.of(Map.of("serviceAccount", serviceAccountJson()));
        var provider = GoogleVertexAI.builder()
            .type(GoogleVertexAI.class.getName())
            .modelName(Property.ofValue("gemini-3.5-flash-lite"))
            .serviceAccount(Property.ofExpression("{{ serviceAccount }}"))
            .build();

        var connection = provider.connection(runContext);

        assertThat(connection.credentials()).isInstanceOf(ServiceAccountCredentials.class);
        assertThat(((ServiceAccountCredentials) connection.credentials()).getClientEmail()).isEqualTo("kestra@my-project.iam.gserviceaccount.com");
        assertThat(((ServiceAccountCredentials) connection.credentials()).getScopes()).containsExactly("https://www.googleapis.com/auth/cloud-platform");
        assertThat(runContext.render(connection.projectId()).as(String.class)).contains("my-project");
    }

    @Test
    void connection_shouldImpersonateServiceAccount() throws Exception {
        var provider = GoogleVertexAI.builder()
            .type(GoogleVertexAI.class.getName())
            .modelName(Property.ofValue("gemini-3.5-flash-lite"))
            .serviceAccount(Property.ofValue(serviceAccountJson()))
            .impersonatedServiceAccount(Property.ofValue("target@my-project.iam.gserviceaccount.com"))
            .build();

        var runContext = runContextFactory.of(Map.of());
        var connection = provider.connection(runContext);

        assertThat(connection.credentials()).isInstanceOf(ImpersonatedCredentials.class);
        assertThat(((ImpersonatedCredentials) connection.credentials()).getAccount()).isEqualTo("target@my-project.iam.gserviceaccount.com");
        assertThat(runContext.render(connection.projectId()).as(String.class)).contains("my-project");
    }

    @Test
    void imageModel_shouldRejectServiceAccount() throws Exception {
        var provider = GoogleVertexAI.builder()
            .type(GoogleVertexAI.class.getName())
            .modelName(Property.ofValue("gemini-3.1-flash-lite-image"))
            .projectId(Property.ofValue("my-project"))
            .serviceAccount(Property.ofValue(serviceAccountJson()))
            .build();

        assertThatThrownBy(() -> provider.imageModel(runContextFactory.of(Map.of())))
            .isInstanceOf(IllegalArgumentException.class)
            .hasMessageContaining("serviceAccount");
    }

    @Test
    void chatModel_shouldUseGlobalEndpointForGlobalLocation() throws Exception {
        var provider = GoogleVertexAI.builder()
            .type(GoogleVertexAI.class.getName())
            .modelName(Property.ofValue("gemini-3.8-flash"))
            .location(Property.ofValue("global"))
            .serviceAccount(Property.ofValue(serviceAccountJson()))
            .build();

        var chatModel = provider.chatModel(runContextFactory.of(Map.of()), ChatConfiguration.empty());

        assertThat(baseUrl(chatModel)).contains("https://aiplatform.googleapis.com");
    }

    @Test
    void chatModel_shouldUseRegionalEndpointForRegionalLocation() throws Exception {
        var provider = GoogleVertexAI.builder()
            .type(GoogleVertexAI.class.getName())
            .modelName(Property.ofValue("gemini-3.8-flash"))
            .location(Property.ofValue("us-central1"))
            .serviceAccount(Property.ofValue(serviceAccountJson()))
            .build();

        var chatModel = provider.chatModel(runContextFactory.of(Map.of()), ChatConfiguration.empty());

        assertThat(baseUrl(chatModel)).contains("https://us-central1-aiplatform.googleapis.com");
    }

    @Test
    void chatModel_shouldSendBackThoughtSignaturesAndLeaveThinkingToTheModelByDefault() throws Exception {
        var chatModel = vertexChatModel(ChatConfiguration.empty());

        assertThat(chatModel).extracting("sendThinking").isEqualTo(true);
        assertThat(chatModel).extracting("returnThinking").isEqualTo(false);
        assertThat(chatModel).extracting("includeThoughts").isNull();
        assertThat(chatModel).extracting("thinkingBudget").isNull();
    }

    @Test
    void chatModel_shouldMapThinkingConfiguration() throws Exception {
        var chatModel = vertexChatModel(
            ChatConfiguration.builder()
                .thinkingEnabled(Property.ofValue(true))
                .thinkingBudgetTokens(Property.ofValue(1024))
                .returnThinking(Property.ofValue(true))
                .build()
        );

        assertThat(chatModel).extracting("includeThoughts").isEqualTo(true);
        assertThat(chatModel).extracting("thinkingBudget").isEqualTo(1024);
        assertThat(chatModel).extracting("returnThinking").isEqualTo(true);
    }

    @Test
    void chatModel_shouldMapJsonResponseFormat() throws Exception {
        var chatModel = vertexChatModel(
            ChatConfiguration.builder()
                .responseFormat(
                    ChatConfiguration.ResponseFormat.builder()
                        .type(Property.ofValue(ResponseFormatType.JSON))
                        .jsonSchema(Property.ofValue(Map.of("type", "object", "properties", Map.of("city", Map.of("type", "string")))))
                        .build()
                )
                .build()
        );

        assertThat(chatModel.defaultRequestParameters().responseFormat().type()).isEqualTo(ResponseFormatType.JSON);
        assertThat(chatModel.defaultRequestParameters().responseFormat().jsonSchema()).isNotNull();
    }

    private ChatModel vertexChatModel(ChatConfiguration configuration) throws Exception {
        var provider = GoogleVertexAI.builder()
            .type(GoogleVertexAI.class.getName())
            .modelName(Property.ofValue("gemini-3.5-flash-lite"))
            .location(Property.ofValue("global"))
            .serviceAccount(Property.ofValue(serviceAccountJson()))
            .build();

        return provider.chatModel(runContextFactory.of(Map.of()), configuration);
    }

    @Test
    void embeddingModel_shouldUseGlobalEndpointForGlobalLocation() throws Exception {
        var provider = GoogleVertexAI.builder()
            .type(GoogleVertexAI.class.getName())
            .modelName(Property.ofValue("gemini-embedding-001"))
            .location(Property.ofValue("global"))
            .serviceAccount(Property.ofValue(serviceAccountJson()))
            .build();

        var embeddingModel = provider.embeddingModel(runContextFactory.of(Map.of()));

        assertThat(embeddingModel).isInstanceOf(GoogleGenAiEmbeddingModel.class);
        assertThat(sdkField(embeddingModel, "client.apiClient.vertexAI")).isEqualTo(true);
        assertThat(sdkField(embeddingModel, "client.apiClient.project")).isEqualTo(Optional.of("my-project"));
        assertThat(sdkField(embeddingModel, "client.apiClient.location")).isEqualTo(Optional.of("global"));
        assertThat(baseUrl(embeddingModel)).contains("https://aiplatform.googleapis.com");
    }

    @Test
    void embeddingModel_shouldUseRegionalEndpointForRegionalLocation() throws Exception {
        var provider = GoogleVertexAI.builder()
            .type(GoogleVertexAI.class.getName())
            .modelName(Property.ofValue("gemini-embedding-001"))
            .location(Property.ofValue("europe-west1"))
            .serviceAccount(Property.ofValue(serviceAccountJson()))
            .build();

        var embeddingModel = provider.embeddingModel(runContextFactory.of(Map.of()));

        assertThat(baseUrl(embeddingModel)).contains("https://europe-west1-aiplatform.googleapis.com");
    }

    @Test
    void embeddingModel_shouldPreferExplicitEndpointOverGlobalLocation() throws Exception {
        var provider = GoogleVertexAI.builder()
            .type(GoogleVertexAI.class.getName())
            .modelName(Property.ofValue("gemini-embedding-001"))
            .location(Property.ofValue("global"))
            .endpoint(Property.ofValue("europe-west1-aiplatform.googleapis.com:443"))
            .serviceAccount(Property.ofValue(serviceAccountJson()))
            .build();

        var embeddingModel = provider.embeddingModel(runContextFactory.of(Map.of()));

        assertThat(baseUrl(embeddingModel)).contains("https://europe-west1-aiplatform.googleapis.com");
    }

    @Test
    void embeddingModel_shouldLimitBatchSizeForTextEmbeddingModels() throws Exception {
        var textEmbedding = GoogleVertexAI.builder()
            .type(GoogleVertexAI.class.getName())
            .modelName(Property.ofValue("text-embedding-005"))
            .location(Property.ofValue("global"))
            .serviceAccount(Property.ofValue(serviceAccountJson()))
            .build();
        var geminiEmbedding = GoogleVertexAI.builder()
            .type(GoogleVertexAI.class.getName())
            .modelName(Property.ofValue("publishers/google/models/gemini-embedding-001"))
            .location(Property.ofValue("global"))
            .serviceAccount(Property.ofValue(serviceAccountJson()))
            .build();
        var sdkDefault = GoogleGenAiEmbeddingModel.builder().modelName("gemini-embedding-001").apiKey("unused").build();

        assertThat(sdkField(textEmbedding.embeddingModel(runContextFactory.of(Map.of())), "maxSegmentsPerBatch"))
            .isEqualTo(GoogleVertexAI.TEXT_EMBEDDING_MAX_SEGMENTS_PER_BATCH);
        assertThat(sdkField(geminiEmbedding.embeddingModel(runContextFactory.of(Map.of())), "maxSegmentsPerBatch"))
            .isEqualTo(sdkField(sdkDefault, "maxSegmentsPerBatch"));
    }

    @Test
    @EnabledIfEnvironmentVariable(named = VertexAITestEnv.CREDENTIALS_ENV, matches = ".+")
    void embeddingModel_shouldEmbedWithGeminiEmbeddingOnGlobalLocation() throws Exception {
        assertEmbedsOnGlobalLocation("gemini-embedding-001");
    }

    @Test
    @EnabledIfEnvironmentVariable(named = VertexAITestEnv.CREDENTIALS_ENV, matches = ".+")
    void embeddingModel_shouldEmbedWithTextEmbeddingOnGlobalLocation() throws Exception {
        assertEmbedsOnGlobalLocation("text-embedding-005");
    }

    // `countTokens` isn't served on `global` for embedding models: a batch of several texts must still embed there
    private void assertEmbedsOnGlobalLocation(String modelName) throws Exception {
        var provider = GoogleVertexAI.builder()
            .type(GoogleVertexAI.class.getName())
            .modelName(Property.ofValue(modelName))
            .location(Property.ofValue("global"))
            .projectId(Property.ofValue(VertexAITestEnv.PROJECT))
            .build();
        var segments = IntStream.range(0, 12).mapToObj(i -> TextSegment.from("Kestra orchestrates workflow number " + i)).toList();

        var embeddingModel = provider.embeddingModel(runContextFactory.of(Map.of()));

        try {
            assertThat(embeddingModel.dimension()).isPositive();
            assertThat(embeddingModel.embedAll(segments).content())
                .hasSize(segments.size())
                .allSatisfy(embedding -> assertThat(embedding.vector()).hasSize(embeddingModel.dimension()));
        } catch (RateLimitException e) {
            abort("Skipped: Vertex AI rate limited (429)");
        }
    }

    @Test
    void apiEndpoint_shouldConvertHostAndPortToBaseUrl() {
        assertThat(GoogleVertexAI.apiEndpoint(null)).isNull();
        assertThat(GoogleVertexAI.apiEndpoint(" ")).isNull();
        assertThat(GoogleVertexAI.apiEndpoint("europe-west1-aiplatform.googleapis.com:443")).isEqualTo("https://europe-west1-aiplatform.googleapis.com");
        assertThat(GoogleVertexAI.apiEndpoint("europe-west1-aiplatform.googleapis.com")).isEqualTo("https://europe-west1-aiplatform.googleapis.com");
        assertThat(GoogleVertexAI.apiEndpoint("localhost:8080")).isEqualTo("https://localhost:8080");
        assertThat(GoogleVertexAI.apiEndpoint("https://europe-west1-aiplatform.googleapis.com")).isEqualTo("https://europe-west1-aiplatform.googleapis.com");
        assertThatThrownBy(() -> GoogleVertexAI.apiEndpoint("http://localhost:8080"))
            .isInstanceOf(IllegalArgumentException.class)
            .hasMessageContaining("https");
    }

    @Test
    void imageModel_shouldRejectImagenModels() {
        for (var modelName : List.of("imagen-4.0-generate-001", "publishers/google/models/imagen-3.0-generate-002")) {
            var provider = GoogleVertexAI.builder()
                .type(GoogleVertexAI.class.getName())
                .modelName(Property.ofValue(modelName))
                .location(Property.ofValue("us-central1"))
                .build();

            assertThatThrownBy(() -> provider.imageModel(runContextFactory.of(Map.of())))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessage("Google shut down the Imagen models on 30 June 2026. Use a Gemini image model such as `gemini-3.1-flash-lite-image` with `location: global`.");
        }
    }

    @Test
    void imageModel_shouldUseRegionalEndpointForRegionalLocation() throws Exception {
        // The only Gemini image model still served in a single region
        var imageModel = imageModel("gemini-2.5-flash-image", "europe-west1", null);

        assertThat(imageModel).isInstanceOf(GoogleGenAiImageModel.class);
        assertThat(sdkField(imageModel, "client.apiClient.vertexAI")).isEqualTo(true);
        assertThat(sdkField(imageModel, "client.apiClient.project")).isEqualTo(Optional.of("my-project"));
        assertThat(baseUrl(imageModel)).contains("https://europe-west1-aiplatform.googleapis.com");
    }

    @Test
    void imageModel_shouldUseGlobalEndpointForGlobalLocation() throws Exception {
        assertThat(baseUrl(imageModel("gemini-3.1-flash-lite-image", "global", null))).contains("https://aiplatform.googleapis.com");
    }

    @Test
    void imageModel_shouldPreferExplicitEndpointOverGlobalLocation() throws Exception {
        var imageModel = imageModel("gemini-3.1-flash-lite-image", "global", "europe-west1-aiplatform.googleapis.com:443");

        assertThat(baseUrl(imageModel)).contains("https://europe-west1-aiplatform.googleapis.com");
    }

    private ImageModel imageModel(String modelName, String location, String endpoint) throws Exception {
        var provider = withFakeCredentials(
            GoogleVertexAI.builder()
                .type(GoogleVertexAI.class.getName())
                .modelName(Property.ofValue(modelName))
                .location(Property.ofValue(location))
                .endpoint(endpoint == null ? null : Property.ofValue(endpoint))
                .build()
        );

        return provider.imageModel(runContextFactory.of(Map.of()));
    }

    @Test
    @EnabledIfEnvironmentVariable(named = VertexAITestEnv.CREDENTIALS_ENV, matches = ".+")
    void chatModel_shouldCallVertexAIWithServiceAccount() throws Exception {
        var provider = serviceAccountProvider(VertexAITestEnv.CHAT_MODEL, VertexAITestEnv.LOCATION);

        var chatModel = provider.chatModel(runContextFactory.of(Map.of()), ChatConfiguration.empty());

        try {
            assertThat(chatModel.chat("Reply with the single word: pong")).containsIgnoringCase("pong");
        } catch (RateLimitException e) {
            abort("Skipped: Vertex AI rate limited (429)");
        }
    }

    @Test
    @EnabledIfEnvironmentVariable(named = VertexAITestEnv.CREDENTIALS_ENV, matches = ".+")
    void embeddingModel_shouldCallVertexAIWithServiceAccount() throws Exception {
        var provider = serviceAccountProvider(VertexAITestEnv.EMBEDDING_MODEL, VertexAITestEnv.LOCATION);

        var embeddingModel = provider.embeddingModel(runContextFactory.of(Map.of()));

        try {
            assertThat(embeddingModel.embed("pong").content().vector()).isNotEmpty();
        } catch (RateLimitException e) {
            abort("Skipped: Vertex AI rate limited (429)");
        }
    }

    // Live calls through the `serviceAccount` property rather than ADC, reusing the ADC key file when it is a service account key
    // (on CI, the GCP_SERVICE_ACCOUNT secret). Locally, ADC is usually user credentials, which the property doesn't accept.
    private static GoogleVertexAI serviceAccountProvider(String modelName, String location) throws Exception {
        var credentials = Files.readString(Path.of(System.getenv(VertexAITestEnv.CREDENTIALS_ENV)));
        assumeTrue(
            "service_account".equals(JacksonMapper.ofJson().readTree(credentials).path("type").asText()),
            "Application Default Credentials are not a service account key"
        );

        return GoogleVertexAI.builder()
            .type(GoogleVertexAI.class.getName())
            .modelName(Property.ofValue(modelName))
            .projectId(Property.ofValue(VertexAITestEnv.PROJECT))
            .location(Property.ofValue(location))
            .serviceAccount(Property.ofValue(credentials))
            .build();
    }

    // Image models only accept Application Default Credentials, which a test cannot provide
    static GoogleVertexAI withFakeCredentials(GoogleVertexAI provider) throws Exception {
        var credentials = GoogleCredentials.create(new AccessToken("test-token", Date.from(Instant.now().plus(Duration.ofHours(1)))));
        var spied = spy(provider);
        doReturn(new CredentialService.GcpConnection(credentials, Property.ofValue("my-project"))).when(spied).connection(any());

        return spied;
    }

    private static Optional<String> baseUrl(Object model) {
        return ((HttpOptions) sdkField(model, "client.apiClient.httpOptions")).baseUrl().map(url -> url.replaceAll("/+$", ""));
    }

    // The only place reading google-genai internals: an SDK bump that renames them only needs fixing here.
    private static Object sdkField(Object model, String path) {
        return PropertyOrFieldSupport.EXTRACTION.getValueOf(path, model);
    }

    private static String serviceAccountJson() throws Exception {
        var keyPairGenerator = KeyPairGenerator.getInstance("RSA");
        keyPairGenerator.initialize(2048);
        var privateKey = "-----BEGIN PRIVATE KEY-----\n"
            + Base64.getMimeEncoder().encodeToString(keyPairGenerator.generateKeyPair().getPrivate().getEncoded())
            + "\n-----END PRIVATE KEY-----\n";

        return new ObjectMapper().writeValueAsString(
            Map.of(
                "type", "service_account",
                "project_id", "my-project",
                "private_key_id", "key-id",
                "private_key", privateKey,
                "client_email", "kestra@my-project.iam.gserviceaccount.com",
                "client_id", "123456789",
                "token_uri", "https://oauth2.googleapis.com/token"
            )
        );
    }
}
