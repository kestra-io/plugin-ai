package io.kestra.plugin.ai;

import java.util.Optional;

import io.kestra.core.models.property.Property;
import io.kestra.plugin.ai.provider.GoogleVertexAI;

/**
 * Live Vertex AI tests run whenever Application Default Credentials are available ({@value #CREDENTIALS_ENV}).
 * On CI, the shared plugins workflow sets them through Workload Identity Federation, as the account named by the
 * {@code GCP_UNIT_TEST_SERVICE_ACCOUNT} repository variable, which may only call models in the {@code kestra-unit-test}
 * project. Fork pull requests cannot federate, so the tests are skipped there.
 * Locally, export {@value #CREDENTIALS_ENV} and override {@code VERTEX_AI_PROJECT} / {@code VERTEX_AI_LOCATION} if needed.
 */
public final class VertexAITestEnv {
    public static final String CREDENTIALS_ENV = "GOOGLE_APPLICATION_CREDENTIALS";
    public static final String PROJECT = Optional.ofNullable(System.getenv("VERTEX_AI_PROJECT")).orElse("kestra-unit-test");
    public static final String LOCATION = Optional.ofNullable(System.getenv("VERTEX_AI_LOCATION")).orElse("global");
    public static final String CHAT_MODEL = "gemini-3.5-flash-lite";
    public static final String EMBEDDING_MODEL = "gemini-embedding-001";

    private VertexAITestEnv() {
    }

    public static GoogleVertexAI provider(String modelName) {
        return GoogleVertexAI.builder()
            .type(GoogleVertexAI.class.getName())
            .modelName(Property.ofValue(modelName))
            .projectId(Property.ofValue(PROJECT))
            .location(Property.ofValue(LOCATION))
            .build();
    }

    public static GoogleVertexAI embeddingProvider() {
        return provider(EMBEDDING_MODEL);
    }
}
