package io.kestra.plugin.ai.provider;

import java.net.URI;
import java.util.Base64;
import java.util.Map;
import java.util.Optional;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.RegisterExtension;
import org.junit.jupiter.api.parallel.Isolated;

import com.github.tomakehurst.wiremock.junit5.WireMockExtension;
import com.google.genai.Client;

import io.kestra.core.context.TestRunContextFactory;
import io.kestra.core.junit.annotations.KestraTest;
import io.kestra.core.models.property.Property;
import io.kestra.core.runners.RunContext;
import io.kestra.plugin.ai.completion.ImageGeneration;

import jakarta.inject.Inject;

import static com.github.tomakehurst.wiremock.client.WireMock.equalTo;
import static com.github.tomakehurst.wiremock.client.WireMock.okJson;
import static com.github.tomakehurst.wiremock.client.WireMock.post;
import static com.github.tomakehurst.wiremock.client.WireMock.postRequestedFor;
import static com.github.tomakehurst.wiremock.client.WireMock.urlPathMatching;
import static com.github.tomakehurst.wiremock.core.WireMockConfiguration.wireMockConfig;
import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

// Isolated: the SDK's default base URL, the only way to reach a plain http server, is shared by the whole JVM
@Isolated
@KestraTest
class GoogleVertexAIImageGenerationTest {
    private static final String TINY_PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNgYPj/HwADAgH/5ncLrgAAAABJRU5ErkJggg==";
    private static final String GENERATE_PATH = ".*/publishers/google/models/gemini-3\\.1-flash-lite-image:generateContent";

    @RegisterExtension
    static WireMockExtension wireMock = WireMockExtension.newInstance().options(wireMockConfig().dynamicPort()).build();

    @Inject
    private TestRunContextFactory runContextFactory;

    @BeforeEach
    void setUp() {
        Client.setDefaultBaseUrls(Optional.empty(), Optional.of(wireMock.baseUrl()));
    }

    @AfterEach
    void tearDown() {
        Client.setDefaultBaseUrls(Optional.empty(), Optional.empty());
    }

    @Test
    void shouldStoreTheInlineImage() throws Exception {
        stubGenerate("""
            {"candidates": [{"content": {"role": "model", "parts": [{"inlineData": {"mimeType": "image/png", "data": "%s"}}]}, "finishReason": "STOP"}]}
            """.formatted(TINY_PNG));
        var runContext = runContextFactory.of(Map.of());

        var output = run(runContext);

        assertThat(output.getImageUrl()).startsWith("kestra://").endsWith("generated-image.png");
        assertThat(output.getModelName()).isEqualTo("gemini-3.1-flash-lite-image");
        try (var image = runContext.storage().getFile(URI.create(output.getImageUrl()))) {
            assertThat(image.readAllBytes()).isEqualTo(Base64.getDecoder().decode(TINY_PNG));
        }
        wireMock.verify(postRequestedFor(urlPathMatching(GENERATE_PATH)).withHeader("Authorization", equalTo("Bearer test-token")));
    }

    @Test
    void shouldFailOnTextOnlyAnswer() {
        stubGenerate("""
            {"candidates": [{"content": {"role": "model", "parts": [{"text": "I cannot draw that"}]}, "finishReason": "STOP"}]}
            """);

        assertNoImage("No image data found in response");
    }

    @Test
    void shouldFailWhenThePromptIsBlocked() {
        stubGenerate("""
            {"promptFeedback": {"blockReason": "SAFETY"}}
            """);

        assertNoImage("No image generated in response");
    }

    @Test
    void shouldFailWhenTheImageIsBlocked() {
        stubGenerate("""
            {"candidates": [{"finishReason": "IMAGE_SAFETY"}]}
            """);

        assertNoImage("IMAGE_SAFETY");
    }

    private void assertNoImage(String reason) {
        assertThatThrownBy(() -> run(runContextFactory.of(Map.of())))
            .isInstanceOf(IllegalStateException.class)
            .hasMessageContaining("no image URL or data")
            .hasMessageContaining(reason);
    }

    private static void stubGenerate(String body) {
        wireMock.stubFor(post(urlPathMatching(GENERATE_PATH)).willReturn(okJson(body)));
    }

    private static ImageGeneration.Output run(RunContext runContext) throws Exception {
        var provider = GoogleVertexAITest.withFakeCredentials(
            GoogleVertexAI.builder()
                .type(GoogleVertexAI.class.getName())
                .modelName(Property.ofValue("gemini-3.1-flash-lite-image"))
                .location(Property.ofValue("global"))
                .build()
        );

        return ImageGeneration.builder()
            .prompt(Property.ofValue("A lighthouse at sunset"))
            .provider(provider)
            .build()
            .run(runContext);
    }
}
