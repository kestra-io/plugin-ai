package io.kestra.plugin.ai.completion;

import java.net.URI;
import java.util.Base64;
import java.util.Map;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.ResourceLock;

import com.github.tomakehurst.wiremock.WireMockServer;
import com.github.tomakehurst.wiremock.client.WireMock;

import io.kestra.core.junit.annotations.KestraTest;
import io.kestra.core.models.property.Property;
import io.kestra.core.runners.RunContext;
import io.kestra.core.runners.RunContextFactory;
import io.kestra.plugin.ai.provider.OpenAI;

import jakarta.inject.Inject;

import static com.github.tomakehurst.wiremock.client.WireMock.*;
import static com.github.tomakehurst.wiremock.core.WireMockConfiguration.options;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.endsWith;
import static org.hamcrest.Matchers.is;

@ResourceLock("kestra-h2-flyway")
@KestraTest
public class ImageGenerationTest {

    private static final String TINY_PNG =
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNgYPj/HwADAgH/5ncLrgAAAABJRU5ErkJggg==";

    @Inject
    private RunContextFactory runContextFactory;

    private WireMockServer wireMockServer;

    @BeforeEach
    void setUp() {
        // Start WireMock server
        wireMockServer = new WireMockServer(options().dynamicPort());
        wireMockServer.start();
        WireMock.configureFor("localhost", wireMockServer.port());
    }

    @AfterEach
    void tearDown() {
        wireMockServer.stop();
    }

    @Test
    void run() throws Exception {
        // Stub the OpenAI API response
        stubFor(
            post(urlEqualTo("/v1/images/generations"))
                .willReturn(
                    aResponse()
                        .withStatus(200)
                        .withHeader("Content-Type", "application/json")
                        .withBody("{\"data\": [{\"url\": \"https://mock-image-url.com/image.png\"}]}")
                )
        );

        var runContext = runContext();
        var task = task();
        // WHEN
        var runOutput = task.run(runContext);

        // THEN
        assertThat(runOutput.getImageUrl(), is("https://mock-image-url.com/image.png"));
        assertThat(runOutput.getModelName(), is("dall-e-3"));

        // Verify WireMock interaction
        verify(
            postRequestedFor(urlEqualTo("/v1/images/generations"))
                .withRequestBody(matchingJsonPath("$.prompt", equalTo("Donald Duck in New York, cartoon style")))
                .withHeader("Authorization", matching("Bearer demo"))
        );
    }

    @Test
    void storesBase64Image() throws Exception {
        stubImage("""
            {"data": [{"b64_json": "%s"}]}
            """.formatted(TINY_PNG));

        var runContext = runContext();
        var output = task().run(runContext);

        var imageUri = URI.create(output.getImageUrl());
        assertThat(imageUri.getScheme(), is("kestra"));
        assertThat(output.getImageUrl(), endsWith("generated-image.png"));
        try (var image = runContext.storage().getFile(imageUri)) {
            assertThat(image.readAllBytes(), is(Base64.getDecoder().decode(TINY_PNG)));
        }
    }

    @Test
    void storesBase64ImageUsingOutputFormat() throws Exception {
        stubImage("""
            {"output_format": "webp", "data": [{"b64_json": "%s"}]}
            """.formatted(TINY_PNG));

        var output = task().run(runContext());

        assertThat(output.getImageUrl(), endsWith("generated-image.webp"));
    }

    @Test
    void rejectsMalformedBase64() {
        stubImage("""
            {"data": [{"b64_json": "%%%"}]}
            """);

        assertThatThrownBy(() -> task().run(runContext()))
            .isInstanceOf(IllegalStateException.class)
            .hasMessageContaining("invalid Base64 image data");
    }

    @Test
    void failsWhenProviderReturnsNoImage() {
        stubImage("""
            {"data": [{}]}
            """);

        assertThatThrownBy(() -> task().run(runContext()))
            .isInstanceOf(IllegalStateException.class)
            .hasMessageContaining("no image URL or data");
    }

    @Test
    void failsWhenProviderReturnsEmptyImageList() {
        stubImage("""
            {"data": []}
            """);

        assertThatThrownBy(() -> task().run(runContext()))
            .isInstanceOf(IllegalStateException.class)
            .hasMessageContaining("no image URL or data");
    }

    private void stubImage(String body) {
        stubFor(
            post(urlEqualTo("/v1/images/generations"))
                .willReturn(okJson(body))
        );
    }

    private RunContext runContext() {
        return runContextFactory.of(
            Map.of(
                "prompt", "Donald Duck in New York, cartoon style",
                "apiKey", "demo",
                "modelName", "dall-e-3",
                "endpoint", "http://localhost:" + wireMockServer.port() + "/v1"
            )
        );
    }

    private ImageGeneration task() {
        return ImageGeneration.builder()
            .prompt(Property.ofExpression("{{ prompt }}"))
            .provider(
                OpenAI.builder()
                    .type(OpenAI.class.getName())
                    .apiKey(Property.ofExpression("{{ apiKey }}"))
                    .modelName(Property.ofExpression("{{ modelName }}"))
                    .baseUrl(Property.ofExpression("{{ endpoint }}"))
                    .build()
            )
            .build();
    }

}
