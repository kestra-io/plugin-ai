package io.kestra.plugin.ai.completion;

import java.io.InputStream;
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
import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.is;

@ResourceLock("kestra-h2-flyway")
@KestraTest
public class ImageGenerationTest {

    @Inject
    private RunContextFactory runContextFactory;

    private WireMockServer wireMockServer;

    @BeforeEach
    void setUp() {
        // Start WireMock server
        wireMockServer = new WireMockServer();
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

        RunContext runContext = runContext();
        ImageGeneration task = task();
        // WHEN
        ImageGeneration.Output runOutput = task.run(runContext);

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
        String png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNgYPj/HwADAgH/5ncLrgAAAABJRU5ErkJggg==";
        stubFor(
            post(urlEqualTo("/v1/images/generations"))
                .willReturn(okJson("""
                    {"data": [{"b64_json": "%s"}]}
                    """.formatted(png)))
        );

        RunContext runContext = runContext();
        ImageGeneration.Output output = task().run(runContext);

        URI imageUri = URI.create(output.getImageUrl());
        assertThat(imageUri.getScheme(), is("kestra"));
        try (InputStream image = runContext.storage().getFile(imageUri)) {
            assertThat(image.readAllBytes(), is(Base64.getDecoder().decode(png)));
        }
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
