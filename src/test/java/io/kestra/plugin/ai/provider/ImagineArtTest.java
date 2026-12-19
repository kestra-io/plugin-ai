package io.kestra.plugin.ai.provider;

import java.util.Map;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.RegisterExtension;
import org.junit.jupiter.api.parallel.ResourceLock;

import com.github.tomakehurst.wiremock.junit5.WireMockExtension;

import io.kestra.core.context.TestRunContextFactory;
import io.kestra.core.junit.annotations.KestraTest;
import io.kestra.core.models.property.Property;
import io.kestra.plugin.ai.completion.ImageGeneration;
import io.kestra.plugin.ai.domain.ChatConfiguration;

import jakarta.inject.Inject;

import static com.github.tomakehurst.wiremock.client.WireMock.*;
import static com.github.tomakehurst.wiremock.core.WireMockConfiguration.wireMockConfig;
import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

@ResourceLock("kestra-h2-flyway")
@KestraTest
class ImagineArtTest {

    @Inject
    private TestRunContextFactory runContextFactory;

    @RegisterExtension
    static WireMockExtension wireMock = WireMockExtension.newInstance()
        .options(wireMockConfig().dynamicPort())
        .build();

    @Test
    void imageGeneration_shouldSubmitPollAndReturnImageUrl() throws Exception {
        wireMock.stubFor(
            post(urlEqualTo("/v1/image/generate"))
                .willReturn(
                    aResponse().withStatus(202).withHeader("Content-Type", "application/json")
                        .withBody("{\"status\":\"success\",\"data\":{\"id\":\"gen-1\",\"status\":\"pending\"}}")
                )
        );
        wireMock.stubFor(
            get(urlEqualTo("/v1/generations/gen-1/status"))
                .willReturn(
                    okJson(
                        "{\"status\":\"success\",\"data\":{\"id\":\"gen-1\",\"status\":\"completed\","
                            + "\"outputs\":[{\"url\":\"https://example.com/generated.png\"}]}}"
                    )
                )
        );

        var task = ImageGeneration.builder()
            .prompt(Property.ofValue("a red panda"))
            .provider(imagineArt().aspectRatio(Property.ofValue("16:9")).build())
            .build();

        var output = task.run(runContextFactory.of(Map.of()));

        assertThat(output.getImageUrl()).isEqualTo("https://example.com/generated.png");
        assertThat(output.getModelName()).isEqualTo("imagineart-2.0");
        wireMock.verify(
            postRequestedFor(urlEqualTo("/v1/image/generate"))
                .withHeader("Authorization", equalTo("Bearer test-key"))
                .withRequestBody(matchingJsonPath("$.model", equalTo("imagineart-2.0")))
                .withRequestBody(matchingJsonPath("$.prompt", equalTo("a red panda")))
                .withRequestBody(matchingJsonPath("$.aspect_ratio", equalTo("16:9")))
        );
        wireMock.verify(getRequestedFor(urlEqualTo("/v1/generations/gen-1/status")));
    }

    @Test
    void imageGeneration_shouldFailWhenGenerationFails() {
        wireMock.stubFor(
            post(urlEqualTo("/v1/image/generate"))
                .willReturn(
                    aResponse().withStatus(202).withHeader("Content-Type", "application/json")
                        .withBody("{\"id\":\"gen-2\",\"status\":\"pending\"}")
                )
        );
        wireMock.stubFor(
            get(urlEqualTo("/v1/generations/gen-2/status"))
                .willReturn(okJson("{\"id\":\"gen-2\",\"status\":\"failed\",\"error\":\"prompt rejected\"}"))
        );

        var task = ImageGeneration.builder()
            .prompt(Property.ofValue("a red panda"))
            .provider(imagineArt().build())
            .build();

        assertThatThrownBy(() -> task.run(runContextFactory.of(Map.of())))
            .isInstanceOf(IllegalStateException.class)
            .hasMessageContaining("gen-2")
            .hasMessageContaining("failed");
    }

    @Test
    void chatAndEmbeddingModels_shouldBeRejected() {
        var provider = imagineArt().build();
        var runContext = runContextFactory.of(Map.of());

        assertThatThrownBy(() -> provider.chatModel(runContext, ChatConfiguration.builder().build()))
            .isInstanceOf(IllegalArgumentException.class)
            .hasMessageContaining("does not support chat");
        assertThatThrownBy(() -> provider.embeddingModel(runContext))
            .isInstanceOf(IllegalArgumentException.class)
            .hasMessageContaining("does not support embeddings");
    }

    private ImagineArt.ImagineArtBuilder<?, ?> imagineArt() {
        return ImagineArt.builder()
            .type(ImagineArt.class.getName())
            .apiKey(Property.ofValue("test-key"))
            .modelName(Property.ofValue("imagineart-2.0"))
            .baseUrl(Property.ofValue("http://localhost:" + wireMock.getPort() + "/v1"));
    }
}
