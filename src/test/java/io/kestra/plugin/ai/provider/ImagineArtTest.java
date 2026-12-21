package io.kestra.plugin.ai.provider;

import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.net.Proxy;
import java.net.ServerSocket;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Map;
import java.util.concurrent.Executors;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.RegisterExtension;
import org.junit.jupiter.api.parallel.ResourceLock;

import com.github.tomakehurst.wiremock.junit5.WireMockExtension;
import com.github.tomakehurst.wiremock.stubbing.Scenario;

import io.kestra.core.context.TestRunContextFactory;
import io.kestra.core.http.client.configurations.ProxyConfiguration;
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
    void imageGeneration_shouldSubmitPollThroughPendingAndReturnImageUrl() throws Exception {
        wireMock.stubFor(
            post(urlEqualTo("/v1/image/generate"))
                .willReturn(
                    aResponse().withStatus(202).withHeader("Content-Type", "application/json")
                        .withBody("{\"status\":\"success\",\"data\":{\"id\":\"gen-1\",\"status\":\"pending\"}}")
                )
        );
        // The envelope status is "success" while the generation is still pending:
        // only data.status may decide completion.
        wireMock.stubFor(
            get(urlEqualTo("/v1/generations/gen-1/status"))
                .inScenario("gen-1")
                .whenScenarioStateIs(Scenario.STARTED)
                .willSetStateTo("completed")
                .willReturn(
                    okJson("{\"status\":\"success\",\"data\":{\"id\":\"gen-1\",\"status\":\"pending\"}}")
                )
        );
        wireMock.stubFor(
            get(urlEqualTo("/v1/generations/gen-1/status"))
                .inScenario("gen-1")
                .whenScenarioStateIs("completed")
                .willReturn(
                    okJson(
                        "{\"status\":\"success\",\"data\":{\"id\":\"gen-1\",\"status\":\"completed\","
                            + "\"images\":[{\"url\":\"https://example.com/generated.png\"}]}}"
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
                .withRequestBody(matchingJsonPath("$.input.prompt", equalTo("a red panda")))
                .withRequestBody(matchingJsonPath("$.input.aspect_ratio", equalTo("16:9")))
        );
        wireMock.verify(2, getRequestedFor(urlEqualTo("/v1/generations/gen-1/status")));
    }

    @Test
    void imageGeneration_shouldFailWhenGenerationFails() {
        wireMock.stubFor(
            post(urlEqualTo("/v1/image/generate"))
                .willReturn(
                    aResponse().withStatus(202).withHeader("Content-Type", "application/json")
                        .withBody("{\"status\":\"success\",\"data\":{\"id\":\"gen-2\",\"status\":\"pending\"}}")
                )
        );
        wireMock.stubFor(
            get(urlEqualTo("/v1/generations/gen-2/status"))
                .willReturn(
                    okJson(
                        "{\"status\":\"success\",\"data\":{\"id\":\"gen-2\",\"status\":\"failed\","
                            + "\"error\":\"prompt rejected\"}}"
                    )
                )
        );

        var task = ImageGeneration.builder()
            .prompt(Property.ofValue("a red panda"))
            .provider(imagineArt().build())
            .build();

        assertThatThrownBy(() -> task.run(runContextFactory.of(Map.of())))
            .isInstanceOf(IllegalStateException.class)
            .hasMessageContaining("gen-2")
            .hasMessageContaining("failed")
            .hasMessageContaining("prompt rejected");
    }

    @Test
    void imageGeneration_shouldRouteRequestsThroughTheProxy() throws Exception {
        var requestLines = new ArrayList<String>();
        try (var proxy = new ServerSocket(0)) {
            var executor = Executors.newSingleThreadExecutor();
            var served = executor.submit(() -> {
                // One connection for the submit, one for the status poll.
                for (var i = 0; i < 2; i++) {
                    try (var socket = proxy.accept()) {
                        var reader = new BufferedReader(
                            new InputStreamReader(socket.getInputStream(), StandardCharsets.UTF_8)
                        );
                        requestLines.add(reader.readLine());
                        var contentLength = 0;
                        String line;
                        while ((line = reader.readLine()) != null && !line.isEmpty()) {
                            if (line.toLowerCase().startsWith("content-length:")) {
                                contentLength = Integer.parseInt(line.substring(15).trim());
                            }
                        }
                        for (var read = 0; read < contentLength; read++) {
                            reader.read();
                        }
                        var body = i == 0
                            ? "{\"status\":\"success\",\"data\":{\"id\":\"gen-3\",\"status\":\"pending\"}}"
                            : "{\"status\":\"success\",\"data\":{\"id\":\"gen-3\",\"status\":\"completed\","
                                + "\"images\":[{\"url\":\"https://example.com/proxied.png\"}]}}";
                        OutputStream out = socket.getOutputStream();
                        out.write(
                            ("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
                                + body.getBytes(StandardCharsets.UTF_8).length
                                + "\r\nConnection: close\r\n\r\n" + body).getBytes(StandardCharsets.UTF_8)
                        );
                        out.flush();
                    }
                }
                return null;
            });

            var task = ImageGeneration.builder()
                .prompt(Property.ofValue("a red panda"))
                .provider(
                    imagineArt()
                        .proxy(
                            ProxyConfiguration.builder()
                                .type(Property.ofValue(Proxy.Type.HTTP))
                                .address(Property.ofValue("127.0.0.1"))
                                .port(Property.ofValue(proxy.getLocalPort()))
                                .build()
                        )
                        .build()
                )
                .build();

            var output = task.run(runContextFactory.of(Map.of()));
            served.get();
            executor.shutdown();

            assertThat(output.getImageUrl()).isEqualTo("https://example.com/proxied.png");
            // Proxied HTTP requests use the absolute URI in the request line.
            assertThat(requestLines).hasSize(2);
            assertThat(requestLines.get(0)).startsWith("POST http://localhost:");
            assertThat(requestLines.get(1)).startsWith("GET http://localhost:");
        }
    }

    @Test
    void imageModel_shouldRejectClientAndCaPem() {
        var runContext = runContextFactory.of(Map.of());

        assertThatThrownBy(
            () -> imagineArt().clientPem(Property.ofValue("pem")).build().imageModel(runContext)
        )
            .isInstanceOf(IllegalArgumentException.class)
            .hasMessageContaining("does not support `clientPem`/`caPem`");
        assertThatThrownBy(
            () -> imagineArt().caPem(Property.ofValue("pem")).build().imageModel(runContext)
        )
            .isInstanceOf(IllegalArgumentException.class)
            .hasMessageContaining("does not support `clientPem`/`caPem`");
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
