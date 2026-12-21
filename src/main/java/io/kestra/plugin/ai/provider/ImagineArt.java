package io.kestra.plugin.ai.provider;

import java.net.URI;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import com.fasterxml.jackson.annotation.JsonIgnoreProperties;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.annotation.JsonDeserialize;

import io.kestra.core.exceptions.IllegalVariableEvaluationException;
import io.kestra.core.http.HttpRequest;
import io.kestra.core.http.client.HttpClient;
import io.kestra.core.http.client.HttpClientResponseException;
import io.kestra.core.http.client.configurations.HttpConfiguration;
import io.kestra.core.http.client.configurations.ProxyConfiguration;
import io.kestra.core.http.client.configurations.TimeoutConfiguration;
import io.kestra.core.models.annotations.Example;
import io.kestra.core.models.annotations.Plugin;
import io.kestra.core.models.annotations.PluginProperty;
import io.kestra.core.models.property.Property;
import io.kestra.core.runners.RunContext;
import io.kestra.core.serializers.JacksonMapper;
import io.kestra.plugin.ai.domain.ChatConfiguration;
import io.kestra.plugin.ai.domain.ModelProvider;

import dev.langchain4j.data.image.Image;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.image.ImageModel;
import dev.langchain4j.model.output.Response;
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
@JsonDeserialize
@Schema(
    title = "Use ImagineArt image models",
    description = """
        Connects to the ImagineArt API for image generation, for use with the ImageGeneration task.
        `modelName` defaults to `imagineart-2.0`. Generation is asynchronous: the provider submits
        the prompt, then polls the generation status every 3 seconds and fails the task after
        10 minutes. Chat and embeddings are not supported. The returned image URL is signed and
        temporary, so download it in a downstream task if you need to keep it.
        """
)
@Plugin(
    examples = {
        @Example(
            title = "Generate an image with ImagineArt",
            full = true,
            code = """
                id: image_generation
                namespace: company.ai

                tasks:
                  - id: image_generation
                    type: io.kestra.plugin.ai.completion.ImageGeneration
                    prompt: A watercolor painting of a lighthouse at sunset
                    provider:
                      type: io.kestra.plugin.ai.provider.ImagineArt
                      apiKey: "{{ secret('IMAGINE_API_KEY') }}"
                      modelName: imagineart-2.0
                      aspectRatio: "16:9"
                """
        )
    }
)
public class ImagineArt extends ModelProvider {
    private static final String BASE_URL = "https://api.imagine.art/v1";
    private static final String DEFAULT_MODEL = "imagineart-2.0";

    @Schema(
        title = "API Key",
        description = """
            ImagineArt API key used to authenticate requests. Store it as a Kestra secret rather
            than inline. No default: this property is required.
            """,
        example = "{{ secret('IMAGINE_API_KEY') }}"
    )
    @NotNull
    @PluginProperty(secret = true, group = "connection")
    private Property<String> apiKey;

    @Schema(
        title = "API base URL",
        description = """
            Base URL of the ImagineArt API. Defaults to `https://api.imagine.art/v1`.
            """,
        example = "https://api.imagine.art/v1"
    )
    @NotNull
    @Builder.Default
    @PluginProperty(group = "connection")
    private Property<String> baseUrl = Property.ofValue(BASE_URL);

    @Schema(
        title = "Aspect ratio",
        description = """
            Aspect ratio passed to the model, for example `1:1` or `16:9`. Supported values depend on
            the model. Not set by default, in which case the model picks its own default.
            """,
        example = "16:9"
    )
    @PluginProperty(group = "main")
    private Property<String> aspectRatio;

    @Override
    protected boolean isModelNameRequired() {
        return false;
    }

    @Override
    public ChatModel chatModel(RunContext runContext, ChatConfiguration configuration) {
        throw new IllegalArgumentException(
            "ImagineArt provider does not support chat. Use it with the ImageGeneration task, and another provider (for example OpenAI or GoogleGemini) for chat."
        );
    }

    @Override
    public EmbeddingModel embeddingModel(RunContext runContext) {
        throw new IllegalArgumentException(
            "ImagineArt provider does not support embeddings. Use another provider (for example OpenAI or GoogleGemini) as the embedding provider."
        );
    }

    @Override
    public ImageModel imageModel(RunContext runContext) throws IllegalVariableEvaluationException {
        if (getClientPem() != null || getCaPem() != null) {
            throw new IllegalArgumentException(
                "ImagineArt provider does not support `clientPem`/`caPem`; remove them instead of expecting a custom CA or mTLS connection."
            );
        }
        return new ImagineArtImageModel(
            runContext,
            getProxy(),
            runContext.render(this.apiKey).as(String.class)
                .orElseThrow(() -> new IllegalArgumentException("`apiKey` is required for the ImagineArt provider")),
            stripTrailingSlash(runContext.render(this.baseUrl).as(String.class).orElse(BASE_URL)),
            runContext.render(this.getModelName()).as(String.class).orElse(DEFAULT_MODEL),
            runContext.render(this.aspectRatio).as(String.class).orElse(null)
        );
    }

    private static String stripTrailingSlash(String url) {
        return url.endsWith("/") ? url.substring(0, url.length() - 1) : url;
    }

    static class ImagineArtImageModel implements ImageModel {
        private static final ObjectMapper MAPPER = JacksonMapper.ofJson();
        private static final Duration POLL_INTERVAL = Duration.ofSeconds(3);
        private static final Duration TIMEOUT = Duration.ofMinutes(10);

        private final RunContext runContext;
        private final ProxyConfiguration proxy;
        private final String apiKey;
        private final String baseUrl;
        private final String modelName;
        private final String aspectRatio;

        ImagineArtImageModel(
            RunContext runContext, ProxyConfiguration proxy, String apiKey, String baseUrl, String modelName, String aspectRatio
        ) {
            this.runContext = runContext;
            this.proxy = proxy;
            this.apiKey = apiKey;
            this.baseUrl = baseUrl;
            this.modelName = modelName;
            this.aspectRatio = aspectRatio;
        }

        @Override
        public Response<Image> generate(String prompt) {
            var input = new LinkedHashMap<String, Object>();
            input.put("prompt", prompt);
            if (aspectRatio != null && !aspectRatio.isBlank()) {
                input.put("aspect_ratio", aspectRatio);
            }
            var payload = Map.of("model", modelName, "input", input);

            try (var httpClient = httpClient()) {
                var created = request(httpClient, "POST", "/image/generate", payload);
                var id = created.id();
                if (id == null || id.isBlank()) {
                    throw new IllegalStateException("ImagineArt did not return a generation id");
                }

                var deadline = System.nanoTime() + TIMEOUT.toNanos();
                while (true) {
                    var generation = request(httpClient, "GET", "/generations/" + id + "/status", null);
                    switch (generation.status() == null ? "" : generation.status()) {
                        case "completed" -> {
                            var url = generation.firstImageUrl();
                            if (url == null) {
                                throw new IllegalStateException(
                                    "ImagineArt generation " + id + " completed without an output image URL"
                                );
                            }
                            return Response.from(Image.builder().url(URI.create(url)).build());
                        }
                        case "failed" -> throw new IllegalStateException(
                            "ImagineArt generation " + id + " failed"
                                + (generation.error() == null ? "" : ": " + truncate(generation.error()))
                        );
                        case "pending", "processing" -> {
                            if (System.nanoTime() > deadline) {
                                throw new IllegalStateException(
                                    "Timed out after " + TIMEOUT.toMinutes()
                                        + " minutes waiting for ImagineArt generation " + id
                                        + " (last status: " + generation.status() + ")"
                                );
                            }
                            sleep();
                        }
                        default -> throw new IllegalStateException(
                            "ImagineArt generation " + id + " returned unexpected status: " + generation.status()
                        );
                    }
                }
            } catch (IllegalStateException e) {
                throw e;
            } catch (Exception e) {
                throw new IllegalStateException("Failed to call the ImagineArt API", e);
            }
        }

        private HttpClient httpClient() {
            return HttpClient.builder()
                .runContext(runContext)
                .configuration(
                    HttpConfiguration.builder()
                        .timeout(
                            TimeoutConfiguration.builder()
                                .connectTimeout(Property.ofValue(Duration.ofSeconds(30)))
                                .readIdleTimeout(Property.ofValue(Duration.ofSeconds(60)))
                                .build()
                        )
                        .proxy(proxy)
                        .build()
                )
                .build();
        }

        private Generation request(HttpClient httpClient, String method, String path, Map<String, Object> payload) {
            try {
                var builder = HttpRequest.builder()
                    .method(method)
                    .uri(URI.create(baseUrl + path))
                    .addHeader("Authorization", "Bearer " + apiKey)
                    .addHeader("Accept", "application/json");
                if (payload != null) {
                    builder.body(HttpRequest.JsonRequestBody.of(payload));
                }
                var response = httpClient.request(builder.build(), String.class);
                var envelope = MAPPER.readValue(response.getBody(), Envelope.class);
                if (envelope == null || envelope.data() == null) {
                    throw new IllegalStateException(
                        "ImagineArt API " + method + " " + path + " returned no generation data: "
                            + truncate(response.getBody())
                    );
                }
                return envelope.data();
            } catch (HttpClientResponseException e) {
                throw new IllegalStateException(
                    "ImagineArt API " + method + " " + path + " failed with HTTP "
                        + e.getResponse().getStatus().getCode() + ": " + truncate(rawBody(e)),
                    e
                );
            } catch (IllegalStateException e) {
                throw e;
            } catch (Exception e) {
                throw new IllegalStateException("Failed to call the ImagineArt API (" + method + " " + path + ")", e);
            }
        }

        private static String rawBody(HttpClientResponseException e) {
            var body = e.getResponse().getBody();
            return switch (body) {
                case null -> "";
                case byte[] bytes -> new String(bytes, StandardCharsets.UTF_8);
                default -> String.valueOf(body);
            };
        }

        private static String truncate(String text) {
            return text.length() > 500 ? text.substring(0, 500) : text;
        }

        private static void sleep() {
            try {
                Thread.sleep(POLL_INTERVAL.toMillis());
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new IllegalStateException("Interrupted while waiting for the ImagineArt generation", e);
            }
        }

        // Documented envelope: the top-level status describes the HTTP request,
        // data.status is the generation progress (pending/processing/completed/failed).
        @JsonIgnoreProperties(ignoreUnknown = true)
        record Envelope(String status, Generation data) {
        }

        @JsonIgnoreProperties(ignoreUnknown = true)
        record Generation(String id, String status, List<Output> images, String error) {
            String firstImageUrl() {
                if (images == null) {
                    return null;
                }
                return images.stream()
                    .map(Output::url)
                    .filter(url -> url != null && !url.isBlank())
                    .findFirst()
                    .orElse(null);
            }
        }

        @JsonIgnoreProperties(ignoreUnknown = true)
        record Output(String url) {
        }
    }
}
