package io.kestra.plugin.ai.provider;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.annotation.JsonDeserialize;

import io.kestra.core.exceptions.IllegalVariableEvaluationException;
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
        Generation is asynchronous: the provider submits the prompt and polls until the image is ready.
        Chat and embeddings are not supported. The returned image URL is signed and temporary, so
        download it in a downstream task if you need to keep it.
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
        description = "ImagineArt API key used to authenticate requests. Store it as a Kestra secret rather than inline. No default: this property is required.",
        example = "{{ secret('IMAGINE_API_KEY') }}"
    )
    @NotNull
    @PluginProperty(secret = true, group = "main")
    private Property<String> apiKey;

    @Schema(
        title = "API base URL",
        description = "Base URL of the ImagineArt API. Defaults to `https://api.imagine.art/v1`.",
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
        rejectProxy(runContext, "ImagineArt", "the underlying client cannot route requests through a proxy.");
        return new ImagineArtImageModel(
            runContext.render(this.apiKey).as(String.class).orElseThrow(),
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
        private static final Set<String> DONE = Set.of("completed", "complete", "succeeded", "success", "done");
        private static final Set<String> FAILED = Set.of("failed", "error", "cancelled", "canceled");

        private final String apiKey;
        private final String baseUrl;
        private final String modelName;
        private final String aspectRatio;
        private final HttpClient httpClient = HttpClient.newBuilder()
            .connectTimeout(Duration.ofSeconds(30))
            .build();

        ImagineArtImageModel(String apiKey, String baseUrl, String modelName, String aspectRatio) {
            this.apiKey = apiKey;
            this.baseUrl = baseUrl;
            this.modelName = modelName;
            this.aspectRatio = aspectRatio;
        }

        @Override
        public Response<Image> generate(String prompt) {
            var payload = new LinkedHashMap<String, Object>();
            payload.put("model", modelName);
            payload.put("prompt", prompt);
            if (aspectRatio != null && !aspectRatio.isBlank()) {
                payload.put("aspect_ratio", aspectRatio);
            }

            var created = unwrap(request("POST", "/image/generate", payload));
            var id = asString(created.get("id"));
            if (id == null) {
                id = asString(created.get("generation_id"));
            }
            if (id == null) {
                throw new IllegalStateException("ImagineArt did not return a generation id: " + truncate(created));
            }

            var deadline = System.nanoTime() + TIMEOUT.toNanos();
            while (true) {
                var generation = unwrap(request("GET", "/generations/" + id + "/status", null));
                var status = asString(generation.get("status"));
                var normalized = status == null ? "" : status.toLowerCase(Locale.ROOT);
                if (DONE.contains(normalized)) {
                    var url = firstOutputUrl(generation);
                    if (url == null) {
                        throw new IllegalStateException(
                            "ImagineArt generation " + id + " completed without an output image URL: " + truncate(generation)
                        );
                    }
                    return Response.from(Image.builder().url(URI.create(url)).build());
                }
                if (FAILED.contains(normalized)) {
                    throw new IllegalStateException(
                        "ImagineArt generation " + id + " " + normalized + ": " + truncate(generation)
                    );
                }
                if (System.nanoTime() > deadline) {
                    throw new IllegalStateException(
                        "Timed out after " + TIMEOUT.toMinutes() + " minutes waiting for ImagineArt generation " + id
                            + " (last status: " + status + ")"
                    );
                }
                sleep();
            }
        }

        private Map<String, Object> request(String method, String path, Map<String, Object> payload) {
            try {
                var builder = HttpRequest.newBuilder()
                    .uri(URI.create(baseUrl + path))
                    .timeout(Duration.ofSeconds(60))
                    .header("Authorization", "Bearer " + apiKey)
                    .header("Accept", "application/json");
                if (payload == null) {
                    builder.GET();
                } else {
                    builder.header("Content-Type", "application/json")
                        .method(method, HttpRequest.BodyPublishers.ofString(MAPPER.writeValueAsString(payload)));
                }
                var response = httpClient.send(builder.build(), HttpResponse.BodyHandlers.ofString());
                if (response.statusCode() < 200 || response.statusCode() >= 300) {
                    throw new IllegalStateException(
                        "ImagineArt API " + method + " " + path + " failed with HTTP " + response.statusCode()
                            + ": " + truncate(response.body())
                    );
                }
                return MAPPER.readValue(response.body(), new TypeReference<Map<String, Object>>() {
                });
            } catch (IllegalStateException e) {
                throw e;
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new IllegalStateException("Interrupted while calling the ImagineArt API", e);
            } catch (Exception e) {
                throw new IllegalStateException("Failed to call the ImagineArt API (" + method + " " + path + ")", e);
            }
        }

        @SuppressWarnings("unchecked")
        private static Map<String, Object> unwrap(Map<String, Object> body) {
            // The API wraps payloads in {status: "success", data: {...}}; some responses are bare.
            if (
                body.get("data") instanceof Map<?, ?> data
                    && (data.containsKey("id") || data.containsKey("generation_id") || data.containsKey("outputs"))
            ) {
                return (Map<String, Object>) data;
            }
            return body;
        }

        private static String firstOutputUrl(Map<String, Object> generation) {
            for (var key : List.of("outputs", "output", "result")) {
                var url = urlFrom(generation.get(key));
                if (url != null) {
                    return url;
                }
            }
            return null;
        }

        private static String urlFrom(Object value) {
            if (value instanceof String text && (text.startsWith("https://") || text.startsWith("http://"))) {
                return text;
            }
            if (value instanceof List<?> list) {
                for (var item : list) {
                    var url = urlFrom(item);
                    if (url != null) {
                        return url;
                    }
                }
            }
            if (value instanceof Map<?, ?> map) {
                for (var key : List.of("url", "image_url", "imageUrl")) {
                    var url = urlFrom(map.get(key));
                    if (url != null) {
                        return url;
                    }
                }
            }
            return null;
        }

        private static String asString(Object value) {
            return value == null ? null : String.valueOf(value);
        }

        private static String truncate(Object body) {
            var text = String.valueOf(body);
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
    }
}
