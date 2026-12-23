package io.kestra.plugin.ai.completion;

import java.io.ByteArrayInputStream;
import java.net.URI;
import java.util.Base64;
import java.util.Locale;

import org.slf4j.Logger;

import io.kestra.core.models.annotations.Example;
import io.kestra.core.models.annotations.Metric;
import io.kestra.core.models.annotations.Plugin;
import io.kestra.core.models.annotations.PluginProperty;
import io.kestra.core.models.executions.metrics.Counter;
import io.kestra.core.models.property.Property;
import io.kestra.core.models.tasks.RunnableTask;
import io.kestra.core.models.tasks.Task;
import io.kestra.core.runners.RunContext;
import io.kestra.plugin.ai.AIUtils;
import io.kestra.plugin.ai.domain.ModelProvider;
import io.kestra.plugin.ai.domain.TokenUsage;

import dev.langchain4j.data.image.Image;
import dev.langchain4j.model.image.ImageModel;
import dev.langchain4j.model.output.FinishReason;
import dev.langchain4j.model.output.Response;
import io.swagger.v3.oas.annotations.media.Schema;
import jakarta.validation.constraints.NotNull;
import lombok.*;
import lombok.experimental.SuperBuilder;

@SuperBuilder
@ToString
@EqualsAndHashCode
@Getter
@Schema(
    title = "Generate images from a prompt",
    description = """
        Calls the configured image model to create an image from the provided text prompt and returns the image location. Output includes finish reason and token usage; image size/format limits follow the provider model."""
)
@NoArgsConstructor
@Plugin(
    examples = {
        @Example(
            title = "Generate an image using OpenAI (DALL-E 3)",
            full = true,
            code = {
                """
                    id: image_generation
                    namespace: company.ai

                    tasks:
                      - id: image_generation
                        type: io.kestra.plugin.ai.completion.ImageGeneration
                        prompt: >
                          Four-panel comic page about a data engineer shipping a workflow.
                          Clean modern line art with soft colors and ample white space.
                          Panel 1: Early morning desk setup with dual monitors, coffee, and a workflow DAG on screen; calm focused mood.
                          Panel 2: Debugging a failing task; close-up of terminal and error icon; speech bubble: "hmm…"
                          Panel 3: Fix applied; green checks ripple through the pipeline; small celebratory detail (cat paw, fist pump).
                          Panel 4: Deployed dashboard showing metrics trending up; sticky note says "ship it".
                          Include subtle tech props (cloud icons, database cylinder) but no logos.
                          Minimal readable text only in tiny bubbles/notes; no large paragraphs of text.
                        provider:
                          type: io.kestra.plugin.ai.provider.OpenAI
                          apiKey: "{{ secret('OPENAI_API_KEY') }}"
                          modelName: dall-e-3
                    """
            }
        ),
    },
    metrics = {
        @Metric(
            name = "input.token.count",
            type = Counter.TYPE,
            unit = "token",
            description = "Large Language Model (LLM) input token count"
        ),
        @Metric(
            name = "output.token.count",
            type = Counter.TYPE,
            unit = "token",
            description = "Large Language Model (LLM) output token count"
        ),
        @Metric(
            name = "total.token.count",
            type = Counter.TYPE,
            unit = "token",
            description = "Large Language Model (LLM) total token count"
        )
    },
    aliases = { "io.kestra.plugin.langchain4j.ImageGeneration", "io.kestra.plugin.langchain4j.completion.ImageGeneration" }
)

public class ImageGeneration extends Task implements RunnableTask<ImageGeneration.Output> {

    @Schema(
        title = "Image prompt",
        description = "Text description of the image the model should generate. No default: this property is required.",
        example = "A watercolor painting of a lighthouse at sunset"
    )
    @NotNull
    @PluginProperty(group = "main")
    private Property<String> prompt;

    @Schema(
        title = "Image model provider",
        description = "Model provider that serves the image generation. It must support image models. No default: this property is required.",
        example = "{type: \"io.kestra.plugin.ai.provider.OpenAI\", apiKey: \"{{ secret('OPENAI_API_KEY') }}\", modelName: \"dall-e-3\"}"
    )
    @NotNull
    @PluginProperty(group = "main")
    private ModelProvider provider;

    private static final String NO_IMAGE_MESSAGE = "The image provider returned no image URL or data; check that the endpoint returns an image URL or inline Base64 data";

    @Override
    public ImageGeneration.Output run(RunContext runContext) throws Exception {
        Logger logger = runContext.logger();

        // Render input properties
        String renderedPrompt = runContext.render(prompt).as(String.class).orElseThrow();

        // Get the model
        ImageModel model = provider.imageModel(runContext);

        var response = generate(model, renderedPrompt);
        var image = response.content();
        var imageUri = resolveImageUri(runContext, image);
        logger.debug("Generated Image URL: {}", imageUri);

        // send metrics for token usage
        var tokenUsage = TokenUsage.from(response.tokenUsage());
        AIUtils.sendMetrics(runContext, tokenUsage);

        return Output.builder()
            .imageUrl(imageUri.toString())
            .modelName(AIUtils.modelName(runContext, provider, null))
            .tokenUsage(tokenUsage)
            .finishReason(response.finishReason())
            .build();
    }

    private static Response<Image> generate(ImageModel model, String prompt) {
        try {
            return model.generate(prompt);
        } catch (IndexOutOfBoundsException e) {
            // LangChain4j reads the first item of the provider's image list without checking that it is not empty
            throw new IllegalStateException(NO_IMAGE_MESSAGE, e);
        } catch (RuntimeException e) {
            if (!isGeminiWithoutImage(e)) {
                throw e;
            }
            throw new IllegalStateException(
                NO_IMAGE_MESSAGE + ". The model may have answered with text only or blocked the prompt: " + e.getMessage(), e
            );
        }
    }

    // LangChain4j's Gemini image model and google-genai only signal an answer without image through these messages
    private static boolean isGeminiWithoutImage(RuntimeException e) {
        var message = String.valueOf(e.getMessage());
        return message.startsWith("No image ") || message.startsWith("The response finished unexpectedly");
    }

    private URI resolveImageUri(RunContext runContext, Image image) throws Exception {
        if (image == null || (image.url() == null && image.base64Data() == null)) {
            throw new IllegalStateException(NO_IMAGE_MESSAGE);
        }
        if (image.url() != null) {
            return image.url();
        }
        var imageBytes = decodeImage(image.base64Data());
        return runContext.storage().putFile(new ByteArrayInputStream(imageBytes), imageFileName(image.mimeType()));
    }

    private static byte[] decodeImage(String base64Data) {
        try {
            return Base64.getDecoder().decode(base64Data);
        } catch (IllegalArgumentException e) {
            throw new IllegalStateException(
                "The image provider returned invalid Base64 image data; check that the provider endpoint and model support inline image responses",
                e
            );
        }
    }

    private static String imageFileName(String mimeType) {
        return "generated-image" + extensionFor(mimeType);
    }

    private static String extensionFor(String mimeType) {
        if (mimeType == null || mimeType.isBlank()) {
            return ".png";
        }
        var normalized = mimeType.toLowerCase(Locale.ROOT).trim();
        var separator = normalized.indexOf(';');
        if (separator >= 0) {
            normalized = normalized.substring(0, separator).trim();
        }
        var slash = normalized.lastIndexOf('/');
        var subtype = slash >= 0 ? normalized.substring(slash + 1) : normalized;
        return switch (subtype) {
            case "png" -> ".png";
            case "jpeg" -> ".jpeg";
            case "jpg" -> ".jpg";
            case "webp" -> ".webp";
            case "gif" -> ".gif";
            default -> ".png";
        };
    }

    @Builder
    @Getter
    public static class Output implements io.kestra.core.models.tasks.Output {
        @Schema(
            title = "Generated image URL",
            description = """
                Provider URL or Kestra internal storage URI for the generated image. Inline Base64 responses are stored in Kestra with an extension taken from the image media type, or `.png` when the provider does not set one.
                The task fails when the provider returns neither a URL nor image data.
                Most provider URLs expire after a short period, so download the image in a downstream task if you need to keep it.
                """,
            example = "https://oaidalleapiprodscus.blob.core.windows.net/private/generated-image.png"
        )
        private String imageUrl;

        @Schema(
            title = "Model name",
            description = """
                Name of the model that produced the result, taken from the configured `modelName` since image models don't report one. Null when no `modelName` is configured.
                """,
            example = "dall-e-3"
        )
        @PluginProperty(group = "execution")
        private String modelName;

        @Schema(
            title = "Token usage",
            description = "Input, output and total tokens billed for the generation, when the provider reports them.",
            example = "{inputTokenCount: 15, outputTokenCount: 0, totalTokenCount: 15}"
        )
        private TokenUsage tokenUsage;

        @Schema(
            title = "Finish reason",
            description = "Why the model stopped generating, such as `STOP`, `LENGTH` or `CONTENT_FILTER`, when the provider reports it.",
            example = "STOP"
        )
        private FinishReason finishReason;
    }
}
