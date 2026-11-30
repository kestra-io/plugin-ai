package io.kestra.plugin.ai.completion;

import java.io.ByteArrayInputStream;
import java.net.URI;
import java.util.Base64;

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

    @Override
    public ImageGeneration.Output run(RunContext runContext) throws Exception {
        Logger logger = runContext.logger();

        // Render input properties
        String renderedPrompt = runContext.render(prompt).as(String.class).orElseThrow();

        // Get the model
        ImageModel model = provider.imageModel(runContext);

        Response<Image> response = model.generate(renderedPrompt);
        Image image = response.content();
        URI imageUri = image.url();
        if (imageUri == null && image.base64Data() != null) {
            byte[] imageBytes = Base64.getDecoder().decode(image.base64Data());
            imageUri = runContext.storage().putFile(new ByteArrayInputStream(imageBytes), "generated-image");
        }
        logger.debug("Generated Image URL: {}", imageUri);

        // send metrics for token usage
        TokenUsage tokenUsage = TokenUsage.from(response.tokenUsage());
        AIUtils.sendMetrics(runContext, tokenUsage);

        return Output.builder()
            .imageUrl(String.valueOf(imageUri))
            .modelName(AIUtils.modelName(runContext, provider, null))
            .tokenUsage(tokenUsage)
            .finishReason(response.finishReason())
            .build();
    }

    @Builder
    @Getter
    public static class Output implements io.kestra.core.models.tasks.Output {
        @Schema(
            title = "Generated image URL",
            description = """
                Provider URL or Kestra internal storage URI for the generated image. Base64 responses are stored in Kestra.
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
