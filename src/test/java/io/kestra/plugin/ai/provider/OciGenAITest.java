package io.kestra.plugin.ai.provider;

import java.nio.file.Files;
import java.nio.file.Path;
import java.security.KeyPairGenerator;
import java.time.Duration;
import java.util.Base64;
import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import io.kestra.core.context.TestRunContextFactory;
import io.kestra.core.junit.annotations.KestraTest;
import io.kestra.core.models.property.Property;
import io.kestra.plugin.ai.domain.ChatConfiguration;

import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.chat.listener.ChatModelListener;
import dev.langchain4j.model.chat.request.ResponseFormat;
import dev.langchain4j.model.chat.request.ResponseFormatType;
import jakarta.inject.Inject;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

// Changes the user.home system property: run alone, not in parallel with other test classes.
@Isolated
@KestraTest
class OciGenAITest {

    @Inject
    private TestRunContextFactory runContextFactory;

    private String previousUserHome;

    // Throwaway ~/.oci/config with a generated key; building the model does not call OCI.
    @BeforeEach
    void setUp(@TempDir Path home) throws Exception {
        var generator = KeyPairGenerator.getInstance("RSA");
        generator.initialize(2048);
        var pem = "-----BEGIN PRIVATE KEY-----\n"
            + Base64.getMimeEncoder(64, "\n".getBytes()).encodeToString(generator.generateKeyPair().getPrivate().getEncoded())
            + "\n-----END PRIVATE KEY-----\n";

        var ociDir = Files.createDirectories(home.resolve(".oci"));
        Files.writeString(ociDir.resolve("key.pem"), pem);
        Files.write(
            ociDir.resolve("config"), List.of(
                "[DEFAULT]",
                "user=ocid1.user.oc1..aaaaaaaatest",
                "fingerprint=aa:bb:cc:dd:ee:ff:00:11:22:33:44:55:66:77:88:99",
                "tenancy=ocid1.tenancy.oc1..aaaaaaaatest",
                "region=us-chicago-1",
                "key_file=" + ociDir.resolve("key.pem")
            )
        );

        previousUserHome = System.getProperty("user.home");
        System.setProperty("user.home", home.toString());
    }

    @AfterEach
    void tearDown() {
        System.setProperty("user.home", previousUserHome);
    }

    @Test
    void chatModel_shouldNotRequireTopK() throws Exception {
        assertThat(chatModel("meta.llama-3.3-70b-instruct")).isNotNull();
    }

    @Test
    void chatModel_givenCohereModel_shouldNotRequireTopK() throws Exception {
        assertThat(chatModel("cohere.command-r-plus")).isNotNull();
    }

    @Test
    void chatModel_shouldForwardResponseFormat() throws Exception {
        var configuration = ChatConfiguration.builder()
            .responseFormat(ChatConfiguration.ResponseFormat.builder().type(Property.ofValue(ResponseFormatType.JSON)).build())
            .build();

        assertThat(chatModel("cohere.command-r-plus", configuration).defaultRequestParameters().responseFormat())
            .isEqualTo(ResponseFormat.JSON);
    }

    @Test
    void chatModel_givenGenericModel_shouldRejectJsonResponseFormat() {
        var configuration = ChatConfiguration.builder()
            .responseFormat(ChatConfiguration.ResponseFormat.builder().type(Property.ofValue(ResponseFormatType.JSON)).build())
            .build();

        assertThatThrownBy(() -> chatModel("meta.llama-3.3-70b-instruct", configuration))
            .isInstanceOf(IllegalArgumentException.class)
            .hasMessageContaining("remove configuration.responseFormat");
    }

    @ParameterizedTest
    @ValueSource(strings = {"logRequests", "logResponses"})
    void chatModel_givenLoggingSet_shouldReject(String setting) {
        var builder = ChatConfiguration.builder();
        var configuration = setting.equals("logRequests")
            ? builder.logRequests(Property.ofValue(true)).build()
            : builder.logResponses(Property.ofValue(true)).build();

        for (var modelName : List.of("cohere.command-r-plus", "meta.llama-3.3-70b-instruct")) {
            assertThatThrownBy(() -> chatModel(modelName, configuration))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("Remove configuration." + setting);
        }
    }

    @Test
    void chatModel_givenLoggingNotSet_shouldAddTimingListener() throws Exception {
        for (var modelName : List.of("cohere.command-r-plus", "meta.llama-3.3-70b-instruct")) {
            assertThat(chatModel(modelName).listeners())
                .hasAtLeastOneElementOfType(TimingChatModelListener.class);
        }
    }

    @Test
    void chatModel_givenTimeoutAndListeners_shouldForwardListeners() throws Exception {
        var listener = new ChatModelListener() {};

        for (var modelName : List.of("cohere.command-r-plus", "meta.llama-3.3-70b-instruct")) {
            var model = provider(modelName).chatModel(runContextFactory.of(Map.of()), ChatConfiguration.empty(), Duration.ofSeconds(5), List.of(listener));

            assertThat(model.listeners()).contains(listener).hasAtLeastOneElementOfType(TimingChatModelListener.class);
        }
    }

    private ChatModel chatModel(String modelName) throws Exception {
        return chatModel(modelName, ChatConfiguration.empty());
    }

    private ChatModel chatModel(String modelName, ChatConfiguration configuration) throws Exception {
        return provider(modelName).chatModel(runContextFactory.of(Map.of()), configuration);
    }

    private OciGenAI provider(String modelName) {
        return OciGenAI.builder()
            .type(OciGenAI.class.getName())
            .modelName(Property.ofValue(modelName))
            .compartmentId(Property.ofValue("ocid1.compartment.oc1..aaaaaaaatest"))
            .region(Property.ofValue("us-chicago-1"))
            .build();
    }
}
