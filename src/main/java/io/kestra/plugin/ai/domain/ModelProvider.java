package io.kestra.plugin.ai.domain;

import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.net.http.HttpClient;
import java.nio.charset.StandardCharsets;
import java.security.*;
import java.security.cert.Certificate;
import java.security.cert.CertificateException;
import java.security.cert.CertificateFactory;
import java.time.Duration;

import javax.net.ssl.KeyManagerFactory;
import javax.net.ssl.SSLContext;
import javax.net.ssl.TrustManagerFactory;

import org.bouncycastle.asn1.pkcs.PrivateKeyInfo;
import org.bouncycastle.cert.X509CertificateHolder;
import org.bouncycastle.cert.jcajce.JcaX509CertificateConverter;
import org.bouncycastle.openssl.PEMParser;
import org.bouncycastle.openssl.jcajce.JcaPEMKeyConverter;

import com.fasterxml.jackson.annotation.JsonIgnore;
import com.fasterxml.jackson.databind.annotation.JsonDeserialize;

import io.kestra.core.exceptions.IllegalVariableEvaluationException;
import io.kestra.core.http.client.configurations.ProxyConfiguration;
import io.kestra.core.models.annotations.Plugin;
import io.kestra.core.models.property.Property;
import io.kestra.core.plugins.AdditionalPlugin;
import io.kestra.core.plugins.serdes.PluginDeserializer;
import io.kestra.core.runners.RunContext;
import io.kestra.plugin.ai.http.ApacheHttpClientBuilder;
import io.kestra.plugin.ai.http.ProxySettings;

import dev.langchain4j.http.client.HttpClientBuilder;
import dev.langchain4j.http.client.HttpClientBuilderLoader;
import dev.langchain4j.http.client.jdk.JdkHttpClientBuilder;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.chat.listener.ChatModelListener;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.image.ImageModel;
import io.swagger.v3.oas.annotations.media.Schema;
import jakarta.validation.constraints.AssertTrue;
import lombok.Getter;
import lombok.NoArgsConstructor;
import lombok.experimental.SuperBuilder;

import java.util.List;
import io.kestra.core.models.annotations.PluginProperty;

@Plugin
@SuperBuilder(toBuilder = true)
@Getter
@NoArgsConstructor
// IMPORTANT: The abstract plugin base class must define using the PluginDeserializer,
// AND concrete subclasses must be annotated by @JsonDeserialize() to avoid StackOverflow.
@JsonDeserialize(using = PluginDeserializer.class)
public abstract class ModelProvider extends AdditionalPlugin {
    @Schema(title = "Model name", requiredMode = Schema.RequiredMode.NOT_REQUIRED)
    @PluginProperty(group = "main")
    private Property<String> modelName;

    @AssertTrue(message = "`modelName` is required for this provider.")
    @JsonIgnore
    public boolean isModelNameValid() {
        return !isModelNameRequired() || modelName != null;
    }

    protected boolean isModelNameRequired() {
        return true;
    }

    @Schema(
        title = "Base URL",
        description = "Custom base URL overriding the provider's default endpoint. Useful for enterprise gateways, proxies, self-hosted deployments, or test doubles such as WireMock. Defaults to the provider's public endpoint.",
        example = "https://my-gateway.internal/v1"
    )
    @PluginProperty(group = "connection")
    protected Property<String> baseUrl;

    @Schema(
        title = "Client PEM certificate content",
        description = "PEM-encoded client certificate and private key, as text, used for mutual-TLS authentication against enterprise AI endpoints. Not set by default, in which case the default HTTP client is used.",
        example = "{{ secret('AI_CLIENT_PEM') }}"
    )
    @PluginProperty(group = "advanced")
    private Property<String> clientPem;

    @Schema(
        title = "CA PEM certificate content",
        description = "PEM-encoded certificate authority chain, as text, used to verify the TLS certificate presented by a custom endpoint. Not set by default, in which case the JVM's default trust store is used.",
        example = "{{ secret('AI_CA_PEM') }}"
    )
    @PluginProperty(group = "advanced")
    private Property<String> caPem;

    @Schema(
        title = "Proxy configuration",
        description = """
            Proxy used to reach the provider. \
            Set `type` to `HTTP` (or `SOCKS`, accepted only without credentials): it defaults to `DIRECT`, which means no proxy. \
            Basic proxy authentication is supported for HTTP proxies, also on HTTPS targets. \
            AmazonBedrock, GoogleVertexAI, OciGenAI and WatsonxAI accept HTTP proxies only (SOCKS is rejected), and WatsonxAI additionally rejects proxy credentials. \
            Token and credential calls use the proxy too (Azure, Vertex AI with a service account, user or impersonated credentials, watsonx.ai), except Vertex AI Compute Engine credentials, which call the metadata server directly; other Vertex AI credential types are rejected. \
            When `proxy` is set on a provider that cannot route its requests through a proxy, the task fails instead of connecting directly. \
            Not set by default, in which case requests go directly to the provider.""",
        example = ProxySettings.EXAMPLE
    )
    @PluginProperty(group = "connection")
    private ProxyConfiguration proxy;

    public abstract ChatModel chatModel(RunContext runContext, ChatConfiguration configuration) throws IllegalVariableEvaluationException;

    public ChatModel chatModel(RunContext runContext, ChatConfiguration configuration, Duration timeout) throws IllegalVariableEvaluationException {
        return chatModel(runContext, configuration);
    }

    public ChatModel chatModel(RunContext runContext, ChatConfiguration configuration, Duration timeout, List<ChatModelListener> additionalListeners) throws IllegalVariableEvaluationException {
        return chatModel(runContext, configuration, timeout);
    }

    public abstract ImageModel imageModel(RunContext runContext) throws IllegalVariableEvaluationException;

    public abstract EmbeddingModel embeddingModel(RunContext runContext) throws IllegalVariableEvaluationException;

    protected ProxySettings renderProxy(RunContext runContext) throws IllegalVariableEvaluationException {
        return ProxySettings.render(runContext, proxy);
    }

    protected void rejectProxy(RunContext runContext, String provider, String hint) throws IllegalVariableEvaluationException {
        ProxySettings.rejectUnsupported(runContext, proxy, "provider " + provider, hint);
    }

    /**
     * Returns the langchain4j HTTP client builder to use, or {@code null} to keep the library default
     * when neither a proxy nor a PEM certificate is configured.
     */
    protected HttpClientBuilder buildHttpClientBuilder(RunContext runContext) throws IllegalVariableEvaluationException {
        var rProxy = renderProxy(runContext);
        var rClientPem = runContext.render(this.clientPem).as(String.class).orElse(null);
        var rCaPem = runContext.render(this.caPem).as(String.class).orElse(null);

        if (rProxy == null && rClientPem == null && rCaPem == null) {
            runContext.logger().debug("No proxy or PEM certificates provided, using default HttpClient");
            return null;
        }

        try {
            if (rProxy != null) {
                runContext.logger().debug("Routing AI provider requests through proxy {}", rProxy);
                var builder = new ApacheHttpClientBuilder().proxy(rProxy);
                if (rClientPem != null || rCaPem != null) {
                    builder.sslContext(sslContext(rClientPem, rCaPem));
                }
                return builder;
            }

            return ((JdkHttpClientBuilder) HttpClientBuilderLoader.loadHttpClientBuilder())
                .httpClientBuilder(HttpClient.newBuilder().sslContext(sslContext(rClientPem, rCaPem)));
        } catch (Exception e) {
            runContext.logger().error("Error while setting up mTLS HTTP client: {}", e.getMessage(), e);
            throw new IllegalArgumentException("Exception while trying to setup AI Service certificates", e);
        }
    }

    private static SSLContext sslContext(String clientPem, String caPem) throws Exception {
        try (
            var clientPemStream = clientPem != null ? new ByteArrayInputStream(clientPem.getBytes(StandardCharsets.UTF_8)) : null;
            var caPemStream = caPem != null ? new ByteArrayInputStream(caPem.getBytes(StandardCharsets.UTF_8)) : null
        ) {
            return createSslContext(clientPemStream, caPemStream);
        }
    }

    public static HttpClient.Builder withPemCertificate(InputStream clientPemIs, InputStream caPem)
        throws KeyStoreException, IOException, NoSuchAlgorithmException, CertificateException, KeyManagementException, UnrecoverableKeyException {
        return HttpClient.newBuilder().sslContext(createSslContext(clientPemIs, caPem));
    }

    private static SSLContext createSslContext(InputStream clientPemIs, InputStream caPem)
        throws KeyStoreException, IOException, NoSuchAlgorithmException, CertificateException, KeyManagementException, UnrecoverableKeyException {

        PrivateKey privateKey = null;
        Certificate clientCertificate = null;

        // Parse the PEM content to extract certificate and private key
        try (PEMParser pemParser = new PEMParser(new InputStreamReader(clientPemIs))) {
            JcaPEMKeyConverter keyConverter = new JcaPEMKeyConverter();
            JcaX509CertificateConverter certConverter = new JcaX509CertificateConverter();
            Object object;
            while ((object = pemParser.readObject()) != null) {
                if (object instanceof PrivateKeyInfo privateKeyInfo) {
                    privateKey = keyConverter.getPrivateKey(privateKeyInfo);
                } else if (object instanceof X509CertificateHolder) {
                    clientCertificate = certConverter.getCertificate((X509CertificateHolder) object);
                }
            }
        }

        KeyStore keyStore = KeyStore.getInstance("PKCS12");
        keyStore.load(null, null);

        Certificate[] privateKeyCertificatesChain = new Certificate[] { clientCertificate };

        if (caPem != null) {
            CertificateFactory cf = CertificateFactory.getInstance("X.509");
            keyStore.setCertificateEntry("ca", cf.generateCertificate(caPem));
        }

        keyStore.setKeyEntry("client-key", privateKey, "".toCharArray(), privateKeyCertificatesChain);

        KeyManagerFactory kmf = KeyManagerFactory.getInstance(KeyManagerFactory.getDefaultAlgorithm());
        kmf.init(keyStore, "".toCharArray());

        TrustManagerFactory tmf = TrustManagerFactory.getInstance(TrustManagerFactory.getDefaultAlgorithm());
        tmf.init(keyStore);

        SSLContext sslContext = SSLContext.getInstance("TLS");
        sslContext.init(kmf.getKeyManagers(), tmf.getTrustManagers(), new SecureRandom());

        return sslContext;
    }
}
