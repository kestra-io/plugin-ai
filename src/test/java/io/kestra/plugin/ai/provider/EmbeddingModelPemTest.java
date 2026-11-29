package io.kestra.plugin.ai.provider;

import java.io.IOException;
import java.io.StringWriter;
import java.math.BigInteger;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.security.KeyPair;
import java.security.KeyPairGenerator;
import java.security.KeyStore;
import java.security.cert.X509Certificate;
import java.time.Duration;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Date;
import java.util.List;
import java.util.Map;
import java.util.function.Function;

import javax.net.ssl.KeyManagerFactory;
import javax.net.ssl.SSLContext;
import javax.net.ssl.TrustManagerFactory;

import org.bouncycastle.asn1.x500.X500Name;
import org.bouncycastle.asn1.x509.BasicConstraints;
import org.bouncycastle.asn1.x509.Extension;
import org.bouncycastle.asn1.x509.GeneralName;
import org.bouncycastle.asn1.x509.GeneralNames;
import org.bouncycastle.cert.jcajce.JcaX509CertificateConverter;
import org.bouncycastle.cert.jcajce.JcaX509v3CertificateBuilder;
import org.bouncycastle.openssl.jcajce.JcaPEMWriter;
import org.bouncycastle.operator.jcajce.JcaContentSignerBuilder;
import org.bouncycastle.util.io.pem.PemObject;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.ResourceLock;

import io.kestra.core.context.TestRunContextFactory;
import io.kestra.core.junit.annotations.KestraTest;
import io.kestra.core.models.property.Property;
import io.kestra.plugin.ai.domain.ModelProvider;

import com.sun.net.httpserver.HttpsConfigurator;
import com.sun.net.httpserver.HttpsParameters;
import com.sun.net.httpserver.HttpsServer;

import jakarta.inject.Inject;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

@ResourceLock("kestra-h2-flyway")
@KestraTest
class EmbeddingModelPemTest {

    // Not a usable certificate: building the mTLS HTTP client from it must fail,
    // which proves that the embedding model reads `clientPem` instead of ignoring it.
    private static final String INVALID_PEM = "-----BEGIN CERTIFICATE-----\nplaceholder\n-----END CERTIFICATE-----";

    @Inject
    private TestRunContextFactory runContextFactory;

    @Test
    void openAiCompliant_embeddingModel_shouldUseClientPem() {
        assertUsesClientPem(
            OpenAI.builder()
                .type(OpenAI.class.getName())
                .modelName(Property.ofValue("text-embedding-3-small"))
                .apiKey(Property.ofValue("placeholder"))
                .baseUrl(Property.ofValue("https://localhost/v1"))
                .clientPem(Property.ofValue(INVALID_PEM))
                .build()
        );
    }

    @Test
    void ollama_embeddingModel_shouldUseClientPem() {
        assertUsesClientPem(
            Ollama.builder()
                .type(Ollama.class.getName())
                .modelName(Property.ofValue("nomic-embed-text"))
                .endpoint(Property.ofValue("https://localhost"))
                .clientPem(Property.ofValue(INVALID_PEM))
                .build()
        );
    }

    @Test
    void mistralAi_embeddingModel_shouldUseClientPem() {
        assertUsesClientPem(
            MistralAI.builder()
                .type(MistralAI.class.getName())
                .modelName(Property.ofValue("mistral-embed"))
                .apiKey(Property.ofValue("placeholder"))
                .baseUrl(Property.ofValue("https://localhost/v1"))
                .clientPem(Property.ofValue(INVALID_PEM))
                .build()
        );
    }

    @Test
    void openRouter_embeddingModel_shouldUseClientPem() {
        assertUsesClientPem(
            OpenRouter.builder()
                .type(OpenRouter.class.getName())
                .modelName(Property.ofValue("openai/text-embedding-3-small"))
                .apiKey(Property.ofValue("placeholder"))
                .baseUrl(Property.ofValue("https://localhost/v1"))
                .clientPem(Property.ofValue(INVALID_PEM))
                .build()
        );
    }

    @Test
    void openAiCompliant_embeddingModel_shouldCallMutualTlsServer() throws Exception {
        assertEmbedsOverMutualTls(pem -> OpenAI.builder()
            .type(OpenAI.class.getName())
            .modelName(Property.ofValue("text-embedding-3-small"))
            .apiKey(Property.ofValue("placeholder"))
            .baseUrl(Property.ofValue(pem.url() + "/v1"))
            .clientPem(pem.clientPem())
            .caPem(pem.caPem())
            .build());
    }

    @Test
    void ollama_embeddingModel_shouldCallMutualTlsServer() throws Exception {
        assertEmbedsOverMutualTls(pem -> Ollama.builder()
            .type(Ollama.class.getName())
            .modelName(Property.ofValue("nomic-embed-text"))
            .endpoint(Property.ofValue(pem.url()))
            .clientPem(pem.clientPem())
            .caPem(pem.caPem())
            .build());
    }

    @Test
    void mistralAi_embeddingModel_shouldCallMutualTlsServer() throws Exception {
        assertEmbedsOverMutualTls(pem -> MistralAI.builder()
            .type(MistralAI.class.getName())
            .modelName(Property.ofValue("mistral-embed"))
            .apiKey(Property.ofValue("placeholder"))
            .baseUrl(Property.ofValue(pem.url() + "/v1"))
            .clientPem(pem.clientPem())
            .caPem(pem.caPem())
            .build());
    }

    @Test
    void openRouter_embeddingModel_shouldCallMutualTlsServer() throws Exception {
        assertEmbedsOverMutualTls(pem -> OpenRouter.builder()
            .type(OpenRouter.class.getName())
            .modelName(Property.ofValue("openai/text-embedding-3-small"))
            .apiKey(Property.ofValue("placeholder"))
            .baseUrl(Property.ofValue(pem.url() + "/v1"))
            .clientPem(pem.clientPem())
            .caPem(pem.caPem())
            .build());
    }

    private record TlsEndpoint(String url, Property<String> clientPem, Property<String> caPem) {
    }

    // Embeds against a local HTTPS server which requires a client certificate, using certificates
    // generated for this run. The same provider without PEM must not be able to connect.
    private void assertEmbedsOverMutualTls(Function<TlsEndpoint, ModelProvider> providerFactory) throws Exception {
        var caKeys = keyPair();
        var ca = certificate("CN=test-ca", caKeys, "CN=test-ca", caKeys, true);
        var serverKeys = keyPair();
        var serverCert = certificate("CN=localhost", serverKeys, "CN=test-ca", caKeys, false);
        var clientKeys = keyPair();
        var clientCert = certificate("CN=test-client", clientKeys, "CN=test-ca", caKeys, false);

        var clientSubjects = new ArrayList<String>();
        var server = mutualTlsServer(ca, serverCert, serverKeys, clientSubjects);
        try {
            var url = "https://localhost:" + server.getAddress().getPort();
            var runContext = runContextFactory.of(Map.of());

            var withPem = providerFactory.apply(new TlsEndpoint(
                url,
                Property.ofValue(pem("CERTIFICATE", clientCert.getEncoded()) + pem("PRIVATE KEY", clientKeys.getPrivate().getEncoded())),
                Property.ofValue(pem("CERTIFICATE", ca.getEncoded()))
            ));
            var response = withPem.embeddingModel(runContext).embed("hello");

            assertThat(response.content().vector()).containsExactly(0.5f, 0.25f);
            assertThat(clientSubjects).containsExactly("CN=test-client");

            var withoutPem = providerFactory.apply(new TlsEndpoint(url, null, null));
            assertThatThrownBy(() -> withoutPem.embeddingModel(runContext).embed("hello"))
                .hasStackTraceContaining("SSLHandshakeException");
            assertThat(clientSubjects).hasSize(1);
        } finally {
            server.stop(0);
        }
    }

    private static HttpsServer mutualTlsServer(X509Certificate ca, X509Certificate serverCert, KeyPair serverKeys, List<String> clientSubjects) throws Exception {
        var password = new char[0];
        var keyStore = KeyStore.getInstance("PKCS12");
        keyStore.load(null, null);
        keyStore.setKeyEntry("server", serverKeys.getPrivate(), password, new X509Certificate[] { serverCert });
        var keyManagers = KeyManagerFactory.getInstance(KeyManagerFactory.getDefaultAlgorithm());
        keyManagers.init(keyStore, password);

        var trustStore = KeyStore.getInstance("PKCS12");
        trustStore.load(null, null);
        trustStore.setCertificateEntry("ca", ca);
        var trustManagers = TrustManagerFactory.getInstance(TrustManagerFactory.getDefaultAlgorithm());
        trustManagers.init(trustStore);

        var sslContext = SSLContext.getInstance("TLS");
        sslContext.init(keyManagers.getKeyManagers(), trustManagers.getTrustManagers(), null);

        var server = HttpsServer.create(new InetSocketAddress(InetAddress.getByName("localhost"), 0), 0);
        server.setHttpsConfigurator(new HttpsConfigurator(sslContext) {
            @Override
            public void configure(HttpsParameters params) {
                var sslParameters = getSSLContext().getDefaultSSLParameters();
                sslParameters.setNeedClientAuth(true);
                params.setSSLParameters(sslParameters);
            }
        });
        server.createContext("/", exchange -> {
            var session = ((com.sun.net.httpserver.HttpsExchange) exchange).getSSLSession();
            clientSubjects.add(session.getPeerPrincipal().getName());
            exchange.getRequestBody().readAllBytes();

            var body = (exchange.getRequestURI().getPath().endsWith("/api/embed")
                ? "{\"model\":\"m\",\"embeddings\":[[0.5,0.25]]}"
                : "{\"object\":\"list\",\"model\":\"m\",\"data\":[{\"object\":\"embedding\",\"index\":0,\"embedding\":[0.5,0.25]}],\"usage\":{\"prompt_tokens\":1,\"total_tokens\":1}}"
            ).getBytes(StandardCharsets.UTF_8);
            exchange.getResponseHeaders().add("Content-Type", "application/json");
            exchange.sendResponseHeaders(200, body.length);
            try (var out = exchange.getResponseBody()) {
                out.write(body);
            }
        });
        server.start();
        return server;
    }

    private static KeyPair keyPair() throws Exception {
        var generator = KeyPairGenerator.getInstance("RSA");
        generator.initialize(2048);
        return generator.generateKeyPair();
    }

    private static X509Certificate certificate(String subject, KeyPair subjectKeys, String issuer, KeyPair issuerKeys, boolean isCa) throws Exception {
        var now = Instant.now();
        var builder = new JcaX509v3CertificateBuilder(
            new X500Name(issuer),
            BigInteger.valueOf(System.nanoTime()),
            Date.from(now.minus(Duration.ofMinutes(5))),
            Date.from(now.plus(Duration.ofHours(1))),
            new X500Name(subject),
            subjectKeys.getPublic()
        )
            .addExtension(Extension.basicConstraints, true, new BasicConstraints(isCa));
        if ("CN=localhost".equals(subject)) {
            builder.addExtension(Extension.subjectAlternativeName, false, new GeneralNames(new GeneralName(GeneralName.dNSName, "localhost")));
        }
        var signer = new JcaContentSignerBuilder("SHA256withRSA").build(issuerKeys.getPrivate());
        return new JcaX509CertificateConverter().getCertificate(builder.build(signer));
    }

    private static String pem(String type, byte[] content) throws IOException {
        var out = new StringWriter();
        try (var writer = new JcaPEMWriter(out)) {
            writer.writeObject(new PemObject(type, content));
        }
        return out.toString();
    }

    private void assertUsesClientPem(ModelProvider provider) {
        var runContext = runContextFactory.of(Map.of());

        assertThatThrownBy(() -> provider.embeddingModel(runContext))
            .isInstanceOf(IllegalArgumentException.class)
            .hasMessage("Exception while trying to setup AI Service certificates");
    }
}
