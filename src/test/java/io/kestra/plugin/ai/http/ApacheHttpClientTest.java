package io.kestra.plugin.ai.http;

import java.math.BigInteger;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.net.Proxy;
import java.nio.charset.StandardCharsets;
import java.security.KeyPairGenerator;
import java.security.KeyStore;
import java.security.cert.Certificate;
import java.time.Duration;
import java.time.Instant;
import java.util.Date;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;

import javax.net.ssl.KeyManagerFactory;
import javax.net.ssl.SSLContext;
import javax.net.ssl.TrustManagerFactory;

import org.bouncycastle.asn1.x500.X500Name;
import org.bouncycastle.asn1.x509.Extension;
import org.bouncycastle.asn1.x509.GeneralName;
import org.bouncycastle.asn1.x509.GeneralNames;
import org.bouncycastle.cert.jcajce.JcaX509CertificateConverter;
import org.bouncycastle.cert.jcajce.JcaX509v3CertificateBuilder;
import org.bouncycastle.operator.jcajce.JcaContentSignerBuilder;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

import com.sun.net.httpserver.HttpServer;
import com.sun.net.httpserver.HttpsConfigurator;
import com.sun.net.httpserver.HttpsServer;

import dev.langchain4j.exception.HttpException;
import dev.langchain4j.exception.TimeoutException;
import dev.langchain4j.http.client.HttpMethod;
import dev.langchain4j.http.client.HttpRequest;
import dev.langchain4j.http.client.sse.DefaultServerSentEventParser;
import dev.langchain4j.http.client.sse.ServerSentEvent;
import dev.langchain4j.http.client.sse.ServerSentEventListener;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

class ApacheHttpClientTest {
    private static final String USERNAME = "proxy-user";
    private static final String PASSWORD = "proxy-secret";

    private AuthenticatingProxy proxy;
    private HttpServer plainTarget;
    private HttpsServer tlsTarget;
    private SSLContext clientSslContext;

    @BeforeEach
    void setUp() throws Exception {
        proxy = new AuthenticatingProxy(USERNAME, PASSWORD);

        plainTarget = HttpServer.create(new InetSocketAddress(InetAddress.getLoopbackAddress(), 0), 0);
        register(plainTarget);
        plainTarget.start();

        var keyPair = KeyPairGenerator.getInstance("RSA");
        keyPair.initialize(2048);
        var pair = keyPair.generateKeyPair();
        var name = new X500Name("CN=localhost");
        var builder = new JcaX509v3CertificateBuilder(
            name, BigInteger.ONE, Date.from(Instant.now().minusSeconds(3600)), Date.from(Instant.now().plusSeconds(3600)), name, pair.getPublic()
        );
        builder.addExtension(
            Extension.subjectAlternativeName, false,
            new GeneralNames(new GeneralName[]{new GeneralName(GeneralName.dNSName, "localhost"), new GeneralName(GeneralName.iPAddress, "127.0.0.1")})
        );
        var certificate = new JcaX509CertificateConverter().getCertificate(builder.build(new JcaContentSignerBuilder("SHA256withRSA").build(pair.getPrivate())));

        var keyStore = KeyStore.getInstance("PKCS12");
        keyStore.load(null, null);
        keyStore.setKeyEntry("server", pair.getPrivate(), new char[0], new Certificate[]{certificate});

        var keyManagers = KeyManagerFactory.getInstance(KeyManagerFactory.getDefaultAlgorithm());
        keyManagers.init(keyStore, new char[0]);
        var trustManagers = TrustManagerFactory.getInstance(TrustManagerFactory.getDefaultAlgorithm());
        trustManagers.init(keyStore);

        var serverContext = SSLContext.getInstance("TLS");
        serverContext.init(keyManagers.getKeyManagers(), null, null);
        clientSslContext = SSLContext.getInstance("TLS");
        clientSslContext.init(null, trustManagers.getTrustManagers(), null);

        tlsTarget = HttpsServer.create(new InetSocketAddress(InetAddress.getLoopbackAddress(), 0), 0);
        tlsTarget.setHttpsConfigurator(new HttpsConfigurator(serverContext));
        register(tlsTarget);
        tlsTarget.start();
    }

    @AfterEach
    void tearDown() throws Exception {
        proxy.close();
        plainTarget.stop(0);
        tlsTarget.stop(0);
    }

    private void execute_shouldAnswerProxyChallengeWithBasicCredentials(String scheme) throws Exception {
        var url = url(scheme, "/echo");

        var response = client(USERNAME, PASSWORD).execute(post(url, "{\"ping\":true}"));

        assertThat(response.statusCode()).isEqualTo(200);
        assertThat(response.body()).isEqualTo("echo:{\"ping\":true}");
        assertThat(proxy.challenges()).isPositive();
        assertThat(proxy.authenticatedRequests()).containsExactly(expectedProxyRequest(scheme, "/echo"));
    }

    private void stream_shouldAnswerProxyChallengeWithBasicCredentials(String scheme) throws Exception {
        var events = new CopyOnWriteArrayList<String>();
        var errors = new CopyOnWriteArrayList<Throwable>();
        var closed = new CountDownLatch(1);

        client(USERNAME, PASSWORD).execute(post(url(scheme, "/stream"), "{}"), new DefaultServerSentEventParser(), new ServerSentEventListener() {
            @Override
            public void onEvent(ServerSentEvent event) {
                events.add(event.data());
            }

            @Override
            public void onError(Throwable error) {
                errors.add(error);
                closed.countDown();
            }

            @Override
            public void onClose() {
                closed.countDown();
            }
        });

        assertThat(closed.await(10, TimeUnit.SECONDS)).isTrue();
        assertThat(errors).isEmpty();
        assertThat(events).containsExactly("one", "two");
        assertThat(proxy.challenges()).isPositive();
        assertThat(proxy.authenticatedRequests()).containsExactly(expectedProxyRequest(scheme, "/stream"));
    }

    private void execute_shouldReportProxyAuthenticationFailureWithoutLeakingCredentials(String scheme) {
        var client = client(USERNAME, "wrong-secret");

        assertThatThrownBy(() -> client.execute(post(url(scheme, "/echo"), "{}")))
            .isInstanceOfSatisfying(HttpException.class, e ->
            {
                assertThat(e.statusCode()).isEqualTo(407);
                assertThat(e.getMessage())
                    .contains("Proxy authentication failed for 127.0.0.1:" + proxy.port())
                    .doesNotContain("wrong-secret")
                    .doesNotContain(USERNAME);
            });
        assertThat(proxy.authenticatedRequests()).isEmpty();
    }

    private void execute_shouldMapTargetErrorToHttpException(String scheme) {
        var client = client(USERNAME, PASSWORD);

        assertThatThrownBy(() -> client.execute(post(url(scheme, "/error"), "{}")))
            .isInstanceOfSatisfying(HttpException.class, e ->
            {
                assertThat(e.statusCode()).isEqualTo(500);
                assertThat(e.getMessage()).contains("boom");
            });
    }

    private void execute_shouldApplyReadTimeout(String scheme) {
        var client = new ApacheHttpClientBuilder()
            .proxy(new ProxySettings(Proxy.Type.HTTP, "127.0.0.1", proxy.port(), USERNAME, PASSWORD))
            .sslContext(clientSslContext)
            .readTimeout(Duration.ofMillis(300))
            .build();

        assertThatThrownBy(() -> client.execute(post(url(scheme, "/slow"), "{}")))
            .isInstanceOf(TimeoutException.class);
    }

    @Test
    void build_shouldRejectCredentialsOnSocksProxy() {
        var builder = new ApacheHttpClientBuilder().proxy(new ProxySettings(Proxy.Type.SOCKS, "127.0.0.1", 1080, USERNAME, PASSWORD));

        assertThatThrownBy(builder::build)
            .isInstanceOf(IllegalArgumentException.class)
            .hasMessageContaining("not supported with a SOCKS proxy");
    }

    @Test
    void execute_shouldAnswerProxyChallengeWithBasicCredentials_http() throws Exception {
        execute_shouldAnswerProxyChallengeWithBasicCredentials("http");
    }

    @Test
    void execute_shouldAnswerProxyChallengeWithBasicCredentials_https() throws Exception {
        execute_shouldAnswerProxyChallengeWithBasicCredentials("https");
    }

    @Test
    void stream_shouldAnswerProxyChallengeWithBasicCredentials_http() throws Exception {
        stream_shouldAnswerProxyChallengeWithBasicCredentials("http");
    }

    @Test
    void stream_shouldAnswerProxyChallengeWithBasicCredentials_https() throws Exception {
        stream_shouldAnswerProxyChallengeWithBasicCredentials("https");
    }

    @Test
    void execute_shouldReportProxyAuthenticationFailureWithoutLeakingCredentials_http() {
        execute_shouldReportProxyAuthenticationFailureWithoutLeakingCredentials("http");
    }

    @Test
    void execute_shouldReportProxyAuthenticationFailureWithoutLeakingCredentials_https() {
        execute_shouldReportProxyAuthenticationFailureWithoutLeakingCredentials("https");
    }

    @Test
    void execute_shouldMapTargetErrorToHttpException_http() {
        execute_shouldMapTargetErrorToHttpException("http");
    }

    @Test
    void execute_shouldMapTargetErrorToHttpException_https() {
        execute_shouldMapTargetErrorToHttpException("https");
    }

    @Test
    void execute_shouldApplyReadTimeout_http() {
        execute_shouldApplyReadTimeout("http");
    }

    @Test
    void execute_shouldApplyReadTimeout_https() {
        execute_shouldApplyReadTimeout("https");
    }

    private ApacheHttpClient client(String username, String password) {
        return new ApacheHttpClientBuilder()
            .proxy(new ProxySettings(Proxy.Type.HTTP, "127.0.0.1", proxy.port(), username, password))
            .sslContext(clientSslContext)
            .build();
    }

    private HttpRequest post(String url, String body) {
        return HttpRequest.builder().method(HttpMethod.POST).url(url).addHeader("Content-Type", "application/json").body(body).build();
    }

    private String url(String scheme, String path) {
        var port = "https".equals(scheme) ? tlsTarget.getAddress().getPort() : plainTarget.getAddress().getPort();
        return scheme + "://localhost:" + port + path;
    }

    private String expectedProxyRequest(String scheme, String path) {
        return "https".equals(scheme)
            ? "CONNECT localhost:" + tlsTarget.getAddress().getPort()
            : "POST http://localhost:" + plainTarget.getAddress().getPort() + path;
    }

    private static void register(HttpServer server) {
        server.createContext("/echo", exchange ->
        {
            var response = ("echo:" + new String(exchange.getRequestBody().readAllBytes(), StandardCharsets.UTF_8)).getBytes(StandardCharsets.UTF_8);
            exchange.sendResponseHeaders(200, response.length);
            exchange.getResponseBody().write(response);
            exchange.close();
        });
        server.createContext("/stream", exchange ->
        {
            exchange.getRequestBody().readAllBytes();
            exchange.getResponseHeaders().add("Content-Type", "text/event-stream");
            exchange.sendResponseHeaders(200, 0);
            exchange.getResponseBody().write("data: one\n\ndata: two\n\n".getBytes(StandardCharsets.UTF_8));
            exchange.close();
        });
        server.createContext("/error", exchange ->
        {
            var response = "boom".getBytes(StandardCharsets.UTF_8);
            exchange.sendResponseHeaders(500, response.length);
            exchange.getResponseBody().write(response);
            exchange.close();
        });
        server.createContext("/slow", exchange ->
        {
            try {
                Thread.sleep(2000);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
            exchange.sendResponseHeaders(200, -1);
            exchange.close();
        });
    }
}
