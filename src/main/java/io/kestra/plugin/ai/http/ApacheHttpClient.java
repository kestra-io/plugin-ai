package io.kestra.plugin.ai.http;

import java.io.FilterInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.net.InetSocketAddress;
import java.net.Proxy;
import java.net.SocketTimeoutException;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.apache.hc.client5.http.ConnectTimeoutException;
import org.apache.hc.client5.http.auth.AuthScope;
import org.apache.hc.client5.http.auth.StandardAuthScheme;
import org.apache.hc.client5.http.auth.UsernamePasswordCredentials;
import org.apache.hc.client5.http.config.ConnectionConfig;
import org.apache.hc.client5.http.config.RequestConfig;
import org.apache.hc.client5.http.impl.TunnelRefusedException;
import org.apache.hc.client5.http.impl.auth.BasicCredentialsProvider;
import org.apache.hc.client5.http.impl.classic.CloseableHttpClient;
import org.apache.hc.client5.http.impl.classic.HttpClients;
import org.apache.hc.client5.http.impl.io.PoolingHttpClientConnectionManagerBuilder;
import org.apache.hc.client5.http.ssl.SSLConnectionSocketFactoryBuilder;
import org.apache.hc.core5.http.ClassicHttpResponse;
import org.apache.hc.core5.http.Header;
import org.apache.hc.core5.http.HttpHost;
import org.apache.hc.core5.http.StreamClosedException;
import org.apache.hc.core5.http.io.SocketConfig;
import org.apache.hc.core5.http.io.entity.EntityUtils;
import org.apache.hc.core5.http.io.entity.StringEntity;
import org.apache.hc.core5.http.io.support.ClassicRequestBuilder;
import org.apache.hc.core5.util.Timeout;

import dev.langchain4j.exception.HttpException;
import dev.langchain4j.exception.TimeoutException;
import dev.langchain4j.http.client.HttpClient;
import dev.langchain4j.http.client.HttpRequest;
import dev.langchain4j.http.client.SuccessfulHttpResponse;
import dev.langchain4j.http.client.sse.ServerSentEventListener;
import dev.langchain4j.http.client.sse.ServerSentEventParser;

/**
 * langchain4j {@link HttpClient} on Apache HttpClient 5, with Basic proxy authentication
 * (including on {@code CONNECT}) scoped to the configured proxy only.
 */
public class ApacheHttpClient implements HttpClient, AutoCloseable {
    private static final int PROXY_AUTH_REQUIRED = 407;

    private final CloseableHttpClient delegate;
    private final ProxySettings proxy;

    ApacheHttpClient(ApacheHttpClientBuilder builder) {
        this.proxy = builder.proxy();

        var connectionManager = PoolingHttpClientConnectionManagerBuilder.create()
            .setDefaultConnectionConfig(ConnectionConfig.custom()
                .setConnectTimeout(toTimeout(builder.connectTimeout()))
                .setSocketTimeout(toTimeout(builder.readTimeout()))
                .build());

        if (builder.sslContext() != null) {
            connectionManager.setSSLSocketFactory(SSLConnectionSocketFactoryBuilder.create().setSslContext(builder.sslContext()).build());
        }

        var client = HttpClients.custom()
            .disableCookieManagement()
            .disableRedirectHandling()
            .disableAutomaticRetries()
            .disableContentCompression()
            .setDefaultRequestConfig(RequestConfig.custom()
                .setProxyPreferredAuthSchemes(List.of(StandardAuthScheme.BASIC))
                .build());

        if (proxy != null) {
            if (proxy.type() == Proxy.Type.SOCKS) {
                if (proxy.hasCredentials()) {
                    throw new IllegalArgumentException("`proxy.username` and `proxy.password` are not supported with a SOCKS proxy. Use an HTTP proxy, or remove the credentials.");
                }
                connectionManager.setDefaultSocketConfig(SocketConfig.custom()
                    .setSocksProxyAddress(new InetSocketAddress(proxy.host(), proxy.port()))
                    .build());
            } else {
                client.setProxy(new HttpHost("http", proxy.host(), proxy.port()));
                if (proxy.hasCredentials()) {
                    var credentials = new BasicCredentialsProvider();
                    credentials.setCredentials(
                        new AuthScope(proxy.host(), proxy.port()),
                        new UsernamePasswordCredentials(proxy.username(), proxy.password().toCharArray())
                    );
                    client.setDefaultCredentialsProvider(credentials);
                }
            }
        }

        this.delegate = client.setConnectionManager(connectionManager.build()).build();
    }

    @Override
    public SuccessfulHttpResponse execute(HttpRequest request) throws HttpException {
        try {
            return delegate.execute(toApacheRequest(request), response -> {
                var body = readBody(response);
                failIfUnsuccessful(response.getCode(), body);
                return toResponse(response, body);
            });
        } catch (IOException e) {
            throw translate(e);
        }
    }

    @Override
    public void execute(HttpRequest request, ServerSentEventParser parser, ServerSentEventListener listener) {
        Thread.ofVirtual().name("ai-http-sse").start(() -> {
            try {
                delegate.execute(toApacheRequest(request), response -> {
                    if (response.getCode() / 100 != 2) {
                        failIfUnsuccessful(response.getCode(), readBody(response));
                    }
                    listener.onOpen(toResponse(response, new byte[0]));
                    if (response.getEntity() != null) {
                        try (var stream = new EofStickyInputStream(response.getEntity().getContent())) {
                            parser.parse(stream, listener);
                        }
                    }
                    listener.onClose();
                    return null;
                });
            } catch (IOException e) {
                listener.onError(translate(e));
            } catch (RuntimeException e) {
                listener.onError(e);
            }
        });
    }

    @Override
    public void close() throws IOException {
        delegate.close();
    }

    // Apache closes a chunked body at its last chunk and throws on a further read, whereas the SSE parser may read again after EOF.
    private static final class EofStickyInputStream extends FilterInputStream {
        private boolean eof;

        private EofStickyInputStream(InputStream in) {
            super(in);
        }

        @Override
        public int read() throws IOException {
            if (eof) {
                return -1;
            }
            try {
                var read = super.read();
                eof = read == -1;
                return read;
            } catch (StreamClosedException e) {
                eof = true;
                return -1;
            }
        }

        @Override
        public int read(byte[] buffer, int offset, int length) throws IOException {
            if (eof) {
                return -1;
            }
            try {
                var read = super.read(buffer, offset, length);
                eof = read == -1;
                return read;
            } catch (StreamClosedException e) {
                eof = true;
                return -1;
            }
        }
    }

    private static byte[] readBody(ClassicHttpResponse response) throws IOException {
        return response.getEntity() == null ? new byte[0] : EntityUtils.toByteArray(response.getEntity());
    }

    private static Timeout toTimeout(Duration duration) {
        return duration == null || duration.isZero() ? Timeout.DISABLED : Timeout.ofMilliseconds(duration.toMillis());
    }

    private static org.apache.hc.core5.http.ClassicHttpRequest toApacheRequest(HttpRequest request) {
        if (!request.formDataFields().isEmpty() || !request.formDataFiles().isEmpty()) {
            throw new UnsupportedOperationException("Multipart form data requests are not supported when a `proxy` is configured.");
        }

        var builder = ClassicRequestBuilder.create(request.method().name()).setUri(request.url());
        request.headers().forEach((name, values) -> values.forEach(value -> builder.addHeader(name, value)));
        if (request.body() != null) {
            builder.setEntity(new StringEntity(request.body(), StandardCharsets.UTF_8));
        }
        return builder.build();
    }

    private static SuccessfulHttpResponse toResponse(ClassicHttpResponse response, byte[] body) {
        var headers = new LinkedHashMap<String, List<String>>();
        for (Header header : response.getHeaders()) {
            headers.computeIfAbsent(header.getName(), name -> new ArrayList<>()).add(header.getValue());
        }
        return SuccessfulHttpResponse.builder()
            .statusCode(response.getCode())
            .headers(Map.copyOf(headers))
            .body(body)
            .build();
    }

    private void failIfUnsuccessful(int status, byte[] body) {
        if (status / 100 == 2) {
            return;
        }
        if (status == PROXY_AUTH_REQUIRED) {
            throw proxyAuthenticationFailed();
        }
        throw new HttpException(status, new String(body, StandardCharsets.UTF_8));
    }

    private HttpException proxyAuthenticationFailed() {
        var target = proxy == null ? "the proxy" : proxy.host() + ":" + proxy.port();
        return new HttpException(PROXY_AUTH_REQUIRED, "Proxy authentication failed for " + target + ". Check `proxy.username` and `proxy.password`.");
    }

    private RuntimeException translate(IOException e) {
        if (e instanceof SocketTimeoutException || e instanceof ConnectTimeoutException) {
            return new TimeoutException(e);
        }
        var cause = e.getCause();
        if (cause instanceof TunnelRefusedException refused && refused.getResponse() != null) {
            return refused.getResponse().getCode() == PROXY_AUTH_REQUIRED
                ? proxyAuthenticationFailed()
                : new HttpException(refused.getResponse().getCode(), "The proxy refused to open a tunnel: " + refused.getResponseMessage());
        }
        return new RuntimeException(e);
    }
}
