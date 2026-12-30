package io.kestra.plugin.ai.http;

import java.time.Duration;

import javax.net.ssl.SSLContext;

import io.kestra.core.exceptions.IllegalVariableEvaluationException;
import io.kestra.core.http.client.configurations.ProxyConfiguration;
import io.kestra.core.runners.RunContext;

import dev.langchain4j.http.client.HttpClientBuilder;

/**
 * langchain4j {@link HttpClientBuilder} backed by Apache HttpClient 5, used when a proxy is configured
 * because the JDK client cannot send Basic {@code Proxy-Authorization} on an HTTPS {@code CONNECT}.
 */
public class ApacheHttpClientBuilder implements HttpClientBuilder {
    private Duration connectTimeout;
    private Duration readTimeout;
    private ProxySettings proxy;
    private SSLContext sslContext;

    /**
     * Returns a builder routed through the proxy, or {@code null} when no proxy applies so callers keep the library default.
     */
    public static ApacheHttpClientBuilder forProxy(RunContext runContext, ProxyConfiguration proxy) throws IllegalVariableEvaluationException {
        var rProxy = ProxySettings.render(runContext, proxy);
        return rProxy == null ? null : new ApacheHttpClientBuilder().proxy(rProxy);
    }

    @Override
    public Duration connectTimeout() {
        return connectTimeout;
    }

    @Override
    public ApacheHttpClientBuilder connectTimeout(Duration connectTimeout) {
        this.connectTimeout = connectTimeout;
        return this;
    }

    @Override
    public Duration readTimeout() {
        return readTimeout;
    }

    @Override
    public ApacheHttpClientBuilder readTimeout(Duration readTimeout) {
        this.readTimeout = readTimeout;
        return this;
    }

    public ProxySettings proxy() {
        return proxy;
    }

    public ApacheHttpClientBuilder proxy(ProxySettings proxy) {
        this.proxy = proxy;
        return this;
    }

    public SSLContext sslContext() {
        return sslContext;
    }

    public ApacheHttpClientBuilder sslContext(SSLContext sslContext) {
        this.sslContext = sslContext;
        return this;
    }

    @Override
    public ApacheHttpClient build() {
        return new ApacheHttpClient(this);
    }
}
