package io.kestra.plugin.ai.provider;

import java.net.Proxy;
import java.time.Duration;

import org.apache.commons.lang3.StringUtils;
import org.apache.http.HttpHost;
import org.apache.http.auth.AuthScope;
import org.apache.http.auth.UsernamePasswordCredentials;
import org.apache.http.impl.client.BasicCredentialsProvider;
import org.apache.http.impl.conn.DefaultProxyRoutePlanner;

import com.google.api.client.http.apache.v2.ApacheHttpTransport;
import com.google.auth.http.HttpTransportFactory;
import com.google.auth.oauth2.ComputeEngineCredentials;
import com.google.auth.oauth2.GoogleCredentials;
import com.google.auth.oauth2.ImpersonatedCredentials;
import com.google.auth.oauth2.ServiceAccountCredentials;
import com.google.auth.oauth2.UserCredentials;
import com.google.genai.Client;
import com.google.genai.types.ClientOptions;
import com.google.genai.types.HttpOptions;
import com.google.genai.types.ProxyOptions;
import com.google.genai.types.ProxyType;

import io.kestra.plugin.ai.http.ProxySettings;

/**
 * Builds the google-genai client for Vertex AI behind a proxy: the genai client carries the model calls and
 * the OAuth credentials carry the token calls, which use the JDK transport (no Basic proxy auth over HTTPS)
 * unless rebuilt on an Apache transport.
 */
final class VertexAIProxyClient {
    private VertexAIProxyClient() {
    }

    static Client create(ProxySettings proxy, GoogleCredentials credentials, String projectId, String location, Duration timeout, String apiEndpoint) {
        if (proxy.type() == Proxy.Type.SOCKS) {
            throw new IllegalArgumentException("`proxy.type: SOCKS` is not supported by provider GoogleVertexAI. Use an HTTP proxy, or remove `proxy`.");
        }

        var proxyOptions = ProxyOptions.builder()
            .type(ProxyType.Known.HTTP)
            .host(proxy.host())
            .port(proxy.port());
        if (proxy.hasCredentials()) {
            proxyOptions.username(proxy.username()).password(proxy.password());
        }

        var httpOptions = HttpOptions.builder().timeout((int) timeout.toMillis());
        if (StringUtils.isNotEmpty(apiEndpoint)) {
            httpOptions.baseUrl(apiEndpoint);
        }

        return Client.builder()
            .httpOptions(httpOptions.build())
            .vertexAI(true)
            .credentials(throughProxy(credentials, transportFactory(proxy)))
            .project(projectId)
            .location(location)
            .clientOptions(ClientOptions.builder().proxyOptions(proxyOptions).build())
            .build();
    }

    static HttpTransportFactory transportFactory(ProxySettings proxy) {
        return () ->
        {
            var proxyHost = new HttpHost(proxy.host(), proxy.port());
            var client = ApacheHttpTransport.newDefaultHttpClientBuilder().setRoutePlanner(new DefaultProxyRoutePlanner(proxyHost));
            if (proxy.hasCredentials()) {
                var credentialsProvider = new BasicCredentialsProvider();
                credentialsProvider.setCredentials(new AuthScope(proxyHost), new UsernamePasswordCredentials(proxy.username(), proxy.password()));
                client.setDefaultCredentialsProvider(credentialsProvider);
            }
            return new ApacheHttpTransport(client.build());
        };
    }

    static GoogleCredentials throughProxy(GoogleCredentials credentials, HttpTransportFactory factory) {
        if (credentials instanceof ServiceAccountCredentials serviceAccount) {
            return serviceAccount.toBuilder().setHttpTransportFactory(factory).build();
        }
        if (credentials instanceof UserCredentials user) {
            return user.toBuilder().setHttpTransportFactory(factory).build();
        }
        if (credentials instanceof ImpersonatedCredentials impersonated) {
            return impersonated.toBuilder()
                .setSourceCredentials(throughProxy(impersonated.getSourceCredentials(), factory))
                .setHttpTransportFactory(factory)
                .build();
        }
        if (credentials instanceof ComputeEngineCredentials) {
            return credentials;
        }
        throw new IllegalArgumentException(
            "`proxy` is not supported by provider GoogleVertexAI with " + credentials.getClass().getSimpleName() +
                ": its token calls cannot be routed through a proxy. Use a service account key (`serviceAccount`) or impersonation, or remove `proxy`."
        );
    }
}
