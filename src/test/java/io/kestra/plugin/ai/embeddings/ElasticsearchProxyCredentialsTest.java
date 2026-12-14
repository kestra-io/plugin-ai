package io.kestra.plugin.ai.embeddings;

import java.net.Proxy;
import java.util.List;
import java.util.Map;

import org.apache.http.auth.AuthScope;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Execution;
import org.junit.jupiter.api.parallel.ExecutionMode;
import org.junit.jupiter.api.parallel.ResourceLock;

import io.kestra.core.context.TestRunContextFactory;
import io.kestra.core.http.client.configurations.ProxyConfiguration;
import io.kestra.core.junit.annotations.KestraTest;
import io.kestra.core.models.property.Property;
import io.kestra.plugin.ai.http.ProxySettings;

import jakarta.inject.Inject;

import static org.assertj.core.api.Assertions.assertThat;

@Execution(ExecutionMode.SAME_THREAD)
@ResourceLock("kestra-h2-flyway")
@KestraTest
class ElasticsearchProxyCredentialsTest {
    private static final int PROXY_PORT = 3128;

    @Inject
    private TestRunContextFactory runContextFactory;

    @Test
    void shouldNotHandClusterCredentialsToTheProxy() throws Exception {
        var runContext = runContextFactory.of(Map.of());
        var connection = connection(proxy("proxy-user", "proxy-secret"));

        var credentials = connection.credentialsProvider(runContext, ProxySettings.render(runContext, connection.getProxy()));

        assertThat(credentials.getCredentials(new AuthScope("127.0.0.1", PROXY_PORT)).getUserPrincipal().getName()).isEqualTo("proxy-user");
        assertThat(credentials.getCredentials(new AuthScope("es.example.com", 9200)).getUserPrincipal().getName()).isEqualTo("elastic");
        assertThat(credentials.getCredentials(new AuthScope("unrelated.example.com", 8080))).isNull();
    }

    @Test
    void shouldNotResolveClusterCredentialsForAnUnauthenticatedProxy() throws Exception {
        var runContext = runContextFactory.of(Map.of());
        var connection = connection(proxy(null, null));

        var credentials = connection.credentialsProvider(runContext, ProxySettings.render(runContext, connection.getProxy()));

        assertThat(credentials.getCredentials(new AuthScope("127.0.0.1", PROXY_PORT))).isNull();
        assertThat(credentials.getCredentials(new AuthScope("es.example.com", 9200))).isNotNull();
    }

    @Test
    void shouldKeepAnyScopeWithoutProxy() throws Exception {
        var runContext = runContextFactory.of(Map.of());

        var credentials = connection(null).credentialsProvider(runContext, null);

        assertThat(credentials.getCredentials(new AuthScope("anywhere.example.com", 1234))).isNotNull();
    }

    private static ProxyConfiguration proxy(String username, String password) {
        var builder = ProxyConfiguration.builder()
            .type(Property.ofValue(Proxy.Type.HTTP))
            .address(Property.ofValue("127.0.0.1"))
            .port(Property.ofValue(PROXY_PORT));
        if (username != null) {
            builder.username(Property.ofValue(username)).password(Property.ofValue(password));
        }
        return builder.build();
    }

    private static Elasticsearch.ElasticsearchConnection connection(ProxyConfiguration proxy) {
        return Elasticsearch.ElasticsearchConnection.builder()
            .hosts(List.of("https://es.example.com:9200"))
            .basicAuth(Elasticsearch.ElasticsearchConnection.BasicAuth.builder()
                .username(Property.ofValue("elastic"))
                .password(Property.ofValue("es-secret"))
                .build())
            .proxy(proxy)
            .build();
    }
}
