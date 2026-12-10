package io.kestra.plugin.ai.provider;

import java.net.Proxy;
import java.security.KeyPairGenerator;
import java.time.Duration;
import java.util.List;

import org.junit.jupiter.api.Test;

import com.google.auth.http.HttpTransportFactory;
import com.google.auth.oauth2.AccessToken;
import com.google.auth.oauth2.ComputeEngineCredentials;
import com.google.auth.oauth2.GoogleCredentials;
import com.google.auth.oauth2.ImpersonatedCredentials;
import com.google.auth.oauth2.ServiceAccountCredentials;
import com.google.auth.oauth2.UserCredentials;

import io.kestra.plugin.ai.http.ProxySettings;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

class VertexAIProxyClientTest {
    private static HttpTransportFactory failingWith(String marker) {
        return () ->
        {
            throw new IllegalStateException(marker);
        };
    }

    @Test
    void throughProxy_shouldRebuildServiceAccountCredentialsOnTheProxyTransport() throws Exception {
        var generator = KeyPairGenerator.getInstance("RSA");
        generator.initialize(2048);
        var original = ServiceAccountCredentials.newBuilder()
            .setClientEmail("sa@project.iam.gserviceaccount.com")
            .setClientId("1")
            .setPrivateKey(generator.generateKeyPair().getPrivate())
            .setPrivateKeyId("key-id")
            .setScopes(List.of("https://www.googleapis.com/auth/cloud-platform"))
            .setHttpTransportFactory(failingWith("original"))
            .build();

        var rebuilt = VertexAIProxyClient.throughProxy(original, failingWith("proxied"));

        assertThat(rebuilt).isInstanceOf(ServiceAccountCredentials.class).isNotSameAs(original);
        assertThat(((ServiceAccountCredentials) rebuilt).getClientEmail()).isEqualTo("sa@project.iam.gserviceaccount.com");
        assertThatThrownBy(rebuilt::refresh).hasStackTraceContaining("proxied");
    }

    @Test
    void throughProxy_shouldRebuildUserCredentialsOnTheProxyTransport() {
        var original = UserCredentials.newBuilder()
            .setClientId("client")
            .setClientSecret("secret")
            .setRefreshToken("refresh")
            .setHttpTransportFactory(failingWith("original"))
            .build();

        var rebuilt = VertexAIProxyClient.throughProxy(original, failingWith("proxied"));

        assertThat(rebuilt).isInstanceOf(UserCredentials.class).isNotSameAs(original);
        assertThat(((UserCredentials) rebuilt).getRefreshToken()).isEqualTo("refresh");
        assertThatThrownBy(rebuilt::refresh).hasStackTraceContaining("proxied");
    }

    @Test
    void throughProxy_shouldRebuildImpersonatedCredentialsAndTheirSource() {
        var source = UserCredentials.newBuilder()
            .setClientId("client")
            .setClientSecret("secret")
            .setRefreshToken("refresh")
            .setHttpTransportFactory(failingWith("original"))
            .build();
        var original = ImpersonatedCredentials.create(
            source, "target@project.iam.gserviceaccount.com", null, List.of("https://www.googleapis.com/auth/cloud-platform"), 300, failingWith("original")
        );

        var rebuilt = VertexAIProxyClient.throughProxy(original, failingWith("proxied"));

        assertThat(rebuilt).isInstanceOf(ImpersonatedCredentials.class).isNotSameAs(original);
        var impersonated = (ImpersonatedCredentials) rebuilt;
        assertThat(impersonated.getSourceCredentials()).isInstanceOf(UserCredentials.class).isNotSameAs(source);
        assertThatThrownBy(impersonated::refresh).hasStackTraceContaining("proxied");
    }

    @Test
    void throughProxy_shouldLeaveComputeEngineCredentialsUntouched() {
        var credentials = ComputeEngineCredentials.create();

        assertThat(VertexAIProxyClient.throughProxy(credentials, failingWith("proxied"))).isSameAs(credentials);
    }

    @Test
    void throughProxy_shouldFailFastForOtherCredentialTypes() {
        var credentials = GoogleCredentials.create(new AccessToken("token", null));

        assertThatThrownBy(() -> VertexAIProxyClient.throughProxy(credentials, failingWith("proxied")))
            .isInstanceOf(IllegalArgumentException.class)
            .hasMessageContaining("`proxy` is not supported by provider GoogleVertexAI")
            .hasMessageContaining("serviceAccount");
    }

    @Test
    void create_shouldRejectSocks() {
        var socks = new ProxySettings(Proxy.Type.SOCKS, "127.0.0.1", 1080, null, null);

        assertThatThrownBy(() -> VertexAIProxyClient.create(socks, GoogleCredentials.create(new AccessToken("token", null)), "project", "us-central1", Duration.ofSeconds(5), null))
            .isInstanceOf(IllegalArgumentException.class)
            .hasMessageContaining("SOCKS");
    }
}
