package io.kestra.plugin.ai.http;

import java.net.Proxy;

import io.kestra.core.exceptions.IllegalVariableEvaluationException;
import io.kestra.core.http.client.configurations.ProxyConfiguration;
import io.kestra.core.runners.RunContext;

import org.apache.commons.lang3.StringUtils;

/**
 * Rendered, immutable view of a {@link ProxyConfiguration}, shared by every client family.
 * {@link #toString()} never prints the credentials.
 */
public record ProxySettings(Proxy.Type type, String host, int port, String username, String password) {
    public static final String DESCRIPTION = """
        Proxy used to reach the service. \
        Set `type` to `HTTP` (or `SOCKS`, accepted only without credentials): it defaults to `DIRECT`, which means no proxy. \
        Basic proxy authentication is supported for HTTP proxies, also on HTTPS targets: set `username` and `password` together, with the password stored as a Kestra secret. \
        Not set by default, in which case requests go directly to the service.""";

    public static final String DESCRIPTION_HTTP_ONLY = """
        HTTP proxy used to reach the service; `SOCKS` is not supported. \
        Set `type` to `HTTP`: it defaults to `DIRECT`, which means no proxy. \
        Basic proxy authentication is supported: set `username` and `password` together, with the password stored as a Kestra secret. \
        Not set by default, in which case requests go directly to the service.""";

    public static final String EXAMPLE = """
        type: HTTP
        address: proxy.example.com
        port: 3128
        username: "{{ secret('PROXY_USERNAME') }}"
        password: "{{ secret('PROXY_PASSWORD') }}"
        """;

    public boolean hasCredentials() {
        return username != null;
    }

    /**
     * Renders the configuration, or returns {@code null} when no proxy applies (absent or {@code DIRECT}).
     */
    public static ProxySettings render(RunContext runContext, ProxyConfiguration proxy) throws IllegalVariableEvaluationException {
        if (proxy == null) {
            return null;
        }

        var rType = runContext.render(proxy.getType()).as(Proxy.Type.class).orElse(Proxy.Type.DIRECT);
        if (rType == Proxy.Type.DIRECT) {
            if (runContext.render(proxy.getAddress()).as(String.class).filter(StringUtils::isNotBlank).isPresent()) {
                runContext.logger().warn("`proxy.address` is set but `proxy.type` is DIRECT (the default), so requests go directly. Set `proxy.type` to HTTP or SOCKS to use the proxy.");
            }
            return null;
        }

        var rHost = runContext.render(proxy.getAddress()).as(String.class).orElse(null);
        if (StringUtils.isBlank(rHost)) {
            throw new IllegalArgumentException("`proxy.address` is required when `proxy` is set. Set the proxy host name, or remove `proxy`.");
        }

        var rPort = runContext.render(proxy.getPort()).as(Integer.class)
            .orElseThrow(() -> new IllegalArgumentException("`proxy.port` is required when `proxy.address` is set."));

        var rUsername = runContext.render(proxy.getUsername()).as(String.class).filter(StringUtils::isNotEmpty).orElse(null);
        var rPassword = runContext.render(proxy.getPassword()).as(String.class).filter(StringUtils::isNotEmpty).orElse(null);
        if ((rUsername == null) != (rPassword == null)) {
            throw new IllegalArgumentException("`proxy.username` and `proxy.password` must be set together. Set both, or neither for an unauthenticated proxy.");
        }

        return new ProxySettings(rType, rHost, rPort, rUsername, rPassword);
    }

    /**
     * Fails fast for a client that cannot honor the proxy, rather than silently going direct.
     */
    public static void rejectUnsupported(RunContext runContext, ProxyConfiguration proxy, String client, String hint) throws IllegalVariableEvaluationException {
        if (render(runContext, proxy) != null) {
            throw new IllegalArgumentException("`proxy` is not supported by " + client + ": " + hint + " Remove `proxy` to connect directly.");
        }
    }

    @Override
    public String toString() {
        return "ProxySettings[type=" + type + ", host=" + host + ", port=" + port + ", credentials=" + (hasCredentials() ? "***" : "none") + "]";
    }
}
