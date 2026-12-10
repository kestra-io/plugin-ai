package io.kestra.plugin.ai.http;

import java.io.ByteArrayOutputStream;
import java.io.Closeable;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.net.URI;
import java.nio.charset.StandardCharsets;
import java.util.Base64;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Minimal in-process forward proxy that answers 407 until the expected Basic {@code Proxy-Authorization}
 * arrives, then forwards plain HTTP requests or tunnels {@code CONNECT}.
 */
final class AuthenticatingProxy implements Closeable {
    private final ServerSocket server;
    private final String expectedAuthorization;
    private final boolean refuseTunnels;
    private final AtomicInteger challenges = new AtomicInteger();
    private final List<String> authenticatedRequests = new CopyOnWriteArrayList<>();

    AuthenticatingProxy(String username, String password) throws IOException {
        this(username, password, false);
    }

    /**
     * With {@code refuseTunnels}, a CONNECT is recorded then answered 502 so no real host is contacted;
     * null credentials make the proxy accept every request without a challenge.
     */
    AuthenticatingProxy(String username, String password, boolean refuseTunnels) throws IOException {
        this.server = new ServerSocket(0, 50, InetAddress.getLoopbackAddress());
        this.refuseTunnels = refuseTunnels;
        this.expectedAuthorization = username == null ? null : "Basic " + Base64.getEncoder().encodeToString((username + ":" + password).getBytes(StandardCharsets.UTF_8));
        Thread.ofVirtual().name("test-proxy-accept").start(this::acceptLoop);
    }

    int port() {
        return server.getLocalPort();
    }

    int challenges() {
        return challenges.get();
    }

    List<String> authenticatedRequests() {
        return authenticatedRequests;
    }

    @Override
    public void close() throws IOException {
        server.close();
    }

    private void acceptLoop() {
        while (!server.isClosed()) {
            try {
                var client = server.accept();
                Thread.ofVirtual().name("test-proxy-conn").start(() -> handle(client));
            } catch (IOException e) {
                return;
            }
        }
    }

    private void handle(Socket client) {
        try (client) {
            var in = client.getInputStream();
            var out = client.getOutputStream();
            while (true) {
                var head = readHead(in);
                if (head == null) {
                    return;
                }
                var lines = head.split("\r\n");
                var requestLine = lines[0].split(" ");
                var contentLength = 0;
                String authorization = null;
                for (var i = 1; i < lines.length; i++) {
                    var header = lines[i].toLowerCase(Locale.ROOT);
                    if (header.startsWith("content-length:")) {
                        contentLength = Integer.parseInt(header.substring("content-length:".length()).trim());
                    } else if (header.startsWith("proxy-authorization:")) {
                        authorization = lines[i].substring("proxy-authorization:".length()).trim();
                    }
                }
                var body = in.readNBytes(contentLength);

                if (expectedAuthorization != null && !expectedAuthorization.equals(authorization)) {
                    challenges.incrementAndGet();
                    out.write("HTTP/1.1 407 Proxy Authentication Required\r\nProxy-Authenticate: Basic realm=\"test\"\r\nContent-Length: 0\r\n\r\n".getBytes(StandardCharsets.US_ASCII));
                    out.flush();
                    continue;
                }

                authenticatedRequests.add(requestLine[0] + " " + requestLine[1]);
                if ("CONNECT".equals(requestLine[0]) && refuseTunnels) {
                    out.write("HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n".getBytes(StandardCharsets.US_ASCII));
                    out.flush();
                } else if ("CONNECT".equals(requestLine[0])) {
                    tunnel(client, requestLine[1]);
                } else {
                    forward(out, requestLine, lines, body);
                }
                return;
            }
        } catch (IOException ignored) {
            // connection closed by the client
        }
    }

    private void tunnel(Socket client, String authority) throws IOException {
        var separator = authority.lastIndexOf(':');
        try (var target = new Socket(authority.substring(0, separator), Integer.parseInt(authority.substring(separator + 1)))) {
            client.getOutputStream().write("HTTP/1.1 200 Connection Established\r\n\r\n".getBytes(StandardCharsets.US_ASCII));
            client.getOutputStream().flush();
            var upstream = Thread.ofVirtual().start(() -> pump(client, target));
            pump(target, client);
            upstream.join();
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
    }

    private static void pump(Socket from, Socket to) {
        try {
            from.getInputStream().transferTo(to.getOutputStream());
            to.getOutputStream().flush();
            to.shutdownOutput();
        } catch (IOException ignored) {
            // the other side closed
        }
    }

    private void forward(OutputStream clientOut, String[] requestLine, String[] lines, byte[] body) throws IOException {
        var uri = URI.create(requestLine[1]);
        var path = uri.getRawPath() + (uri.getRawQuery() == null ? "" : "?" + uri.getRawQuery());
        try (var target = new Socket(uri.getHost(), uri.getPort() == -1 ? 80 : uri.getPort())) {
            var request = new ByteArrayOutputStream();
            request.write((requestLine[0] + " " + path + " HTTP/1.1\r\n").getBytes(StandardCharsets.US_ASCII));
            for (var i = 1; i < lines.length; i++) {
                var name = lines[i].toLowerCase(Locale.ROOT);
                if (!name.startsWith("proxy-authorization:") && !name.startsWith("connection:") && !name.startsWith("proxy-connection:") && !name.startsWith("upgrade:")) {
                    request.write((lines[i] + "\r\n").getBytes(StandardCharsets.US_ASCII));
                }
            }
            request.write("Connection: close\r\n\r\n".getBytes(StandardCharsets.US_ASCII));
            request.write(body);
            target.getOutputStream().write(request.toByteArray());
            target.getOutputStream().flush();
            target.getInputStream().transferTo(clientOut);
            clientOut.flush();
        }
    }

    private static String readHead(InputStream in) throws IOException {
        var head = new ByteArrayOutputStream();
        int read;
        while ((read = in.read()) != -1) {
            head.write(read);
            var size = head.size();
            if (size >= 4) {
                var bytes = head.toByteArray();
                if (bytes[size - 4] == '\r' && bytes[size - 3] == '\n' && bytes[size - 2] == '\r' && bytes[size - 1] == '\n') {
                    return new String(bytes, 0, size - 4, StandardCharsets.ISO_8859_1);
                }
            }
        }
        return null;
    }
}
