package io.kestra.plugin.ai.http;

import java.net.Proxy;
import java.time.Duration;
import java.util.List;
import java.util.Map;

import org.assertj.core.api.ThrowableAssert.ThrowingCallable;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.RegisterExtension;
import org.junit.jupiter.api.parallel.Execution;
import org.junit.jupiter.api.parallel.ExecutionMode;
import org.junit.jupiter.api.parallel.ResourceLock;

import com.github.tomakehurst.wiremock.junit5.WireMockExtension;

import io.kestra.core.context.TestRunContextFactory;
import io.kestra.core.http.client.configurations.ProxyConfiguration;
import io.kestra.core.junit.annotations.KestraTest;
import io.kestra.core.models.property.Property;
import io.kestra.core.serializers.JacksonMapper;
import io.kestra.plugin.ai.completion.ChatCompletion;
import io.kestra.plugin.ai.domain.ChatConfiguration;
import io.kestra.plugin.ai.domain.ChatMessage;
import io.kestra.plugin.ai.domain.ChatMessageType;
import io.kestra.plugin.ai.langdock.ListModels;
import io.kestra.plugin.ai.provider.AmazonBedrock;
import io.kestra.plugin.ai.provider.DashScope;
import io.kestra.plugin.ai.provider.GoogleVertexAI;
import io.kestra.plugin.ai.provider.Langdock;
import io.kestra.plugin.ai.provider.LocalAI;
import io.kestra.plugin.ai.provider.Onnx;
import io.kestra.plugin.ai.provider.OpenAI;
import io.kestra.plugin.ai.provider.WatsonxAI;
import io.kestra.plugin.ai.provider.ZhiPuAI;

import jakarta.inject.Inject;

import static com.github.tomakehurst.wiremock.client.WireMock.equalTo;
import static com.github.tomakehurst.wiremock.client.WireMock.get;
import static com.github.tomakehurst.wiremock.client.WireMock.okJson;
import static com.github.tomakehurst.wiremock.client.WireMock.post;
import static com.github.tomakehurst.wiremock.client.WireMock.postRequestedFor;
import static com.github.tomakehurst.wiremock.client.WireMock.urlPathEqualTo;
import static com.github.tomakehurst.wiremock.client.WireMock.urlPathMatching;
import static com.github.tomakehurst.wiremock.core.WireMockConfiguration.wireMockConfig;
import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

@Execution(ExecutionMode.SAME_THREAD)
@ResourceLock("kestra-h2-flyway")
@KestraTest
class ProviderProxyTest {
    private static final String USERNAME = "proxy-user";
    private static final String PASSWORD = "proxy-secret";
    private static final String CHAT_RESPONSE = """
        {
          "id": "chatcmpl-1",
          "object": "chat.completion",
          "model": "test-model",
          "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Hello through the proxy"}}],
          "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14}
        }""";

    @Inject
    private TestRunContextFactory runContextFactory;

    @RegisterExtension
    static WireMockExtension wireMock = WireMockExtension.newInstance()
        .options(wireMockConfig().dynamicPort())
        .build();

    private AuthenticatingProxy proxy;

    @BeforeEach
    void setUp() throws Exception {
        proxy = new AuthenticatingProxy(USERNAME, PASSWORD);
        wireMock.stubFor(post(urlPathMatching(".*/chat/completions")).willReturn(okJson(CHAT_RESPONSE)));
    }

    @AfterEach
    void tearDown() throws Exception {
        proxy.close();
    }

    @Test
    void contextTool_shouldSendItsRequestsThroughAuthenticatedProxy() throws Exception {
        try (var refusingProxy = new AuthenticatingProxy(USERNAME, PASSWORD, true)) {
            var provider = JacksonMapper.ofYaml().readValue(contextYaml("tool", refusingProxy.port()), io.kestra.plugin.ai.tool.ContextDevWebSearch.class);
            var tools = provider.tool(runContextFactory.of(Map.of()), Map.of());
            assertThatThrownBy(
                () -> tools.values().iterator().next().execute(
                    dev.langchain4j.agent.tool.ToolExecutionRequest.builder().name("searchWeb").arguments("{\"arg0\":\"native proxy query\"}").build(), null
                )
            ).hasMessageContaining("Context search returned HTTP 502").hasStackTraceContaining("Context search returned HTTP 502")
                .satisfies(e -> assertThat(e.toString()).doesNotContain(PASSWORD, USERNAME, "context-proxy-key"));
            assertThat(refusingProxy.challenges()).isPositive();
            assertThat(refusingProxy.authenticatedRequests()).contains("CONNECT api.context.dev:443");
        }
    }

    @Test
    void contextRetriever_shouldSendItsRequestsThroughAuthenticatedProxy() throws Exception {
        try (var refusingProxy = new AuthenticatingProxy(USERNAME, PASSWORD, true)) {
            var provider = JacksonMapper.ofYaml().readValue(contextYaml("retriever", refusingProxy.port()), io.kestra.plugin.ai.retriever.ContextDevWebSearch.class);
            var retriever = provider.contentRetriever(runContextFactory.of(Map.of()));
            assertThatThrownBy(() -> retriever.retrieve(dev.langchain4j.rag.query.Query.from("native proxy query")))
                .hasMessageContaining("Context search returned HTTP 502").satisfies(e -> assertThat(e.toString()).doesNotContain(PASSWORD, USERNAME, "context-proxy-key"));
            assertThat(refusingProxy.challenges()).isPositive();
            assertThat(refusingProxy.authenticatedRequests()).contains("CONNECT api.context.dev:443");
        }
    }

    private String contextYaml(String kind, int port) {
        return """
            type: io.kestra.plugin.ai.%s.ContextDevWebSearch
            apiKey: context-proxy-key
            proxy:
              type: HTTP
              address: 127.0.0.1
              port: %d
              username: proxy-user
              password: proxy-secret
            """.formatted(kind, port);
    }

    @Test
    void openAi_chatCompletion_shouldGoThroughAuthenticatedProxy() throws Exception {
        var task = ChatCompletion.builder()
            .messages(Property.ofValue(List.of(ChatMessage.builder().type(ChatMessageType.USER).content("Hello").build())))
            .provider(
                OpenAI.builder()
                    .type(OpenAI.class.getName())
                    .apiKey(Property.ofValue("test-key"))
                    .modelName(Property.ofValue("test-model"))
                    .baseUrl(Property.ofValue(wireMockUrl()))
                    .proxy(proxyConfiguration(PASSWORD))
                    .build()
            )
            .build();

        var output = task.run(runContextFactory.of(Map.of()));

        assertThat(output.getTextOutput()).contains("Hello through the proxy");
        assertThat(proxy.challenges()).isPositive();
        assertThat(proxy.authenticatedRequests()).containsExactly("POST " + wireMockUrl() + "/chat/completions");
        wireMock.verify(postRequestedFor(urlPathMatching(".*/chat/completions")).withHeader("Authorization", equalTo("Bearer test-key")));
    }

    @Test
    void openAi_chatCompletion_shouldFailClearlyWhenProxyCredentialsAreWrong() {
        var task = ChatCompletion.builder()
            .messages(Property.ofValue(List.of(ChatMessage.builder().type(ChatMessageType.USER).content("Hello").build())))
            .provider(
                OpenAI.builder()
                    .type(OpenAI.class.getName())
                    .apiKey(Property.ofValue("test-key"))
                    .modelName(Property.ofValue("test-model"))
                    .baseUrl(Property.ofValue(wireMockUrl()))
                    .proxy(proxyConfiguration("wrong-secret"))
                    .build()
            )
            .build();

        assertThatThrownBy(() -> task.run(runContextFactory.of(Map.of())))
            .hasStackTraceContaining("Proxy authentication failed for 127.0.0.1:" + proxy.port())
            .satisfies(e -> assertThat(String.valueOf(e) + e.getCause()).doesNotContain("wrong-secret"));
    }

    @Test
    void langdock_shouldForwardProxyToItsDelegate() throws Exception {
        var langdock = Langdock.builder()
            .type(Langdock.class.getName())
            .apiKey(Property.ofValue("test-key"))
            .modelName(Property.ofValue("test-model"))
            .baseUrl(Property.ofValue(wireMockUrl()))
            .proxy(proxyConfiguration(PASSWORD))
            .build();

        var model = langdock.chatModel(runContextFactory.of(Map.of()), ChatConfiguration.builder().build(), Duration.ofSeconds(10));

        assertThat(model.chat("Hello")).isEqualTo("Hello through the proxy");
        assertThat(proxy.authenticatedRequests()).hasSize(1);
    }

    @Test
    void langdockListModels_shouldGoThroughAuthenticatedProxy() throws Exception {
        wireMock.stubFor(get(urlPathEqualTo("/models")).willReturn(okJson("""
            {"object": "list", "data": [{"id": "gpt-5-mini", "object": "model", "created": 1700000000, "owned_by": "openai"}]}""")));

        var output = ListModels.builder()
            .id("list_models")
            .type(ListModels.class.getName())
            .apiKey(Property.ofValue("test-key"))
            .baseUrl(Property.ofValue(wireMockUrl()))
            .proxy(proxyConfiguration(PASSWORD))
            .build()
            .run(runContextFactory.of(Map.of()));

        assertThat(output.getModels()).extracting("id").containsExactly("gpt-5-mini");
        assertThat(proxy.challenges()).isPositive();
        assertThat(proxy.authenticatedRequests()).containsExactly("GET " + wireMockUrl() + "/models");
    }

    @Test
    void proxy_shouldDeserializeFromYamlAndRenderSecrets() throws Exception {
        var provider = JacksonMapper.ofYaml().readValue(
            """
                type: io.kestra.plugin.ai.provider.OpenAI
                modelName: gpt-5-mini
                apiKey: test-key
                proxy:
                  type: HTTP
                  address: proxy.example.com
                  port: 3128
                  username: "{{ inputs.proxyUser }}"
                  password: "{{ inputs.proxyPassword }}"
                """,
            OpenAI.class
        );

        var settings = ProxySettings.render(runContextFactory.of(Map.of("inputs", Map.of("proxyUser", USERNAME, "proxyPassword", PASSWORD))), provider.getProxy());

        assertThat(settings).isEqualTo(new ProxySettings(Proxy.Type.HTTP, "proxy.example.com", 3128, USERNAME, PASSWORD));
    }

    @Test
    void proxySettings_shouldRedactCredentials() throws Exception {
        var settings = ProxySettings.render(runContextFactory.of(Map.of()), proxyConfiguration(PASSWORD));

        assertThat(settings).isNotNull();
        assertThat(settings.toString())
            .contains("127.0.0.1", String.valueOf(proxy.port()))
            .doesNotContain(PASSWORD)
            .doesNotContain(USERNAME);
    }

    @Test
    void proxySettings_shouldTreatDirectAndAbsentProxyAsNoProxy() throws Exception {
        var runContext = runContextFactory.of(Map.of());

        assertThat(ProxySettings.render(runContext, null)).isNull();
        assertThat(ProxySettings.render(runContext, ProxyConfiguration.builder().type(Property.ofValue(Proxy.Type.DIRECT)).build())).isNull();
    }

    @Test
    void proxySettings_shouldRejectIncompleteConfiguration() {
        var runContext = runContextFactory.of(Map.of());
        var withoutPassword = ProxyConfiguration.builder()
            .type(Property.ofValue(Proxy.Type.HTTP))
            .address(Property.ofValue("proxy.example.com"))
            .port(Property.ofValue(3128))
            .username(Property.ofValue(USERNAME))
            .build();
        var withoutPort = ProxyConfiguration.builder().type(Property.ofValue(Proxy.Type.HTTP)).address(Property.ofValue("proxy.example.com")).build();
        var withoutAddress = ProxyConfiguration.builder().type(Property.ofValue(Proxy.Type.HTTP)).port(Property.ofValue(3128)).build();

        assertThatThrownBy(() -> ProxySettings.render(runContext, withoutPassword))
            .isInstanceOf(IllegalArgumentException.class)
            .hasMessageContaining("`proxy.username` and `proxy.password` must be set together");
        assertThatThrownBy(() -> ProxySettings.render(runContext, withoutPort))
            .isInstanceOf(IllegalArgumentException.class)
            .hasMessageContaining("`proxy.port` is required");
        assertThatThrownBy(() -> ProxySettings.render(runContext, withoutAddress))
            .isInstanceOf(IllegalArgumentException.class)
            .hasMessageContaining("`proxy.address` is required");
    }

    @Test
    void localAi_chatCompletion_shouldGoThroughAuthenticatedProxy() throws Exception {
        var task = ChatCompletion.builder()
            .messages(Property.ofValue(List.of(ChatMessage.builder().type(ChatMessageType.USER).content("Hello").build())))
            .provider(
                LocalAI.builder()
                    .type(LocalAI.class.getName())
                    .modelName(Property.ofValue("test-model"))
                    .baseUrl(Property.ofValue(wireMockUrl()))
                    .proxy(proxyConfiguration(PASSWORD))
                    .build()
            )
            .build();

        var output = task.run(runContextFactory.of(Map.of()));

        assertThat(output.getTextOutput()).contains("Hello through the proxy");
        assertThat(proxy.challenges()).isPositive();
        assertThat(proxy.authenticatedRequests()).containsExactly("POST " + wireMockUrl() + "/chat/completions");
    }

    @Test
    void localAi_embeddings_shouldFailFastInsteadOfBypassingTheProxy() {
        var provider = LocalAI.builder()
            .type(LocalAI.class.getName())
            .modelName(Property.ofValue("test-model"))
            .baseUrl(Property.ofValue(wireMockUrl()))
            .proxy(proxyConfiguration(PASSWORD))
            .build();

        assertProxyRejected(() -> provider.embeddingModel(runContextFactory.of(Map.of())), "LocalAI");
    }

    @Test
    void zhiPuAi_shouldFailFastInsteadOfBypassingTheProxy() {
        var provider = ZhiPuAI.builder()
            .type(ZhiPuAI.class.getName())
            .apiKey(Property.ofValue("test-key"))
            .modelName(Property.ofValue("test-model"))
            .proxy(proxyConfiguration(PASSWORD))
            .build();

        assertProxyRejected(() -> provider.chatModel(runContextFactory.of(Map.of()), ChatConfiguration.builder().build()), "ZhiPuAI");
        assertProxyRejected(() -> provider.imageModel(runContextFactory.of(Map.of())), "ZhiPuAI");
        assertProxyRejected(() -> provider.embeddingModel(runContextFactory.of(Map.of())), "ZhiPuAI");
    }

    @Test
    void dashScope_shouldFailFastInsteadOfBypassingTheProxy() {
        var provider = DashScope.builder()
            .type(DashScope.class.getName())
            .apiKey(Property.ofValue("test-key"))
            .modelName(Property.ofValue("test-model"))
            .proxy(proxyConfiguration(PASSWORD))
            .build();

        assertProxyRejected(() -> provider.chatModel(runContextFactory.of(Map.of()), ChatConfiguration.builder().build()), "DashScope");
        assertProxyRejected(() -> provider.imageModel(runContextFactory.of(Map.of())), "DashScope");
        assertProxyRejected(() -> provider.embeddingModel(runContextFactory.of(Map.of())), "DashScope");
    }

    @Test
    void vertexAiImageModel_shouldFailFastInsteadOfBypassingTheProxy() {
        var provider = GoogleVertexAI.builder()
            .type(GoogleVertexAI.class.getName())
            .modelName(Property.ofValue("imagen-4.0-generate-001"))
            .location(Property.ofValue("us-central1"))
            .projectId(Property.ofValue("my-project"))
            .proxy(proxyConfiguration(PASSWORD))
            .build();

        assertProxyRejected(() -> provider.imageModel(runContextFactory.of(Map.of())), "GoogleVertexAI image models");
    }

    @Test
    void amazonBedrock_shouldSendItsRequestsThroughAuthenticatedProxy() throws Exception {
        try (var refusingProxy = new AuthenticatingProxy(USERNAME, PASSWORD, true)) {
            var provider = bedrock(proxyConfiguration(PASSWORD, refusingProxy.port()));

            // the AWS client resolves a region at build time
            var previousRegion = System.getProperty("aws.region");
            System.setProperty("aws.region", "us-east-1");
            try {
                var model = provider.chatModel(runContextFactory.of(Map.of()), ChatConfiguration.builder().build());
                assertThatThrownBy(() -> model.chat("Hello")).isNotNull();
            } finally {
                if (previousRegion == null) {
                    System.clearProperty("aws.region");
                } else {
                    System.setProperty("aws.region", previousRegion);
                }
            }

            assertThat(refusingProxy.challenges()).isPositive();
            assertThat(refusingProxy.authenticatedRequests()).contains("CONNECT bedrock-runtime.us-east-1.amazonaws.com:443");
        }
    }

    @Test
    void watsonx_shouldSendTheIamTokenCallThroughTheProxy() throws Exception {
        try (var refusingProxy = new AuthenticatingProxy(null, null, true)) {
            var provider = WatsonxAI.builder()
                .type(WatsonxAI.class.getName())
                .apiKey(Property.ofValue("test-api-key"))
                .projectId(Property.ofValue("project"))
                .modelName(Property.ofValue("ibm/granite-3-3-8b-instruct"))
                .baseUrl(Property.ofValue("https://us-south.ml.cloud.ibm.com"))
                .proxy(unauthenticatedProxy(refusingProxy.port()))
                .build();

            var model = provider.chatModel(runContextFactory.of(Map.of()), ChatConfiguration.builder().build());
            assertThatThrownBy(() -> model.chat("Hello")).isNotNull();

            assertThat(refusingProxy.authenticatedRequests()).contains("CONNECT iam.cloud.ibm.com:443");
        }
    }

    @Test
    void watsonx_shouldRejectProxyCredentialsAndSocks() {
        var withCredentials = WatsonxAI.builder()
            .type(WatsonxAI.class.getName())
            .apiKey(Property.ofValue("test-api-key"))
            .projectId(Property.ofValue("project"))
            .modelName(Property.ofValue("ibm/granite-3-3-8b-instruct"))
            .baseUrl(Property.ofValue("https://us-south.ml.cloud.ibm.com"))
            .proxy(proxyConfiguration(PASSWORD))
            .build();
        var socks = WatsonxAI.builder()
            .type(WatsonxAI.class.getName())
            .apiKey(Property.ofValue("test-api-key"))
            .projectId(Property.ofValue("project"))
            .modelName(Property.ofValue("ibm/granite-3-3-8b-instruct"))
            .baseUrl(Property.ofValue("https://us-south.ml.cloud.ibm.com"))
            .proxy(ProxyConfiguration.builder().type(Property.ofValue(Proxy.Type.SOCKS)).address(Property.ofValue("127.0.0.1")).port(Property.ofValue(1080)).build())
            .build();

        assertThatThrownBy(() -> withCredentials.chatModel(runContextFactory.of(Map.of()), ChatConfiguration.builder().build()))
            .isInstanceOf(IllegalArgumentException.class)
            .hasMessageContaining("Proxy authentication")
            .hasMessageContaining("not supported by provider WatsonxAI")
            .hasMessageNotContaining(PASSWORD);
        assertThatThrownBy(() -> socks.chatModel(runContextFactory.of(Map.of()), ChatConfiguration.builder().build()))
            .isInstanceOf(IllegalArgumentException.class)
            .hasMessageContaining("SOCKS");
    }

    private ProxyConfiguration unauthenticatedProxy(int port) {
        return ProxyConfiguration.builder()
            .type(Property.ofValue(Proxy.Type.HTTP))
            .address(Property.ofValue("127.0.0.1"))
            .port(Property.ofValue(port))
            .build();
    }

    @Test
    void amazonBedrock_shouldRejectSocksProxy() {
        var socks = ProxyConfiguration.builder()
            .type(Property.ofValue(Proxy.Type.SOCKS))
            .address(Property.ofValue("127.0.0.1"))
            .port(Property.ofValue(1080))
            .build();

        assertThatThrownBy(() -> bedrock(socks).chatModel(runContextFactory.of(Map.of()), ChatConfiguration.builder().build()))
            .isInstanceOf(IllegalArgumentException.class)
            .hasMessageContaining("`proxy.type: SOCKS` is not supported by provider AmazonBedrock");
    }

    private AmazonBedrock bedrock(ProxyConfiguration proxyConfiguration) {
        return AmazonBedrock.builder()
            .type(AmazonBedrock.class.getName())
            .accessKeyId(Property.ofValue("key"))
            .secretAccessKey(Property.ofValue("secret"))
            .modelName(Property.ofValue("test-model"))
            .proxy(proxyConfiguration)
            .build();
    }

    @Test
    void onnx_shouldRejectProxyAsItMakesNoNetworkCalls() {
        var provider = Onnx.builder()
            .type(Onnx.class.getName())
            .modelName(Property.ofValue("label"))
            .modelUri(Property.ofValue("kestra:///model.onnx"))
            .tokenizerUri(Property.ofValue("kestra:///tokenizer.json"))
            .proxy(proxyConfiguration(PASSWORD))
            .build();

        assertProxyRejected(() -> provider.embeddingModel(runContextFactory.of(Map.of())), "Onnx");
    }

    private void assertProxyRejected(ThrowingCallable callable, String client) {
        assertThatThrownBy(callable)
            .isInstanceOf(IllegalArgumentException.class)
            .hasMessageContaining("`proxy` is not supported by")
            .hasMessageContaining(client)
            .hasMessageContaining("Remove `proxy`")
            .hasMessageNotContaining(PASSWORD);
    }

    private String wireMockUrl() {
        return "http://localhost:" + wireMock.getPort();
    }

    private ProxyConfiguration proxyConfiguration(String password) {
        return proxyConfiguration(password, proxy.port());
    }

    private ProxyConfiguration proxyConfiguration(String password, int port) {
        return ProxyConfiguration.builder()
            .type(Property.ofValue(Proxy.Type.HTTP))
            .address(Property.ofValue("127.0.0.1"))
            .port(Property.ofValue(port))
            .username(Property.ofValue(USERNAME))
            .password(Property.ofValue(password))
            .build();
    }
}
