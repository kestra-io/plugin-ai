package io.kestra.plugin.ai.provider;

import java.lang.reflect.Proxy;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;

import org.junit.jupiter.api.Test;
import org.slf4j.Logger;

import dev.langchain4j.data.message.AiMessage;
import dev.langchain4j.data.message.UserMessage;
import dev.langchain4j.model.ModelProvider;
import dev.langchain4j.model.chat.listener.ChatModelRequestContext;
import dev.langchain4j.model.chat.listener.ChatModelResponseContext;
import dev.langchain4j.model.chat.request.ChatRequest;
import dev.langchain4j.model.chat.response.ChatResponse;

import static org.assertj.core.api.Assertions.assertThat;

class LoggingChatModelListenerTest {

    @Test
    void shouldLogOnlyWhatIsEnabled() {
        assertThat(logged(true, true)).hasSize(2);
        assertThat(logged(true, false)).singleElement().asString().contains("LLM request", "Hello");
        assertThat(logged(false, true)).singleElement().asString().contains("LLM response", "Hi there");
    }

    private List<String> logged(boolean logRequests, boolean logResponses) {
        var messages = new ArrayList<String>();
        var logger = (Logger) Proxy.newProxyInstance(
            Logger.class.getClassLoader(),
            new Class<?>[] { Logger.class },
            (proxy, method, args) -> {
                if ("info".equals(method.getName())) {
                    messages.add(args[0] + " " + args[1]);
                }
                return null;
            }
        );

        var listener = new LoggingChatModelListener(logger, logRequests, logResponses);
        var request = ChatRequest.builder().messages(UserMessage.from("Hello")).build();
        var response = ChatResponse.builder().aiMessage(AiMessage.from("Hi there")).build();
        listener.onRequest(new ChatModelRequestContext(request, ModelProvider.OTHER, new HashMap<>()));
        listener.onResponse(new ChatModelResponseContext(response, request, ModelProvider.OTHER, new HashMap<>()));

        return messages;
    }
}