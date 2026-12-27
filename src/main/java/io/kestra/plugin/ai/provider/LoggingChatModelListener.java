package io.kestra.plugin.ai.provider;

import org.slf4j.Logger;

import dev.langchain4j.model.chat.listener.ChatModelListener;
import dev.langchain4j.model.chat.listener.ChatModelRequestContext;
import dev.langchain4j.model.chat.listener.ChatModelResponseContext;

/**
 * Logs chat requests and responses at INFO level, for clients without built-in logging options.
 */
class LoggingChatModelListener implements ChatModelListener {
    private final Logger logger;
    private final boolean logRequests;
    private final boolean logResponses;

    LoggingChatModelListener(Logger logger, boolean logRequests, boolean logResponses) {
        this.logger = logger;
        this.logRequests = logRequests;
        this.logResponses = logResponses;
    }

    @Override
    public void onRequest(ChatModelRequestContext requestContext) {
        if (logRequests) {
            logger.info("LLM request: {}", requestContext.chatRequest());
        }
    }

    @Override
    public void onResponse(ChatModelResponseContext responseContext) {
        if (logResponses) {
            logger.info("LLM response: {}", responseContext.chatResponse());
        }
    }
}