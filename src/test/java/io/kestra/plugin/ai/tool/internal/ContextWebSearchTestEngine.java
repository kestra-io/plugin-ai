package io.kestra.plugin.ai.tool.internal;

import java.net.URI;

import io.kestra.core.runners.RunContext;

public final class ContextWebSearchTestEngine {
    private ContextWebSearchTestEngine() {
    }

    public static ContextWebSearchEngine create(RunContext runContext, String apiKey, int maxResults, URI endpoint) {
        return new ContextWebSearchEngine(runContext, apiKey, maxResults, endpoint);
    }
}
