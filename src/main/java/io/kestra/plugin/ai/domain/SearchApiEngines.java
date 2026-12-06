package io.kestra.plugin.ai.domain;

import java.util.List;

public final class SearchApiEngines {
    public static final String DEFAULT = "google";

    private static final List<String> SUPPORTED = List.of("google", "google_news", "bing", "bing_news", "baidu");

    private SearchApiEngines() {
    }

    public static String validate(String engine) {
        if (!SUPPORTED.contains(engine)) {
            throw new IllegalArgumentException(
                "Unsupported SearchApi engine '%s'. Supported engines are: %s".formatted(engine, String.join(", ", SUPPORTED))
            );
        }
        return engine;
    }
}