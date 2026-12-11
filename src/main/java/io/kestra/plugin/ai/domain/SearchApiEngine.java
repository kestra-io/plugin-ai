package io.kestra.plugin.ai.domain;

import lombok.Getter;

@Getter
public enum SearchApiEngine {
    GOOGLE("google"),
    GOOGLE_NEWS("google_news"),
    BING("bing"),
    BING_NEWS("bing_news"),
    BAIDU("baidu");

    private final String value;

    SearchApiEngine(String value) {
        this.value = value;
    }
}
