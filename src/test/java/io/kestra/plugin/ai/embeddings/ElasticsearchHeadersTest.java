package io.kestra.plugin.ai.embeddings;

import java.util.List;
import java.util.Map;

import org.apache.http.Header;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Execution;
import org.junit.jupiter.api.parallel.ExecutionMode;
import org.junit.jupiter.api.parallel.ResourceLock;

import io.kestra.core.context.TestRunContextFactory;
import io.kestra.core.junit.annotations.KestraTest;
import io.kestra.core.models.property.Property;

import jakarta.inject.Inject;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

@Execution(ExecutionMode.SAME_THREAD)
@ResourceLock("kestra-h2-flyway")
@KestraTest
class ElasticsearchHeadersTest {
    @Inject
    private TestRunContextFactory runContextFactory;

    @Test
    void shouldKeepColonsInHeaderValues() throws Exception {
        var runContext = runContextFactory.of(Map.of());
        var connection = connection(List.of("X-Forwarded-Host: es.example.com:9200", "Authorization: ApiKey abc"));

        Header[] headers = connection.defaultHeaders(runContext);

        assertThat(headers).hasSize(2);
        assertThat(headers[0].getName()).isEqualTo("X-Forwarded-Host");
        assertThat(headers[0].getValue()).isEqualTo("es.example.com:9200");
        assertThat(headers[1].getName()).isEqualTo("Authorization");
        assertThat(headers[1].getValue()).isEqualTo("ApiKey abc");
    }

    @Test
    void shouldRejectHeaderWithoutColon() {
        var runContext = runContextFactory.of(Map.of());
        var connection = connection(List.of("X-Missing-Separator"));

        assertThatThrownBy(() -> connection.defaultHeaders(runContext))
            .isInstanceOf(IllegalArgumentException.class)
            .hasMessageContaining("X-Missing-Separator");
    }

    private static Elasticsearch.ElasticsearchConnection connection(List<String> headers) {
        return Elasticsearch.ElasticsearchConnection.builder()
            .hosts(List.of("https://es.example.com:9200"))
            .headers(Property.ofValue(headers))
            .build();
    }
}
