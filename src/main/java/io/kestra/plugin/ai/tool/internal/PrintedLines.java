package io.kestra.plugin.ai.tool.internal;

import org.apache.commons.lang3.StringUtils;

import io.kestra.plugin.scripts.exec.scripts.models.ScriptOutput;

public final class PrintedLines {
    // the core log tail limits the number of lines but not their length, and one huge line would fill the model's context
    public static final int MAX_LENGTH = 16_384;

    private PrintedLines() {
    }

    public static String of(ScriptOutput output) {
        return StringUtils.right(StringUtils.defaultString(output.getLogTail()), MAX_LENGTH);
    }
}
