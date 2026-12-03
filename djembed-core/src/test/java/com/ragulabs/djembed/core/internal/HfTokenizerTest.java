package com.ragulabs.djembed.core.internal;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.assertEquals;

class HfTokenizerTest {

    /** A word-level tokenizer without special tokens: one id per word. */
    private static final String TOKENIZER = """
            {"version": "1.0", "truncation": null, "padding": null, "added_tokens": [], "normalizer": null,
             "pre_tokenizer": {"type": "Whitespace"}, "post_processor": null, "decoder": null,
             "model": {"type": "WordLevel", "vocab": {"[UNK]": 0, "hello": 1, "world": 2}, "unk_token": "[UNK]"}}""";

    @TempDir
    Path dir;

    @Test
    void reportsTheFirstTruncatedPair() throws IOException {
        try (HfTokenizer tokenizer = HfTokenizer.load(Files.writeString(dir.resolve("tokenizer.json"), TOKENIZER), 4, true)) {
            Encoded fits = tokenizer.encodePairs("hello", new String[]{"world", "world world world"}, false);
            Encoded cut = tokenizer.encodePairs("hello", new String[]{"world", "world world world world world"}, false);

            assertEquals(-1, fits.firstTruncated());
            assertEquals(1, cut.firstTruncated());
            assertEquals(4, cut.ids()[1].length);
        }
    }
}
