package com.ragulabs.djembed.core.internal;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

class HfTokenizerTest {

    /** A word-level tokenizer without special tokens: one id per word. */
    private static final String TOKENIZER = """
            {"version": "1.0", "truncation": null, "padding": null, "added_tokens": [], "normalizer": null,
             "pre_tokenizer": {"type": "Whitespace"}, "post_processor": null, "decoder": null,
             "model": {"type": "WordLevel", "vocab": {"[UNK]": 0, "hello": 1, "world": 2}, "unk_token": "[UNK]"}}""";

    /** The same with BERT's special tokens around every encoding. */
    private static final String WITH_SPECIALS = """
            {"version": "1.0", "truncation": null, "padding": null, "added_tokens": [], "normalizer": null,
             "pre_tokenizer": {"type": "Whitespace"}, "decoder": null,
             "post_processor": {"type": "BertProcessing", "sep": ["[SEP]", 4], "cls": ["[CLS]", 3]},
             "model": {"type": "WordLevel", "vocab": {"[UNK]": 0, "hello": 1, "world": 2, "[CLS]": 3, "[SEP]": 4},
                       "unk_token": "[UNK]"}}""";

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

    @Test
    void promptIdsLeaveOutTheSpecialTokens() throws IOException {
        try (HfTokenizer tokenizer = HfTokenizer.load(Files.writeString(dir.resolve("tokenizer.json"), WITH_SPECIALS), 16, true)) {
            long[] prompt = tokenizer.idsWithoutSpecials("hello");
            long[][] ids = tokenizer.encode(new String[]{"hello world"}, false).ids();

            assertArrayEquals(new long[]{1}, prompt);
            assertArrayEquals(new long[]{3, 1, 2, 4}, ids[0]);
            assertArrayEquals(new int[]{1}, Sequences.promptHeaders(ids, tokenizer.prefix().length, tokenizer.suffix().length, prompt));
        }
    }
}
