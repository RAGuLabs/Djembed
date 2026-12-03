package com.ragulabs.djembed.core;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CompletableFuture;

/**
 * Turns texts into vectors. Implementations are thread-safe.
 */
public interface EmbeddingEngine extends AutoCloseable {

    /**
     * One vector per text, in input order. Cancelling the future drops the work not yet started.
     *
     * @throws EngineOverloadedException when the engine's queue is full
     */
    CompletableFuture<Embeddings> embedAsync(List<String> texts);

    /**
     * One vector per text, each embedded with {@code prompt} before it, as sentence-transformers applies its prompts
     * (such as {@code "query: "} for E5 models): the strings are joined before tokenization, so a text over the token
     * limit loses its end, never the prompt.
     *
     * <p>The default implementation joins the strings and calls {@link #embedAsync(List)}; engines that split long
     * inputs into windows override it so every window starts with the prompt.
     *
     * @param prompt text to put before every text; {@code null} or empty for none
     * @throws EngineOverloadedException when the engine's queue is full
     */
    default CompletableFuture<Embeddings> embedAsync(List<String> texts, String prompt) {
        if (prompt == null || prompt.isEmpty()) {
            return embedAsync(texts);
        }
        List<String> prompted = new ArrayList<>(texts.size());
        for (String text : texts) {
            prompted.add(text == null ? null : prompt + text);
        }
        return embedAsync(prompted);
    }

    /** Blocking form of {@link #embedAsync(List)}. */
    default Embeddings embed(List<String> texts) {
        return Futures.await(embedAsync(texts));
    }

    /** Blocking form of {@link #embedAsync(List, String)}. */
    default Embeddings embed(List<String> texts, String prompt) {
        return Futures.await(embedAsync(texts, prompt));
    }

    int dimension();

    /** Token limit per sequence, special tokens included. */
    int maxInputTokens();

    /** Inputs accepted and not yet completed, across all callers. */
    default int queuedInputs() {
        return 0;
    }

    @Override
    void close();
}
