package com.ragulabs.djembed.core;

import java.util.Objects;

/**
 * Relevance scores of one {@link RerankEngine#score} call, in the order the documents were given.
 */
public final class RerankScores {

    private final float[] scores;
    private final long promptTokens;
    private final int firstTruncated;

    /** Scores of pairs that all fitted the token limit. */
    public RerankScores(float[] scores, long promptTokens) {
        this(scores, promptTokens, -1);
    }

    public RerankScores(float[] scores, long promptTokens, int firstTruncated) {
        this.scores = Objects.requireNonNull(scores, "scores");
        this.promptTokens = promptTokens;
        this.firstTruncated = firstTruncated;
    }

    public int count() {
        return scores.length;
    }

    public float score(int index) {
        return scores[index];
    }

    /** Tokens fed to the model, special tokens included. */
    public long promptTokens() {
        return promptTokens;
    }

    /**
     * Index of the first document whose (query, document) pair was cut to the token limit, or -1 when every pair
     * fitted.
     */
    public int firstTruncated() {
        return firstTruncated;
    }
}
