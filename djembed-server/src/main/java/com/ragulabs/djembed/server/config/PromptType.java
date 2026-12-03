package com.ragulabs.djembed.server.config;

import java.util.Locale;

/**
 * The input types an embedding model can have a prompt for, the keys of {@code models[].prompts}. Each API maps its
 * own {@code input_type} values onto these.
 */
public enum PromptType {
    QUERY, DOCUMENT, CLASSIFICATION, CLUSTERING;

    /** Its key under {@code models[].prompts}. */
    public String key() {
        return name().toLowerCase(Locale.ROOT);
    }
}
