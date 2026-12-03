package com.ragulabs.djembed.server.config;

import com.ragulabs.djembed.core.Device;
import com.ragulabs.djembed.core.EmbeddingOptions;
import com.ragulabs.djembed.core.EngineOptions;
import com.ragulabs.djembed.core.LongInputStrategy;
import com.ragulabs.djembed.core.PoolingMode;
import com.ragulabs.djembed.core.RerankOptions;
import com.ragulabs.djembed.core.ScoreActivation;

import java.nio.file.Path;
import java.util.Arrays;
import java.util.Collections;
import java.util.EnumMap;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;

/**
 * A model served under {@code name}, which is what clients pass in the {@code model} request field.
 * {@code path} points to the model directory; a relative path is resolved against the directory of the
 * configuration file. Unset settings fall back to the engine defaults.
 *
 * <p>{@code prompts} maps {@link PromptType} keys to the text put before inputs of that type, for models trained
 * with prompts (E5's {@code "query: "} and {@code "passage: "}); {@code ""} accepts a type without a prompt.
 */
public record ModelConfig(
        String name,
        ModelTask task,
        Path path,
        String device,
        Integer maxBatchSize,
        Integer tokenBudget,
        Integer maxInputTokens,
        Integer maxQueuedInputs,
        Boolean tf32,
        LongInputStrategy longInput,
        PoolingMode pooling,
        Boolean normalize,
        ScoreActivation activation,
        Map<String, String> prompts) {

    public ModelConfig {
        if (name == null || name.isBlank()) {
            throw new IllegalArgumentException("models[].name is required");
        }
        Objects.requireNonNull(task, () -> "models[" + name + "].task is required");
        Objects.requireNonNull(path, () -> "models[" + name + "].path is required");
        if (device != null) {
            Device.parse(device);
        }
        // A compact constructor sees its parameters, not yet the fields: everything below works on the former.
        if (task == ModelTask.RERANK) {
            rejectFor(name, "long-input", longInput, "rerank");
            rejectFor(name, "pooling", pooling, "rerank");
            rejectFor(name, "normalize", normalize, "rerank");
            rejectFor(name, "prompts", prompts, "rerank");
        } else {
            rejectFor(name, "activation", activation, "embed");
        }
        try {
            engineOptions(device, maxBatchSize, tokenBudget, maxInputTokens, maxQueuedInputs, tf32);
        } catch (IllegalArgumentException e) {
            throw new IllegalArgumentException("models[" + name + "]: " + e.getMessage(), e);
        }
        promptsByType(name, prompts);
        prompts = prompts == null ? null : Collections.unmodifiableMap(new LinkedHashMap<>(prompts));
    }

    /** The configured prompts by input type; empty when the model takes none. */
    public Map<PromptType, String> promptsByType() {
        return promptsByType(name, prompts);
    }

    private static Map<PromptType, String> promptsByType(String name, Map<String, String> prompts) {
        Map<PromptType, String> byType = new EnumMap<>(PromptType.class);
        if (prompts == null) {
            return byType;
        }
        for (Map.Entry<String, String> entry : prompts.entrySet()) {
            PromptType type = Arrays.stream(PromptType.values())
                    .filter(t -> t.key().equals(entry.getKey()))
                    .findFirst()
                    .orElseThrow(() -> new IllegalArgumentException("models[" + name + "].prompts: unknown input type '"
                            + entry.getKey() + "', expected query, document, classification or clustering"));
            if (entry.getValue() == null) {
                throw new IllegalArgumentException("models[" + name + "].prompts." + entry.getKey()
                        + " has no value: use \"\" to accept the type without a prompt");
            }
            byType.put(type, entry.getValue());
        }
        return byType;
    }

    private static void rejectFor(String name, String key, Object value, String taskName) {
        if (value != null) {
            throw new IllegalArgumentException("models[" + name + "]." + key + " does not apply to " + taskName + " models");
        }
    }

    EngineOptions engineOptions() {
        return engineOptions(device, maxBatchSize, tokenBudget, maxInputTokens, maxQueuedInputs, tf32);
    }

    private static EngineOptions engineOptions(String device, Integer maxBatchSize, Integer tokenBudget,
                                               Integer maxInputTokens, Integer maxQueuedInputs, Boolean tf32) {
        EngineOptions options = EngineOptions.defaults();
        if (device != null) {
            options = options.withDevice(Device.parse(device));
        }
        if (maxBatchSize != null) {
            options = options.withMaxBatchSize(maxBatchSize);
        }
        if (tokenBudget != null) {
            options = options.withTokenBudget(tokenBudget);
        }
        if (maxInputTokens != null) {
            options = options.withMaxInputTokens(maxInputTokens);
        }
        if (maxQueuedInputs != null) {
            options = options.withMaxQueuedInputs(maxQueuedInputs);
        }
        if (tf32 != null) {
            options = options.withTf32(tf32);
        }
        return options;
    }

    public EmbeddingOptions embeddingOptions() {
        EmbeddingOptions options = EmbeddingOptions.defaults().withEngine(engineOptions());
        if (longInput != null) {
            options = options.withLongInput(longInput);
        }
        if (pooling != null) {
            options = options.withPooling(pooling);
        }
        if (normalize != null) {
            options = options.withNormalize(normalize);
        }
        return options;
    }

    public RerankOptions rerankOptions() {
        RerankOptions options = RerankOptions.defaults().withEngine(engineOptions());
        if (activation != null) {
            options = options.withActivation(activation);
        }
        return options;
    }

    ModelConfig resolveAgainst(Path baseDir) {
        return path.isAbsolute() ? this : new ModelConfig(name, task, baseDir.resolve(path).normalize(), device,
                maxBatchSize, tokenBudget, maxInputTokens, maxQueuedInputs, tf32, longInput, pooling, normalize, activation,
                prompts);
    }
}
