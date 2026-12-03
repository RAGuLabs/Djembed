package com.ragulabs.djembed.server.api;

import com.ragulabs.djembed.server.ModelRegistry;
import com.ragulabs.djembed.server.config.PromptType;

import java.util.Map;

public final class Prompts {

    private Prompts() {
    }

    /**
     * The prompt to embed inputs of {@code type} with on {@code model}, or {@code null} for none: when the request
     * names no type, or when the model has no prompts and so embeds every type alike.
     *
     * @param inputType the request's own value for {@code type}, for the error message
     * @throws ApiException a 400 when the model has prompts but none for {@code type}: embedding without one would
     *                      give worse vectors without anyone noticing
     */
    public static String resolve(ModelRegistry registry, String model, PromptType type, String inputType) {
        if (type == null) {
            return null;
        }
        Map<PromptType, String> prompts = registry.prompts(model);
        if (prompts.isEmpty()) {
            return null;
        }
        String prompt = prompts.get(type);
        if (prompt == null) {
            throw ApiException.badRequest("model '" + model + "' has no prompt for input_type '" + inputType + "'");
        }
        return prompt;
    }
}
