package com.ragulabs.djembed.server.voyage;

import com.fasterxml.jackson.core.JsonParser;
import com.fasterxml.jackson.core.JsonToken;
import com.fasterxml.jackson.databind.DeserializationContext;
import com.fasterxml.jackson.databind.annotation.JsonDeserialize;
import com.fasterxml.jackson.databind.deser.std.StdDeserializer;

import java.io.IOException;
import java.io.Serial;
import java.util.ArrayList;
import java.util.List;

/**
 * Body of {@code /voyage/v1/embeddings}. Voyage's Python client sends every field, those it does not use as
 * {@code null}.
 *
 * @param input a string or an array of strings
 */
record EmbeddingsRequest(
        String model,
        @JsonDeserialize(using = EmbeddingsRequest.InputDeserializer.class) List<String> input,
        String inputType,
        Boolean truncation,
        Integer outputDimension,
        String outputDtype,
        String encodingFormat) {

    /** Streams {@code input} straight into strings, without an intermediate JSON tree. */
    static final class InputDeserializer extends StdDeserializer<List<String>> {

        @Serial
        private static final long serialVersionUID = 1L;

        InputDeserializer() {
            super(List.class);
        }

        @Override
        public List<String> deserialize(JsonParser p, DeserializationContext ctxt) throws IOException {
            if (p.currentToken() == JsonToken.VALUE_STRING) {
                List<String> single = new ArrayList<>(1);
                single.add(p.getText());
                return single;
            }
            if (p.currentToken() != JsonToken.START_ARRAY) {
                return ctxt.reportInputMismatch(this, "input must be a string or an array of strings");
            }
            List<String> texts = new ArrayList<>();
            JsonToken token;
            while ((token = p.nextToken()) != JsonToken.END_ARRAY) {
                switch (token) {
                    case VALUE_STRING -> texts.add(p.getText());
                    case VALUE_NULL -> texts.add(null);
                    default -> ctxt.reportInputMismatch(this, "input must be a string or an array of strings");
                }
            }
            return texts;
        }
    }
}
