package com.ragulabs.djembed.server.voyage;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.linecorp.armeria.client.WebClient;
import com.linecorp.armeria.common.AggregatedHttpResponse;
import com.linecorp.armeria.common.HttpStatus;
import com.linecorp.armeria.common.MediaType;
import com.linecorp.armeria.server.ServerBuilder;
import com.linecorp.armeria.testing.junit5.server.ServerExtension;
import com.ragulabs.djembed.server.FakeEngines;
import com.ragulabs.djembed.server.config.PromptType;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.RegisterExtension;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Base64;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class VoyageServiceTest {

    @RegisterExtension
    static final ServerExtension server = new ServerExtension() {
        @Override
        protected void configure(ServerBuilder sb) {
            sb.annotatedService(new VoyageService(FakeEngines.registry()));
        }
    };

    /** The embedding model with a 7-character query prompt and no document prompt. */
    @RegisterExtension
    static final ServerExtension prompted = new ServerExtension() {
        @Override
        protected void configure(ServerBuilder sb) {
            sb.annotatedService(new VoyageService(FakeEngines.registry(Map.of(PromptType.QUERY, "query: "))));
        }
    };

    private static final ObjectMapper JSON = new ObjectMapper();
    private static final String EMBEDDINGS = "/voyage/v1/embeddings";
    private static final String RERANK = "/voyage/v1/rerank";
    private static final String LONG = "x".repeat(FakeEngines.LIMIT + 1);

    @Test
    void floatEmbeddings() throws IOException {
        JsonNode body = ok(EMBEDDINGS, """
                {"model": "fake-embed", "input": ["ab", "abcd"], "input_type": "document"}""");

        assertEquals("list", body.path("object").asText());
        assertEquals("fake-embed", body.path("model").asText());
        JsonNode second = body.path("data").get(1);
        assertEquals("embedding", second.path("object").asText());
        assertEquals(1, second.path("index").asInt());
        assertEquals(4.0, second.path("embedding").get(0).asDouble());
        assertEquals(0.5, second.path("embedding").get(2).asDouble());
        assertEquals(6, body.path("usage").path("total_tokens").asInt());
        assertEquals(1, body.path("usage").size());
    }

    @Test
    void singleStringInput() throws IOException {
        JsonNode body = ok(EMBEDDINGS, """
                {"model": "fake-embed", "input": "abc", "input_type": "query"}""");

        assertEquals(1, body.path("data").size());
        assertEquals(3.0, body.path("data").get(0).path("embedding").get(0).asDouble());
    }

    /** The body Voyage's Python client sends by default: every field, unused ones null, base64 encoding. */
    @Test
    void pythonClientDefaults() throws IOException {
        JsonNode body = ok(EMBEDDINGS, """
                {"input": ["abcd"], "model": "fake-embed", "input_type": null, "truncation": true,
                 "output_dtype": null, "output_dimension": null, "encoding_format": "base64"}""");

        byte[] bytes = Base64.getDecoder().decode(body.path("data").get(0).path("embedding").asText());
        ByteBuffer buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN);
        assertEquals(12, bytes.length);
        assertEquals(4f, buffer.getFloat(0));
        assertEquals(1f, buffer.getFloat(4));
        assertEquals(0.5f, buffer.getFloat(8));
    }

    @Test
    void inputTypeSelectsTheModelsPrompt() throws IOException {
        assertEquals(9.0, promptedLength("\"query\""));
        assertEquals(2.0, promptedLength("null"));

        AggregatedHttpResponse missing = postTo(prompted, EMBEDDINGS, """
                {"model": "fake-embed", "input": ["ab"], "input_type": "document"}""");
        assertEquals(HttpStatus.BAD_REQUEST, missing.status());
        assertTrue(JSON.readTree(missing.contentUtf8()).path("detail").asText()
                .contains("no prompt for input_type 'document'"), missing.contentUtf8());
    }

    /** The first component of the vector of "ab" with {@code inputType}: its length, prompt included. */
    private static double promptedLength(String inputType) throws IOException {
        AggregatedHttpResponse response = postTo(prompted, EMBEDDINGS, """
                {"model": "fake-embed", "input": ["ab"], "input_type": %s}""".formatted(inputType));
        assertEquals(HttpStatus.OK, response.status(), response.contentUtf8());
        return JSON.readTree(response.contentUtf8()).path("data").get(0).path("embedding").get(0).asDouble();
    }

    @Test
    void longInputsAreTruncatedUnlessTruncationIsFalse() throws IOException {
        assertEquals(1, ok(EMBEDDINGS, """
                {"model": "fake-embed", "input": ["%s"]}""".formatted(LONG)).path("data").size());

        assertTrue(error(EMBEDDINGS, """
                {"model": "fake-embed", "input": ["a", "%s"], "truncation": false}""".formatted(LONG), HttpStatus.BAD_REQUEST)
                .contains("input[1] exceeds the model limit"));
    }

    @Test
    void floatOutputAtTheModelDimensionOnly() throws IOException {
        ok(EMBEDDINGS, """
                {"model": "fake-embed", "input": "a", "output_dtype": "float", "output_dimension": 3}""");

        assertTrue(error(EMBEDDINGS, """
                {"model": "fake-embed", "input": "a", "output_dimension": 2}""", HttpStatus.BAD_REQUEST)
                .contains("3 dimensions"));
        for (String dtype : new String[]{"int8", "uint8", "binary", "ubinary"}) {
            assertTrue(error(EMBEDDINGS, """
                    {"model": "fake-embed", "input": "a", "output_dtype": "%s"}""".formatted(dtype), HttpStatus.BAD_REQUEST)
                    .contains("only float"), dtype);
        }
        assertTrue(error(EMBEDDINGS, """
                {"model": "fake-embed", "input": "a", "encoding_format": "float"}""", HttpStatus.BAD_REQUEST)
                .contains("encoding_format"));
    }

    @Test
    void embeddingErrorsUseTheVoyageShape() throws IOException {
        assertTrue(error(EMBEDDINGS, """
                {"model": "nope", "input": "a"}""", HttpStatus.BAD_REQUEST).contains("not found"));
        assertTrue(error(EMBEDDINGS, """
                {"model": "fake-rerank", "input": "a"}""", HttpStatus.BAD_REQUEST).contains("does not support embeddings"));
        assertTrue(error(EMBEDDINGS, """
                {"input": "a"}""", HttpStatus.BAD_REQUEST).contains("model is required"));
        assertTrue(error(EMBEDDINGS, """
                {"model": "fake-embed", "input": ["a", ""]}""", HttpStatus.BAD_REQUEST).contains("input[1]"));
        assertTrue(error(EMBEDDINGS, """
                {"model": "fake-embed", "input": [1, 2]}""", HttpStatus.BAD_REQUEST).contains("array of strings"));
        assertTrue(error(EMBEDDINGS, """
                {"model": "fake-embed", "input": "a", "input_type": "search_query"}""", HttpStatus.BAD_REQUEST)
                .contains("input_type"));
        assertTrue(error(EMBEDDINGS, "{", HttpStatus.BAD_REQUEST).contains("invalid request body"));
        error(EMBEDDINGS, """
                {"model": "fake-embed", "input": "overload"}""", HttpStatus.SERVICE_UNAVAILABLE);
    }

    @Test
    void rerankRanksByDescendingScore() throws IOException {
        JsonNode body = ok(RERANK, """
                {"model": "fake-rerank", "query": "cat", "documents": ["a dog", "the cat", "hi"]}""");

        assertEquals("list", body.path("object").asText());
        assertEquals("fake-rerank", body.path("model").asText());
        JsonNode data = body.path("data");
        assertEquals(3, data.size());
        assertEquals(1, data.get(0).path("index").asInt());
        assertEquals(0.9, data.get(0).path("relevance_score").asDouble(), 1e-6);
        assertEquals(0, data.get(1).path("index").asInt());
        assertEquals(2, data.get(2).path("index").asInt());
        assertFalse(data.get(0).has("document"));
        assertEquals(30, body.path("usage").path("total_tokens").asInt());
    }

    @Test
    void rerankTopKAndDocuments() throws IOException {
        JsonNode data = ok(RERANK, """
                {"model": "fake-rerank", "query": "cat", "documents": ["a dog", "the cat", "hi"],
                 "top_k": 2, "return_documents": true, "truncation": true}""").path("data");

        assertEquals(2, data.size());
        assertEquals("the cat", data.get(0).path("document").asText());
        assertEquals("a dog", data.get(1).path("document").asText());

        assertEquals(3, ok(RERANK, """
                {"model": "fake-rerank", "query": "cat", "documents": ["a dog", "the cat", "hi"], "top_k": 10}""")
                .path("data").size());
    }

    @Test
    void longPairsAreTruncatedUnlessTruncationIsFalse() throws IOException {
        ok(RERANK, """
                {"model": "fake-rerank", "query": "q", "documents": ["%s"]}""".formatted(LONG));

        assertTrue(error(RERANK, """
                {"model": "fake-rerank", "query": "q", "documents": ["a", "%s"], "truncation": false}""".formatted(LONG),
                HttpStatus.BAD_REQUEST).contains("documents[1]"));
    }

    @Test
    void rerankErrorsUseTheVoyageShape() throws IOException {
        assertTrue(error(RERANK, """
                {"model": "fake-embed", "query": "q", "documents": ["a"]}""", HttpStatus.BAD_REQUEST)
                .contains("does not support rerank"));
        assertTrue(error(RERANK, """
                {"model": "fake-rerank", "query": "", "documents": ["a"]}""", HttpStatus.BAD_REQUEST).contains("query"));
        assertTrue(error(RERANK, """
                {"model": "fake-rerank", "query": "q", "documents": []}""", HttpStatus.BAD_REQUEST).contains("documents"));
        assertTrue(error(RERANK, """
                {"model": "fake-rerank", "query": "q", "documents": ["a", null]}""", HttpStatus.BAD_REQUEST)
                .contains("documents[1]"));
        assertTrue(error(RERANK, """
                {"model": "fake-rerank", "query": "q", "documents": ["a"], "top_k": 0}""", HttpStatus.BAD_REQUEST)
                .contains("top_k"));
        error(RERANK, """
                {"model": "fake-rerank", "query": "overload", "documents": ["a"]}""", HttpStatus.SERVICE_UNAVAILABLE);
    }

    private static JsonNode ok(String path, String body) throws IOException {
        AggregatedHttpResponse response = post(path, body);
        assertEquals(HttpStatus.OK, response.status(), response.contentUtf8());
        return JSON.readTree(response.contentUtf8());
    }

    /** The {@code detail} message of an error answered with {@code status}. */
    private static String error(String path, String body, HttpStatus status) throws IOException {
        AggregatedHttpResponse response = post(path, body);
        assertEquals(status, response.status(), response.contentUtf8());
        JsonNode error = JSON.readTree(response.contentUtf8());
        assertEquals(1, error.size(), response.contentUtf8());
        assertTrue(error.path("detail").isTextual(), response.contentUtf8());
        return error.path("detail").asText();
    }

    private static AggregatedHttpResponse post(String path, String body) {
        return postTo(server, path, body);
    }

    private static AggregatedHttpResponse postTo(ServerExtension target, String path, String body) {
        return WebClient.of(target.httpUri()).prepare().post(path).content(MediaType.JSON, body)
                .execute().aggregate().join();
    }
}
