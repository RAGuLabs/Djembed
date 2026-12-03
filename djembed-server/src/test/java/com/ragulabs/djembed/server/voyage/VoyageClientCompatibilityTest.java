package com.ragulabs.djembed.server.voyage;

import com.linecorp.armeria.server.ServerBuilder;
import com.linecorp.armeria.testing.junit5.server.ServerExtension;
import com.ragulabs.djembed.server.FakeEngines;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.output.Response;
import dev.langchain4j.model.voyageai.VoyageAiEmbeddingModel;
import dev.langchain4j.model.voyageai.VoyageAiScoringModel;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.RegisterExtension;

import java.util.List;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Drives the server with LangChain4j's Voyage AI client, pointed at the {@code /voyage/v1} base URL.
 */
class VoyageClientCompatibilityTest {

    @RegisterExtension
    static final ServerExtension server = new ServerExtension() {
        @Override
        protected void configure(ServerBuilder sb) {
            sb.annotatedService(new VoyageService(FakeEngines.registry()));
        }
    };

    @Test
    void embeddingModel() {
        assertEmbeds(VoyageAiEmbeddingModel.builder()
                .baseUrl(server.httpUri() + "/voyage/v1")
                .apiKey("unused")
                .modelName(FakeEngines.EMBED)
                .inputType("document")
                .build());
    }

    @Test
    void base64EmbeddingModel() {
        assertEmbeds(VoyageAiEmbeddingModel.builder()
                .baseUrl(server.httpUri() + "/voyage/v1")
                .apiKey("unused")
                .modelName(FakeEngines.EMBED)
                .encodingFormat("base64")
                .truncation(false)
                .build());
    }

    private static void assertEmbeds(VoyageAiEmbeddingModel model) {
        Response<List<Embedding>> response = model.embedAll(List.of(TextSegment.from("ab"), TextSegment.from("abcd")));
        List<Embedding> embeddings = response.content();

        assertEquals(2, embeddings.size());
        assertArrayEquals(new float[]{2f, 1f, 0.5f}, embeddings.get(0).vector());
        assertArrayEquals(new float[]{4f, 1f, 0.5f}, embeddings.get(1).vector());
        assertEquals(6, response.tokenUsage().totalTokenCount());
    }

    @Test
    void scoringModel() {
        VoyageAiScoringModel model = VoyageAiScoringModel.builder()
                .baseUrl(server.httpUri() + "/voyage/v1")
                .apiKey("unused")
                .modelName(FakeEngines.RERANK)
                .build();

        Response<List<Double>> response = model.scoreAll(List.of(TextSegment.from("dogs"), TextSegment.from("a cat")), "cat");

        // Input order, even though the server ranks "a cat" first.
        assertEquals(0.004, response.content().get(0), 1e-6);
        assertEquals(0.9, response.content().get(1), 1e-6);
        assertEquals(20, response.tokenUsage().totalTokenCount());
    }
}
