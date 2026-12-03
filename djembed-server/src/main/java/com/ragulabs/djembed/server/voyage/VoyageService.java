package com.ragulabs.djembed.server.voyage;

import com.fasterxml.jackson.core.Base64Variants;
import com.fasterxml.jackson.core.JsonGenerator;
import com.fasterxml.jackson.databind.DeserializationFeature;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.PropertyNamingStrategies;
import com.fasterxml.jackson.databind.json.JsonMapper;
import com.linecorp.armeria.common.AggregatedHttpRequest;
import com.linecorp.armeria.common.HttpResponse;
import com.linecorp.armeria.common.HttpStatus;
import com.linecorp.armeria.server.ServiceRequestContext;
import com.linecorp.armeria.server.annotation.ExceptionHandler;
import com.linecorp.armeria.server.annotation.PathPrefix;
import com.linecorp.armeria.server.annotation.Post;
import com.ragulabs.djembed.core.CpuPool;
import com.ragulabs.djembed.core.EmbeddingEngine;
import com.ragulabs.djembed.core.Embeddings;
import com.ragulabs.djembed.core.RerankEngine;
import com.ragulabs.djembed.core.RerankScores;
import com.ragulabs.djembed.server.ModelRegistry;
import com.ragulabs.djembed.server.config.PromptType;
import com.ragulabs.djembed.server.api.ApiException;
import com.ragulabs.djembed.server.api.JsonBodies;
import com.ragulabs.djembed.server.api.Prompts;
import com.ragulabs.djembed.server.api.Ranking;
import com.ragulabs.djembed.server.json.FloatWriter;
import com.ragulabs.djembed.server.json.JsonResponses;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.List;
import java.util.concurrent.CompletableFuture;

/**
 * Voyage AI-compatible {@code /embeddings} and {@code /rerank}, served under {@code /voyage/v1} because the paths
 * Voyage uses ({@code /v1/embeddings}, {@code /v1/rerank}) already answer as OpenAI and Cohere: a Voyage client is
 * pointed at {@code http://<host>:<port>/voyage/v1}.
 *
 * <p>Fully asynchronous, as the other APIs: parsed and validated on the CPU pool, batched by the engine with other
 * requests, rendered on the thread that completes the work; a client that goes away cancels its work if it has not
 * reached the device yet.
 *
 * <p>As with Voyage, inputs over the model's token limit are truncated unless {@code truncation} is {@code false},
 * which refuses them instead. Text and float embeddings only: an {@code output_dtype} other than {@code float}, or an
 * {@code output_dimension} the model does not produce, is refused with a 400. {@code input_type} selects the model's
 * {@code query} or {@code document} prompt, in place of the ones Voyage puts before inputs for its own models; a
 * model without prompts embeds every type alike.
 */
@ExceptionHandler(VoyageExceptionHandler.class)
@PathPrefix("/voyage/v1")
public final class VoyageService {

    private static final ObjectMapper JSON = JsonMapper.builder()
            .propertyNamingStrategy(PropertyNamingStrategies.SNAKE_CASE)
            .disable(DeserializationFeature.FAIL_ON_UNKNOWN_PROPERTIES)
            .build();

    private static final String FLOAT = "float";
    private static final String BASE64 = "base64";

    private final ModelRegistry registry;

    public VoyageService(ModelRegistry registry) {
        this.registry = registry;
    }

    private record EmbedCall(String model, EmbeddingEngine engine, List<String> texts, String prompt, boolean truncate,
                             boolean base64) {
    }

    private record RerankCall(String model, RerankEngine engine, String query, List<String> documents, int topK,
                              boolean returnDocuments, boolean truncate) {
    }

    @Post("/embeddings")
    public CompletableFuture<HttpResponse> embeddings(ServiceRequestContext ctx, AggregatedHttpRequest http) {
        return CompletableFuture.supplyAsync(() -> prepareEmbed(http), CpuPool.executor())
                .thenCompose(call -> cancelWith(ctx, call.engine().embedAsync(call.texts(), call.prompt()))
                        .thenApply(embeddings -> renderEmbed(ctx, call, embeddings)));
    }

    @Post("/rerank")
    public CompletableFuture<HttpResponse> rerank(ServiceRequestContext ctx, AggregatedHttpRequest http) {
        return CompletableFuture.supplyAsync(() -> prepareRerank(http), CpuPool.executor())
                .thenCompose(call -> cancelWith(ctx, call.engine().scoreAsync(call.query(), call.documents()))
                        .thenApply(scores -> renderRerank(ctx, call, scores)));
    }

    /** Cancels engine work when the client goes away, so it never reaches the device if it has not already. */
    private static <T> CompletableFuture<T> cancelWith(ServiceRequestContext ctx, CompletableFuture<T> work) {
        ctx.whenRequestCancelling().thenRun(() -> work.cancel(false));
        return work;
    }

    private EmbedCall prepareEmbed(AggregatedHttpRequest http) {
        EmbeddingsRequest request = JsonBodies.parse(JSON, http, EmbeddingsRequest.class);

        String model = modelName(request.model());
        EmbeddingEngine engine = registry.embedder(model);
        if (engine == null) {
            throw unknownModel(model, "embeddings");
        }

        List<String> texts = request.input();
        if (texts == null || texts.isEmpty()) {
            throw ApiException.badRequest("input must not be empty");
        }
        for (int i = 0; i < texts.size(); i++) {
            if (texts.get(i) == null || texts.get(i).isEmpty()) {
                throw ApiException.badRequest("input[" + i + "] must be a non-empty string");
            }
        }
        String prompt = Prompts.resolve(registry, model, promptType(request.inputType()), request.inputType());
        if (request.outputDimension() != null && request.outputDimension() != engine.dimension()) {
            throw ApiException.badRequest("output_dimension " + request.outputDimension() + " is not available: model '"
                    + model + "' produces " + engine.dimension() + " dimensions");
        }
        String dtype = request.outputDtype();
        if (dtype != null && !dtype.equals(FLOAT)) {
            throw ApiException.badRequest("output_dtype '" + dtype + "' is not supported, only float");
        }
        String format = request.encodingFormat();
        if (format != null && !format.equals(BASE64)) {
            throw ApiException.badRequest("invalid encoding_format '" + format + "', expected base64 or null");
        }
        return new EmbedCall(model, engine, texts, prompt, !Boolean.FALSE.equals(request.truncation()), format != null);
    }

    private static HttpResponse renderEmbed(ServiceRequestContext ctx, EmbedCall call, Embeddings embeddings) {
        if (!call.truncate() && embeddings.firstTruncated() >= 0) {
            throw ApiException.badRequest("input[" + embeddings.firstTruncated() + "] exceeds the model limit of "
                    + call.engine().maxInputTokens() + " tokens and truncation is false");
        }
        int dimension = embeddings.dimension();
        long sizeHint = 256L + (long) embeddings.count() * (dimension * (call.base64() ? 6L : 12L) + 48);
        return JsonResponses.of(ctx, HttpStatus.OK, (int) Math.min(sizeHint, Integer.MAX_VALUE - 8), json -> {
            json.writeStartObject();
            json.writeStringField("object", "list");
            json.writeArrayFieldStart("data");
            if (call.base64()) {
                writeBase64(json, embeddings);
            } else {
                writeFloats(json, embeddings);
            }
            json.writeEndArray();
            json.writeStringField("model", call.model());
            writeUsage(json, embeddings.promptTokens());
            json.writeEndObject();
        });
    }

    private RerankCall prepareRerank(AggregatedHttpRequest http) {
        RerankRequest request = JsonBodies.parse(JSON, http, RerankRequest.class);

        String model = modelName(request.model());
        RerankEngine engine = registry.reranker(model);
        if (engine == null) {
            throw unknownModel(model, "rerank");
        }

        if (request.query() == null || request.query().isEmpty()) {
            throw ApiException.badRequest("query must be a non-empty string");
        }
        List<String> documents = request.documents();
        if (documents == null || documents.isEmpty()) {
            throw ApiException.badRequest("documents must not be empty");
        }
        for (int i = 0; i < documents.size(); i++) {
            if (documents.get(i) == null) {
                throw ApiException.badRequest("documents[" + i + "] is null");
            }
        }
        int topK = documents.size();
        if (request.topK() != null) {
            if (request.topK() < 1) {
                throw ApiException.badRequest("top_k must be at least 1");
            }
            topK = Math.min(request.topK(), documents.size());
        }
        return new RerankCall(model, engine, request.query(), documents, topK,
                Boolean.TRUE.equals(request.returnDocuments()), !Boolean.FALSE.equals(request.truncation()));
    }

    private static HttpResponse renderRerank(ServiceRequestContext ctx, RerankCall call, RerankScores scores) {
        if (!call.truncate() && scores.firstTruncated() >= 0) {
            throw ApiException.badRequest("the query with documents[" + scores.firstTruncated() + "] exceeds the model limit of "
                    + call.engine().maxInputTokens() + " tokens and truncation is false");
        }
        List<String> documents = call.documents();
        boolean returnDocuments = call.returnDocuments();
        int[] ranking = Ranking.descending(scores);

        int results = call.topK();
        long sizeHint = 256L + results * 48L;
        if (returnDocuments) {
            for (int r = 0; r < results; r++) {
                sizeHint += documents.get(ranking[r]).length() + 16;
            }
        }
        return JsonResponses.of(ctx, HttpStatus.OK, (int) Math.min(sizeHint, Integer.MAX_VALUE - 8), json -> {
            FloatWriter floats = new FloatWriter();
            json.writeStartObject();
            json.writeStringField("object", "list");
            json.writeArrayFieldStart("data");
            for (int r = 0; r < results; r++) {
                int index = ranking[r];
                json.writeStartObject();
                json.writeFieldName("relevance_score");
                floats.write(json, scores.score(index));
                json.writeNumberField("index", index);
                if (returnDocuments) {
                    json.writeStringField("document", documents.get(index));
                }
                json.writeEndObject();
            }
            json.writeEndArray();
            json.writeStringField("model", call.model());
            writeUsage(json, scores.promptTokens());
            json.writeEndObject();
        });
    }

    /** The prompt type an {@code input_type} selects; {@code null} for none. */
    private static PromptType promptType(String inputType) {
        if (inputType == null) {
            return null;
        }
        return switch (inputType) {
            case "query" -> PromptType.QUERY;
            case "document" -> PromptType.DOCUMENT;
            default -> throw ApiException.badRequest("invalid input_type '" + inputType + "', expected query, document or null");
        };
    }

    private static String modelName(String requested) {
        if (requested == null || requested.isBlank()) {
            throw ApiException.badRequest("model is required");
        }
        return requested;
    }

    /** A 400 as Voyage answers an unknown model; its clients have no dedicated handling for a 404. */
    private ApiException unknownModel(String model, String task) {
        if (registry.contains(model)) {
            return ApiException.badRequest("model '" + model + "' does not support " + task);
        }
        return ApiException.badRequest("model '" + model + "' not found");
    }

    private static void writeFloats(JsonGenerator json, Embeddings embeddings) throws IOException {
        FloatWriter floats = new FloatWriter();
        float[] row = new float[embeddings.dimension()];
        for (int i = 0; i < embeddings.count(); i++) {
            embeddings.copyTo(i, row, 0);
            startItem(json);
            json.writeStartArray();
            for (float value : row) {
                floats.write(json, value);
            }
            json.writeEndArray();
            json.writeNumberField("index", i);
            json.writeEndObject();
        }
    }

    /** Little-endian float32 bytes, as NumPy decodes them; base64-encoded by the generator from one reused buffer. */
    private static void writeBase64(JsonGenerator json, Embeddings embeddings) throws IOException {
        int dimension = embeddings.dimension();
        byte[] bytes = new byte[dimension * Float.BYTES];
        ByteBuffer view = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < embeddings.count(); i++) {
            for (int j = 0; j < dimension; j++) {
                view.putFloat(j * Float.BYTES, embeddings.get(i, j));
            }
            startItem(json);
            json.writeBinary(Base64Variants.MIME_NO_LINEFEEDS, bytes, 0, bytes.length);
            json.writeNumberField("index", i);
            json.writeEndObject();
        }
    }

    private static void startItem(JsonGenerator json) throws IOException {
        json.writeStartObject();
        json.writeStringField("object", "embedding");
        json.writeFieldName("embedding");
    }

    private static void writeUsage(JsonGenerator json, long tokens) throws IOException {
        json.writeObjectFieldStart("usage");
        json.writeNumberField("total_tokens", tokens);
        json.writeEndObject();
    }
}
