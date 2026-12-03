package com.ragulabs.djembed.server.voyage;

import java.util.List;

/**
 * Body of {@code /voyage/v1/rerank}.
 */
record RerankRequest(
        String model,
        String query,
        List<String> documents,
        Integer topK,
        Boolean returnDocuments,
        Boolean truncation) {
}
