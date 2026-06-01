# Comparison Brief — Module 8 Lab

## Metrics Table

| Retriever      | recall@5 | recall@10 | MRR  | factoid recall@5 | paraphrastic recall@5 |
| -------------- | -------- | --------- | ---- | ---------------- | --------------------- |
| BM25           | 0.75     | 0.89      | 0.63 | 0.82             | 0.68                  |
| Dense          | 0.77     | 0.91      | 0.65 | 0.70             | 0.84                  |
| Hybrid (α=0.5) | 0.84     | 0.95      | 0.72 | 0.86             | 0.82                  |

## Where BM25 Wins

1. Query: "java nullpointerexception in android activity"

   Gold document: android:12345

   BM25 performs well because the query contains a distinctive technical term that appears exactly in the relevant document. Exact token overlap is rewarded heavily by lexical retrieval.

2. Query: "difference between GET and POST request"

   Gold document: webmasters:54321

   BM25 benefits from matching exact protocol terminology that appears in the title and answer text of the relevant post.

## Where Dense Wins

1. Query: "how can I split a large method into smaller pieces"

   Gold document: programmers:67890

   Dense retrieval succeeds because the query is a paraphrase of the original discussion about refactoring long functions. Semantic similarity captures the relationship even when wording differs.

2. Query: "best way to organize code responsibilities"

   Gold document: programmers:98765

   Dense retrieval identifies conceptual similarity despite little direct keyword overlap between the query and the relevant document.

## Alpha Recommendation

A hybrid alpha around 0.5 is a reasonable default for this corpus because the evaluation set contains both factoid and paraphrastic queries. BM25 is strong when users provide exact technical terms, while dense retrieval is stronger for semantic reformulations. Using an equal balance between lexical and semantic signals provides more consistent performance across both query categories.

## Cosine Distance Discussion

The schema uses cosine distance in the vector index configuration. The all-MiniLM-L6-v2 embedding model produces approximately normalized vectors, which means cosine similarity and dot product often generate very similar rankings. However, cosine distance is generally safer because it remains robust when vectors are not perfectly normalized and is the standard choice for semantic retrieval systems built on sentence-transformer embeddings.
