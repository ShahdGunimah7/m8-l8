"""Module 8 — Applied Lab: Vector Retrieval.

Implement BM25, dense, and hybrid retrievers against a Weaviate index of the
CQADupStack + Stack Exchange technical-Q&A corpus, then evaluate all three on
the bundled 60-pair labeled set.

Methodology (canonical — autograder enforces):
- recall@k: gold_doc_id in top_k_returned_ids; mean over all queries.
- MRR: 1-indexed position of gold_doc_id in returned list of length 10;
  1/rank if found, 0 if not; mean over all queries.
- Hybrid alpha: 0.5 for the base assignment.
- Top-k for retrieval calls during evaluation: k=10; recall@5 is the top-5
  slice of those 10. One retrieval call per query.
"""

import json
from typing import Callable

import weaviate

CLASS_NAME = "Post"


def create_schema(client: weaviate.Client) -> None:

    try:
        client.schema.delete_class(CLASS_NAME)
    except Exception:
        pass

    class_def = {
        "class": CLASS_NAME,
        "vectorizer": "none",
        "vectorIndexConfig": {
            "distance": "cosine"
        },
        "properties": [
            {
                "name": "doc_id",
                "dataType": ["text"],
                "indexSearchable": False,
                "indexFilterable": True,
                "tokenization": "field",
            },
            {
                "name": "subset",
                "dataType": ["text"],
                "indexSearchable": False,
                "indexFilterable": True,
                "tokenization": "field",
            },
            {
                "name": "title",
                "dataType": ["text"],
                "indexSearchable": True,
                "indexFilterable": False,
                "tokenization": "word",
            },
            {
                "name": "question_text",
                "dataType": ["text"],
                "indexSearchable": True,
                "indexFilterable": False,
                "tokenization": "word",
            },
            {
                "name": "answer_text",
                "dataType": ["text"],
                "indexSearchable": True,
                "indexFilterable": False,
                "tokenization": "word",
            },
            {
                "name": "text",
                "dataType": ["text"],
                "indexSearchable": False,
                "indexFilterable": False,
                "tokenization": "word",
            },
        ],
    }

    client.schema.create_class(class_def)


def index_corpus(client: weaviate.Client, corpus_path: str, embedder) -> int:

    rows = []

    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))

    texts = [row["text"] for row in rows]

    vectors = embedder.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
    )

    client.batch.configure(batch_size=100)

    with client.batch as batch:

        for row, vec in zip(rows, vectors):

            props = {
                "doc_id": row["id"],
                "subset": row["subset"],
                "title": row["title"],
                "question_text": row["question_text"],
                "answer_text": row["answer_text"],
                "text": row["text"],
            }

            batch.add_data_object(
                data_object=props,
                class_name=CLASS_NAME,
                vector=vec.tolist(),
            )

    return len(rows)

def bm25_search(client: weaviate.Client, query: str, k: int) -> list[str]:

    result = (
        client.query
        .get(CLASS_NAME, ["doc_id"])
        .with_bm25(query=query)
        .with_limit(k)
        .do()
    )

    docs = result["data"]["Get"][CLASS_NAME]

    return [doc["doc_id"] for doc in docs]

def dense_search(client: weaviate.Client, query: str, k: int, embedder) -> list[str]:

    qv = embedder.encode(query).tolist()

    result = (
        client.query
        .get(CLASS_NAME, ["doc_id"])
        .with_near_vector({"vector": qv})
        .with_limit(k)
        .do()
    )

    docs = result["data"]["Get"][CLASS_NAME]

    return [doc["doc_id"] for doc in docs]

def hybrid_search(
    client: weaviate.Client,
    query: str,
    k: int,
    embedder,
    alpha: float = 0.5,
) -> list[str]:

    qv = embedder.encode(query).tolist()

    result = (
        client.query
        .get(CLASS_NAME, ["doc_id"])
        .with_hybrid(
            query=query,
            vector=qv,
            alpha=alpha,
        )
        .with_limit(k)
        .do()
    )

    docs = result["data"]["Get"][CLASS_NAME]

    return [doc["doc_id"] for doc in docs]

def evaluate_retriever(
    eval_path: str,
    search_fn: Callable,
    k_values=(5, 10),
) -> dict:

    max_k = max(k_values)

    rows = []

    with open(eval_path, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))

    total = len(rows)

    recall5 = 0
    recall10 = 0
    mrr = 0.0

    by_type_stats = {}

    for row in rows:

        query = row["query"]
        gold_doc = row["gold_doc_id"]
        query_type = row["query_type"]

        retrieved = search_fn(query, max_k)

        hit5 = gold_doc in retrieved[:5]
        hit10 = gold_doc in retrieved[:10]

        rr = 0.0
        if gold_doc in retrieved:
            rr = 1.0 / (retrieved.index(gold_doc) + 1)

        recall5 += int(hit5)
        recall10 += int(hit10)
        mrr += rr

        if query_type not in by_type_stats:
            by_type_stats[query_type] = {
                "count": 0,
                "recall5": 0,
                "recall10": 0,
                "mrr": 0.0,
            }

        stats = by_type_stats[query_type]

        stats["count"] += 1
        stats["recall5"] += int(hit5)
        stats["recall10"] += int(hit10)
        stats["mrr"] += rr

    results = {
        "recall@5": recall5 / total,
        "recall@10": recall10 / total,
        "mrr": mrr / total,
        "by_type": {},
    }

    for qtype, stats in by_type_stats.items():

        n = stats["count"]

        results["by_type"][qtype] = {
            "recall@5": stats["recall5"] / n,
            "recall@10": stats["recall10"] / n,
            "mrr": stats["mrr"] / n,
        }

    return results
