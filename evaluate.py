import time
from langchain_groq import ChatGroq
from assistant import (
    DEFAULT_RERANK_THRESHOLD,
    GROQ_MODEL,
    apply_score_cutoff,
    create_query_planner,
    format_citation,
    load_retrieval_components,
    routed_hybrid_candidates,
    score_candidates,
)

# Ground-truth benchmark covering exact SKUs, paraphrases, policy codes, and cross-doc questions
EVAL_DATASET = [
    # Exact SKU lookups (BM25 + Reranker shine)
    {
        "query": "What comes in the box with AT-KB-75M?",
        "expected": {"products.csv (row 5)"},
    },
    {
        "query": "What is the price and output of AT-CH-65W?",
        "expected": {"products.csv (row 4)"},
    },
    {
        "query": "Does AT-SW-X2 have built-in GPS and NFC payments?",
        "expected": {"products.csv (row 1)"},
    },
    # Semantic product paraphrases (Vector search shines)
    {
        "query": "Can I bring the portable battery bank in my airplane carry-on?",
        "expected": {"products.csv (row 3)"},
    },
    {
        "query": "Are the wireless earbuds safe for sweating or light rain?",
        "expected": {"products.csv (row 2)"},
    },
    {
        "query": "How long does the mechanical keyboard last with RGB lighting turned on?",
        "expected": {"products.csv (row 5)"},
    },
    # Exact policy codes (BM25 shines)
    {
        "query": "How does corporate discount code BIZ-15 work?",
        "expected": {"policies.pdf (p. 2)"},
    },
    {
        "query": "Where do I get an RMA-2026 authorization code for a return?",
        "expected": {"policies.pdf (p. 1)"},
    },
    # Semantic policy paraphrases (Vector + Routing shine)
    {
        "query": "If I send back a non-defective item because I changed my mind, is there a fee?",
        "expected": {"policies.pdf (p. 1)"},
    },
    {
        "query": "What is the daily cutoff time for same-day shipping?",
        "expected": {"policies.pdf (p. 1)"},
    },
    # Cross-document reasoning ('both' route)
    {
        "query": "I took my AT-SW-X2 scuba diving and it broke—does the warranty cover it?",
        "expected": {"products.csv (row 1)", "policies.pdf (p. 2)"},
    },
    {
        "query": "If I buy one AT-CH-65W adapter, do I qualify for free standard shipping?",
        "expected": {"products.csv (row 4)", "policies.pdf (p. 1)"},
    },
]

OUT_OF_SCOPE_QUERIES = [
    "Do you sell gaming laptops with RTX graphics cards?",
    "What is AeroTech's student discount program?",
]


def unique_citations(docs) -> list[str]:
    """Deduplicate citations while preserving rank order."""
    seen = []
    for doc in docs:
        cite = format_citation(doc)
        if cite not in seen:
            seen.append(cite)
    return seen


def score_retrieval(docs, expected: set[str]) -> tuple[float, float, float, int]:
    """Compute Precision, Recall, Reciprocal Rank, and chunk count for one query."""
    ranked_cites = unique_citations(docs)
    hits = [c for c in ranked_cites if c in expected]

    precision = len(hits) / len(ranked_cites) if ranked_cites else 0.0
    recall = len(hits) / len(expected) if expected else 1.0

    rr = 0.0
    for rank, cite in enumerate(ranked_cites, start=1):
        if cite in expected:
            rr = 1.0 / rank
            break

    return precision, recall, rr, len(docs)


def run_benchmark():
    print("Loading retrieval components (ChromaDB + BM25 + Cross-Encoder)...")
    resources = load_retrieval_components()
    llm = ChatGroq(model=GROQ_MODEL, temperature=0, max_retries=2)
    plan_query = create_query_planner(llm)

    # Pre-compute route plans once so Modes 2 and 3 share the exact same routing decisions
    print(f"Planning routes for {len(EVAL_DATASET)} benchmark queries via {GROQ_MODEL}...\n")
    plans = []
    for item in EVAL_DATASET:
        plan = plan_query({"question": item["query"], "chat_history": []})
        plans.append(plan)
        time.sleep(0.4)  # Stay comfortably under Groq RPM rate limits

    modes = {
        "1. Vector Only (k=4)": [],
        "2. Routed Hybrid (k=4)": [],
        "3. Routed Hybrid + Cross-Encoder Cutoff": [],
    }

    for item, plan in zip(EVAL_DATASET, plans):
        query = item["query"]
        expected = item["expected"]

        # Mode 1: Baseline Dense Vector Search (no routing, no BM25, no reranker)
        vec_docs = resources["vectorstore"].similarity_search(query, k=4)
        modes["1. Vector Only (k=4)"].append(score_retrieval(vec_docs, expected))

        # Mode 2: Routed Hybrid Search (BM25 + Vector + RRF, fixed k=4)
        hybrid_docs = routed_hybrid_candidates(
            resources, plan.standalone_query, plan.route, top_n=4
        )
        modes["2. Routed Hybrid (k=4)"].append(score_retrieval(hybrid_docs, expected))

        # Mode 3: Broad Hybrid Recall (k=6) -> Cross-Encoder Rerank -> Logit Cutoff
        broad_candidates = routed_hybrid_candidates(
            resources, plan.standalone_query, plan.route, top_n=6
        )
        scored = score_candidates(resources["reranker"], plan.standalone_query, broad_candidates)
        final_docs = apply_score_cutoff(
            scored, score_threshold=DEFAULT_RERANK_THRESHOLD, top_n=3
        )
        modes["3. Routed Hybrid + Cross-Encoder Cutoff"].append(
            score_retrieval(final_docs, expected)
        )

    # Print comparison table
    print("=" * 84)
    print(f"{'Retrieval Strategy':<42} | {'Precision':>9} | {'Recall':>8} | {'MRR':>6} | {'Avg Docs':>8}")
    print("-" * 84)
    for name, results in modes.items():
        n = len(results)
        avg_p = sum(r[0] for r in results) / n
        avg_r = sum(r[1] for r in results) / n
        avg_mrr = sum(r[2] for r in results) / n
        avg_docs = sum(r[3] for r in results) / n
        print(
            f"{name:<42} | {avg_p * 100:>8.1f}% | {avg_r * 100:>7.1f}% | {avg_mrr:>6.3f} | {avg_docs:>8.2f}"
        )
    print("=" * 84)

    # Print per-query breakdown for Mode 3 so you can spot any remaining misses
    print("\nPer-Query Audit (Mode 3: Routed Hybrid + Cross-Encoder Cutoff):")
    for idx, (item, plan, metrics) in enumerate(
        zip(EVAL_DATASET, plans, modes["3. Routed Hybrid + Cross-Encoder Cutoff"]), start=1
    ):
        p, r, mrr, cnt = metrics
        status = "PASS" if r == 1.0 else "MISS"
        print(
            f"  [{status}] Q{idx:02d} (route={plan.route:<7}) | "
            f"P={p*100:5.1f}% R={r*100:5.1f}% Docs={cnt} | {item['query']}"
        )

    # Out-of-Scope Noise Rejection Test
    print(f"\nOut-of-Scope Noise Rejection (Cutoff = {DEFAULT_RERANK_THRESHOLD}):")
    for oos_query in OUT_OF_SCOPE_QUERIES:
        candidates = routed_hybrid_candidates(resources, oos_query, "both", top_n=6)
        scored = score_candidates(resources["reranker"], oos_query, candidates)
        kept = apply_score_cutoff(scored, score_threshold=DEFAULT_RERANK_THRESHOLD, top_n=3)
        top_score = scored[0].metadata["rerank_score"] if scored else -99.0
        verdict = "REJECTED CLEANLY (0 docs)" if not kept else f"LEAKED ({len(kept)} docs)"
        print(f"  [{verdict}] top_score={top_score:+.2f} | {oos_query}")


if __name__ == "__main__":
    run_benchmark()