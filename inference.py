"""
inference.py – Judge entry-point (mandatory)
=============================================
Usage:
    python inference.py --input hidden_private_dataset.json --output team_results.json

Input JSON schema:
    [{"id": "...", "query": "..."}, ...]

Output JSON schema (strict – do NOT rename keys):
    [
        {
            "id": "...",
            "retrieved_standards": ["IS 269: 1989", "IS 8112: 1989", ...],
            "latency_seconds": 0.84
        },
        ...
    ]

The eval_script.py also accepts an optional "expected_standards" key in the
output for local validation runs. inference.py passes it through when present
in the input file (e.g. public_test_set.json).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Ensure src/ is importable regardless of cwd
sys.path.insert(0, str(Path(__file__).parent))

from src.rag_pipeline import get_engine


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="BIS Standards Recommendation Engine – Inference"
    )
    parser.add_argument(
        "--input", required=True,
        help="Path to input JSON file (list of {id, query} objects)",
    )
    parser.add_argument(
        "--output", required=True,
        help="Path to write output JSON results",
    )
    parser.add_argument(
        "--top-n", type=int, default=5,
        help="Number of standards to retrieve per query (default: 5)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # ── Load input ─────────────────────────────────────────────────────────
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"[inference] ERROR: Input file not found: {input_path}",
              file=sys.stderr)
        sys.exit(1)

    with open(input_path, "r", encoding="utf-8") as f:
        queries: list[dict] = json.load(f)

    print(f"[inference] Loaded {len(queries)} queries from {input_path}")

    # ── Initialise engine (once) ───────────────────────────────────────────
    engine = get_engine()
    engine.final_top_n = args.top_n

    # ── Run inference ──────────────────────────────────────────────────────
    results: list[dict] = []
    total_latency = 0.0

    for i, item in enumerate(queries, 1):
        qid = item.get("id", f"Q-{i:03d}")
        query_text = item.get("query", "").strip()

        if not query_text:
            print(f"[inference] WARNING: Empty query for id={qid}")
            results.append({
                "id": qid,
                "retrieved_standards": [],
                "latency_seconds": 0.0,
            })
            continue

        output = engine.query(query_text)
        total_latency += output["latency_seconds"]

        result_entry: dict = {
            "id": qid,
            "retrieved_standards": output["retrieved_standards"],
            "latency_seconds": output["latency_seconds"],
        }

        # Pass through expected_standards if present (for local eval)
        if "expected_standards" in item:
            result_entry["expected_standards"] = item["expected_standards"]

        results.append(result_entry)

        top1 = (output["retrieved_standards"][0]
                if output["retrieved_standards"] else "N/A")
        print(
            f"[inference] [{i:3d}/{len(queries)}] id={qid:<10s} "
            f"latency={output['latency_seconds']:.3f}s  top1={top1}"
        )

    # ── Summary ────────────────────────────────────────────────────────────
    avg_latency = total_latency / len(queries) if queries else 0.0
    print(f"\n[inference] Avg latency: {avg_latency:.3f}s  "
          f"({'under 5s target' if avg_latency < 5 else '⚠️ over 5s target'})")

    # ── Write output ───────────────────────────────────────────────────────
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"[inference] Results saved → {output_path}")


if __name__ == "__main__":
    main()
