"""
setup_pipeline.py – One-shot setup script
==========================================
Runs both pipeline stages in order:

  STAGE 1 – pdf_processor.py
      dataset.pdf → data/bis_standards.json
      (per-standard segmentation, domain classification, intent derivation,
       multi-vector text construction)

  STAGE 2 – build_index.py
      data/bis_standards.json → data/faiss_index.bin
                               → data/index_meta.json
                               → data/bm25_corpus.json
      (multi-vector BGE embeddings, FAISS IndexFlatIP, BM25 tokenised corpus)

Usage:
    python setup_pipeline.py
    python setup_pipeline.py --pdf path/to/custom.pdf
    python setup_pipeline.py --stage 1          # only PDF processing
    python setup_pipeline.py --stage 2          # only index building
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

# Make src/ importable
sys.path.insert(0, str(Path(__file__).parent))


def run_stage1(pdf_path: Path, out_dir: Path) -> int:
    """Parse PDF → data/bis_standards.json. Returns number of standards."""
    from src.pdf_processor import parse_pdf

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "bis_standards.json"

    t0 = time.perf_counter()
    standards = parse_pdf(str(pdf_path))
    elapsed = time.perf_counter() - t0

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(standards, f, indent=2, ensure_ascii=False)

    print(f"\n[setup] Stage 1 complete in {elapsed:.1f}s")
    print(f"[setup] Saved {len(standards)} standards → {out_path}")

    # Print domain distribution
    from collections import Counter
    domains = Counter(s.get("domain", "unknown") for s in standards)
    print("[setup] Domain distribution:")
    for domain, count in domains.most_common():
        print(f"         {domain:20s} {count:4d} standards")

    return len(standards)


def run_stage2(out_dir: Path) -> None:
    """Build FAISS + BM25 index from data/bis_standards.json."""
    import src.build_index as bi

    t0 = time.perf_counter()
    bi.main()
    elapsed = time.perf_counter() - t0
    print(f"\n[setup] Stage 2 complete in {elapsed:.1f}s")


def main():
    parser = argparse.ArgumentParser(
        description="BIS RAG Pipeline – Setup",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--pdf",
        default="dataset.pdf",
        help="Path to BIS SP 21 PDF (default: dataset.pdf)",
    )
    parser.add_argument(
        "--stage",
        type=int,
        choices=[1, 2],
        default=None,
        help="Run only stage 1 or 2 (default: run both)",
    )
    parser.add_argument(
        "--data-dir",
        default="data",
        help="Output directory for generated files (default: data/)",
    )
    args = parser.parse_args()

    pdf_path = Path(args.pdf)
    out_dir = Path(args.data_dir)

    print("=" * 65)
    print("  BIS Standards Recommendation Engine – Pipeline Setup")
    print("=" * 65)

    # ── Stage 1 ────────────────────────────────────────────────────────────
    if args.stage in (None, 1):
        if not pdf_path.exists():
            print(f"\n[setup] ERROR: PDF not found at '{pdf_path}'")
            print("  Place dataset.pdf in the project root, or pass --pdf <path>")
            sys.exit(1)

        print(f"\n{'─'*65}")
        print("  STAGE 1/2 – PDF Parsing & Structuring")
        print(f"{'─'*65}")
        n = run_stage1(pdf_path, out_dir)
    else:
        n = None

    # ── Stage 2 ────────────────────────────────────────────────────────────
    if args.stage in (None, 2):
        standards_path = out_dir / "bis_standards.json"
        if not standards_path.exists():
            print(f"\n[setup] ERROR: {standards_path} not found.")
            print("  Run Stage 1 first: python setup_pipeline.py --stage 1")
            sys.exit(1)

        print(f"\n{'─'*65}")
        print("  STAGE 2/2 – Embedding & Index Building")
        print(f"{'─'*65}")
        run_stage2(out_dir)

    # ── Done ───────────────────────────────────────────────────────────────
    print(f"\n{'='*65}")
    print("  ✅  Setup complete!")
    print(f"{'='*65}")
    print("\nNext steps:")
    print("  1. Validate on public test set:")
    print("       python inference.py --input public_test_set.json \\")
    print("                           --output data/public_results.json")
    print("  2. Evaluate:")
    print("       python eval_script.py --results data/public_results.json")
    print("  3. Launch web UI:")
    print("       python src/app.py")
    print()


if __name__ == "__main__":
    main()
