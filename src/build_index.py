"""
STAGE 2 – Index Builder
=======================
Embeds all BIS standards using sentence-transformers and builds a FAISS index.

Multi-vector strategy:
    Each standard produces THREE embedding vectors:
        vec_title        – standard_id + domain + title + intent + keywords
        vec_scope        – standard_id + scope + use_cases + keywords
        vec_requirements – standard_id + title + requirements text

    All three are stored in a single FAISS IndexFlatIP.
    The metadata file maps each FAISS position back to (standard_id, vec_type).

    At query time, scores from all three vectors for the same standard are
    aggregated (max-pooling) before ranking.

Index files produced:
    data/faiss_index.bin   – FAISS IndexFlatIP (cosine via normalised IP)
    data/index_meta.json   – position → {standard_id, vec_type}
    data/bm25_corpus.json  – tokenised corpus for BM25 hybrid retrieval
"""

from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# ── Config ─────────────────────────────────────────────────────────────────────
# bge-small: 384-dim, ~33MB, ~5ms/query — matches rag_pipeline.py
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
BATCH_SIZE = 64          # small model fits larger batches in CPU RAM

# Vector field names to embed (must match keys in bis_standards.json)
VEC_FIELDS = ["vec_title", "vec_scope", "vec_requirements"]


# ══════════════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════════════

def load_standards(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def embed_batch(texts: list[str], model: SentenceTransformer) -> np.ndarray:
    """Embed texts; returns float32 (N, dim) normalised array."""
    vecs = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    return vecs.astype(np.float32)


def build_bm25_corpus(standards: list[dict]) -> list[dict]:
    """
    Build a tokenised corpus for BM25 retrieval.
    Each entry: {standard_id, tokens, domain, keywords, title}
    """
    import re
    corpus = []
    for s in standards:
        # Combine all text fields for BM25
        combined = " ".join(filter(None, [
            s.get("standard_id", ""),
            s.get("title", ""),
            s.get("domain", ""),
            s.get("scope", ""),
            s.get("use_cases", ""),
            " ".join(s.get("requirements", [])[:10]),
            " ".join(s.get("keywords", [])),
        ]))
        tokens = re.findall(r"\b[a-zA-Z0-9]{2,}\b", combined.lower())
        corpus.append({
            "standard_id": s["standard_id"],
            "tokens": tokens,
            "domain": s.get("domain", ""),
            "keywords": s.get("keywords", []),
            "title": s.get("title", ""),
        })
    return corpus


# ══════════════════════════════════════════════════════════════════════════════
# Main build function
# ══════════════════════════════════════════════════════════════════════════════

def main():
    base_dir = Path(__file__).parent.parent
    data_dir = base_dir / "data"
    standards_path = data_dir / "bis_standards.json"
    index_path = data_dir / "faiss_index.bin"
    meta_path = data_dir / "index_meta.json"
    bm25_path = data_dir / "bm25_corpus.json"

    if not standards_path.exists():
        raise FileNotFoundError(
            "bis_standards.json not found. Run pdf_processor.py first:\n"
            "  python src/pdf_processor.py"
        )

    standards = load_standards(str(standards_path))
    print(f"[build_index] Loaded {len(standards)} standards.")

    # ── Load embedding model ───────────────────────────────────────────────
    print(f"[build_index] Loading model: {EMBED_MODEL}")
    model = SentenceTransformer(EMBED_MODEL)
    dim = model.get_sentence_embedding_dimension()
    print(f"[build_index] Embedding dimension: {dim}")

    # ── Build multi-vector embeddings ──────────────────────────────────────
    # Collect (text, standard_id, vec_type) triples
    all_texts: list[str] = []
    all_meta: list[dict] = []   # positional metadata for FAISS

    for s in standards:
        for vf in VEC_FIELDS:
            text = s.get(vf) or s.get("embedding_text", "")
            if not text.strip():
                # Fallback: use embedding_text
                text = s.get("embedding_text", s["standard_id"])
            all_texts.append(text)
            all_meta.append({
                "standard_id": s["standard_id"],
                "vec_type": vf,
            })

    print(f"[build_index] Total vectors to embed: {len(all_texts)} "
          f"({len(standards)} standards × {len(VEC_FIELDS)} vec types)")

    # ── Embed ──────────────────────────────────────────────────────────────
    embeddings = embed_batch(all_texts, model)

    # ── Build FAISS IndexFlatIP ────────────────────────────────────────────
    # IndexFlatIP with normalised vectors = cosine similarity
    # For >5000 vectors, consider IndexIVFFlat for speed
    n_vectors = embeddings.shape[0]

    if n_vectors > 5000:
        # IVF index: faster search, slight accuracy trade-off
        nlist = min(int(n_vectors ** 0.5), 256)
        quantizer = faiss.IndexFlatIP(dim)
        index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
        print(f"[build_index] Training IVF index (nlist={nlist})...")
        index.train(embeddings)
        index.nprobe = max(nlist // 4, 4)   # search 25% of cells
    else:
        # Flat exact search (preferred for small corpora like BIS SP 21)
        index = faiss.IndexFlatIP(dim)

    index.add(embeddings)
    print(f"[build_index] FAISS index: {index.ntotal} vectors, dim={dim}")

    # ── Persist ────────────────────────────────────────────────────────────
    faiss.write_index(index, str(index_path))
    print(f"[build_index] Saved FAISS index → {index_path}")

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({
            "positions": all_meta,          # list[{standard_id, vec_type}]
            "standard_ids": [m["standard_id"] for m in all_meta],  # legacy compat
            "embed_model": EMBED_MODEL,
            "vec_fields": VEC_FIELDS,
            "n_standards": len(standards),
            "n_vectors": n_vectors,
        }, f, indent=2)
    print(f"[build_index] Saved meta → {meta_path}")

    # ── BM25 corpus ────────────────────────────────────────────────────────
    bm25_corpus = build_bm25_corpus(standards)
    with open(bm25_path, "w", encoding="utf-8") as f:
        json.dump(bm25_corpus, f, ensure_ascii=False)
    print(f"[build_index] Saved BM25 corpus → {bm25_path}")

    print(f"\n[build_index] ✅ Done. {len(standards)} standards indexed.")


if __name__ == "__main__":
    main()
