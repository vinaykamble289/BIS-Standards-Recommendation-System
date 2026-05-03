"""
STAGE 2 – RAG Pipeline (Retrieval-Only, No Generative LLM)
===========================================================

Architecture:
    Query
      │
      ├─► [Query Expansion]  domain synonym injection (rule-based)
      │
      ├─► [Dense Retrieval]  FAISS multi-vector search (BGE embeddings)
      │       └─ Top-20 candidates per vec_type → max-pool per standard
      │
      ├─► [BM25 Retrieval]   rank_bm25 keyword search
      │       └─ Top-20 candidates
      │
      ├─► [Hybrid Fusion]    Reciprocal Rank Fusion (RRF) of both lists
      │
      ├─► [Domain Filter]    optional: restrict to detected query domain
      │
      ├─► [Cross-Encoder]    ms-marco-MiniLM reranker on top-20 fused
      │
      └─► [Output]           Top-5 standard IDs + rationale (no LLM)

Scoring formula (pre-reranker):
    RRF_score(d) = Σ  1 / (k + rank_i(d))   for each retrieval list i
    k = 60  (standard RRF constant)

Rationale: built from structured metadata fields — zero hallucination.
"""

from __future__ import annotations

import json
import re
import time
from functools import lru_cache
from pathlib import Path
from typing import Optional

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder

# ── Model identifiers ──────────────────────────────────────────────────────────
# bge-small: 384-dim, ~33MB, ~5ms/query on CPU — 3x faster than bge-base
# with only marginal accuracy loss on this domain
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# BGE query prefix (document texts are NOT prefixed)
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# ── Retrieval hyper-parameters ─────────────────────────────────────────────────
DENSE_TOP_K = 20        # FAISS candidates per vec_type
BM25_TOP_K = 20         # BM25 candidates
RRF_K = 60              # RRF constant (higher = smoother rank blending)
RERANK_TOP_K = 12       # candidates fed to cross-encoder (reduced for speed)
FINAL_TOP_N = 5         # standards returned to caller
SCORE_THRESHOLD = 0.0   # minimum rerank score (cross-encoder raw logit)

# ── Query expansion synonyms ───────────────────────────────────────────────────
# Maps abbreviations / short forms → expanded terms added to query
QUERY_SYNONYMS: dict[str, list[str]] = {
    r"\bopc\b":         ["ordinary portland cement"],
    r"\bppc\b":         ["portland pozzolana cement"],
    r"\bpsc\b":         ["portland slag cement"],
    r"\brcc\b":         ["reinforced cement concrete"],
    r"\btmt\b":         ["thermo mechanically treated steel bar"],
    r"\bhsd\b":         ["high strength deformed bar"],
    r"\baac\b":         ["autoclaved aerated concrete block"],
    r"\bfal-g\b":       ["fly ash lime gypsum brick"],
    r"\bfa brick\b":    ["fly ash brick"],
    r"\bm-sand\b":      ["manufactured sand fine aggregate"],
    r"\bmsand\b":       ["manufactured sand fine aggregate"],
    r"\bwpc\b":         ["white portland cement"],
    r"\bsrc\b":         ["sulphate resisting cement"],
    r"\bhap\b":         ["high alumina cement"],
    r"\bpipe\b":        ["precast concrete pipe drainage water main"],
    r"\bblock\b":       ["concrete masonry block hollow solid"],
    r"\bbrick\b":       ["clay brick masonry unit"],
    r"\baggregate\b":   ["coarse fine aggregate natural source concrete"],
    r"\bcement\b":      ["portland cement binding material construction"],
    r"\bconcrete\b":    ["cement concrete structural reinforced"],
    r"\bsteel\b":       ["reinforcement bar structural steel"],
    r"\bmortar\b":      ["masonry mortar cement sand mix"],
    r"\btile\b":        ["ceramic floor wall tile"],
    r"\bglass\b":       ["float glass glazing sheet"],
    r"\blime\b":        ["hydrated lime calcined building"],
    r"\bgypsum\b":      ["gypsum plaster building material"],
    r"\bplywood\b":     ["plywood board timber panel"],
    r"\bpaint\b":       ["paint coating primer surface finish"],
    r"\binsulation\b":  ["thermal acoustic insulation material"],
    r"\bwaterproof\b":  ["waterproofing membrane damp proof"],
    r"\broofing\b":     ["roofing sheet tile corrugated asbestos"],
    r"\basbestos\b":    ["asbestos cement sheet corrugated roofing"],
}

# Domain keyword sets for query domain detection
DOMAIN_DETECT: dict[str, list[str]] = {
    "cement":        ["cement", "portland", "pozzolana", "slag", "opc", "ppc",
                      "psc", "clinker", "masonry cement", "supersulphated"],
    "aggregates":    ["aggregate", "coarse", "fine aggregate", "gravel", "sand",
                      "natural source", "grading", "sieve"],
    "concrete":      ["concrete", "rcc", "precast", "reinforced concrete",
                      "ready mix", "prestressed"],
    "masonry":       ["brick", "block", "masonry", "mortar", "hollow block",
                      "fly ash brick", "calcium silicate"],
    "steel":         ["steel", "rebar", "reinforcement", "tmt", "bar", "wire"],
    "pipes":         ["pipe", "culvert", "drainage", "sewer", "water main"],
    "roofing":       ["roof", "roofing sheet", "tile", "asbestos", "corrugated"],
    "lime":          ["lime", "calcined", "hydrated lime"],
    "gypsum":        ["gypsum", "plaster of paris"],
    "glass":         ["glass", "glazing"],
    "timber":        ["timber", "wood", "plywood", "particle board"],
    "waterproofing": ["waterproof", "damp proof", "bitumen", "membrane"],
    "insulation":    ["insulation", "thermal", "acoustic", "mineral wool"],
    "paint":         ["paint", "primer", "varnish", "coating"],
    "flooring":      ["floor", "tile", "mosaic", "terrazzo", "ceramic"],
}

# IS code mention pattern (for keyword score bonus)
IS_MENTION_RE = re.compile(
    r"\bIS\s*\d+(?:\s*\(Part\s*\d+\))?(?:\s*:\s*\d{4})?\b",
    re.IGNORECASE,
)

# Grade number pattern — matches "33 grade", "43 grade", "53 grade" etc.
GRADE_RE = re.compile(r"\b(\d+)\s*grade\b", re.IGNORECASE)

# Normalise IS IDs for comparison (strip spaces, lowercase)
def _norm_id(s: str) -> str:
    return re.sub(r"\s+", "", s).lower().replace("part", "part")


# ══════════════════════════════════════════════════════════════════════════════
# BM25 wrapper (lazy import — rank_bm25 is optional but recommended)
# ══════════════════════════════════════════════════════════════════════════════

class BM25Index:
    """Thin wrapper around rank_bm25.BM25Okapi."""

    def __init__(self, corpus: list[dict]):
        """
        corpus: list of {standard_id, tokens, domain, keywords, title}
        """
        try:
            from rank_bm25 import BM25Okapi
            tokenised = [entry["tokens"] for entry in corpus]
            self._bm25 = BM25Okapi(tokenised)
            self._ids = [entry["standard_id"] for entry in corpus]
            self._available = True
            print(f"[rag_pipeline] BM25 index built ({len(corpus)} docs).")
        except ImportError:
            print("[rag_pipeline] WARNING: rank_bm25 not installed. "
                  "BM25 retrieval disabled. Install with: pip install rank-bm25")
            self._available = False

    @property
    def available(self) -> bool:
        return self._available

    def search(self, query_tokens: list[str], top_k: int = 20) -> list[tuple[str, float]]:
        """Returns [(standard_id, bm25_score), ...] sorted descending."""
        if not self._available:
            return []
        scores = self._bm25.get_scores(query_tokens)
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(self._ids[i], float(scores[i])) for i in top_indices if scores[i] > 0]


# ══════════════════════════════════════════════════════════════════════════════
# Reciprocal Rank Fusion
# ══════════════════════════════════════════════════════════════════════════════

def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    k: int = RRF_K,
) -> list[tuple[str, float]]:
    """
    Merge multiple ranked lists using RRF.
    Returns [(standard_id, rrf_score), ...] sorted descending.
    """
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, std_id in enumerate(ranked, start=1):
            scores[std_id] = scores.get(std_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


# ══════════════════════════════════════════════════════════════════════════════
# Query utilities
# ══════════════════════════════════════════════════════════════════════════════

def expand_query(query: str) -> str:
    """
    Inject domain synonyms into the query string.
    Purely additive — original query is preserved.
    """
    additions: list[str] = []
    q_lower = query.lower()
    for pattern, expansions in QUERY_SYNONYMS.items():
        if re.search(pattern, q_lower):
            additions.extend(expansions)
    if additions:
        return query + " " + " ".join(additions)
    return query


def detect_query_domain(query: str) -> Optional[str]:
    """
    Detect the primary domain of the query for optional domain filtering.
    Returns domain string or None if ambiguous.
    """
    q_lower = query.lower()
    scores: dict[str, int] = {}
    for domain, kws in DOMAIN_DETECT.items():
        scores[domain] = sum(1 for kw in kws if kw in q_lower)
    best_domain = max(scores, key=scores.get)
    return best_domain if scores[best_domain] >= 1 else None


def tokenize_query(query: str) -> list[str]:
    """Simple whitespace + punctuation tokeniser for BM25."""
    return re.findall(r"\b[a-zA-Z0-9]{2,}\b", query.lower())


def keyword_score(query: str, record: dict) -> float:
    """
    Compute a [0, 1] keyword overlap score between query and record.
    Components:
        1. Direct IS code mention in query matching this standard
        2. Grade number match (e.g. "33 grade" must match "33 GRADE" in title)
        3. Domain keyword overlap
        4. Title word overlap (Jaccard-like)
    """
    score = 0.0
    q_lower = query.lower()
    std_id = record.get("standard_id", "")
    title_lower = record.get("title", "").lower()
    content_lower = record.get("content", "").lower()

    # 1. Exact IS code mention in query
    mentioned = IS_MENTION_RE.findall(query)
    for mid in mentioned:
        norm_mid = re.sub(r"\s+", "", mid).lower()
        norm_sid = re.sub(r"\s+", "", std_id).lower()
        if norm_mid in norm_sid or norm_sid.startswith(norm_mid):
            score += 1.0

    # 2. Grade number match — critical for OPC 33/43/53 disambiguation
    query_grades = set(m.group(1) for m in GRADE_RE.finditer(q_lower))
    if query_grades:
        title_grades = set(m.group(1) for m in GRADE_RE.finditer(title_lower))
        content_grades = set(m.group(1) for m in GRADE_RE.finditer(content_lower))
        all_record_grades = title_grades | content_grades
        if query_grades & all_record_grades:
            score += 0.8   # strong boost for grade match
        elif all_record_grades and not (query_grades & all_record_grades):
            score -= 0.3   # penalty for wrong grade

    # 3. Domain keyword overlap
    domain_kws = record.get("keywords", [])
    hits = sum(1 for kw in domain_kws if kw in q_lower)
    score += min(hits * 0.08, 0.4)

    # 4. Title word overlap (Jaccard-like)
    title_words = set(re.findall(r"\b[a-z]{4,}\b", title_lower))
    query_words = set(re.findall(r"\b[a-z]{4,}\b", q_lower))
    if title_words:
        overlap = len(title_words & query_words) / len(title_words)
        score += overlap * 0.3

    return min(max(score, 0.0), 2.0)  # allow >1.0 for strong matches


# ══════════════════════════════════════════════════════════════════════════════
# Main engine
# ══════════════════════════════════════════════════════════════════════════════

class BISRecommendationEngine:
    """
    Load once, query many times.

    Retrieval flow:
        expand_query → dense_retrieve (multi-vec FAISS)
                     → bm25_retrieve
                     → RRF fusion
                     → domain filter (optional)
                     → cross-encoder rerank
                     → top-N output
    """

    def __init__(
        self,
        data_dir: Optional[str] = None,
        final_top_n: int = FINAL_TOP_N,
        use_domain_filter: bool = True,
    ):
        if data_dir is None:
            data_dir = str(Path(__file__).parent.parent / "data")

        self.data_dir = Path(data_dir)
        self.final_top_n = final_top_n
        self.use_domain_filter = use_domain_filter

        self._load_artifacts()
        self._warmup()

    # ── Initialisation ─────────────────────────────────────────────────────────

    def _load_artifacts(self):
        print("[rag_pipeline] Loading artifacts...")

        # 1. Standards metadata
        standards_path = self.data_dir / "bis_standards.json"
        if not standards_path.exists():
            raise FileNotFoundError(
                f"bis_standards.json not found in {self.data_dir}.\n"
                "Run: python src/pdf_processor.py"
            )
        with open(standards_path, "r", encoding="utf-8") as f:
            self.standards: list[dict] = json.load(f)
        self.id_to_record: dict[str, dict] = {
            s["standard_id"]: s for s in self.standards
        }
        print(f"[rag_pipeline] Loaded {len(self.standards)} standards.")

        # 2. FAISS index
        index_path = self.data_dir / "faiss_index.bin"
        if not index_path.exists():
            raise FileNotFoundError(
                f"faiss_index.bin not found in {self.data_dir}.\n"
                "Run: python src/build_index.py"
            )
        self.faiss_index = faiss.read_index(str(index_path))

        # 3. Index metadata
        meta_path = self.data_dir / "index_meta.json"
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        # Support both old format (standard_ids list) and new format (positions list)
        if "positions" in meta:
            self.index_positions: list[dict] = meta["positions"]
        else:
            # Legacy: each position maps to a standard_id (single-vector)
            self.index_positions = [
                {"standard_id": sid, "vec_type": "vec_title"}
                for sid in meta["standard_ids"]
            ]

        print(f"[rag_pipeline] FAISS index: {self.faiss_index.ntotal} vectors.")

        # 4. BM25 corpus
        bm25_path = self.data_dir / "bm25_corpus.json"
        if bm25_path.exists():
            with open(bm25_path, "r", encoding="utf-8") as f:
                bm25_corpus = json.load(f)
            self.bm25 = BM25Index(bm25_corpus)
        else:
            print("[rag_pipeline] bm25_corpus.json not found — BM25 disabled.")
            self.bm25 = BM25Index([])

        # 5. Embedding model
        print(f"[rag_pipeline] Loading embed model: {EMBED_MODEL}")
        self.embed_model = SentenceTransformer(EMBED_MODEL)

        # 6. Cross-encoder reranker
        print(f"[rag_pipeline] Loading rerank model: {RERANK_MODEL}")
        self.reranker = CrossEncoder(RERANK_MODEL, max_length=512)

        print("[rag_pipeline] All artifacts loaded.")

    def _warmup(self):
        """Pre-warm models to eliminate first-call JIT latency."""
        print("[rag_pipeline] Warming up models...")
        _ = self.embed_model.encode(
            [BGE_QUERY_PREFIX + "warmup query"],
            normalize_embeddings=True,
        )
        _ = self.reranker.predict([("warmup query", "warmup document")])
        print("[rag_pipeline] Ready.")

    # ── Public query interface ─────────────────────────────────────────────────

    def query(self, product_description: str) -> dict:
        """
        Full pipeline for a single query.

        Returns:
            {
                "retrieved_standards": ["IS 383: 1970", ...],  # top-N IDs
                "results": [
                    {
                        "standard_id": "IS 383: 1970",
                        "title": "...",
                        "domain": "aggregates",
                        "rationale": "...",
                        "score": 9.42,
                        "keyword_score": 0.72,
                    }, ...
                ],
                "latency_seconds": 0.84,
                "query_domain": "aggregates",
                "expanded_query": "...",
            }
        """
        t0 = time.perf_counter()

        # ── Step 1: Query expansion ────────────────────────────────────────
        expanded = expand_query(product_description)
        query_domain = detect_query_domain(product_description)

        # ── Step 2: Dense retrieval (multi-vector FAISS) ───────────────────
        dense_ranked = self._dense_retrieve(expanded)

        # ── Step 3: BM25 retrieval ─────────────────────────────────────────
        bm25_ranked = self._bm25_retrieve(expanded)

        # ── Step 4: RRF fusion ─────────────────────────────────────────────
        fused = reciprocal_rank_fusion([dense_ranked, bm25_ranked], k=RRF_K)

        # ── Step 5: Domain filter (optional) ──────────────────────────────
        if self.use_domain_filter and query_domain:
            fused = self._domain_filter(fused, query_domain)

        # ── Step 6: Take top candidates for reranking ──────────────────────
        top_candidates = [sid for sid, _ in fused[:RERANK_TOP_K]]

        # ── Step 6b: Exact-match injection ────────────────────────────────
        # If query mentions a specific grade/type that maps to a known standard,
        # ensure it's in the candidate list even if retrieval missed it.
        top_candidates = self._inject_exact_matches(
            product_description, top_candidates
        )

        # ── Step 7: Cross-encoder reranking ───────────────────────────────
        reranked = self._rerank(product_description, top_candidates)

        # ── Step 8: Build final output ─────────────────────────────────────
        top_n = reranked[: self.final_top_n]
        retrieved_ids = [r["standard_id"] for r in top_n]

        latency = time.perf_counter() - t0

        return {
            "retrieved_standards": retrieved_ids,
            "results": top_n,
            "latency_seconds": round(latency, 4),
            "query_domain": query_domain,
            "expanded_query": expanded if expanded != product_description else None,
        }

    # ── Exact-match injection ──────────────────────────────────────────────────

    def _inject_exact_matches(
        self, query: str, candidates: list[str]
    ) -> list[str]:
        """
        Scan all standards for strong keyword signals in the query
        (grade numbers, specific material names) and inject any high-confidence
        matches that retrieval may have missed into the candidate list.
        Keeps candidates capped at RERANK_TOP_K.
        """
        q_lower = query.lower()
        injected: list[str] = []

        # Extract grade numbers from query (e.g. "33 grade" → "33")
        query_grades = set(m.group(1) for m in GRADE_RE.finditer(q_lower))

        for std_id, record in self.id_to_record.items():
            if std_id in candidates:
                continue
            title_lower = record.get("title", "").lower()
            content_lower = record.get("content", "").lower()

            # Grade-number exact match
            if query_grades:
                title_grades = set(m.group(1) for m in GRADE_RE.finditer(title_lower))
                content_grades = set(m.group(1) for m in GRADE_RE.finditer(content_lower))
                if query_grades & (title_grades | content_grades):
                    # Also check domain alignment
                    domain = record.get("domain", "")
                    query_domain = detect_query_domain(query)
                    if query_domain is None or domain == query_domain:
                        injected.append(std_id)

        # Prepend injected candidates (they'll be reranked fairly)
        combined = injected + candidates
        return combined[:RERANK_TOP_K]

    # ── Dense retrieval ────────────────────────────────────────────────────────

    def _dense_retrieve(self, query: str) -> list[str]:
        """
        Embed query and search FAISS.
        Multi-vector: aggregate scores per standard via max-pooling.
        Returns ordered list of standard_ids.
        """
        prefixed = BGE_QUERY_PREFIX + query
        q_vec = self.embed_model.encode(
            [prefixed],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)

        # Fetch more candidates to account for multi-vector aggregation
        k = min(DENSE_TOP_K * len(["vec_title", "vec_scope", "vec_requirements"]),
                self.faiss_index.ntotal)
        scores, indices = self.faiss_index.search(q_vec, k)

        # Aggregate: max score per standard across all vec_types
        std_scores: dict[str, float] = {}
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.index_positions):
                continue
            std_id = self.index_positions[idx]["standard_id"]
            if score > std_scores.get(std_id, -999):
                std_scores[std_id] = float(score)

        # Sort by aggregated score
        ranked = sorted(std_scores.items(), key=lambda x: x[1], reverse=True)
        return [sid for sid, _ in ranked[:DENSE_TOP_K]]

    # ── BM25 retrieval ─────────────────────────────────────────────────────────

    def _bm25_retrieve(self, query: str) -> list[str]:
        """Tokenise query and run BM25 search."""
        tokens = tokenize_query(query)
        results = self.bm25.search(tokens, top_k=BM25_TOP_K)
        return [sid for sid, _ in results]

    # ── Domain filter ──────────────────────────────────────────────────────────

    # Related domains that should NOT be filtered out when a query domain is detected
    _DOMAIN_SIBLINGS: dict[str, set[str]] = {
        "concrete":   {"pipes", "masonry", "aggregates"},
        "cement":     {"concrete", "masonry"},
        "masonry":    {"concrete", "cement"},
        "pipes":      {"concrete"},
        "aggregates": {"concrete"},
        "roofing":    {"pipes"},   # asbestos cement pipes/sheets overlap
    }

    def _domain_filter(
        self,
        fused: list[tuple[str, float]],
        query_domain: str,
        keep_top_n: int = 5,
    ) -> list[tuple[str, float]]:
        """
        Soft domain filter with sibling-domain awareness.
        Keeps: exact domain matches + sibling domain matches + top-N others.
        Relaxes entirely if fewer than 5 domain+sibling matches found.
        """
        allowed_domains = {query_domain} | self._DOMAIN_SIBLINGS.get(query_domain, set())

        domain_matches = []
        non_domain = []

        for std_id, score in fused:
            record = self.id_to_record.get(std_id, {})
            if record.get("domain") in allowed_domains:
                domain_matches.append((std_id, score))
            else:
                non_domain.append((std_id, score))

        # Relax if too few matches
        if len(domain_matches) < 5:
            return fused

        return domain_matches + non_domain[:keep_top_n]

    # ── Cross-encoder reranking ────────────────────────────────────────────────

    def _rerank(self, query: str, candidate_ids: list[str]) -> list[dict]:
        """
        Score each candidate with the cross-encoder.
        Builds the rerank document from: standard_id + title + scope + intent.
        Returns sorted list of enriched result dicts.
        """
        if not candidate_ids:
            return []

        records = []
        pairs = []
        for std_id in candidate_ids:
            record = self.id_to_record.get(std_id)
            if record is None:
                continue
            doc_text = " ".join(filter(None, [
                record.get("standard_id", ""),
                record.get("title", ""),
                record.get("scope", "")[:300],
                record.get("intent", ""),
                " ".join(record.get("keywords", [])[:6]),
            ]))
            pairs.append((query, doc_text))
            records.append(record)

        if not pairs:
            return []

        ce_scores = self.reranker.predict(pairs)

        results = []
        for record, ce_score in zip(records, ce_scores):
            kw_s = keyword_score(query, record)
            # Combined score: cross-encoder is primary signal,
            # keyword score provides a tie-breaking boost
            # Normalise ce_score (typically -10 to +10) to 0-1 range via sigmoid
            import math
            ce_norm = 1.0 / (1.0 + math.exp(-ce_score * 0.5))
            combined = ce_norm * 0.75 + min(kw_s, 1.0) * 0.25
            results.append({
                "standard_id": record["standard_id"],
                "title": record.get("title", ""),
                "domain": record.get("domain", ""),
                "intent": record.get("intent", ""),
                "rationale": self._build_rationale(query, record),
                "score": round(combined, 4),
                "keyword_score": round(kw_s, 4),
                "rerank_score": float(ce_score),
                "_combined": combined,
            })

        results.sort(key=lambda x: x["_combined"], reverse=True)
        # Clean internal key
        for r in results:
            r.pop("_combined", None)
        return results

    # ── Rationale builder (zero hallucination) ─────────────────────────────────

    def _build_rationale(self, query: str, record: dict) -> str:
        """
        Construct a factual rationale purely from structured metadata.
        No generative model — no hallucination risk.
        """
        parts: list[str] = []

        title = record.get("title", "").strip()
        if title:
            parts.append(f"This standard covers {title}.")

        intent = record.get("intent", "").strip()
        if intent:
            parts.append(intent)

        scope = record.get("scope", "").strip()
        if scope:
            sentences = re.split(r"(?<=[.!?])\s+", scope)
            meaningful = [s for s in sentences if len(s) > 30]
            if meaningful:
                parts.append(meaningful[0])

        reqs = record.get("requirements", [])
        if reqs:
            parts.append(f"Key requirements include: {reqs[0]}")

        if not parts:
            parts.append("Relevant BIS standard for building materials compliance.")

        return " ".join(parts)


# ══════════════════════════════════════════════════════════════════════════════
# Module-level singleton with LRU-cached query embedding
# ══════════════════════════════════════════════════════════════════════════════

_engine: Optional[BISRecommendationEngine] = None


def get_engine(data_dir: Optional[str] = None) -> BISRecommendationEngine:
    """Return the shared engine instance, initialising on first call."""
    global _engine
    if _engine is None:
        _engine = BISRecommendationEngine(data_dir=data_dir)
    return _engine


# ══════════════════════════════════════════════════════════════════════════════
# CLI quick-test
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys

    query_text = (
        " ".join(sys.argv[1:])
        or "We manufacture 33 Grade Ordinary Portland Cement. Which BIS standard applies?"
    )

    engine = get_engine()
    result = engine.query(query_text)

    print(f"\nQuery        : {query_text}")
    if result.get("expanded_query"):
        print(f"Expanded     : {result['expanded_query'][:120]}...")
    print(f"Domain       : {result['query_domain']}")
    print(f"Latency      : {result['latency_seconds']} s")
    print(f"\nTop {len(result['results'])} Standards:")
    for i, r in enumerate(result["results"], 1):
        print(f"\n  {i}. {r['standard_id']}  "
              f"[domain={r['domain']}  score={r['score']}  kw={r['keyword_score']}]")
        print(f"     {r['rationale'][:120]}...")
