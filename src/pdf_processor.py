"""
STAGE 1 – PDF Processor
=======================
Parses the BIS SP 21 PDF into fully structured standard records.

Pipeline:
    PDF → pdfplumber extraction → OCR noise cleaning
        → IS-boundary segmentation (per-standard, not fixed-size)
        → field extraction (title, domain, scope, requirements, keywords)
        → intent derivation (rule-based templates + scope sentences)
        → multi-vector text construction (title_vec, scope_vec, req_vec)
        → data/bis_standards.json

Output schema per record:
    {
        "standard_id"        : "IS 383: 1970",
        "title"              : "...",
        "domain"             : "aggregates",
        "intent"             : "Governs grading and quality of ...",
        "keywords"           : ["aggregate", "concrete", ...],
        "content"            : "<full cleaned block text>",
        "scope"              : "...",
        "requirements"       : ["1. The aggregate shall ...", ...],
        "use_cases"          : "...",
        "page_start"         : 12,
        "page_end"           : 13,
        # Three separate embedding texts (multi-vector strategy)
        "vec_title"          : "IS 383: 1970 | aggregates | <title> | <intent>",
        "vec_scope"          : "IS 383: 1970 | <scope> | <keywords>",
        "vec_requirements"   : "IS 383: 1970 | <requirements joined>",
        # Legacy single-vector field kept for backward compat
        "embedding_text"     : "<combined rich text>",
    }
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pdfplumber

# ── IS standard boundary regex ─────────────────────────────────────────────────
# Matches: "IS 383 : 1970", "IS 2185 (Part 2) : 1983", "IS 1489 (Part 1) : 1991"
IS_BOUNDARY_RE = re.compile(
    r"^(IS\s+\d+(?:\s*\(Part\s*\d+\))?(?:\s*\(Sec(?:tion)?\s*\d+\))?)"
    r"\s*[:\-]\s*(\d{4})\b",
    re.IGNORECASE,
)

# Section-label detectors (used to split block text into sub-sections)
_SEC = {
    "scope":        re.compile(r"\bscope\b", re.IGNORECASE),
    "use":          re.compile(r"\b(use|application|purpose|intended\s+for)\b", re.IGNORECASE),
    "requirements": re.compile(r"\brequirements?\b", re.IGNORECASE),
    "test":         re.compile(r"\btest(ing|s|method)?\b", re.IGNORECASE),
    "material":     re.compile(r"\bmaterial[s]?\b", re.IGNORECASE),
}

# ── Domain taxonomy ────────────────────────────────────────────────────────────
DOMAIN_KEYWORDS: dict[str, list[str]] = {
    "cement":       ["cement", "portland", "pozzolana", "slag", "clinker",
                     "opc", "ppc", "psc", "white cement", "masonry cement",
                     "supersulphated", "hydrophobic", "rapid hardening"],
    "aggregates":   ["aggregate", "coarse aggregate", "fine aggregate",
                     "gravel", "crushed stone", "sand", "natural source",
                     "grading", "sieve"],
    "concrete":     ["concrete", "reinforced concrete", "rcc", "precast",
                     "ready mix", "prestressed", "plain concrete"],
    "masonry":      ["brick", "block", "masonry", "mortar", "hollow block",
                     "solid block", "fly ash brick", "calcium silicate"],
    "steel":        ["steel", "rebar", "reinforcement bar", "tmt", "wire",
                     "structural steel", "mild steel", "high yield"],
    "pipes":        ["pipe", "culvert", "drainage", "sewer", "water main",
                     "precast pipe", "asbestos cement pipe", "stoneware"],
    "roofing":      ["roof", "roofing sheet", "tile", "asbestos cement sheet",
                     "corrugated", "semi-corrugated", "cladding"],
    "lime":         ["lime", "calcined", "hydrated lime", "quick lime",
                     "fat lime", "hydraulic lime"],
    "gypsum":       ["gypsum", "plaster of paris", "anhydrite"],
    "glass":        ["glass", "glazing", "float glass", "wired glass"],
    "timber":       ["timber", "wood", "plywood", "particle board",
                     "fibre board", "hardboard"],
    "waterproofing":["waterproof", "damp proof", "bitumen", "felt",
                     "membrane", "sealant"],
    "insulation":   ["insulation", "thermal", "acoustic", "mineral wool",
                     "glass wool", "expanded polystyrene"],
    "paint":        ["paint", "primer", "varnish", "distemper", "enamel",
                     "coating", "whitewash"],
    "flooring":     ["floor", "tile", "mosaic", "terrazzo", "ceramic",
                     "vitrified", "marble", "granite slab"],
}

# Intent templates per domain
_INTENT_TEMPLATES: dict[str, str] = {
    "cement":        "Governs the chemical composition, physical properties, and testing of {title} for construction use.",
    "aggregates":    "Specifies grading, cleanliness, and quality requirements for {title} used in structural concrete.",
    "concrete":      "Defines manufacturing, dimensional, and strength requirements for {title}.",
    "masonry":       "Covers dimensional tolerances, compressive strength, and water absorption for {title}.",
    "steel":         "Specifies mechanical properties, chemical composition, and testing for {title}.",
    "pipes":         "Governs dimensions, strength, and watertightness requirements for {title}.",
    "roofing":       "Specifies dimensions, strength, and weathering resistance for {title}.",
    "lime":          "Covers chemical composition, fineness, and soundness requirements for {title}.",
    "gypsum":        "Specifies purity, setting time, and strength requirements for {title}.",
    "glass":         "Governs dimensions, optical quality, and strength requirements for {title}.",
    "timber":        "Specifies grading, moisture content, and mechanical properties for {title}.",
    "waterproofing": "Covers composition, application, and performance requirements for {title}.",
    "insulation":    "Specifies thermal/acoustic performance and dimensional requirements for {title}.",
    "paint":         "Governs composition, consistency, and performance requirements for {title}.",
    "flooring":      "Specifies dimensions, surface finish, and strength requirements for {title}.",
}

# Requirement-line patterns
_REQ_PATTERNS = [
    re.compile(r"^\d+\.\d*\s+.{15,}"),          # "1.1 The aggregate shall..."
    re.compile(r"^\d+\)\s+.{15,}"),              # "1) Grading..."
    re.compile(r"^[a-z]\)\s+.{15,}"),            # "a) ..."
    re.compile(r"^[-•–]\s+.{15,}"),              # bullet
    re.compile(r"\bshall\s+[a-z].{10,80}"),      # "shall conform to..."
    re.compile(r"\bmust\s+[a-z].{10,80}"),       # "must not exceed..."
]

# Stop-words for keyword extraction
_STOP = frozenset({
    "the","a","an","of","for","in","to","and","or","is","are","be","been",
    "shall","with","by","as","at","on","from","this","that","which","its",
    "their","have","has","not","but","also","such","when","where","than",
    "more","each","all","any","may","will","was","were","been","being",
    "into","over","under","after","before","between","through","during",
    "used","use","uses","using","part","section","clause","table","figure",
    "standard","indian","bureau","bis","specification","code","method",
})


# ══════════════════════════════════════════════════════════════════════════════
# Text cleaning
# ══════════════════════════════════════════════════════════════════════════════

def clean_text(text: str) -> str:
    """Remove OCR artefacts and normalise whitespace."""
    # Strip non-ASCII noise (OCR garbage)
    text = re.sub(r"[^\x00-\x7F]+", " ", text)
    # Fix hyphenated line-breaks: "aggre-\ngate" → "aggregate"
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    # Join wrapped sentence continuations (line ending with lowercase)
    text = re.sub(r"\n(?=[a-z,;])", " ", text)
    # Fix missing space after period before capital
    text = re.sub(r"(?<=[a-z])\.(?=[A-Z])", ". ", text)
    # Collapse multiple spaces / tabs
    text = re.sub(r"[ \t]{2,}", " ", text)
    # Collapse 3+ newlines to 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ══════════════════════════════════════════════════════════════════════════════
# ID normalisation
# ══════════════════════════════════════════════════════════════════════════════

def normalize_standard_id(raw_id: str, year: str) -> str:
    """
    Canonical form: 'IS 383: 1970', 'IS 2185 (Part 2): 1983'
    Collapses internal whitespace, title-cases 'Part' and 'Sec'.
    """
    clean = re.sub(r"\s+", " ", raw_id).strip()
    # Normalise PART/part → Part, SEC/sec → Sec
    clean = re.sub(r"\bPART\b", "Part", clean)
    clean = re.sub(r"\bSEC\b", "Sec", clean)
    clean = re.sub(r"\bSECTION\b", "Sec", clean)
    # Remove stray trailing numbers that leaked from TOC (e.g. "IS 383 1.5" → "IS 383")
    # These appear as "IS XXXX (Part N) : YYYY TITLE 1.NN" — year is already captured
    return f"{clean}: {year}"


# ══════════════════════════════════════════════════════════════════════════════
# Domain classification
# ══════════════════════════════════════════════════════════════════════════════

def classify_domain(text: str) -> str:
    """
    Score each domain by keyword frequency in the text.
    Returns the highest-scoring domain, or 'general' if no match.
    """
    text_lower = text.lower()
    scores: dict[str, int] = {}
    for domain, kws in DOMAIN_KEYWORDS.items():
        scores[domain] = sum(text_lower.count(kw) for kw in kws)
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "general"


# ══════════════════════════════════════════════════════════════════════════════
# Keyword extraction
# ══════════════════════════════════════════════════════════════════════════════

def extract_keywords(text: str, top_n: int = 15) -> list[str]:
    """
    Simple frequency-based keyword extraction.
    Filters stop-words and short tokens; returns top_n by frequency.
    """
    words = re.findall(r"\b[a-zA-Z]{4,}\b", text.lower())
    freq: dict[str, int] = {}
    for w in words:
        if w not in _STOP:
            freq[w] = freq.get(w, 0) + 1
    return sorted(freq, key=freq.get, reverse=True)[:top_n]


# ══════════════════════════════════════════════════════════════════════════════
# Requirements extraction
# ══════════════════════════════════════════════════════════════════════════════

def extract_requirements(text: str, max_reqs: int = 20) -> list[str]:
    """
    Pull numbered/bulleted rules and 'shall/must' sentences from block text.
    """
    reqs: list[str] = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        for pat in _REQ_PATTERNS:
            if pat.match(line):
                reqs.append(line)
                break
        if len(reqs) >= max_reqs:
            break
    return reqs


# ══════════════════════════════════════════════════════════════════════════════
# Intent derivation
# ══════════════════════════════════════════════════════════════════════════════

def derive_intent(domain: str, title: str, scope_text: str) -> str:
    """
    Build a one-sentence compliance intent string.
    Uses a domain template + first meaningful sentence from scope.
    Deterministic — no LLM call.
    """
    template = _INTENT_TEMPLATES.get(
        domain,
        "Specifies requirements for {title} under BIS building materials standards."
    )
    base = template.format(title=title.lower() if title else "this material")

    # Append first meaningful scope sentence (>40 chars)
    sentences = re.split(r"(?<=[.!?])\s+", scope_text)
    meaningful = [s.strip() for s in sentences if len(s.strip()) > 40]
    if meaningful:
        base = base.rstrip(".") + ". " + meaningful[0]

    return base


# ══════════════════════════════════════════════════════════════════════════════
# Section splitter
# ══════════════════════════════════════════════════════════════════════════════

def _split_sections(lines: list[str]) -> dict[str, str]:
    """
    Walk block lines and assign each to scope / use / requirements / other.
    Returns a dict of joined section strings.
    """
    buckets: dict[str, list[str]] = {
        "scope": [], "use": [], "requirements": [], "other": []
    }
    current = "other"
    for line in lines:
        if _SEC["scope"].search(line):
            current = "scope"
        elif _SEC["use"].search(line):
            current = "use"
        elif _SEC["requirements"].search(line):
            current = "requirements"
        # Don't switch back to 'other' once a section is found
        buckets[current].append(line)

    return {k: " ".join(v).strip() for k, v in buckets.items()}


# ══════════════════════════════════════════════════════════════════════════════
# Multi-vector text builders
# ══════════════════════════════════════════════════════════════════════════════

def build_vec_title(record: dict) -> str:
    """
    Primary embedding: standard_id + domain + title + intent + top keywords.
    Most discriminative for exact-standard queries.
    """
    return " | ".join(filter(None, [
        record["standard_id"],
        record["domain"],
        record["title"],
        record["intent"],
        " ".join(record["keywords"][:8]),
    ]))


def build_vec_scope(record: dict) -> str:
    """
    Scope/use embedding: captures what the standard is about.
    Good for 'what standard covers X' queries.
    """
    return " | ".join(filter(None, [
        record["standard_id"],
        record["scope"][:600],
        record.get("use_cases", "")[:300],
        " ".join(record["keywords"]),
    ]))


def build_vec_requirements(record: dict) -> str:
    """
    Requirements embedding: captures compliance rules.
    Good for 'what are the requirements for X' queries.
    """
    reqs_text = " ".join(record["requirements"][:10])
    return " | ".join(filter(None, [
        record["standard_id"],
        record["title"],
        reqs_text[:600],
    ]))


def build_embedding_text(record: dict) -> str:
    """
    Legacy single-vector: weighted concatenation of all fields.
    Kept for backward compatibility with build_index.py.
    """
    return " | ".join(filter(None, [
        record["standard_id"],
        record["title"],
        record["intent"],
        record["domain"],
        " ".join(record["keywords"][:8]),
        record["scope"][:500],
        record.get("use_cases", "")[:200],
        " ".join(record["requirements"][:5]),
    ]))


# ══════════════════════════════════════════════════════════════════════════════
# Core PDF parser
# ══════════════════════════════════════════════════════════════════════════════

def parse_pdf(pdf_path: str) -> list[dict]:
    """
    Parse the BIS SP 21 PDF.

    Strategy:
    - Extract text page-by-page with pdfplumber (layout-aware).
    - Detect IS-boundary lines to segment per-standard blocks.
    - Track page_start / page_end for each standard.
    - Clean OCR noise before field extraction.

    Returns a list of structured standard dicts.
    """
    # ── Pass 1: collect (page_num, line) pairs ─────────────────────────────
    page_lines: list[tuple[int, str]] = []
    print(f"[pdf_processor] Opening: {pdf_path}")
    with pdfplumber.open(pdf_path) as pdf:
        total = len(pdf.pages)
        for page_num, page in enumerate(pdf.pages, start=1):
            raw = page.extract_text(x_tolerance=2, y_tolerance=3) or ""
            raw = clean_text(raw)
            for line in raw.split("\n"):
                line = line.strip()
                if line:
                    page_lines.append((page_num, line))
        print(f"[pdf_processor] Read {total} pages, {len(page_lines)} lines.")

    # ── Pass 2: segment into per-standard blocks ───────────────────────────
    blocks: list[dict] = []
    current_block: dict | None = None
    current_lines: list[str] = []
    current_page_start: int = 1

    def flush():
        nonlocal current_block, current_lines, current_page_start
        if current_block is None:
            return
        text = "\n".join(current_lines).strip()
        current_block["content"] = text
        current_block["page_end"] = current_lines and page_lines[
            min(len(page_lines) - 1, 0)
        ][0] or current_page_start
        blocks.append(current_block)
        current_block = None
        current_lines = []

    for page_num, line in page_lines:
        m = IS_BOUNDARY_RE.match(line)
        if m:
            flush()
            raw_id = m.group(1)
            year = m.group(2)
            std_id = normalize_standard_id(raw_id, year)
            title_part = line[m.end():].strip(" :-–—")
            # Strip trailing TOC page-reference numbers like "1.10", "1.23", "2.5"
            title_part = re.sub(r"\s+\d+\.\d+\s*$", "", title_part).strip()
            current_page_start = page_num
            current_block = {
                "standard_id": std_id,
                "title": title_part,
                "domain": "",
                "intent": "",
                "keywords": [],
                "content": "",
                "scope": "",
                "use_cases": "",
                "requirements": [],
                "page_start": page_num,
                "page_end": page_num,
            }
            current_lines = [line]
        elif current_block is not None:
            current_lines.append(line)
            current_block["page_end"] = page_num

    flush()
    print(f"[pdf_processor] Segmented {len(blocks)} raw blocks.")

    # ── Pass 2b: deduplicate — keep richest content per standard_id ────────
    # The PDF has both TOC entries (1 line) and full standard pages (many lines)
    # for the same IS code. We keep the one with the most content.
    best: dict[str, dict] = {}
    for record in blocks:
        sid = record["standard_id"]
        existing = best.get(sid)
        if existing is None or len(record["content"]) > len(existing["content"]):
            best[sid] = record
    blocks = list(best.values())
    print(f"[pdf_processor] After deduplication: {len(blocks)} unique standards.")

    # ── Pass 3: enrich each block ──────────────────────────────────────────
    for record in blocks:
        text = record["content"]
        lines = text.split("\n")

        # Section split (skip header line)
        sections = _split_sections(lines[1:])
        record["scope"] = sections["scope"] or sections["other"][:500]
        record["use_cases"] = sections["use"]

        # Domain
        record["domain"] = classify_domain(text)

        # Requirements
        record["requirements"] = extract_requirements(
            sections["requirements"] or text
        )

        # Keywords
        record["keywords"] = extract_keywords(text)

        # Intent
        record["intent"] = derive_intent(
            record["domain"], record["title"], record["scope"]
        )

        # Multi-vector texts
        record["vec_title"] = build_vec_title(record)
        record["vec_scope"] = build_vec_scope(record)
        record["vec_requirements"] = build_vec_requirements(record)

        # Legacy single-vector
        record["embedding_text"] = build_embedding_text(record)

    print(f"[pdf_processor] Enrichment complete.")
    return blocks


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════

def main():
    base_dir = Path(__file__).parent.parent
    pdf_path = base_dir / "dataset.pdf"
    out_dir = base_dir / "data"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "bis_standards.json"

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF not found at {pdf_path}.\n"
            "Place dataset.pdf in the project root."
        )

    standards = parse_pdf(str(pdf_path))

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(standards, f, indent=2, ensure_ascii=False)

    print(f"[pdf_processor] Saved {len(standards)} records → {out_path}")

    # Quick sanity print
    for s in standards[:3]:
        print(f"  {s['standard_id']:30s}  domain={s['domain']:15s}  "
              f"kws={s['keywords'][:4]}")

    return standards


if __name__ == "__main__":
    main()
