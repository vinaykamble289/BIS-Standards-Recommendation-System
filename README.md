---
title: BIS-Recommendation-system
app_file: src/app.py
sdk: gradio
sdk_version: 5.9.1
---
# BIS Standards Recommendation Engine

An AI-powered RAG (Retrieval-Augmented Generation) system that maps product descriptions to relevant Bureau of Indian Standards (BIS) from SP 21 – Building Materials.

Built for the **BIS × SS Hackathon** – *Accelerating MSE Compliance*.

---

## Architecture

```
Product Description
        │
        ▼
┌───────────────────┐
│  BGE Embeddings   │  (BAAI/bge-base-en-v1.5)
│  Dense Retrieval  │  FAISS IndexFlatIP  →  Top-20 candidates
└───────────────────┘
        │
        ▼
┌───────────────────┐
│  Cross-Encoder    │  (ms-marco-MiniLM-L-6-v2)
│  Reranking        │  Top-20 → Top-5 final results
└───────────────────┘
        │
        ▼
┌───────────────────┐
│  Structured       │  Rationale from metadata fields
│  Rationale        │  (zero hallucination – no generative LLM)
└───────────────────┘
```

### Why no generative LLM?
- Eliminates hallucinated standard IDs (critical for scoring)
- Keeps latency well under the 5-second target
- Rationale is built from structured metadata extracted from the PDF

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Place the dataset

Put `dataset.pdf` (BIS SP 21) in the project root.

### 3. Run the setup pipeline (one-time)

```bash
python setup_pipeline.py
```

This runs two steps:
- **Step 1** – Parses the PDF → `data/bis_standards.json`
- **Step 2** – Builds FAISS index → `data/faiss_index.bin` + `data/index_meta.json`

---

## Running Inference

### Judge command (mandatory entry-point)

```bash
python inference.py --input hidden_private_dataset.json --output team_results.json
```

### Public test set validation

```bash
python inference.py --input public_test_set.json --output data/public_results.json
```

### Evaluate with the official script

```bash
python eval_script.py --results data/public_results.json
```

---

## Web UI

```bash
python src/app.py
```

Opens at `http://localhost:7860`

---

## Project Structure

```
├── dataset.pdf                  # BIS SP 21 source document (not committed)
├── inference.py                 # Judge entry-point (mandatory)
├── setup_pipeline.py            # One-shot setup runner
├── eval_script.py               # Official evaluation script (provided by organizers)
├── public_test_set.json         # 10 public queries
├── requirements.txt
├── README.md
├── src/
│   ├── pdf_processor.py         # Step 1: PDF → structured JSON
│   ├── build_index.py           # Step 2: JSON → FAISS index
│   ├── rag_pipeline.py          # Core retrieval + reranking engine
│   └── app.py                   # Gradio web UI
└── data/
    ├── bis_standards.json       # Extracted standards (generated)
    ├── faiss_index.bin          # FAISS vector index (generated)
    ├── index_meta.json          # Index metadata (generated)
    └── public_results.json      # Results on public test set (generated)
```

---

## Retrieval Strategy

| Stage | Method | Model | Purpose |
|-------|--------|-------|---------|
| Dense retrieval | FAISS IndexFlatIP | `BAAI/bge-base-en-v1.5` | Fast semantic candidate fetch (Top-20) |
| Reranking | Cross-encoder | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Precision scoring of candidates |

### Chunking strategy
Each BIS standard is treated as one semantic unit. The embedding text is a structured concatenation:

```
standard_id | title | intent | scope | use_cases | requirements_summary
```

The `intent` field is derived programmatically from title + scope keywords, enriching the embedding with domain context beyond what the raw text provides.

---

## Evaluation Targets

| Metric | Target | Description |
|--------|--------|-------------|
| Hit Rate @3 | > 80% | ≥1 correct standard in top-3 |
| MRR @5 | > 0.7 | Mean Reciprocal Rank in top-5 |
| Avg Latency | < 5 s | Per-query response time |

---

## Environment

- Python 3.10+
- CPU-only (no GPU required; `faiss-cpu`)
- Tested on Windows 11 / Ubuntu 22.04

---

## External APIs & Data Sources

| Component | Source | License |
|-----------|--------|---------|
| BGE embeddings | HuggingFace – BAAI/bge-base-en-v1.5 | MIT |
| Cross-encoder | HuggingFace – cross-encoder/ms-marco-MiniLM-L-6-v2 | Apache 2.0 |
| FAISS | Meta Research | MIT |
| Dataset | BIS SP 21 (provided by organizers) | BIS |

No external API calls are made at inference time. All models run locally.
