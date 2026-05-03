"""
Gradio Web UI – BIS Standards Recommendation Engine
====================================================
Run: python src/app.py
Opens at: http://localhost:7860
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import gradio as gr
from src.rag_pipeline import get_engine

# ── Load engine once at startup ────────────────────────────────────────────────
print("[app] Initialising RAG engine...")
engine = get_engine()
print("[app] Engine ready.")

# ── Example queries (from public test set) ─────────────────────────────────────
EXAMPLES = [
    ["We are a small enterprise manufacturing 33 Grade Ordinary Portland Cement. "
     "Which BIS standard covers the chemical and physical requirements?"],
    ["I need to comply with the regulations for coarse and fine aggregates derived "
     "from natural sources intended for use in structural concrete."],
    ["What is the official specification for manufacturing precast concrete pipes, "
     "both with and without reinforcement, for water mains?"],
    ["Our company is shifting to manufacturing hollow and solid lightweight concrete "
     "masonry blocks. What standard outlines the dimensions and physical requirements?"],
    ["Looking for the standard detailing corrugated and semi-corrugated asbestos "
     "cement sheets used for roofing and cladding."],
    ["What is the Indian Standard covering the manufacture, chemical, and physical "
     "requirements for Portland slag cement?"],
    ["We are setting up a plant to produce Portland pozzolana cement that is "
     "calcined clay based. What is the applicable standard?"],
    ["Which standard applies to masonry cement used for general purposes where "
     "mortars for masonry are required, but not intended for structural concrete?"],
]


# ══════════════════════════════════════════════════════════════════════════════
# Gradio handler
# ══════════════════════════════════════════════════════════════════════════════

def recommend(
    product_description: str,
    top_n: int = 5,
    use_domain_filter: bool = True,
) -> tuple[str, str, str]:
    """
    Returns:
        results_markdown  – formatted standard cards
        debug_info        – query expansion / domain detection info
        json_output       – raw JSON for copy-paste / inference.py
    """
    if not product_description.strip():
        return "⚠️ Please enter a product description.", "", ""

    engine.final_top_n = int(top_n)
    engine.use_domain_filter = use_domain_filter

    result = engine.query(product_description)

    # ── Results markdown ───────────────────────────────────────────────────
    md_lines: list[str] = [
        f"### 🏗️ Top {len(result['results'])} BIS Standards",
        f"*Latency: **{result['latency_seconds']:.3f} s***\n",
    ]

    for i, r in enumerate(result["results"], 1):
        domain_badge = f"`{r['domain']}`" if r.get("domain") else ""
        md_lines.append(
            f"---\n"
            f"**{i}. {r['standard_id']}** {domain_badge}  \n"
            f"*{r.get('title', '')}*  \n\n"
            f"{r['rationale']}  \n\n"
            f"<sub>Rerank score: {r['score']:.3f} &nbsp;|&nbsp; "
            f"Keyword score: {r['keyword_score']:.3f}</sub>\n"
        )

    # ── Debug info ─────────────────────────────────────────────────────────
    debug_parts: list[str] = []
    if result.get("query_domain"):
        debug_parts.append(f"**Detected domain:** `{result['query_domain']}`")
    if result.get("expanded_query"):
        short = result["expanded_query"][:200]
        debug_parts.append(f"**Expanded query:** {short}{'...' if len(result['expanded_query']) > 200 else ''}")
    debug_md = "\n\n".join(debug_parts) if debug_parts else "*No expansion applied.*"

    # ── JSON output ────────────────────────────────────────────────────────
    json_out = json.dumps(
        {
            "retrieved_standards": result["retrieved_standards"],
            "latency_seconds": result["latency_seconds"],
        },
        indent=2,
    )

    return "\n".join(md_lines), debug_md, json_out


# ══════════════════════════════════════════════════════════════════════════════
# UI layout
# ══════════════════════════════════════════════════════════════════════════════

with gr.Blocks(
    title="BIS Standards Recommendation Engine",
    theme=gr.themes.Soft(),
    css=".gradio-container { max-width: 1200px !important; }",
) as demo:

    gr.Markdown(
        """
        # 🏗️ BIS Standards Recommendation Engine
        **Accelerating MSE Compliance – Automating BIS Standard Discovery**

        Powered by **BGE embeddings** + **BM25 hybrid retrieval** + **cross-encoder reranking**.
        Enter a product description to instantly find the most relevant BIS standards from SP 21.
        """
    )

    with gr.Row():
        # ── Left column: inputs ────────────────────────────────────────────
        with gr.Column(scale=2):
            query_box = gr.Textbox(
                label="Product / Compliance Description",
                placeholder=(
                    "e.g. We manufacture 33 Grade Ordinary Portland Cement and need "
                    "to know the chemical and physical requirements standard."
                ),
                lines=5,
            )

            with gr.Row():
                top_n_slider = gr.Slider(
                    minimum=1, maximum=10, value=5, step=1,
                    label="Standards to retrieve",
                )
                domain_filter_cb = gr.Checkbox(
                    value=True,
                    label="Enable domain filter",
                )

            submit_btn = gr.Button("🔍 Find Standards", variant="primary", size="lg")

            gr.Markdown("#### Example Queries")
            gr.Examples(
                examples=EXAMPLES,
                inputs=query_box,
                label="",
            )

        # ── Right column: outputs ──────────────────────────────────────────
        with gr.Column(scale=3):
            results_md = gr.Markdown(
                label="Recommended Standards",
                value="*Results will appear here.*",
            )

            with gr.Accordion("🔍 Query Analysis", open=False):
                debug_md = gr.Markdown()

            with gr.Accordion("📋 JSON Output (copy for inference.py)", open=False):
                results_json = gr.Code(
                    language="json",
                    lines=8,
                )

    submit_btn.click(
        fn=recommend,
        inputs=[query_box, top_n_slider, domain_filter_cb],
        outputs=[results_md, debug_md, results_json],
    )

    # Also trigger on Enter key in textbox
    query_box.submit(
        fn=recommend,
        inputs=[query_box, top_n_slider, domain_filter_cb],
        outputs=[results_md, debug_md, results_json],
    )

    gr.Markdown(
        """
        ---
        *Dataset: BIS SP 21 – Summaries of Indian Standards for Building Materials*  
        *Pipeline: Dense (BAAI/bge-base-en-v1.5) + BM25 → RRF → Cross-encoder (ms-marco-MiniLM-L-6-v2)*
        """
    )


if __name__ == "__main__":
    demo.launch(share=True, server_port=7860)
