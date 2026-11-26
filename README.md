# TrustRAG: Grounded LLMs & Hallucination Evaluation Framework

> **Research Question:** *How do different retrieval strategies, embedding models, and context selection methods influence the factual reliability of LLM-generated answers?*

TrustRAG is an end-to-end research, benchmarking, and interactive diagnostic framework for measuring retrieval quality, groundedness, atomic-claim faithfulness, unsupported claim rates, and missing-information robustness across RAG pipelines.

---

## Architecture

```text
  Documents (.json / .txt / .md / .pdf)
                 │
                 ▼
         [ Word/Char Chunker ] ──► preserves exact char offsets for fair Recall@K
                 │
      ┌──────────┼──────────┐
      ▼          ▼          ▼
   [BM25]    [Dense]    [Hybrid: RRF / Weighted]
      │          │          │
      └──────────┼──────────┘
                 ▼
       [ Top-K Context Builder ]
                 │
                 ▼
     [ Grounded LLM Generator ]  (Gemini / OpenAI / Ollama / Local Extractive)
                 │
                 ▼
     [ Atomic Claim Detector ]   (Supported / Unsupported / Contradicted)
                 │
                 ▼
   [ Metrics + Causal Attribution ] ──► FastAPI Evaluation Dashboard & CLI
```

---

## Experiment Matrix & Metrics

| Experiment Suite | Configurations Tested | Primary Focus |
|---|---|---|
| **1. Retrieval** | `BM25` vs. `Dense` vs. `Hybrid (RRF)` vs. `Hybrid (Weighted)` | Exact technical codes vs. semantic paraphrasing |
| **2. Embeddings** | `BAAI/bge-small-en-v1.5`, `all-MiniLM-L6-v2`, `e5-small-v2`, `tfidf-svd-256` | Embedding model retrieval & grounding trade-offs |
| **3. Chunking** | `85 words (ov 15)`, `160 words (ov 30)`, `280 words (ov 50)` | Granularity vs. context dilution |
| **4. Context (Top-K)** | `Top-1`, `Top-3`, `Top-5`, `Top-8` | Recall@K vs. Precision@K & noise |
| **5. Answer Quality** | Groundedness, Answer Relevance, Faithfulness, Factual Accuracy | Claim verification & citation accuracy |
| **6. Robustness** | 10 unanswerable `missing_info` stress queries + distractor traps | Abstention accuracy vs. hallucination rate |

### Metrics Tracked
- **Retrieval:** `Recall@K`, `Precision@K`, `MRR`, `HitRate@K`
- **Generation & Grounding:** `Faithfulness`, `Groundedness`, `Answer Relevance`, `Factual Accuracy`, `Unsupported Claim Rate`, `Missing-Info Abstention Accuracy`, `False Refusal Rate`
- **Causal Error Attribution:** `grounded_accurate`, `retrieval_miss`, `context_pollution`, `generator_hallucination`, `missing_info_failure`, `false_refusal`

---

## How Anyone Can Test TrustRAG Locally (Step-by-Step)

Requires **Python 3.11+** and works out-of-the-box with **zero API keys** (and optionally supports Gemini, OpenAI, or local Ollama).

### Step 1: Clone & Install

**Windows (PowerShell):**
```powershell
git clone <your-repo-url>
cd rag
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
pip install pytest
```

**macOS / Linux (Bash):**
```bash
git clone <your-repo-url>
cd rag
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
pip install pytest
```

### Step 2: Run the Automated Test Suite
Verifies dataset integrity (16 documents, 40 evidence-anchored QA items), chunk offset preservation, BM25/Dense/Hybrid retrievers, metric math, claim verification (Supported / Unsupported / Contradicted), and FastAPI endpoints:
```bash
pytest -v
```
Expected result: **9 passed**.

### Step 3: Run the Evaluation Benchmark in Terminal
Run the fast offline suite (all 6 experiment categories, 22 pipelines, zero API keys needed):
```bash
trustrag run --config configs/offline_fast.yaml
```
Or run a subset of experiments:
```bash
trustrag run --config configs/offline_fast.yaml --experiments retrieval context robustness
```
Test single queries directly from the terminal:
```bash
# Answerable lexical query
trustrag query "What telemetry fault code does AetherDB v4.2 emit when a network partition isolates the primary leader?" --strategy hybrid --top-k 3

# Unanswerable query (verifies calibrated abstention)
trustrag query "What is the exact launch mass in kilograms of the Helios-3 satellite?" --strategy hybrid --top-k 4
```

### Step 4: Launch & Test the Interactive Dashboard
```bash
trustrag serve
```
Open **http://127.0.0.1:8000** in your browser and test:
1. **Overview & Matrix:** View Recall@K vs. Faithfulness scatter plot, Causal Error Attribution bars, and click **Export CSV / JSON**.
2. **Experiment Tabs (1–6):** Compare Retrieval, Embeddings, Chunking, Top-K curves, Answer Quality, and Missing-Info Robustness.
3. **Claim Inspector:** Click any pipeline row or query to inspect retrieved chunks (`GOLD HIT` vs `CONTEXT`) and atomic claims color-coded `SUPPORTED`, `UNSUPPORTED`, or `CONTRADICTED`.
4. **Live Playground:** Click any quick-try prompt chip (or write your own), switch between `BM25`, `Dense`, and `Hybrid`, adjust `Chunk Size` / `Top-K`, and verify claims live.
5. **Upload Custom Document:** Click **+ Upload Doc (.txt/.md/.pdf)** in the top bar, upload your own file, and query it immediately in **Live Playground**.

### Step 5: Test the REST API Directly (Optional)
```bash
# Health check
curl http://127.0.0.1:8000/health

# Live playground query via API
curl -X POST http://127.0.0.1:8000/api/playground/query \
  -H "Content-Type: application/json" \
  -d "{\"question\":\"What TLS alert code is returned by MeshCore sidecars when a workload SVID is expired?\",\"strategy\":\"hybrid\",\"top_k\":3}"
```

### Step 6: Test with Real LLMs & Transformer Embeddings (Optional)
1. Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```
2. Add one of:
   - `GEMINI_API_KEY=...`
   - `OPENAI_API_KEY=...`
   - Or local **Ollama**: `OPENAI_BASE_URL=http://localhost:11434/v1` and `OPENAI_API_KEY=ollama`
3. Run the full FastEmbed (`bge-small-en-v1.5`, `all-MiniLM-L6-v2`, `e5-small-v2`) + LLM-as-judge suite:
   ```bash
   trustrag run --config configs/default.yaml
   ```

---

## Deploy Anywhere (Docker / Render / Railway / Cloud Run)

TrustRAG includes a production `Dockerfile`, `render.yaml`, `Procfile`, `/health` check, and automatic first-boot baseline generation.

### Docker
```bash
docker build -t trustrag .
docker run -p 8000:8000 -e GEMINI_API_KEY="optional_key" trustrag
```

### Render (One-Click Blueprint)
1. Push this repository to GitHub.
2. In Render, click **New + → Blueprint** and select your repo (`render.yaml` is detected automatically).
3. Optionally set `GEMINI_API_KEY` or `OPENAI_API_KEY` in Environment Variables (or leave blank—visitors can still use offline mode or enter their own temporary BYOK key in Live Playground).

---

## Project Structure

```text
├── configs/
│   ├── default.yaml          # FastEmbed + Auto LLM suite
│   └── offline_fast.yaml     # Zero-network TF-IDF SVD + local verifier suite
├── data/
│   ├── documents.json        # 16 multi-domain technical/policy documents
│   └── qa_dataset.json       # 40 evidence-anchored benchmark queries
├── src/trustrag/
│   ├── api/app.py            # FastAPI backend + health + upload + playground
│   ├── chunking/             # Word/char overlapping chunker with char spans
│   ├── dashboard/index.html  # Interactive evaluation & claim inspector UI
│   ├── dataset/              # Corpus builder & PDF/MD/TXT ingestion
│   ├── embeddings/           # FastEmbed, TF-IDF+SVD, Gemini, OpenAI providers
│   ├── evaluation/           # Retrieval metrics, claim detector, error attribution
│   ├── experiments/          # 6-suite automated experiment runner
│   ├── generation/           # Grounded LLM client & abstention detector
│   ├── retrieval/            # BM25, Dense, and Hybrid (RRF/Weighted) retrievers
│   └── cli.py                # CLI entrypoints
├── tests/                    # Pytest suite
├── Dockerfile
├── render.yaml
├── Procfile
└── pyproject.toml
```
