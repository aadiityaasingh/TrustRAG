# TrustRAG: Grounded LLMs & Hallucination Evaluation Framework

> **Research Question:** *How do different retrieval strategies, embedding models, and context selection methods influence the factual reliability of LLM-generated answers?*

TrustRAG is an end-to-end research, benchmarking, and interactive diagnostic framework for evaluating retrieval quality, groundedness, atomic-claim faithfulness, unsupported claim rates, and missing-information robustness across RAG pipelines.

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

## Features & Experiment Suites

| Experiment Suite | Configurations Tested | Primary Focus |
|---|---|---|
| **1. Retrieval** | `BM25` vs. `Dense` vs. `Hybrid (RRF)` vs. `Hybrid (Weighted)` | Lexical codes vs. semantic paraphrasing |
| **2. Embeddings** | `BAAI/bge-small-en-v1.5`, `all-MiniLM-L6-v2`, `e5-small-v2`, `tfidf-svd-256` | Embedding model trade-offs |
| **3. Chunking** | `85 words (ov 15)`, `160 words (ov 30)`, `280 words (ov 50)` | Granularity vs. context dilution |
| **4. Context (Top-K)** | `Top-1`, `Top-3`, `Top-5`, `Top-8` | Recall@K vs. Precision@K & noise |
| **5. Answer Quality** | Groundedness, Answer Relevance, Faithfulness, Factual Accuracy | Claim verification & citation quality |
| **6. Robustness** | 10 unanswerable `missing_info` stress queries + distractor traps | Abstention accuracy vs. hallucination |

### Metrics Tracked
- **Retrieval:** `Recall@K`, `Precision@K`, `MRR`, `HitRate@K`
- **Generation & Grounding:** `Faithfulness`, `Groundedness`, `Answer Relevance`, `Factual Accuracy`, `Unsupported Claim Rate`, `Missing-Info Abstention Accuracy`, `False Refusal Rate`
- **Causal Error Attribution:** `grounded_accurate`, `retrieval_miss`, `context_pollution`, `generator_hallucination`, `missing_info_failure`, `false_refusal`

---

## Local Quickstart

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install package & dependencies
pip install -e .

# 3. Run unit & integration tests
pytest -v

# 4. Run the offline fast benchmark (zero API keys required)
trustrag run --config configs/offline_fast.yaml

# 5. Launch the interactive dashboard at http://127.0.0.1:8000
trustrag serve
```

### Optional: Enable Cloud LLMs (Gemini / OpenAI / Ollama) & FastEmbed Models
1. Copy `.env.example` to `.env` and set `GEMINI_API_KEY` or `OPENAI_API_KEY` (or `OPENAI_BASE_URL=http://localhost:11434/v1` for local Ollama).
2. Run the transformer + LLM suite:
   ```powershell
   trustrag run --config configs/default.yaml
   ```

---

## Deploy Anywhere (Docker / Render / Railway / Cloud Run)

TrustRAG includes a production `Dockerfile`, `render.yaml`, `Procfile`, `/health` check, and automatic first-boot baseline generation (if no prior run exists, the server boots immediately and computes the initial baseline suite in a background thread).

### Option 1: Docker
```bash
docker build -t trustrag .
docker run -p 8000:8000 -e GEMINI_API_KEY="your_key_optional" trustrag
```

### Option 2: Render (One-Click Blueprint)
1. Push this repository to GitHub.
2. In Render, click **New + → Blueprint** and select your repo (`render.yaml` is automatically detected).
3. Optionally set `GEMINI_API_KEY` or `OPENAI_API_KEY` in Render Environment Variables (or leave empty to run in free offline mode, while visitors can still enter their own temporary key in the Live Playground!).

### Option 3: Railway / Heroku / Fly.io
- Both `Dockerfile` and `Procfile` bind `0.0.0.0:$PORT` automatically.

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
