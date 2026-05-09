# AI Hỏi - Vietnamese Medical QA Chatbot with RAG and QLoRA SFT

![System Architecture](picture/Kien_truc_he_thon.png)

**AI Hỏi** is a Vietnamese medical question-answering chatbot built around **Qwen2.5-7B-Instruct**, hybrid retrieval over a medical QA knowledge base, and LoRA/QLoRA supervised fine-tuning. The project compares four inference pipelines to measure the impact of retrieval-augmented generation and supervised fine-tuning.

> This system is for educational and research purposes. It does not replace medical diagnosis, medical treatment, or professional advice from a qualified clinician.

## Highlights

- Vietnamese medical QA chatbot with a browser-based chat UI.
- Four comparable pipelines: baseline LLM, RAG, SFT, and RAG + SFT.
- Hybrid retrieval using dense embeddings in **Qdrant** plus sparse BM25.
- Embedding model: **BAAI/bge-m3**.
- Generator: **Qwen2.5-7B-Instruct** served through Colab/Gradio.
- Fine-tuning: **QLoRA/SFT** adapter for Qwen2.5-7B.
- Dockerized FastAPI + Qdrant runtime.
- Automatic evaluation on a 50-question test set.

## Public Artifacts

The large artifacts are hosted on Hugging Face instead of being committed to GitHub.

| Artifact | Link |
|---|---|
| Medical QA dataset | https://huggingface.co/datasets/gdllelf/medical-qa-dataset |
| Qwen2.5-7B medical SFT QLoRA adapter/checkpoints | https://huggingface.co/gdllelf/qwen2-5-7b-medical-sft-qlora |

## Dataset

The project uses a Vietnamese medical QA dataset prepared for both retrieval and supervised fine-tuning.

Main dataset files:

| File | Purpose |
|---|---|
| `qa_dataset_rag_preprocessed.jsonl` | Knowledge base source for RAG indexing. |
| `qa_dataset_full.json` | Full QA dataset. |
| `eval_set.jsonl` | 50-question evaluation set with reference answers and expected chunk IDs. |
| `sft_messages_*.jsonl` | Chunked SFT training files for LoRA/QLoRA training. |

The dataset contains medical QA records with fields such as:

```json
{
  "chunk_id": "QA00000001",
  "title": "...",
  "question": "...",
  "answer": "...",
  "content": "..."
}
```

For RAG, each QA record is converted into a retrievable chunk. Long answers are split using a token-window strategy while preserving title and question context.

## System Architecture

The runtime is divided into three major parts:

1. **Frontend**: `code.html`
   - Web-based chat interface.
   - Allows selecting Pipeline A/B/C/D.
   - Shows retrieved sources for RAG pipelines.

2. **Backend**: `server.py` + `src/`
   - FastAPI server.
   - Routes chat requests to the selected pipeline.
   - Handles prompt construction, retrieval, generation call, logging, and source detail lookup.

3. **Retrieval and model services**
   - Qdrant stores dense vectors.
   - SQLite/BM25 stores sparse retrieval index.
   - Qwen2.5-7B runs on Colab/Gradio and is called as a remote generation endpoint.

## Four Evaluation Pipelines

| Pipeline | Name | Retrieval | Fine-tuned model | Description |
|---|---|---:|---:|---|
| A | Baseline LLM | No | No | Qwen2.5-7B-Instruct answers directly without external context. |
| B | RAG + Baseline | Yes | No | Hybrid retriever gets relevant chunks, then Qwen base answers using the context. |
| C | SFT LLM - No RAG | No | Yes | Fine-tuned Qwen adapter answers directly without retrieval. |
| D | RAG + SFT LLM | Yes | Yes | Hybrid retriever gets context, then fine-tuned Qwen answers using retrieved evidence. |

## RAG Pipeline

Pipeline B and D use hybrid retrieval:

```text
User question
  -> Query embedding with BAAI/bge-m3
  -> Dense vector search in Qdrant
  -> Sparse BM25 search
  -> Reciprocal Rank Fusion
  -> Lightweight rerank
  -> Top context chunks
  -> Prompt Qwen through Gradio endpoint
```

Runtime retrieval configuration is defined in:

```text
docker/pipelines.docker.json
docker/pipelines.colab_embedding_import.json
```

Qdrant collection:

```text
medical_qa
```

## Fine-tuning with QLoRA

The fine-tuned model is trained with **QLoRA supervised fine-tuning** using the notebook:

```text
colab/qwen2_5_7b_sft_qlora.ipynb
```

QLoRA combines:

- **4-bit quantization** of the base model to reduce GPU memory usage.
- **LoRA adapters** trained on a small number of additional parameters.
- **Supervised fine-tuning** on chat-style medical QA messages.

Main configuration:

| Parameter | Value |
|---|---|
| Base model | `Qwen/Qwen2.5-7B-Instruct` |
| Quantization | 4-bit NF4 |
| LoRA rank | 16 |
| LoRA alpha | 32 |
| LoRA dropout | 0.05 |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj` |
| Optimizer | `paged_adamw_8bit` |
| Max length | 768 |

The adapter is used by:

- **Pipeline C**: SFT model without RAG.
- **Pipeline D**: SFT model with retrieved RAG context.

## Evaluation Results

The system was evaluated on a 50-question test set. The table below summarizes automatic answer quality metrics for the four pipelines.

**Table 4.1 - Automatic evaluation results on 4 pipelines**

| Test scenario | Lexical F1 | BLEU-1 | ROUGE-L (F1) | BERTScore F1 | Answer Accuracy (Cosine) |
|---|---:|---:|---:|---:|---:|
| Pipeline A - Baseline LLM | 26.53% | 23.31% | 29.60% | 68.53% | 76.08% |
| Pipeline B - RAG + Baseline | 47.91% | 26.98% | 33.98% | 72.36% | 84.95% |
| Pipeline C - SFT LLM - No RAG | 22.00% | 17.99% | 27.91% | 66.90% | 71.05% |
| Pipeline D - RAG + SFT LLM | **51.99%** | **74.31%** | **83.88%** | **89.35%** | **87.45%** |

Key observations:

- RAG improves grounding and answer similarity compared with the baseline LLM.
- Pipeline D achieves the strongest overall result because it combines retrieved context with the fine-tuned model.
- Pipeline C alone does not outperform the baseline in this test, showing that SFT quality depends strongly on training data volume, formatting consistency, and adapter training strategy.

## Project Structure

```text
.
├── assets/                         # Frontend assets
├── colab/                          # Colab/Kaggle notebooks for Qwen, embedding, evaluation, QLoRA
├── configs/                        # Local pipeline configs
├── docker/                         # Dockerfile, compose file, Docker runtime configs
├── picture/                        # Architecture image
├── scripts/                        # Indexing, importing, evaluation, upload helpers
├── src/                            # Core pipeline, retrieval, generator, evaluation logic
├── chat.py                         # Simple chat entrypoint
├── code.html                       # Web frontend
├── server.py                       # FastAPI application
├── requirements.txt
└── README.md
```

Large generated folders are intentionally excluded from GitHub:

```text
qa_dataset_full.jsonl/
rag_embedding_export/
docker_data/
qdrant_storage/
SFT_QLORA_Adapter/
evaluation_results/
Video/
```

Use the Hugging Face links above to download dataset and model artifacts.

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/Dang123-ui/Chat_box_AI_hoi.git
cd Chat_box_AI_hoi
```

### 2. Create environment file

```powershell
Copy-Item docker/.env.example docker/.env
```

Edit `docker/.env`:

```env
COLAB_QWEN_BASE_URL=https://your-base-qwen-gradio-url.gradio.live
COLAB_QWEN_FINETUNED_URL=https://your-finetuned-qwen-gradio-url.gradio.live
REMOTE_QWEN_TIMEOUT=300
REMOTE_QWEN_MAX_NEW_TOKENS=384
REMOTE_QWEN_TEMPERATURE=0.1
REMOTE_QWEN_TOP_P=0.9
REMOTE_QWEN_REPETITION_PENALTY=1.18
```

### 3. Start Qdrant

```powershell
docker compose -f docker/docker-compose.yml --env-file docker/.env up -d qdrant
```

Qdrant dashboard:

```text
http://localhost:6333/dashboard
```

### 4. Import RAG embeddings

Download or generate `rag_embedding_export/` first. The folder should contain:

```text
rag_embedding_export/chunks.jsonl
rag_embedding_export/embeddings.npy
rag_embedding_export/manifest.json
```

Then import into Qdrant:

```powershell
py scripts/import_embeddings_to_qdrant.py --config docker/pipelines.colab_embedding_import.json --export-dir rag_embedding_export --batch-size 64 --timeout 600
```

### 5. Start FastAPI and the web UI

```powershell
docker compose -f docker/docker-compose.yml --env-file docker/.env up -d fastapi
```

Open:

```text
http://localhost:8000
```

## Running Qwen on Colab

Use:

```text
colab/qwen2_5_7b_gradio.ipynb
```

Run the notebook on a GPU runtime and copy the generated `.gradio.live` URL into `docker/.env`.

For the fine-tuned endpoint, load the QLoRA adapter from the Hugging Face model repository and expose the model through the same Gradio API format.

## API Example

```powershell
$body = @{
  question = "Tôi bị cận thì có cách nào hết cận không?"
  pipeline = "B"
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://localhost:8000/api/chat" -Method Post -ContentType "application/json" -Body $body
```

## Evaluation

Evaluation script:

```text
scripts/run_eval.py
```

Example:

```powershell
python scripts/run_eval.py --config docker/pipelines.colab_embedding_import.json --eval-file qa_dataset_full.jsonl/eval_set.jsonl --pipelines B --limit 50 --output-dir evaluation_results_B --answer-metric embedding --answer-embedding-model BAAI/bge-m3 --answer-embedding-device cpu
```

Additional text metrics can be added with:

```text
colab/add_eval_text_metrics.ipynb
```

## Notes

- `.env`, Qdrant storage, logs, datasets, checkpoints, and evaluation outputs are excluded from GitHub.
- The repository contains source code and reproducible notebooks; large artifacts are stored on Hugging Face.
- Medical answers should be treated as references only and should not replace professional medical consultation.

