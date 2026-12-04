# Bilingual RAG for Indian Government Documents

Code and data for the paper *Optimizing Retrieval-Augmented Generation for Hindi–English Indian Government
Documents: Embedding Models, Hybrid Search and Reranking on a Consumer GPU*.

Five open embedding models (BGE-M3, Jina-v3, Qwen3-Embedding-8B, Granite-278M, Vyakyarth) are compared in one
fixed pipeline over guideline documents of ten government schemes, with 135 English, Hindi and Hinglish questions.
Dense, BM25, hybrid (RRF) and reranked (Qwen3-Reranker-0.6B) retrieval are evaluated, and answer quality is
measured with RAGAS using Llama 3.1 8B served locally by Ollama.

## Contents

```
01_DATASET/
  04_CHUNKS/chunk_128|256|512/   corpus chunks (BGE-M3 tokenizer)
  04_CHUNKS/extended/            256-token corpus plus two extra Hindi documents
  05_METADATA/corpus_manifest.csv
  06_EVALUATION_DATASET/         qa_final_v1.json (135 questions), official FAQ set
02_BASELINE_RAG/
  config/pilot_config.yaml       models, prefixes, paths
  code/pilot/                    corpus building, OCR, embedding / indexing
  code/final/                    evaluation scripts
05_RESULTS/                      per-query results used in the paper
```

The source PDFs are not included; they are the public scheme guidelines listed in `corpus_manifest.csv`.

## Setup

Python 3.11, CUDA 12.8. Tesseract OCR (with Hindi) is needed only to rebuild the corpus.

```
pip install -r requirements.txt
```

Models are loaded with `local_files_only=True`, so download them to your Hugging Face cache first
(`HF_HOME`). Qwen3-Embedding-8B runs on the CPU in bf16. For RAGAS, run `ollama pull llama3.1:8b`.

## Running

From the repository root:

```
python 02_BASELINE_RAG/code/pilot/run_pilot_embedding.py --model bge_m3 --corpus final --size 256
python 02_BASELINE_RAG/code/final/run_final_eval.py --all
python 02_BASELINE_RAG/code/final/run_final_rerank.py --all
python 02_BASELINE_RAG/code/final/run_final_ragas.py --model qwen3_8b --all-queries
python 02_BASELINE_RAG/code/final/run_extended_corpus.py
python 02_BASELINE_RAG/code/final/run_independent_faq.py
```

Build an index for every model and chunk size (`bge_m3`, `jina_v3`, `qwen3_8b`, `granite`, `vyakyarth`;
128 / 256 / 512) before running the evaluation.
