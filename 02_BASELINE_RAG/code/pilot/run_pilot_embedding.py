"""Step D — Embed the corpus with ONE embedding model and build its FAISS"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import faiss
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pilot_common import (
    format_document_text,
    get_model_config,
    implemented_model_keys,
    load_config,
    load_embedding_model,
    resolve,
    vector_store_dir,
)


def parse_args(implemented_keys: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Embed the corpus with one model.")
    parser.add_argument(
        "--model",
        required=True,
        choices=implemented_keys,
        help=f"Model key from pilot_config.yaml. Implemented: {implemented_keys}",
    )
    parser.add_argument(
        "--corpus",
        type=str,
        choices=['pilot', 'final'],
        default='pilot',
        help="Corpus to use: 'pilot' (default) or 'final'",
    )
    parser.add_argument(
        "--chunks",
        type=str,
        default="",
        help="Chunk set basename (without .json). Default: auto-resolve from --size or pilot_all_chunks",
    )
    parser.add_argument(
        "--size",
        type=int,
        choices=[128, 256, 512],
        default=0,
        help="Chunk size (auto-resolves chunks path). Overrides --chunks if provided. (128, 256, 512)",
    )
    return parser.parse_args()


def main() -> None:
    config = load_config()
    implemented_keys = implemented_model_keys(config)

    args = parse_args(implemented_keys)
    model_key = args.model
    model_cfg = get_model_config(config, model_key)

    if args.corpus == "final":
        basename = "final_corpus_chunks"
        output_corpus_prefix = "final"
    else:
        basename = "pilot_all_chunks"
        output_corpus_prefix = "pilot"

    if args.size > 0:
        chunk_size = args.size
        if args.corpus == "final":
            chunks_basename = f"{basename}_{chunk_size}"
        else:
            chunks_basename = f"full_corpus_chunks_{chunk_size}"
        chunks_dir = resolve(config, f"01_DATASET/04_CHUNKS/chunk_{chunk_size}")
    elif args.chunks:
        chunks_basename = args.chunks
        if "128" in chunks_basename:
            chunks_dir = resolve(config, "01_DATASET/04_CHUNKS/chunk_128")
        elif "512" in chunks_basename:
            chunks_dir = resolve(config, "01_DATASET/04_CHUNKS/chunk_512")
        else:
            chunks_dir = resolve(config, "01_DATASET/04_CHUNKS/chunk_256")
    else:
        chunk_size = 256
        if args.corpus == "final":
            chunks_basename = f"{basename}_{chunk_size}"
        else:
            chunks_basename = "full_corpus_chunks_256"
        chunks_dir = resolve(config, "01_DATASET/04_CHUNKS/chunk_256")

    chunks_path = chunks_dir / f"{chunks_basename}.json"

    if "128" in chunks_basename or args.size == 128:
        chunk_size_match = "chunk_128"
    elif "512" in chunks_basename or args.size == 512:
        chunk_size_match = "chunk_512"
    else:
        chunk_size_match = "chunk_256"

    output_base = resolve(config, "03_VECTOR_STORES") / output_corpus_prefix / model_key / chunk_size_match
    output_dir = output_base
    output_dir.mkdir(parents=True, exist_ok=True)
    tolerance = config["faiss"]["self_test_score_tolerance"]

    print("=" * 78)
    print(f"STEP D — Embedding corpus with model '{model_key}'")
    print("=" * 78)
    print(f"HF id      : {model_cfg['hf_id']}")
    print(f"Device     : {model_cfg['device']}")
    print(f"Batch size : {model_cfg['batch_size']}")
    print(f"Chunk set  : {basename}")
    print(f"Chunks dir : {chunks_dir}")
    print(f"Output dir : {output_dir}\n")

    if not chunks_path.exists():
        raise FileNotFoundError(
            f"Chunks file not found: {chunks_path}\n"
            f"Run chunk_full_corpus.py with appropriate --size flag first."
        )
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunk_records = json.load(f)
    print(f"Loaded {len(chunk_records)} chunks from {basename}.")

    formatted_texts = []
    encode_kwargs = {}
    for record in chunk_records:
        formatted_text, kwargs = format_document_text(model_cfg, record["text"])
        formatted_texts.append(formatted_text)
        encode_kwargs = kwargs
    if encode_kwargs:
        print(f"Document encode_kwargs: {encode_kwargs}")

    print(f"\nLoading model '{model_cfg['hf_id']}' from local cache (local_files_only=True)...")
    load_start = time.time()
    model = load_embedding_model(model_key, model_cfg)
    load_seconds = time.time() - load_start
    print(f"Model loaded in {load_seconds:.2f}s")

    device = model_cfg["device"]
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    print(f"\nEncoding {len(formatted_texts)} chunks...")
    embed_start = time.time()
    embeddings = model.encode(
        formatted_texts,
        batch_size=model_cfg["batch_size"],
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
        **encode_kwargs,
    )
    embed_seconds = time.time() - embed_start
    embeddings = embeddings.astype(np.float32)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings /= norms
    print(f"\nEmbedding generation time: {embed_seconds:.2f}s")
    print(f"Embedding matrix shape: {embeddings.shape}")

    peak_vram_mb = 0.0
    if device == "cuda" and torch.cuda.is_available():
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        print(f"Peak GPU VRAM used: {peak_vram_mb:.1f} MB")

    embeddings = embeddings.astype("float32")
    np.save(output_dir / f"{basename}_embeddings.npy", embeddings)

    metadata = [{k: v for k, v in c.items() if k != "text"} for c in chunk_records]
    with open(output_dir / f"{basename}_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    print(f"\nSaved embeddings : {output_dir / f'{basename}_embeddings.npy'}")
    print(f"Saved metadata   : {output_dir / f'{basename}_metadata.json'}")

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)
    index_path = output_dir / f"{basename}.faiss"
    faiss.write_index(index, str(index_path))

    id_map = [record["chunk_id"] for record in chunk_records]
    id_map_path = output_dir / f"{basename}_id_map.json"
    with open(id_map_path, "w", encoding="utf-8") as f:
        json.dump(id_map, f, ensure_ascii=False, indent=2)
    print(f"Saved FAISS index: {index_path} (ntotal={index.ntotal}, dim={dimension})")
    print(f"Saved id_map     : {id_map_path}")

    print("\n--- Self-test: re-encode chunk 0 end-to-end, search own index ---")
    probe_text, probe_kwargs = format_document_text(model_cfg, chunk_records[0]["text"])
    probe_vec = model.encode(
        [probe_text],
        normalize_embeddings=True,
        convert_to_numpy=True,
        **probe_kwargs,
    ).astype("float32")

    probe_norms = np.linalg.norm(probe_vec, axis=1, keepdims=True)
    probe_vec /= probe_norms

    scores, indices = index.search(probe_vec, k=3)
    top1_idx = int(indices[0][0])
    top1_score = float(scores[0][0])
    top1_chunk_id = id_map[top1_idx]

    self_test_passed = (
        top1_idx == 0
        and abs(top1_score - 1.0) <= tolerance
    )

    print(f"Expected top-1  : {chunk_records[0]['chunk_id']} (score ~1.0, tol={tolerance})")
    print(f"Actual top-1    : {top1_chunk_id} (score={top1_score:.6f})")
    print(f"Self-test       : {'PASS' if self_test_passed else 'FAIL'}")

    if not self_test_passed:
        print(
            "\nWARNING: self-test did not pass. The saved index/embeddings may "
            "still be usable, but investigate before trusting retrieval "
            "results for this model."
        )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    hw_log_dir = resolve(config, config["paths"]["hardware_logs_dir"])
    hw_log_dir.mkdir(parents=True, exist_ok=True)
    hw_log_path = hw_log_dir / f"pilot_{model_key}_{timestamp}.json"

    hw_log = {
        "model_key": model_key,
        "hf_id": model_cfg["hf_id"],
        "device": device,
        "batch_size": model_cfg["batch_size"],
        "trust_remote_code": model_cfg.get("trust_remote_code", False),
        "num_chunks": len(chunk_records),
        "embedding_dim": dimension,
        "model_load_seconds": round(load_seconds, 3),
        "embedding_seconds": round(embed_seconds, 3),
        "chunks_per_second": round(len(chunk_records) / embed_seconds, 3) if embed_seconds > 0 else None,
        "peak_gpu_vram_mb": round(peak_vram_mb, 1),
        "self_test_passed": self_test_passed,
        "self_test_top1_chunk_id": top1_chunk_id,
        "self_test_top1_score": top1_score,
        "self_test_score_tolerance": tolerance,
        "output_dir": str(output_dir),
        "pilot_artifact_basename": basename,
        "timestamp": datetime.now().isoformat(),
    }
    with open(hw_log_path, "w", encoding="utf-8") as f:
        json.dump(hw_log, f, ensure_ascii=False, indent=2)
    print(f"\nHardware/timing log saved: {hw_log_path}")

    print("\n" + "-" * 78)
    print(
        f"SUMMARY  model={model_key:12s} chunks={len(chunk_records):4d} dim={dimension:5d} "
        f"load={load_seconds:6.2f}s  embed={embed_seconds:6.2f}s  "
        f"self_test={'PASS' if self_test_passed else 'FAIL'} (score={top1_score:.4f})  "
        f"vram={peak_vram_mb:.1f}MB"
    )
    print("-" * 78)


if __name__ == "__main__":
    main()
