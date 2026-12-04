#!/usr/bin/env python3
"""FINAL retrieval evaluation (Experiments 1-4 in one script)."""
from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
import re
import statistics
import sys
import time
import unicodedata
from datetime import datetime
from pathlib import Path

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

try:
    import torch
except Exception:
    torch = None

SCENARIOS = ["EN→EN", "HI→EN", "HG→EN", "HI→HI", "ALL"]
VARIANTS = ["dense", "bm25", "hybrid"]
KS = (3, 5, 10)
RRF_K = 60
TOPN = 10


def norm_hit(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    s = s.replace("​", "").replace("‌", "").replace("‍", "")
    s = s.replace(",", "")
    return re.sub(r"\s+", " ", s)


def stem(x) -> str:
    """Strip only a trailing .pdf/.txt (Path.stem would cut 'PMKVY-4.0-Guidelines...' at '.0')."""
    return re.sub(r"\.(pdf|txt)$", "", str(x).replace("\\", "/").split("/")[-1], flags=re.I)


_TOKEN_RE = re.compile(r"[\wऀ-ॣ०-ॿ]+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(unicodedata.normalize("NFKC", text).lower())


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def rrf(dense: list[int], bm25: list[int], k: int = RRF_K) -> list[int]:
    s: dict[int, float] = {}
    for r, i in enumerate(dense, 1):
        s[i] = s.get(i, 0.0) + 1.0 / (k + r)
    for r, i in enumerate(bm25, 1):
        s[i] = s.get(i, 0.0) + 1.0 / (k + r)
    order = {i: n for n, i in enumerate(dense + bm25)}
    return sorted(s, key=lambda i: (-s[i], order[i]))


def load_chunks(config, resolve, size: int) -> list[dict]:
    """Chunk file the embeddings were built from: final_corpus_chunks_<size>.json"""
    d = resolve(config, f"01_DATASET/04_CHUNKS/chunk_{size}")
    p = d / f"final_corpus_chunks_{size}.json"
    recs = json.loads(p.read_text(encoding="utf-8"))
    return recs["chunks"] if isinstance(recs, dict) and "chunks" in recs else recs


def load_store(config, resolve, model_key: str, size: int, recs: list[dict]):
    import faiss

    sd = resolve(config, "03_VECTOR_STORES") / "final" / model_key / f"chunk_{size}"
    idx_p, map_p = sd / "final_corpus_chunks.faiss", sd / "final_corpus_chunks_id_map.json"
    if not idx_p.exists() or not map_p.exists():
        raise FileNotFoundError(f"missing vector store: {sd}")
    index = faiss.read_index(str(idx_p))
    id_map = json.loads(map_p.read_text(encoding="utf-8"))
    ids = [id_map[k] for k in sorted(id_map, key=int)] if isinstance(id_map, dict) else list(id_map)
    by_id = {r["chunk_id"]: r for r in recs}
    if not (index.ntotal == len(ids) == len(recs)):
        raise ValueError(f"SANITY: index={index.ntotal} id_map={len(ids)} chunks={len(recs)} ({model_key}, {size})")
    if set(ids) != set(by_id):
        raise ValueError(f"SANITY: chunk ids in id_map and chunk file differ ({model_key}, {size})")
    pos_recs = [by_id[i] for i in ids]
    meta_p = sd / "final_corpus_chunks_metadata.json"
    if meta_p.exists():
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        meta = meta if isinstance(meta, list) else next(iter(meta.values()))
        bad = 0
        for m, r in zip(meta, pos_recs):
            if m.get("chunk_id") != r["chunk_id"] or (
                    "token_count" in m and "token_count" in r and m["token_count"] != r["token_count"]):
                bad += 1
        if bad or len(meta) != len(pos_recs):
            raise ValueError(f"SANITY: metadata and chunk file disagree at {bad} positions ({model_key}, {size})")
    return index, ids, pos_recs


def load_bm25(config, resolve, size: int, ids: list[str], pos_recs: list[dict]):
    from rank_bm25 import BM25Okapi

    cp = resolve(config, f"01_DATASET/04_CHUNKS/chunk_{size}") / "final_corpus_chunks_bm25v2.pkl"
    if cp.exists():
        try:
            with open(cp, "rb") as f:
                saved_ids, bm = pickle.load(f)
            if saved_ids == ids:
                return bm
        except Exception:
            pass
    bm = BM25Okapi([tokenize(r["text"]) for r in pos_recs])
    with open(cp, "wb") as f:
        pickle.dump((ids, bm), f)
    return bm


def first_hit_rank(ranked: list[int], pos_recs, norm_texts, stems, q_phr, gold) -> int:
    """1-based rank of the first hit within `ranked` (positions), 0 if none."""
    for r, p in enumerate(ranked[:TOPN], 1):
        if stems[p] in gold and any(ph in norm_texts[p] for ph in q_phr):
            return r
    return 0


def summarise(rows_by_q: list[dict], variant: str, size: int):
    """rows_by_q: list of {scenario, ranks:{variant: rank}} -> list of summary dicts."""
    out = []
    for sc in SCENARIOS:
        sel = [r for r in rows_by_q if sc == "ALL" or r["scenario"] == sc]
        if not sel:
            continue
        n = len(sel)
        d = {"scenario": sc, "n": n}
        for k in KS:
            hits = [1 if 0 < r["ranks"][variant] <= k else 0 for r in sel]
            mrrs = [1.0 / r["ranks"][variant] if 0 < r["ranks"][variant] <= k else 0.0 for r in sel]
            d[f"hit_at_{k}"] = round(sum(hits) / n, 4)
            d[f"mrr_at_{k}"] = round(sum(mrrs) / n, 4)
            if k == 5:
                lo, hi = wilson(sum(hits), n)
                d["hit5_ci_lo"], d["hit5_ci_hi"] = round(lo, 4), round(hi, 4)
        out.append(d)
    return out


def evaluate_model(model_key, config, fns, questions, sizes, run_id):
    format_query_text, get_model_config, load_embedding_model, resolve = fns
    model_cfg = get_model_config(config, model_key)

    print(f"\n{'=' * 78}\nMODEL {model_key}  ({model_cfg['hf_id']}, device={model_cfg['device']})\n{'=' * 78}")
    t0 = time.time()
    model = load_embedding_model(model_key, model_cfg)
    print(f"Model loaded in {time.time() - t0:.1f}s")

    cuda = model_cfg["device"] == "cuda" and torch is not None and torch.cuda.is_available()
    if cuda:
        torch.cuda.reset_peak_memory_stats()

    vecs, enc_ms = [], []
    print(f"Encoding {len(questions)} queries (one at a time)...")
    for i, q in enumerate(questions, 1):
        text, kw = format_query_text(model_cfg, q["question"])
        t1 = time.perf_counter()
        v = model.encode([text], normalize_embeddings=True, convert_to_numpy=True, **kw).astype("float32")
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        enc_ms.append((time.perf_counter() - t1) * 1000)
        vecs.append(v[0])
        if i % 20 == 0:
            print(f"  encoded {i}/{len(questions)}")
    Q = np.stack(vecs).astype("float32")
    peak_vram = round(torch.cuda.max_memory_allocated() / 2**20, 1) if cuda else 0.0
    mean_ms, med_ms = round(statistics.mean(enc_ms), 2), round(statistics.median(enc_ms), 2)
    print(f"Query encoding: mean {mean_ms} ms, median {med_ms} ms, peak VRAM {peak_vram} MB")
    del model
    if cuda:
        torch.cuda.empty_cache()

    gold_sets = [{stem(d) for d in q["gold_source_docs"]} for q in questions]
    phrases = [[norm_hit(p) for p in q["primary_key_phrases"]] for q in questions]
    q_tok_example = False

    summary_rows, per_q = [], {q["id"]: {} for q in questions}
    for size in sizes:
        print(f"\n--- chunk size {size} ---")
        recs = load_chunks(config, resolve, size)
        index, ids, pos_recs = load_store(config, resolve, model_key, size, recs)
        if index.d != Q.shape[1]:
            raise ValueError(f"dimension mismatch: index {index.d} vs queries {Q.shape[1]}")
        norm_texts = [norm_hit(r["text"]) for r in pos_recs]
        stems = [stem(r.get("doc_id") or r["source_doc"]) for r in pos_recs]
        missing = set().union(*gold_sets) - set(stems)
        if missing:
            raise ValueError(f"gold documents not present in chunk file: {sorted(missing)}")
        bm = load_bm25(config, resolve, size, ids, pos_recs)

        _, D = index.search(Q, TOPN)
        rows_by_q = []
        for qi, q in enumerate(questions):
            dense = [int(i) for i in D[qi] if i != -1]
            toks = tokenize(q["question"])
            if not q_tok_example and q["language"] == "hi":
                print(f"  BM25 tokenizer check (Hindi query): {toks[:8]}")
                q_tok_example = True
            sc = bm.get_scores(toks)
            order = np.argsort(-sc, kind="stable")
            bm25 = [int(i) for i in order[:TOPN] if sc[i] > 0]
            hybrid = rrf(dense, bm25)[:TOPN]
            ranks = {}
            for name, lst in (("dense", dense), ("bm25", bm25), ("hybrid", hybrid)):
                ranks[name] = first_hit_rank(lst, pos_recs, norm_texts, stems, phrases[qi], gold_sets[qi])
                per_q[q["id"]].setdefault(str(size), {})[name] = {
                    "first_hit_rank": ranks[name],
                    "retrieved_chunk_ids": [ids[p] for p in lst],
                }
            rows_by_q.append({"scenario": q["scenario"], "ranks": ranks})

        stamp = datetime.now().isoformat(timespec="seconds")
        for variant in VARIANTS:
            for d in summarise(rows_by_q, variant, size):
                summary_rows.append({"run_id": run_id, "timestamp": stamp, "model_key": model_key, "chunk_size": size,
                                     "variant": variant, **d, "mean_encode_ms": mean_ms, "median_encode_ms": med_ms,
                                     "peak_vram_mb": peak_vram})
        print(f"  {'variant':<8}" + "".join(f"{sc:>14}" for sc in SCENARIOS[:-1]) + f"{'ALL':>14}   (Hit@5 / MRR@5)")
        for variant in VARIANTS:
            cells = {r["scenario"]: r for r in summary_rows
                     if r["chunk_size"] == size and r["variant"] == variant and r["model_key"] == model_key}
            print(f"  {variant:<8}" + "".join(
                f"{cells[sc]['hit_at_5']:>7.2f}/{cells[sc]['mrr_at_5']:<6.3f}" if sc in cells else f"{'-':>14}"
                for sc in SCENARIOS))
    return summary_rows, per_q, {"mean_encode_ms": mean_ms, "median_encode_ms": med_ms, "peak_vram_mb": peak_vram}


def main():
    ap = argparse.ArgumentParser(description="Final retrieval evaluation (dense / BM25 / hybrid, 3 chunk sizes).")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--model", help="model key from pilot_config.yaml")
    g.add_argument("--all", action="store_true", help="all models, Qwen3-8B last")
    ap.add_argument("--sizes", type=int, nargs="+", default=[128, 256, 512], choices=[128, 256, 512])
    ap.add_argument("--limit", type=int, default=0, help="use only the first N queries (quick test)")
    ap.add_argument("--qa", default="01_DATASET/06_EVALUATION_DATASET/qa_final_v1.json")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root / "02_BASELINE_RAG" / "code" / "pilot"))
    from pilot_common import (format_query_text, get_model_config, implemented_model_keys, load_config,
                              load_embedding_model, resolve)

    config = load_config()
    keys = implemented_model_keys(config)
    if args.all:
        model_keys = [k for k in keys if k != "qwen3_8b"] + (["qwen3_8b"] if "qwen3_8b" in keys else [])
    else:
        if args.model not in keys:
            sys.exit(f"unknown model {args.model}; choose from {keys}")
        model_keys = [args.model]

    qa = json.loads(resolve(config, args.qa).read_text(encoding="utf-8"))
    questions = qa["questions"]
    if args.limit:
        questions = questions[: args.limit]
    print(f"Loaded {len(questions)} queries ({qa.get('version')}); sizes={args.sizes}; models={model_keys}")

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_csv = resolve(config, "05_RESULTS/processed_results") / "final_eval_summary.csv"
    raw_dir = resolve(config, "05_RESULTS/raw_results") / "final"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = ["run_id", "timestamp", "model_key", "chunk_size", "variant", "scenario", "n",
              "hit_at_3", "mrr_at_3", "hit_at_5", "mrr_at_5", "hit_at_10", "mrr_at_10", "hit5_ci_lo", "hit5_ci_hi",
              "mean_encode_ms", "median_encode_ms", "peak_vram_mb"]

    fns = (format_query_text, get_model_config, load_embedding_model, resolve)
    for mk in model_keys:
        try:
            rows, per_q, meta = evaluate_model(mk, config, fns, questions, args.sizes, run_id)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"ERROR in {mk}: {e}")
            continue
        new = not out_csv.exists()
        with open(out_csv, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            if new:
                w.writeheader()
            w.writerows(rows)
        raw_p = raw_dir / f"final_eval__{mk}__{run_id}.json"
        raw_p.write_text(json.dumps({
            "run_id": run_id, "model_key": mk, "sizes": args.sizes, "meta": meta,
            "queries": [{"id": q["id"], "group": q["group"], "scenario": q["scenario"], "language": q["language"],
                         "type": q["type"], "results": per_q[q["id"]]} for q in questions]},
            ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\nSaved: {out_csv}\nSaved: {raw_p}")
    print("\nDONE run_id =", run_id)


if __name__ == "__main__":
    main()