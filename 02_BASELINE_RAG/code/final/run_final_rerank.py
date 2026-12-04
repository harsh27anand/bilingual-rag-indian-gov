#!/usr/bin/env python3
"""Experiment 5: Qwen3-Reranker-0.6B on top of dense and hybrid retrieval (FINAL corpus, 135 queries)."""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_final_eval as E

try:
    import torch
except Exception:
    torch = None

RERANKER_ID = os.environ.get("RERANKER_DIR") or "Qwen/Qwen3-Reranker-0.6B"
INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"
PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the "
          "Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n")
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


class QwenReranker:
    """Official Qwen3-Reranker usage: P('yes') from the last-token logits of a yes/no prompt."""

    def __init__(self, max_length: int = 1024, batch_size: int = 8):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(RERANKER_ID, padding_side="left", local_files_only=True)
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(RERANKER_ID, torch_dtype=dtype, local_files_only=True)
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.dev).eval()
        self.yes = self.tok.convert_tokens_to_ids("yes")
        self.no = self.tok.convert_tokens_to_ids("no")
        self.pre = self.tok.encode(PREFIX, add_special_tokens=False)
        self.suf = self.tok.encode(SUFFIX, add_special_tokens=False)
        self.max_body = max_length - len(self.pre) - len(self.suf)
        self.bs = batch_size

    def score(self, pairs: list[tuple[str, str]]) -> list[float]:
        texts = [f"<Instruct>: {INSTRUCTION}\n<Query>: {q}\n<Document>: {d}" for q, d in pairs]
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = [0.0] * len(texts)
        for s in range(0, len(order), self.bs):
            idx = order[s:s + self.bs]
            enc = self.tok([texts[i] for i in idx], padding=False, truncation="longest_first",
                           return_attention_mask=False, max_length=self.max_body)
            enc["input_ids"] = [self.pre + ids + self.suf for ids in enc["input_ids"]]
            enc = self.tok.pad(enc, padding=True, return_tensors="pt", max_length=self.max_body + len(self.pre) + len(self.suf))
            enc = {k: v.to(self.dev) for k, v in enc.items()}
            with torch.no_grad():
                logits = self.model(**enc).logits[:, -1, :]
            two = torch.stack([logits[:, self.no], logits[:, self.yes]], dim=1).float()
            prob_yes = torch.nn.functional.log_softmax(two, dim=1)[:, 1].exp().cpu().tolist()
            for i, p in zip(idx, prob_yes):
                out[i] = p
        return out


class FakeReranker:
    def score(self, pairs):
        res = []
        for q, d in pairs:
            qt, dt = set(E.tokenize(q)), set(E.tokenize(d))
            res.append(len(qt & dt) / (len(qt) + 1))
        return res


def encode_queries(model_key, model_cfg, fns, questions):
    format_query_text, load_embedding_model = fns
    model = load_embedding_model(model_key, model_cfg)
    cuda = model_cfg["device"] == "cuda" and torch is not None and torch.cuda.is_available()
    vecs = []
    for q in questions:
        text, kw = format_query_text(model_cfg, q["question"])
        v = model.encode([text], normalize_embeddings=True, convert_to_numpy=True, **kw).astype("float32")
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        vecs.append(v[0])
    del model
    if cuda:
        torch.cuda.empty_cache()
    return np.stack(vecs).astype("float32")


def first_hit(ranked, norm_texts, stems, q_phr, gold, depth=10):
    for r, p in enumerate(ranked[:depth], 1):
        if stems[p] in gold and any(ph in norm_texts[p] for ph in q_phr):
            return r
    return 0


def main():
    ap = argparse.ArgumentParser(description="Qwen3-Reranker-0.6B on dense / hybrid candidate pools.")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--model")
    g.add_argument("--all", action="store_true")
    ap.add_argument("--sizes", type=int, nargs="+", default=[128, 256], choices=[128, 256, 512])
    ap.add_argument("--candidates", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--qa", default="01_DATASET/06_EVALUATION_DATASET/qa_final_v1.json")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root / "02_BASELINE_RAG" / "code" / "pilot"))
    from pilot_common import (format_query_text, get_model_config, implemented_model_keys, load_config,
                              load_embedding_model, resolve)
    config = load_config()
    keys = implemented_model_keys(config)
    model_keys = ([k for k in keys if k != "qwen3_8b"] + (["qwen3_8b"] if "qwen3_8b" in keys else [])) if args.all \
        else [args.model]
    questions = json.loads(resolve(config, args.qa).read_text(encoding="utf-8"))["questions"]
    if args.limit:
        questions = questions[: args.limit]
    N = args.candidates
    print(f"{len(questions)} queries; models={model_keys}; sizes={args.sizes}; candidates={N}")

    Q = {}
    for mk in model_keys:
        t0 = time.time()
        print(f"Encoding queries with {mk} ...")
        Q[mk] = encode_queries(mk, get_model_config(config, mk), (format_query_text, load_embedding_model), questions)
        print(f"  done in {time.time() - t0:.0f}s")

    gold_sets = [{E.stem(d) for d in q["gold_source_docs"]} for q in questions]
    phrases = [[E.norm_hit(p) for p in q["primary_key_phrases"]] for q in questions]
    pools = {}
    ctx = {}
    needed = {}
    for mk in model_keys:
        for size in args.sizes:
            recs = E.load_chunks(config, resolve, size)
            index, ids, pos_recs = E.load_store(config, resolve, mk, size, recs)
            bm = E.load_bm25(config, resolve, size, ids, pos_recs)
            _, D = index.search(Q[mk], N)
            dense_l, hyb_l = [], []
            for qi, q in enumerate(questions):
                dense = [int(i) for i in D[qi] if i != -1]
                sc = bm.get_scores(E.tokenize(q["question"]))
                order = np.argsort(-sc, kind="stable")
                bm25 = [int(i) for i in order[:N] if sc[i] > 0]
                hyb = E.rrf(dense, bm25)[:N]
                dense_l.append(dense); hyb_l.append(hyb)
                for p in set(dense) | set(hyb):
                    needed[(qi, size, ids[p])] = (q["question"], pos_recs[p]["text"])
            ctx[(mk, size)] = dict(ids=ids, pos_recs=pos_recs,
                                   norm_texts=[E.norm_hit(r["text"]) for r in pos_recs],
                                   stems=[E.stem(r.get("doc_id") or r["source_doc"]) for r in pos_recs])
            pools[(mk, size)] = {"dense": dense_l, "hybrid": hyb_l}

    keys_list = list(needed)
    print(f"\nScoring {len(keys_list)} unique (query, chunk) pairs with the reranker ...")
    reranker = FakeReranker() if os.environ.get("RERANK_FAKE") else QwenReranker()
    t0 = time.time()
    scores = reranker.score([needed[k] for k in keys_list])
    per_pair_ms = (time.time() - t0) * 1000 / max(1, len(keys_list))
    score_of = dict(zip(keys_list, scores))
    print(f"  scored in {time.time() - t0:.0f}s ({per_pair_ms:.1f} ms per pair)")

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    stamp = datetime.now().isoformat(timespec="seconds")
    rows, raw = [], []
    for (mk, size), pl in pools.items():
        c = ctx[(mk, size)]
        results = {v: [] for v in ("dense", "hybrid", "dense+rerank", "hybrid+rerank")}
        pool_hit = {"dense": [], "hybrid": []}
        for qi, q in enumerate(questions):
            for base in ("dense", "hybrid"):
                cand = pl[base][qi]
                rr = sorted(cand, key=lambda p: -score_of[(qi, size, c["ids"][p])])
                r_plain = first_hit(cand, c["norm_texts"], c["stems"], phrases[qi], gold_sets[qi])
                r_rerank = first_hit(rr, c["norm_texts"], c["stems"], phrases[qi], gold_sets[qi])
                r_pool = first_hit(cand, c["norm_texts"], c["stems"], phrases[qi], gold_sets[qi], depth=N)
                results[base].append({"scenario": q["scenario"], "ranks": {base: r_plain}})
                results[base + "+rerank"].append({"scenario": q["scenario"], "ranks": {base + "+rerank": r_rerank}})
                pool_hit[base].append({"scenario": q["scenario"], "hit": 1 if r_pool else 0})
                raw.append({"model_key": mk, "chunk_size": size, "id": q["id"], "base": base,
                            "rank_plain": r_plain, "rank_rerank": r_rerank, "in_pool": 1 if r_pool else 0})
        for variant, lst in results.items():
            base = variant.split("+")[0]
            for d in E.summarise(lst, variant, size):
                ph = [p["hit"] for p in pool_hit[base] if d["scenario"] == "ALL" or p["scenario"] == d["scenario"]]
                rows.append({"run_id": run_id, "timestamp": stamp, "model_key": mk, "chunk_size": size,
                             "variant": variant, **d, "hit_at_pool": round(sum(ph) / len(ph), 4),
                             "candidates": N, "rerank_ms_per_pair": round(per_pair_ms, 2)})
        print(f"\n{mk} @ {size}   (Hit@5 / MRR@5)")
        print(f"  {'variant':<15}" + "".join(f"{s:>14}" for s in E.SCENARIOS))
        for variant in results:
            cells = {r["scenario"]: r for r in rows if r["model_key"] == mk and r["chunk_size"] == size
                     and r["variant"] == variant and r["run_id"] == run_id}
            print(f"  {variant:<15}" + "".join(f"{cells[s]['hit_at_5']:>7.2f}/{cells[s]['mrr_at_5']:<6.3f}"
                                              if s in cells else f"{'-':>14}" for s in E.SCENARIOS))

    fields = ["run_id", "timestamp", "model_key", "chunk_size", "variant", "scenario", "n", "hit_at_3", "mrr_at_3",
              "hit_at_5", "mrr_at_5", "hit_at_10", "mrr_at_10", "hit5_ci_lo", "hit5_ci_hi", "hit_at_pool",
              "candidates", "rerank_ms_per_pair"]
    out_csv = resolve(config, "05_RESULTS/processed_results") / "final_rerank_summary.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    new = not out_csv.exists()
    with open(out_csv, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerows(rows)
    raw_dir = resolve(config, "05_RESULTS/raw_results") / "final"
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / f"final_rerank__{run_id}.json").write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {out_csv}\nDONE run_id = {run_id}")


if __name__ == "__main__":
    main()