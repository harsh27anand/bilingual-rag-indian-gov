#!/usr/bin/env python3
"""Retrieval evaluation on official scheme FAQs (myScheme / PMAY-U 2.0 portals)."""
from __future__ import annotations

import csv
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "02_BASELINE_RAG" / "code" / "pilot"))
import run_final_eval as E
import run_final_rerank as RR

SIZE, N_POOL = 256, 20
SCHEME = {"PMFBY": "PMFBY", "KCC": "KCC", "PMMVY": "PMMVY", "MGNREGA": "MGNREGA", "PM Vishwakarma": "PM_VISHWAKARMA",
          "PMKVY 4.0": "PMKVY", "PMAY-G": "PMAY_G", "PMAY-U 2.0": "PMAY_U_2_0", "PM SVANidhi": "PM_SVANIDHI"}
KEEP = {
    0: "tenant farmers", 1: "14 days", 7: "discretion of the bank", 8: "hypothecation of crops",
    9: "prompt repayment incentive", 15: "on a weekly basis", 20: "aadhaar mobile number bank details ration card",
    21: "18 months", 22: "standard loan account and have adopted digital transactions", 23: "collateral",
    24: "to an extent of 8%", 25: "every certified candidate will be provided with", 27: "convergence with mgnrega",
    28: "convergence with sbm-g", 29: "verified by the gram sabhas", 31: "70000/-", 33: "in the name of any member",
    35: "ews households are defined as households",
}


def build_questions(chunks):
    rows = list(csv.DictReader(open(ROOT / "01_DATASET/06_EVALUATION_DATASET/independent_faq_raw.csv", encoding="utf-8-sig")))
    docs = {}
    for c in chunks:
        docs.setdefault(c["source_scheme"], set()).add(c["doc_id"])
    qs = []
    for i, ph in KEEP.items():
        r = rows[i]
        assert ph in E.norm_hit(r["official_answer"]), (i, ph)
        qs.append({"id": f"FAQ{i:02d}", "group": f"FAQ{i:02d}", "scenario": "EN→EN", "language": "en", "type": "official_faq",
                   "scheme": SCHEME[r["scheme"]], "question": r["question"], "official_answer": r["official_answer"],
                   "source_url": r["source_url"], "gold_source_docs": sorted(docs[SCHEME[r["scheme"]]]),
                   "primary_key_phrases": [ph]})
    return qs, len(rows)


def main():
    from pilot_common import format_query_text, get_model_config, implemented_model_keys, load_config, load_embedding_model, resolve
    config = load_config()
    keys = implemented_model_keys(config)
    models = [k for k in keys if k != "qwen3_8b"] + ["qwen3_8b"]
    chunks = E.load_chunks(config, resolve, SIZE)
    qs, n_raw = build_questions(chunks)
    qa_p = ROOT / "01_DATASET/06_EVALUATION_DATASET/qa_independent_faq_v1.json"
    qa_p.write_text(json.dumps({"version": "independent_faq_v1", "n_raw": n_raw, "questions": qs}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(qs)} of {n_raw} FAQs kept -> {qa_p}")

    gold = [{E.stem(d) for d in q["gold_source_docs"]} for q in qs]
    phr = [[E.norm_hit(p) for p in q["primary_key_phrases"]] for q in qs]
    res = {q["id"]: {} for q in qs}
    needed, pools, ctx = {}, {}, {}
    for mk in models:
        Q = RR.encode_queries(mk, get_model_config(config, mk), (format_query_text, load_embedding_model), qs)
        index, ids, recs = E.load_store(config, resolve, mk, SIZE, chunks)
        nt = [E.norm_hit(r["text"]) for r in recs]
        st = [E.stem(r.get("doc_id") or r["source_doc"]) for r in recs]
        bm = E.load_bm25(config, resolve, SIZE, ids, recs)
        _, D = index.search(Q, N_POOL)
        pl = {"dense": [], "hybrid": []}
        for qi, q in enumerate(qs):
            d20 = [int(i) for i in D[qi] if i != -1]
            sc = bm.get_scores(E.tokenize(q["question"]))
            o = np.argsort(-sc, kind="stable")
            b20 = [int(i) for i in o[:N_POOL] if sc[i] > 0]
            for name, lst in (("dense", d20[:E.TOPN]), ("bm25", b20[:E.TOPN]), ("hybrid", E.rrf(d20[:E.TOPN], b20[:E.TOPN])[:E.TOPN])):
                res[q["id"]].setdefault(mk, {})[name] = E.first_hit_rank(lst, recs, nt, st, phr[qi], gold[qi])
            pl["dense"].append(d20); pl["hybrid"].append(E.rrf(d20, b20)[:N_POOL])
            for p in set(d20) | set(pl["hybrid"][-1]):
                needed[(qi, ids[p])] = (q["question"], recs[p]["text"])
        pools[mk], ctx[mk] = pl, (ids, nt, st)
        print(f"  {mk}: retrieval done")

    kl = list(needed)
    score = dict(zip(kl, RR.QwenReranker().score([needed[k] for k in kl])))
    for mk in models:
        ids, nt, st = ctx[mk]
        for qi, q in enumerate(qs):
            for base in ("dense", "hybrid"):
                rr = sorted(pools[mk][base][qi], key=lambda p: -score[(qi, ids[p])])
                res[q["id"]][mk][f"{base}20+rerank"] = RR.first_hit(rr, nt, st, phr[qi], gold[qi])

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = ROOT / "05_RESULTS/raw_results/independent" / f"independent_eval__{run_id}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"run_id": run_id, "chunk_size": SIZE, "queries": [
        {"id": q["id"], "scheme": q["scheme"], "first_hit_rank": res[q["id"]]} for q in qs]}, ensure_ascii=False, indent=1), encoding="utf-8")
    V = ("dense", "bm25", "hybrid", "dense20+rerank", "hybrid20+rerank")
    print(f"\nHit@5 on {len(qs)} official FAQs\n{'model':<11}" + "".join(f"{v:>17}" for v in V))
    for mk in models:
        print(f"{mk:<11}" + "".join(f"{np.mean([0 < res[q['id']][mk][v] <= 5 for q in qs]):>17.4f}" for v in V))
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
