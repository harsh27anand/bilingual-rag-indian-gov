#!/usr/bin/env python3
"""Extended corpus: the 256-token corpus plus two additional Hindi guideline documents."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")

ROOT =Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "02_BASELINE_RAG" / "code" / "pilot"))
import run_final_eval as E
import run_final_rerank as RR
import build_final_corpus as B

SIZE, OVERLAP, N_POOL = 256, 50, 20
OCR_DIR = ROOT / "01_DATASET" / "_OCR_STAGING"
NEW_DOCS = [
    ("KCC", "Agriculture", "FSD7722052012_OCR.txt"),
    ("PM_VISHWAKARMA", "Employment", "Hindi_Scheme_Guideline_OCR.txt"),
]


def new_chunks() -> list[dict]:
    """Clean + chunk the new documents exactly as build_final_corpus.py does."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    tok = B.load_tokenizer()
    splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(tok, chunk_size=SIZE, chunk_overlap=OVERLAP)
    out = []
    for scheme, sector, fname in NEW_DOCS:
        p = OCR_DIR / fname
        if not p.exists():
            sys.exit(f"missing OCR text: {p}  (run pilot/ocr_hindi_pdfs.py first)")
        cleaned = []
        for num, txt in B.split_pages(p.read_text(encoding="utf-8")):
            c, _ = B.clean_page(txt, True)
            if c:
                cleaned.append((num, c))
        body, offsets, pos = "\n\n".join(c for _, c in cleaned), [], 0
        for n, c in cleaned:
            offsets.append((pos, n))
            pos += len(c) + 2
        doc_id = fname.removesuffix("_OCR.txt")
        chunks, _ = B.chunk_document(body, offsets, splitter, tok)
        kept = [c for c in chunks if B.text_chars(c[0]) >= B.MIN_TEXT_CHARS]
        for text, page, n_tok in kept:
            out.append({"chunk_id": f"ext_{SIZE}_{len(out):05d}", "text": text, "token_count": n_tok,
                        "source_doc": doc_id + ".pdf", "doc_id": doc_id, "source_scheme": scheme,
                        "sector": sector, "language": "hi", "page": page})
        print(f"  {doc_id}: {len(cleaned)} pages, {len(body):,} chars, {len(kept)} chunks")
    return out


def frozen_dense(mk: str) -> dict | None:
    """Dense ranks @256 from the frozen final_eval run (the 044046 test run excluded)."""
    for f in sorted((ROOT / "05_RESULTS/raw_results/final").glob(f"final_eval__{mk}__*.json")):
        if "044046" in f.name:
            continue
        d = json.loads(f.read_text(encoding="utf-8"))
        if len(d["queries"]) == 135:
            return {q["id"]: q["results"][str(SIZE)]["dense"]["first_hit_rank"] for q in d["queries"]}
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    from pilot_common import (format_document_text, format_query_text, get_model_config, implemented_model_keys,
                              load_config, load_embedding_model, resolve)
    import faiss
    import torch
    from rank_bm25 import BM25Okapi

    config = load_config()
    keys = implemented_model_keys(config)
    models = args.models or ([k for k in keys if k != "qwen3_8b"] + ["qwen3_8b"])
    questions = json.loads((ROOT / "01_DATASET/06_EVALUATION_DATASET/qa_final_v1.json").read_text(encoding="utf-8"))["questions"]
    if args.limit:
        questions = questions[: args.limit]

    orig = E.load_chunks(config, resolve, SIZE)
    print(f"Original corpus: {len(orig)} chunks")
    new = new_chunks()
    ext_dir = ROOT / "01_DATASET/04_CHUNKS/extended"
    ext_dir.mkdir(parents=True, exist_ok=True)
    (ext_dir / f"extended_corpus_chunks_{SIZE}.json").write_text(
        json.dumps(orig + new, ensure_ascii=False, indent=1), encoding="utf-8")
    n_hi = sum(r["language"] == "hi" for r in orig + new)
    print(f"Extended corpus: {len(orig) + len(new)} chunks ({len(new)} new); Hindi share "
          f"{sum(r['language'] == 'hi' for r in orig) / len(orig):.3f} -> {n_hi / (len(orig) + len(new)):.3f}")

    gold = [{E.stem(d) for d in q["gold_source_docs"]} for q in questions]
    phr = [[E.norm_hit(p) for p in q["primary_key_phrases"]] for q in questions]
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    res = {mk: {q["id"]: {} for q in questions} for mk in models}
    meta, pools, needed, ctx, pools0, ctx0 = {}, {}, {}, {}, {}, {}

    for mk in models:
        cfg = get_model_config(config, mk)
        print(f"\n=== {mk} ({cfg['hf_id']}, {cfg['device']})")
        index0, ids0, recs0 = E.load_store(config, resolve, mk, SIZE, orig)
        V0 = index0.reconstruct_n(0, index0.ntotal)
        model = load_embedding_model(mk, cfg)
        texts, kw = [], {}
        for r in new:
            t, kw = format_document_text(cfg, r["text"])
            texts.append(t)
        t0 = time.time()
        V1 = model.encode(texts, batch_size=cfg["batch_size"], normalize_embeddings=True,
                          convert_to_numpy=True, show_progress_bar=False, **kw).astype("float32")
        V1 /= np.linalg.norm(V1, axis=1, keepdims=True)
        embed_s = time.time() - t0
        qv = []
        for q in questions:
            t, qkw = format_query_text(cfg, q["question"])
            v = model.encode([t], normalize_embeddings=True, convert_to_numpy=True, **qkw).astype("float32")
            qv.append(v[0] / np.linalg.norm(v[0]))
        Q = np.stack(qv).astype("float32")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"  embedded {len(new)} new chunks in {embed_s:.0f}s")

        nt0 = [E.norm_hit(r["text"]) for r in recs0]
        st0 = [E.stem(r.get("doc_id") or r["source_doc"]) for r in recs0]
        bm0 = E.load_bm25(config, resolve, SIZE, ids0, recs0)
        _, D0 = index0.search(Q, N_POOL)
        frozen = frozen_dense(mk)
        for qi, q in enumerate(questions):
            d20 = [int(i) for i in D0[qi] if i != -1]
            sc = bm0.get_scores(E.tokenize(q["question"]))
            o = np.argsort(-sc, kind="stable")
            b20 = [int(i) for i in o[:N_POOL] if sc[i] > 0]
            r = E.first_hit_rank(d20[:E.TOPN], recs0, nt0, st0, phr[qi], gold[qi])
            if frozen and r != frozen[q["id"]]:
                sys.exit(f"SANITY: {mk} {q['id']} original-corpus dense rank {r} != frozen {frozen[q['id']]}")
            res[mk][q["id"]]["orig_dense"] = {"first_hit_rank": r}
            pools0.setdefault(mk, {"dense": [], "hybrid": []})
            pools0[mk]["dense"].append(d20)
            pools0[mk]["hybrid"].append(E.rrf(d20, b20)[:N_POOL])
            for p in set(d20) | set(pools0[mk]["hybrid"][-1]):
                needed[(qi, ids0[p])] = (q["question"], recs0[p]["text"])
        ctx0[mk] = (ids0, nt0, st0)

        ids = ids0 + [r["chunk_id"] for r in new]
        recs = recs0 + new
        index = faiss.IndexFlatIP(V0.shape[1])
        index.add(np.vstack([V0, V1]).astype("float32"))
        sd = ROOT / "03_VECTOR_STORES/extended" / mk / f"chunk_{SIZE}"
        sd.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(sd / "extended_corpus_chunks.faiss"))
        (sd / "extended_corpus_chunks_id_map.json").write_text(json.dumps(ids), encoding="utf-8")

        norm_texts = [E.norm_hit(r["text"]) for r in recs]
        stems = [E.stem(r.get("doc_id") or r["source_doc"]) for r in recs]
        bm = BM25Okapi([E.tokenize(r["text"]) for r in recs])
        _, D = index.search(Q, N_POOL)
        dl, hl = [], []
        for qi, q in enumerate(questions):
            dense20 = [int(i) for i in D[qi] if i != -1]
            sc = bm.get_scores(E.tokenize(q["question"]))
            order = np.argsort(-sc, kind="stable")
            bm20 = [int(i) for i in order[:N_POOL] if sc[i] > 0]
            dense, bm25 = dense20[:E.TOPN], bm20[:E.TOPN]
            hybrid = E.rrf(dense, bm25)[:E.TOPN]
            for name, lst in (("dense", dense), ("bm25", bm25), ("hybrid", hybrid)):
                res[mk][q["id"]][name] = {
                    "first_hit_rank": E.first_hit_rank(lst, recs, norm_texts, stems, phr[qi], gold[qi]),
                    "retrieved_chunk_ids": [ids[p] for p in lst]}
            hyb20 = E.rrf(dense20, bm20)[:N_POOL]
            dl.append(dense20); hl.append(hyb20)
            for p in set(dense20) | set(hyb20):
                needed[(qi, ids[p])] = (q["question"], recs[p]["text"])
        pools[mk] = {"dense": dl, "hybrid": hl}
        ctx[mk] = (ids, norm_texts, stems)
        meta[mk] = {"new_chunk_embed_s": round(embed_s, 1)}

    keys_list = list(needed)
    print(f"\nReranking: {len(keys_list)} unique pairs ...")
    t0 = time.time()
    score_of = dict(zip(keys_list, RR.QwenReranker().score([needed[k] for k in keys_list])))
    print(f"  done in {time.time() - t0:.0f}s")
    for mk in models:
        ids, norm_texts, stems = ctx0[mk]
        for qi, q in enumerate(questions):
            for base in ("dense", "hybrid"):
                cand = pools0[mk][base][qi]
                rr = sorted(cand, key=lambda p: -score_of[(qi, ids[p])])
                res[mk][q["id"]][f"orig_{base}20+rerank"] = {
                    "first_hit_rank": RR.first_hit(rr, norm_texts, stems, phr[qi], gold[qi])}
        ids, norm_texts, stems = ctx[mk]
        for qi, q in enumerate(questions):
            for base in ("dense", "hybrid"):
                cand = pools[mk][base][qi]
                rr = sorted(cand, key=lambda p: -score_of[(qi, ids[p])])
                res[mk][q["id"]][f"{base}20+rerank"] = {
                    "first_hit_rank": RR.first_hit(rr, norm_texts, stems, phr[qi], gold[qi]),
                    "in_pool": int(bool(RR.first_hit(cand, norm_texts, stems, phr[qi], gold[qi], depth=N_POOL))),
                    "retrieved_chunk_ids": [ids[p] for p in rr[:E.TOPN]]}

    out_dir = ROOT / "05_RESULTS/raw_results/extended"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"extended_eval__{run_id}.json"
    out.write_text(json.dumps({
        "run_id": run_id, "chunk_size": SIZE, "n_orig_chunks": len(orig), "n_new_chunks": len(new),
        "new_docs": [d[2].removesuffix("_OCR.txt") for d in NEW_DOCS], "meta": meta,
        "queries": [{"id": q["id"], "group": q["group"], "scenario": q["scenario"],
                     "results": {mk: res[mk][q["id"]] for mk in models}} for q in questions]},
        ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"\n{'model':<11}" + "".join(f"{v:>22}" for v in ("orig_dense", "dense", "bm25", "hybrid", "orig_hybrid20+rerank", "hybrid20+rerank")))
    for mk in models:
        cells = []
        for v in ("orig_dense", "dense", "bm25", "hybrid", "orig_hybrid20+rerank", "hybrid20+rerank"):
            h = [0 < res[mk][q["id"]][v]["first_hit_rank"] <= 5 for q in questions]
            he = [x for x, q in zip(h, questions) if q["scenario"] == "HI→EN"]
            cells.append(f"{np.mean(h):.3f} / {np.mean(he) if he else float('nan'):.3f}")
        print(f"{mk:<11}" + "".join(f"{c:>22}" for c in cells))
    print("(Hit@5 over all queries / HI→EN only)")
    print(f"\nSaved: {out}\nDONE run_id = {run_id}")


if __name__ == "__main__":
    main()
