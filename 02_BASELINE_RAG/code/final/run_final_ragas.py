#!/usr/bin/env python3
"""Experiment 6: end-to-end answer quality (RAGAS) on the FINAL corpus. Fully local:"""
from __future__ import annotations

import argparse
import asyncio
import csv
import glob
import json
import math
import os
import re
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

warnings.filterwarnings("ignore", category=DeprecationWarning)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pilot"))
from pilot_common import load_config, resolve

JUDGE_MODEL = "llama3.1:8b"
OLLAMA_URL = "http://localhost:11434"
NUM_CTX = 8192
METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
BATCH = 5
REFUSAL_PAT = re.compile(r"cannot find|can't find|not (?:mentioned|available|specified) in the (?:provided )?context|"
                         r"नहीं मिल|उपलब्ध नहीं|जानकारी नहीं", re.I)


def pick_subset(questions: list[dict]) -> list[dict]:
    keep = {f"Q{n:02d}" for n in range(4, 41, 4)} | {"HN03", "HN06", "HN09", "HN12", "HN15"}
    return [q for q in questions if q["group"] in keep]


def lang_instruction(language: str) -> str:
    if language == "hi":
        return "Answer in Hindi (Devanagari)."
    return "Answer in English."


def build_prompt(question: str, contexts: list[str], language: str) -> str:
    p = ("You are a helpful assistant answering questions about Indian government schemes. "
         "Answer the question ONLY using the provided context. Keep the answer short and factual. "
         "If the answer is not in the context, say exactly: 'I cannot find this information in the provided context.' "
         + lang_instruction(language) + "\n\nContext:\n")
    for i, c in enumerate(contexts, 1):
        p += f"[{i}] {c}\n\n"
    return p + f"Question: {question}\n\nAnswer:"


def _ollama_post(path: str, payload: dict, timeout: int = 600) -> dict:
    """Plain HTTP call to the local Ollama server (stdlib only: no ollama / langchain_ollama package needed)."""
    import urllib.request
    req = urllib.request.Request(OLLAMA_URL + path, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def generate(question: str, contexts: list[str], language: str) -> tuple[str, float]:
    if os.environ.get("RAGAS_FAKE"):
        return "I cannot find this information in the provided context." if len(question) % 2 else contexts[0][:80], 0.1
    t0 = time.time()
    r = _ollama_post("/api/generate", {"model": JUDGE_MODEL, "prompt": build_prompt(question, contexts, language),
                                       "stream": False, "options": {"temperature": 0.0, "num_ctx": NUM_CTX}})
    return (r.get("response") or "").strip(), time.time() - t0


def check_ollama() -> None:
    if os.environ.get("RAGAS_FAKE"):
        return
    import urllib.request
    try:
        with urllib.request.urlopen(OLLAMA_URL + "/api/tags", timeout=10) as r:
            names = [m["name"] for m in json.loads(r.read().decode("utf-8")).get("models", [])]
    except Exception as e:
        sys.exit(f"ERROR: cannot reach Ollama at {OLLAMA_URL}: {e}\nStart the Ollama app (system tray) and retry.")
    if JUDGE_MODEL not in names:
        sys.exit(f"ERROR: {JUDGE_MODEL} not found in Ollama. Available: {names}")


def make_embeddings():
    from ragas.embeddings import BaseRagasEmbeddings
    from ragas.run_config import RunConfig

    class LocalBGE(BaseRagasEmbeddings):
        def __init__(self):
            super().__init__()
            if os.environ.get("RAGAS_FAKE") or os.environ.get("RAGAS_FAKE_EMB"):
                import numpy as np
                class _M:
                    def encode(self, texts, **k):
                        return np.array([[(hash(t) >> i) % 7 - 3.0 for i in range(8)] for t in texts])
                self.m = _M()
            else:
                from sentence_transformers import SentenceTransformer
                self.m = SentenceTransformer("BAAI/bge-m3", device="cpu", local_files_only=True)
            self.run_config = RunConfig()

        def set_run_config(self, run_config):
            self.run_config = run_config

        def _enc(self, texts):
            return self.m.encode(texts, normalize_embeddings=True, batch_size=8).tolist()

        def embed_query(self, text):
            return self._enc([text])[0]

        def embed_documents(self, texts):
            return self._enc(texts)

        async def aembed_query(self, text):
            return await asyncio.get_event_loop().run_in_executor(None, self.embed_query, text)

        async def aembed_documents(self, texts):
            return await asyncio.get_event_loop().run_in_executor(None, self.embed_documents, texts)

    return LocalBGE()


def make_judge():
    """RAGAS judge LLM backed by the local Ollama HTTP API (no langchain_ollama needed)."""
    from dataclasses import dataclass
    from langchain_core.outputs import Generation, LLMResult
    from ragas.llms.base import BaseRagasLLM

    @dataclass
    class OllamaRagasLLM(BaseRagasLLM):
        model: str = JUDGE_MODEL

        def _call(self, prompt, n, temperature, stop):
            if os.environ.get("RAGAS_FAKE"):
                return [("{}", "stop")] * n
            outs = []
            for _ in range(n):
                opts = {"temperature": temperature if temperature is not None else 0.0,
                        "num_ctx": NUM_CTX, "num_predict": 2048}
                if stop:
                    opts["stop"] = stop
                r = _ollama_post("/api/generate", {"model": self.model, "prompt": prompt.to_string(),
                                                   "stream": False, "options": opts})
                outs.append(((r.get("response") or ""), r.get("done_reason") or "stop"))
            return outs

        @staticmethod
        def _wrap(outs):
            return LLMResult(generations=[[Generation(text=t, generation_info={"finish_reason": fr})
                                           for t, fr in outs]])

        def generate_text(self, prompt, n=1, temperature=0.01, stop=None, callbacks=None):
            return self._wrap(self._call(prompt, n, temperature, stop))

        async def agenerate_text(self, prompt, n=1, temperature=0.01, stop=None, callbacks=None):
            loop = asyncio.get_event_loop()
            outs = await loop.run_in_executor(None, self._call, prompt, n, temperature, stop)
            return self._wrap(outs)

        def is_finished(self, response):
            return all(g.generation_info.get("finish_reason") != "length"
                       for gs in response.generations for g in gs)

    return OllamaRagasLLM()


def score_batch(rows: list[dict], llm, emb) -> list[dict]:
    from ragas import EvaluationDataset, evaluate
    from ragas.dataset_schema import SingleTurnSample
    from ragas.metrics import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness
    from ragas.run_config import RunConfig

    samples = [SingleTurnSample(user_input=r["question"], response=r["answer"],
                                retrieved_contexts=r["contexts"], reference=r["reference"]) for r in rows]
    res = evaluate(EvaluationDataset(samples=samples),
                   metrics=[Faithfulness(), AnswerRelevancy(), ContextPrecision(), ContextRecall()],
                   llm=llm, embeddings=emb,
                   run_config=RunConfig(timeout=300, max_retries=3, max_workers=2),
                   raise_exceptions=False, show_progress=False)
    df = res.to_pandas()
    out = []
    for i in range(len(rows)):
        d = {}
        for m in METRICS:
            v = df[m].iloc[i] if m in df.columns else float("nan")
            d[m] = None if (v is None or (isinstance(v, float) and math.isnan(v))) else float(v)
        out.append(d)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--variant", default="dense", choices=["dense", "hybrid"])
    ap.add_argument("--size", type=int, default=256, choices=[128, 256, 512])
    ap.add_argument("--limit", type=int, default=0, help="only the first N queries of the subset (quick test)")
    ap.add_argument("--all-queries", action="store_true")
    ap.add_argument("--qa", default="01_DATASET/06_EVALUATION_DATASET/qa_final_v1.json")
    a = ap.parse_args()

    config = load_config()
    qa = json.load(open(resolve(config, a.qa), encoding="utf-8"))["questions"]
    qs = qa if a.all_queries else pick_subset(qa)

    raw_dir = resolve(config, "05_RESULTS/raw_results/final")
    cand = [f for f in sorted(glob.glob(str(raw_dir / f"final_eval__{a.model}__*.json")))
            if len(json.load(open(f, encoding="utf-8"))["queries"]) == 135]
    if not cand:
        sys.exit(f"ERROR: no full (135-query) final_eval__{a.model}__*.json in {raw_dir}")
    raw = json.load(open(cand[-1], encoding="utf-8"))
    by_id = {q["id"]: q for q in raw["queries"]}
    qs = [q for q in qs if q["id"] in by_id]
    if a.limit:
        qs = qs[:a.limit]

    chunks = json.load(open(resolve(config, f"01_DATASET/04_CHUNKS/chunk_{a.size}")
                            / f"final_corpus_chunks_{a.size}.json", encoding="utf-8"))
    text_of = {c["chunk_id"]: c["text"] for c in chunks}

    out_dir = resolve(config, "05_RESULTS/processed_results/final")
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{a.model}_{a.variant}_{a.size}" + ("_all" if a.all_queries else "")
    jl = out_dir / f"ragas_final_{tag}.jsonl"
    done = {}
    if jl.exists():
        for line in jl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["id"]] = r
    todo = [q for q in qs if q["id"] not in done]
    print(f"{a.model} / {a.variant} / {a.size}: {len(qs)} queries in subset, {len(done)} already done, {len(todo)} to do")

    if todo:
        check_ollama()
        print("Loading judge + local BGE-M3 (CPU) ...")
        llm, emb = make_judge(), make_embeddings()
        for b in range(0, len(todo), BATCH):
            batch = todo[b:b + BATCH]
            rows = []
            for q in batch:
                res = by_id[q["id"]]["results"][str(a.size)][a.variant]
                ids = res["retrieved_chunk_ids"][:5]
                ctx = [text_of[i] for i in ids]
                ans, lat = generate(q["question"], ctx, q["language"])
                rank = res["first_hit_rank"]
                rows.append(dict(id=q["id"], group=q["group"], scenario=q["scenario"], language=q["language"],
                                 question=q["question"], reference=q["answer_hint"], answer=ans, contexts=ctx,
                                 chunk_ids=ids, gen_latency_s=round(lat, 2),
                                 gold_in_top5=bool(0 < rank <= 5), refused=bool(REFUSAL_PAT.search(ans))))
            t0 = time.time()
            scores = score_batch(rows, llm, emb)
            for r, s in zip(rows, scores):
                r.update(s)
                done[r["id"]] = r
                with open(jl, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"  {len(done)}/{len(qs)} done  (judge {time.time() - t0:.0f}s for {len(batch)} queries)", flush=True)

    rows = [done[q["id"]] for q in qs if q["id"] in done]

    def mean(xs):
        xs = [x for x in xs if x is not None]
        return (round(sum(xs) / len(xs), 4), len(xs)) if xs else (None, 0)

    def agg(sel, name):
        d = {"model": a.model, "variant": a.variant, "chunk_size": a.size, "subset": name, "n": len(sel),
             "refusal_rate": round(sum(r["refused"] for r in sel) / len(sel), 4) if sel else None,
             "gold_in_top5": round(sum(r["gold_in_top5"] for r in sel) / len(sel), 4) if sel else None,
             "mean_gen_latency_s": round(sum(r["gen_latency_s"] for r in sel) / len(sel), 2) if sel else None}
        for m in METRICS:
            v, n = mean([r.get(m) for r in sel])
            d[m], d[m + "_n_valid"] = v, n
        return d

    summ = [agg(rows, "ALL")]
    for sc in ("EN→EN", "HI→EN", "HG→EN", "HI→HI"):
        sel = [r for r in rows if r["scenario"] == sc]
        if sel:
            summ.append(agg(sel, sc))
    summ.append(agg([r for r in rows if r["gold_in_top5"]], "gold_in_top5=yes"))
    summ.append(agg([r for r in rows if not r["gold_in_top5"]], "gold_in_top5=no"))
    summ = [s for s in summ if s["n"]]

    (out_dir / f"ragas_final_{tag}.json").write_text(
        json.dumps({"config": vars(a), "timestamp": datetime.now().isoformat(), "summary": summ, "per_query": rows},
                   ensure_ascii=False, indent=1), encoding="utf-8")
    cp = out_dir / "ragas_final_summary.csv"
    new = not cp.exists()
    with open(cp, "a", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=["run_ts"] + list(summ[0]))
        if new:
            w.writeheader()
        for s in summ:
            w.writerow({"run_ts": datetime.now().isoformat(timespec="seconds"), **s})

    print("\n=== RAGAS summary (mean over valid scores; n_valid in the CSV) ===")
    print(f"{'subset':<20}{'n':>4}{'faith':>8}{'ans_rel':>9}{'ctx_prec':>10}{'ctx_rec':>9}{'refusal':>9}{'gold@5':>8}")
    f = lambda v: "   -  " if v is None else f"{v:6.3f}"
    for s in summ:
        print(f"{s['subset']:<20}{s['n']:>4}{f(s['faithfulness']):>8}{f(s['answer_relevancy']):>9}"
              f"{f(s['context_precision']):>10}{f(s['context_recall']):>9}{f(s['refusal_rate']):>9}{f(s['gold_in_top5']):>8}")
    nv = {m: summ[0][m + "_n_valid"] for m in METRICS}
    print(f"\nvalid judge scores out of {summ[0]['n']}: {nv}")
    print(f"Saved: {out_dir / ('ragas_final_' + tag + '.json')}\nDONE")


if __name__ == "__main__":
    main()