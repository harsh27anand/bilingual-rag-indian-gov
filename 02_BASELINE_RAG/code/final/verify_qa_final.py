"""Verify qa_final_v1.json against the FINAL corpus."""
import csv, json, re, sys, unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3] if len(Path(__file__).resolve().parents) > 3 else Path('.')
if len(sys.argv) > 1: ROOT = Path(sys.argv[1])
QA = ROOT / "01_DATASET/06_EVALUATION_DATASET/qa_final_v1.json"
MANIFEST = ROOT / "01_DATASET/05_METADATA/corpus_manifest.csv"
OUT = ROOT / "05_RESULTS/processed_results/qa_final_verification.csv"

def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    s = s.replace("​", "").replace("‌", "").replace("‍", "")
    s = s.replace(",", "")
    return re.sub(r"\s+", " ", s)

docs = {}
with open(MANIFEST, encoding="utf-8") as f:
    for r in csv.DictReader(f):
        p = ROOT / r["cleaned_path"].replace("\\", "/")
        docs[r["doc_id"] + ".txt"] = norm(p.read_text(encoding="utf-8"))
print(f"Loaded {len(docs)} documents from manifest")

data = json.loads(QA.read_text(encoding="utf-8"))
qs = data["questions"]
rows, bad = [], 0
for q in qs:
    miss = [d for d in q["gold_source_docs"] if d not in docs]
    if miss:
        print(f"FAIL {q['id']}: gold doc not in corpus: {miss}"); bad += 1; continue
    hits = {ph: sum(docs[d].count(norm(ph)) for d in q["gold_source_docs"]) for ph in q["primary_key_phrases"]}
    q["_doc_hits"] = hits
    if not any(hits.values()):
        print(f"FAIL {q['id']}: no key phrase in gold docs. phrases={q['primary_key_phrases']}"); bad += 1
print(f"Level 1 (document level): {len(qs)-bad}/{len(qs)} OK")

def chunk_text(c):
    for k in ("text", "page_content", "chunk_text", "content"):
        if k in c: return c[k]
    raise KeyError(f"no text field in chunk; keys = {list(c)}")
def stem(x):
    """Strip only a trailing .pdf/.txt. (Path.stem would wrongly cut 'PMKVY-4.0-Guidelines...' at the '.0')"""
    return re.sub(r"\.(pdf|txt)$", "", str(x).replace("\\", "/").split("/")[-1], flags=re.I)
def chunk_doc(c):
    for k in ("doc_id", "source_doc", "source", "doc"):
        if k in c and c[k]: return stem(c[k])
    raise KeyError(f"no doc field in chunk; keys = {list(c)}")

per_size = {}
for size in (128, 256, 512):
    p = ROOT / f"01_DATASET/04_CHUNKS/chunk_{size}/final_corpus_chunks_{size}.json"
    if not p.exists():
        print(f"(skip chunk level {size}: {p.name} not found)"); continue
    raw = json.loads(p.read_text(encoding="utf-8"))
    chunks = raw["chunks"] if isinstance(raw, dict) and "chunks" in raw else raw
    idx = [(chunk_doc(c), norm(chunk_text(c))) for c in chunks]
    ans, nrel = 0, {}
    for q in qs:
        gold = {stem(d) for d in q["gold_source_docs"]}
        phs = [norm(x) for x in q["primary_key_phrases"]]
        n = sum(1 for d, t in idx if d in gold and any(ph in t for ph in phs))
        nrel[q["id"]] = n
        ans += n > 0
    per_size[size] = nrel
    print(f"Level 2 (chunk level, size {size}): {ans}/{len(qs)} answerable; chunks in file = {len(idx)}")
    for q in qs:
        if nrel[q['id']] == 0: print(f"   NOT ANSWERABLE @ {size}: {q['id']}  {q['primary_key_phrases']}")

OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["id","scenario","scheme","doc_phrase_hits","rel_chunks_128","rel_chunks_256","rel_chunks_512"])
    for q in qs:
        w.writerow([q["id"], q["scenario"], q["scheme"], sum(q.get("_doc_hits", {}).values()),
                    *[per_size.get(s, {}).get(q["id"], "") for s in (128,256,512)]])
print(f"Wrote {OUT}")
sys.exit(1 if bad else 0)