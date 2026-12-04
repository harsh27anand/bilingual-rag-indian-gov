"""build_final_corpus.py  --  Build the FINAL corpus and chunk it at 128 / 256 / 512 tokens."""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import re
import unicodedata
from bisect import bisect_right
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoTokenizer

TOKENIZER_ID = "BAAI/bge-m3"
CHUNK_CONFIGS = {128: 25, 256: 50, 512: 100}
MIN_TEXT_CHARS = 20
TESS_EXE = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")

RAW = "01_DATASET/01_RAW_PDFS"
EXT = "01_DATASET/02_EXTRACTED_TEXT"
OCR = "01_DATASET/_OCR_STAGING"
CLEAN_DIR = Path("01_DATASET/03_CLEANED_TEXT")
MANIFEST = Path("01_DATASET/05_METADATA/corpus_manifest.csv")
CHUNK_ROOT = Path("01_DATASET/04_CHUNKS")

CORPUS = [
    ("PM_KISAN", "Agriculture", "en", "txt", f"{EXT}/Agriculture/PM_KISAN/English/PM_KISAN_Revised_Operational_Guidelines_EN.txt"),
    ("PM_KISAN", "Agriculture", "en", "txt", f"{EXT}/Agriculture/PM_KISAN/English/PM_KISAN_FAQ_EN.txt"),
    ("PM_KISAN", "Agriculture", "en", "pdf", f"{RAW}/Agriculture/PM_KISAN/English/Aadhaar seeding of database of beneficiaries.pdf"),
    ("PM_KISAN", "Agriculture", "en", "pdf", f"{RAW}/Agriculture/PM_KISAN/English/Fund transfer Guideline.pdf"),
    ("PM_KISAN", "Agriculture", "en", "pdf", f"{RAW}/Agriculture/PM_KISAN/English/PM Kisan Refund Mechanism.pdf"),
    ("PM_KISAN", "Agriculture", "en", "pdf", f"{RAW}/Agriculture/PM_KISAN/English/SettingupofGrievanceMechanismbyStates.pdf"),
    ("PM_KISAN", "Agriculture", "en", "pdf", f"{RAW}/Agriculture/PM_KISAN/English/Transfer of Benefits NPCI 18 feb.pdf"),
    ("PMFBY", "Agriculture", "en", "txt", f"{EXT}/Agriculture/PMFBY/English/pmfby.txt"),
    ("PMFBY", "Agriculture", "hi", "ocr_txt", f"{OCR}/OperationalGuidelines_PMFBY_Hindi_OCR.txt"),
    ("KCC", "Agriculture", "en", "pdf", f"{RAW}/Agriculture/KCC/English/*.pdf"),
    ("KCC", "Agriculture", "hi", "ocr_txt", f"{OCR}/doc2026311820401_OCR.txt"),
    ("AB_PMJAY", "Healthcare", "en", "txt", f"{EXT}/Healthcare/AB_PMJAY/English/Operation-Manual-for-AB-PM-JAY-April-2022.txt"),
    ("PMMVY", "Healthcare", "en", "txt", f"{EXT}/Healthcare/PMMVY/English/PMMVY Scheme Implemetation Guidelines.txt"),
    ("PMMVY", "Healthcare", "hi", "ocr_txt", f"{OCR}/PMMVY GuideLine-08122017_OCR.txt"),
    ("MGNREGA", "Employment", "en", "txt", f"{EXT}/Employment/MGNREGA/English/Op_gui_4thE_eng_2013.txt"),
    ("PM_VISHWAKARMA", "Employment", "en", "txt", f"{EXT}/Employment/PM_VISHWAKARMA/English/PM Vishwakarma-Guidelines-final (2)_compressed.txt"),
    ("PMKVY", "Employment", "en", "txt", f"{EXT}/Employment/PM_VISHWAKARMA/English/PMKVY-4.0-Guidelines_final-copy.txt"),
    ("PMAY_G", "Housing_Welfare", "en", "txt", f"{EXT}/Housing_Welfare/PMAY_G/English/Guidelines-English_Book_Final.txt"),
    ("PMAY_U_2_0", "Housing_Welfare", "en", "txt", f"{EXT}/Housing_Welfare/PMAY_U_2_0/English/Operational-Guidelines-of-PMAY-U.txt"),
    ("PM_SVANIDHI", "Housing_Welfare", "en", "txt", f"{EXT}/Housing_Welfare/PM_SVANIDHI/English/bde957bc3a87fb001c05ddd09484edda.txt"),
]

PAGE_SPLIT = re.compile(r"^--- PAGE (\d+) ---[ \t]*$", re.M)
PAGE_LINE = re.compile(r"^--- PAGE \d+ ---$")


def split_pages(text: str) -> list[tuple[int, str]]:
    """Split text that contains '--- PAGE N ---' markers into [(page_number, page_text)]."""
    parts = PAGE_SPLIT.split(text)
    if len(parts) == 1:
        return [(1, parts[0])]
    pages = []
    if parts[0].strip():
        pages.append((int(parts[1]), parts[0]))
    for i in range(1, len(parts), 2):
        pages.append((int(parts[i]), parts[i + 1]))
    return pages


def read_pdf(path: Path) -> tuple[list[tuple[int, str]], bool]:
    """Extract a PDF. If it is scanned (almost no text layer), OCR it in English."""
    import pymupdf

    doc = pymupdf.open(path)
    texts = [p.get_text() for p in doc]
    n_chars = sum(len("".join(t.split())) for t in texts)
    if len(doc) and n_chars / len(doc) >= 100:
        return [(i + 1, t) for i, t in enumerate(texts)], False

    import io

    import pytesseract
    from PIL import Image

    if TESS_EXE.exists():
        pytesseract.pytesseract.tesseract_cmd = str(TESS_EXE)
    pages = []
    for i, page in enumerate(doc, start=1):
        pix = page.get_pixmap(dpi=300)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        pages.append((i, pytesseract.image_to_string(img, lang="eng")))
    return pages, True


def is_junk_line(s: str) -> bool:
    """Tiny OCR fragments: no Devanagari, no digits, fewer than 4 letters (e.g. 'Be', '>', 'oe .')."""
    s = s.strip()
    if not s or PAGE_LINE.match(s):
        return False
    if any("\u0900" <= c <= "\u097F" for c in s):
        return False
    if any(c.isdigit() for c in s):
        return False
    return sum(c.isalpha() for c in s) < 4


LEADERS = re.compile(r"(?:[.\u00b7\u2026][ \t]?){4,}|[_\-=~*]{4,}")


def text_chars(s: str) -> int:
    """Number of letters, combining marks (Hindi vowel signs) and digits in s."""
    return sum(1 for c in s if unicodedata.category(c)[0] in "LMN")


def clean_page(text: str, ocr: bool) -> tuple[str, int]:
    """Return (cleaned page text, number of OCR fixes applied)."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    text = LEADERS.sub(" ", text)
    lines = [re.sub(r"[ \t]{2,}", " ", ln).rstrip() for ln in text.split("\n")]
    if ocr:
        lines = [ln for ln in lines if not is_junk_line(ln)]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    fixes = 0
    if ocr:
        fixes = text.count("ल्र")
        text = text.replace("ल्र", "ल")
    return text, fixes


def chunk_document(clean: str, offsets: list[tuple[int, int]], splitter, tokenizer):
    """Chunk one document; return [(chunk_text, page, token_count)] and the number of unlocated chunks."""
    starts = [o[0] for o in offsets]
    out, cursor, unresolved = [], 0, 0
    for chunk in splitter.split_text(clean):
        pos = clean.find(chunk, cursor)
        if pos == -1:
            pos = clean.find(chunk)
        if pos == -1:
            page = None
            unresolved += 1
        else:
            cursor = pos
            page = offsets[max(bisect_right(starts, pos) - 1, 0)][1]
        n_tok = len(tokenizer.encode(chunk, add_special_tokens=False))
        out.append((chunk, page, n_tok))
    return out, unresolved


def load_tokenizer():
    try:
        return AutoTokenizer.from_pretrained(TOKENIZER_ID, local_files_only=True)
    except Exception as exc:
        raise RuntimeError(
            f"Could not load tokenizer '{TOKENIZER_ID}' from the local cache. "
            f"It was downloaded earlier; check that HF_HOME points to your model cache.\nOriginal error: {exc}"
        ) from exc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, choices=sorted(CHUNK_CONFIGS), default=None,
                    help="Chunk size in tokens. Default: build all of 128, 256 and 512.")
    args = ap.parse_args()
    sizes = [args.size] if args.size else sorted(CHUNK_CONFIGS)

    print("=" * 84)
    print("BUILD FINAL CORPUS")
    print("=" * 84)

    docs, seen_hashes, skipped = [], {}, []
    for scheme, sector, lang, kind, path in CORPUS:
        matches = sorted(glob.glob(path)) if "*" in path else ([path] if Path(path).exists() else [])
        if not matches:
            skipped.append((scheme, lang, f"{path}  (file not found)"))
            continue
        for m in matches:
            p = Path(m)
            used_ocr = kind == "ocr_txt"
            if kind == "pdf":
                pages, scanned = read_pdf(p)
                used_ocr = scanned
            else:
                pages = split_pages(p.read_text(encoding="utf-8", errors="ignore"))

            fixes, cleaned = 0, []
            for num, txt in pages:
                c, f = clean_page(txt, used_ocr)
                fixes += f
                if c:
                    cleaned.append((num, c))
            if not cleaned:
                skipped.append((scheme, lang, f"{m}  (no readable text found)"))
                continue

            doc_id = re.sub(r"_OCR$", "", p.stem)
            body = "\n\n".join(c for _, c in cleaned)
            digest = hashlib.md5(body.encode("utf-8")).hexdigest()
            if digest in seen_hashes:
                skipped.append((scheme, lang, f"{m}  (identical to {seen_hashes[digest]})"))
                continue
            seen_hashes[digest] = doc_id

            marked = "\n\n".join(f"--- PAGE {n} ---\n{c}" for n, c in cleaned)
            out_path = CLEAN_DIR / sector / scheme / lang / f"{doc_id}.txt"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(marked, encoding="utf-8")

            offsets, pos = [], 0
            for n, c in cleaned:
                offsets.append((pos, n))
                pos += len(c) + 2
            docs.append({
                "doc_id": doc_id, "source_doc": doc_id + ".pdf", "scheme": scheme, "sector": sector,
                "language": lang, "kind": kind + ("+ocr" if (kind == "pdf" and used_ocr) else ""),
                "pages": len(cleaned), "chars": len(body), "ocr_fixes": fixes,
                "source_path": m, "cleaned_path": str(out_path), "clean": body, "offsets": offsets,
            })

    print(f"\nDocuments included: {len(docs)}")
    if skipped:
        print("\nNOT included (check these):")
        for scheme, lang, why in skipped:
            print(f"   [{scheme} / {lang}]  {why}")

    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    cols = ["doc_id", "source_doc", "scheme", "sector", "language", "kind", "pages", "chars",
            "ocr_fixes", "source_path", "cleaned_path"]
    with open(MANIFEST, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(docs)
    print(f"Manifest written: {MANIFEST}")

    print("\nLoading BGE-M3 tokenizer (local cache only)...")
    tokenizer = load_tokenizer()

    per_doc_counts = {d["doc_id"]: {} for d in docs}
    for size in sizes:
        overlap = CHUNK_CONFIGS[size]
        splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
            tokenizer, chunk_size=size, chunk_overlap=overlap)
        print(f"\n--- chunk_{size} (overlap {overlap}) ---")
        records, unresolved_total, dropped_total, idx = [], 0, 0, 0
        for d in docs:
            chunks, unresolved = chunk_document(d["clean"], d["offsets"], splitter, tokenizer)
            unresolved_total += unresolved
            kept = [c for c in chunks if text_chars(c[0]) >= MIN_TEXT_CHARS]
            dropped_total += len(chunks) - len(kept)
            per_doc_counts[d["doc_id"]][size] = len(kept)
            for text, page, n_tok in kept:
                records.append({
                    "chunk_id": f"final_{size}_{idx:05d}", "text": text, "token_count": n_tok,
                    "source_doc": d["source_doc"], "doc_id": d["doc_id"], "source_scheme": d["scheme"],
                    "sector": d["sector"], "language": d["language"], "page": page,
                })
                idx += 1
        out_dir = CHUNK_ROOT / f"chunk_{size}"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / f"final_corpus_chunks_{size}.json"
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)

        toks = [r["token_count"] for r in records]
        by_lang = {}
        for r in records:
            by_lang[r["language"]] = by_lang.get(r["language"], 0) + 1
        print(f"Saved {len(records)} chunks -> {out_file}")
        if toks:
            print(f"Tokens per chunk: min {min(toks)}  avg {sum(toks) / len(toks):.1f}  max {max(toks)}")
        print(f"Chunks by language: {by_lang}")
        print(f"Dropped as junk (fewer than {MIN_TEXT_CHARS} letters/digits): {dropped_total}   page not located: {unresolved_total}")

    print("\n" + "=" * 84)
    print("PER-DOCUMENT SUMMARY")
    print("=" * 84)
    head = f"{'scheme':<15}{'lang':<5}{'pages':>6}{'chars':>10}"
    for s in sizes:
        head += f"{'c' + str(s):>8}"
    print(head + "  document")
    for d in docs:
        row = f"{d['scheme']:<15}{d['language']:<5}{d['pages']:>6}{d['chars']:>10,}"
        for s in sizes:
            row += f"{per_doc_counts[d['doc_id']][s]:>8}"
        print(row + "  " + d["doc_id"][:40])

    total_chars = sum(d["chars"] for d in docs)
    print("\nShare of corpus text by scheme:")
    share = {}
    for d in docs:
        share[d["scheme"]] = share.get(d["scheme"], 0) + d["chars"]
    for scheme, n in sorted(share.items(), key=lambda kv: -kv[1]):
        print(f"   {scheme:<16}{n / total_chars:>7.1%}")
    print("\nDone. Nothing existing was changed.")


if __name__ == "__main__":
    main()