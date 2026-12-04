import io
import sys
import time
from pathlib import Path

import pymupdf
import pytesseract
from PIL import Image

TESS_EXE = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
if TESS_EXE.exists():
    pytesseract.pytesseract.tesseract_cmd = str(TESS_EXE)

RAW_ROOT = Path("01_DATASET/01_RAW_PDFS")
OUT_DIR = Path("01_DATASET/_OCR_STAGING")
OUT_DIR.mkdir(parents=True, exist_ok=True)

COMMON = {"है", "हैं", "के", "की", "का", "में", "से", "को", "पर", "और", "एवं", "तथा",
          "लिए", "यह", "इस", "वह", "द्वारा", "किया", "जाएगा", "जाए", "होगा", "होगी",
          "करने", "अंतर्गत", "कि", "भी", "एक", "या", "नहीं", "गया", "गई", "सभी"}

wanted = sys.argv[1:]

pdfs = [p for p in RAW_ROOT.rglob("*.pdf")
        if {"hindi", "bilingual_other"} & {part.lower() for part in p.parts}]
if wanted:
    pdfs = [p for p in pdfs if any(w.lower() in p.name.lower() for w in wanted)]
if not pdfs:
    print("No matching PDFs found.")

for pdf in sorted(pdfs):
    out_path = OUT_DIR / (pdf.stem + "_OCR.txt")
    if out_path.exists():
        print(f"SKIP (already done): {pdf.name}")
        continue

    doc = pymupdf.open(pdf)
    print(f"\nOCR: {pdf.name}  ({len(doc)} pages)")
    parts = []
    t0 = time.time()
    for i, page in enumerate(doc, start=1):
        pix = page.get_pixmap(dpi=300)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        text = pytesseract.image_to_string(img, lang="eng+hin")
        parts.append(f"\n--- PAGE {i} ---\n{text}")
        if i % 5 == 0 or i == len(doc):
            print(f"  page {i}/{len(doc)}  ({time.time() - t0:.0f}s)")

    full = "".join(parts)
    out_path.write_text(full, encoding="utf-8")

    tokens = full.split()
    share = sum(t.strip('.,;:()।"\'-|') in COMMON for t in tokens) / max(len(tokens), 1)
    mid = parts[len(parts) // 2] if parts else ""
    print(f"  saved: {out_path}")
    print(f"  characters={len(full)}  common_word_share={share:.2f}  (the garbled PMFBY text scored 0.07)")
    print("  middle-page sample:", " ".join(mid.split())[:300])