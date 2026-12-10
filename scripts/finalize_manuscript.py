"""
Produce the submission copy of the manuscript.

Removes the working scaffolding and applies the terminology the CLAIM 2024
Update requires, then refuses to write the file if anything unresolved remains.

What it strips
--------------
* AUTHOR NOTE boxes (blue)
* REMOVED boxes (red)
* Appendix A (fill-in guide) and Appendix B (change log)

What it renames
---------------
* "external validation" -> "external testing", per the 2024 Update, which
  discourages "validation" as ambiguous. The word is left alone where it names
  the tuning *partition* rather than the process.

What it refuses
---------------
If any placeholder marker survives, the script reports them and exits non-zero
without writing. A manuscript with a visible marker must not reach an editor.

Usage
-----
    python scripts/finalize_manuscript.py --docx Filled.docx --out Submission.docx
    python scripts/finalize_manuscript.py --docx Filled.docx --check-only
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from docx import Document

MARK = re.compile(r"\u3010([A-Za-z0-9]+)\u3011")
NOTE_PREFIXES = ("AUTHOR NOTE", "REMOVED")
APPENDIX_HEADS = ("Appendix A:", "Appendix B:")

# Applied only outside the reference list, so cited titles are never altered.
RENAMES = [
    ("External validation", "External testing"),
    ("external validation", "external testing"),
    ("externally validated", "externally tested"),
]


def _delete(paragraph) -> None:
    el = paragraph._element
    el.getparent().remove(el)


def scaffolding_report(doc) -> dict:
    notes = sum(1 for p in doc.paragraphs
                if p.text.strip().startswith(NOTE_PREFIXES))
    appendix = sum(1 for p in doc.paragraphs
                   if p.text.strip().startswith(APPENDIX_HEADS))
    marks = []
    for p in doc.paragraphs:
        marks += MARK.findall(p.text)
    for t in doc.tables:
        for row in t.rows:
            for c in row.cells:
                for p in c.paragraphs:
                    marks += MARK.findall(p.text)
    return {"note_boxes": notes, "appendix_headings": appendix,
            "placeholders": sorted(set(marks))}


def strip(doc) -> dict:
    """Remove notes and everything from the first appendix heading onward."""
    stats = {"notes_removed": 0, "appendix_paragraphs_removed": 0,
             "renames_applied": 0}

    # 1. note boxes
    for p in list(doc.paragraphs):
        if p.text.strip().startswith(NOTE_PREFIXES):
            _delete(p)
            stats["notes_removed"] += 1

    # 2. appendices: delete from the first appendix heading to the end of body
    paras = list(doc.paragraphs)
    start = next((i for i, p in enumerate(paras)
                  if p.text.strip().startswith(APPENDIX_HEADS)), None)
    if start is not None:
        for p in paras[start:]:
            _delete(p)
            stats["appendix_paragraphs_removed"] += 1
        # tables belonging to the appendices sit after the body tables;
        # remove any table that now follows the deleted heading region
        for t in list(doc.tables):
            txt = " ".join(c.text for c in t.rows[0].cells).lower()
            if "source file" in txt or "action taken" in txt:
                t._element.getparent().remove(t._element)

    # 3. terminology, skipping the reference list
    in_refs = False
    for p in doc.paragraphs:
        if p.text.strip() == "References":
            in_refs = True
        if in_refs:
            continue
        for run in p.runs:
            for old, new in RENAMES:
                if old in run.text:
                    run.text = run.text.replace(old, new)
                    stats["renames_applied"] += 1
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Produce the submission copy")
    ap.add_argument("--docx", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--allow-placeholders", action="store_true",
                    help="write the file even if markers remain (not for submission)")
    args = ap.parse_args()

    doc = Document(args.docx)
    before = scaffolding_report(doc)
    print("BEFORE")
    print(f"  note boxes        : {before['note_boxes']}")
    print(f"  appendix headings : {before['appendix_headings']}")
    print(f"  placeholders      : {len(before['placeholders'])}"
          + (f"  {before['placeholders']}" if before["placeholders"] else ""))

    if args.check_only:
        sys.exit(0 if not before["placeholders"] else 1)

    stats = strip(doc)
    after = scaffolding_report(doc)

    print("\nAFTER")
    print(f"  notes removed     : {stats['notes_removed']}")
    print(f"  appendix paras    : {stats['appendix_paragraphs_removed']}")
    print(f"  renames applied   : {stats['renames_applied']}")
    print(f"  placeholders left : {len(after['placeholders'])}")

    if after["placeholders"] and not args.allow_placeholders:
        print("\n  REFUSING TO WRITE. Unresolved placeholders remain:")
        print(f"    {', '.join(after['placeholders'])}")
        print("  Run the experiments and scripts/fill_placeholders.py first,")
        print("  or write the prose ones yourself. A visible marker in a")
        print("  submitted PDF is worse than a late submission.")
        sys.exit(1)

    out = Path(args.out) if args.out else Path(args.docx).with_name(
        Path(args.docx).stem.replace("_FILLED", "") + "_SUBMISSION.docx")
    doc.save(str(out))
    print(f"\n  written -> {out}")
    print("  Check the rendered PDF before submitting.")


if __name__ == "__main__":
    main()
