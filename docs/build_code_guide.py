#!/usr/bin/env python3
"""Build docs/CODE_GUIDE.md: one section per source file with its header description
and one line per function or class (signature and the first line of its docstring).

The source files are only parsed, never imported or run.

    python docs/build_code_guide.py            (from the root of the repository)
"""
import ast
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
GROUPS = [
    ("src", "Library: data handling, models, training, evaluation, statistics, saliency"),
    ("scripts", "Command-line scripts: the run, the planned analyses, figures, checks"),
    ("local_run", "Launcher for a run on one Windows computer"),
    ("analysis", "Post hoc tables and the figures of the article"),
    ("tests", "Test suite"),
]


def signature(node: ast.AST) -> str:
    if isinstance(node, ast.ClassDef):
        bases = ", ".join(ast.unparse(b) for b in node.bases)
        return f"class {node.name}({bases})" if bases else f"class {node.name}"
    args = ast.unparse(node.args)
    if len(args) > 90:
        args = args[:87] + "..."
    return f"{node.name}({args})"


def first_line(doc):
    if not doc:
        return ""
    para = doc.strip().split("\n\n")[0]
    return " ".join(line.strip() for line in para.splitlines())


def describe(path: Path) -> str:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = [f"### `{path.relative_to(ROOT).as_posix()}`", ""]
    doc = ast.get_docstring(tree)
    n_lines = len(path.read_text(encoding="utf-8").splitlines())
    out += [f"{n_lines} lines.", ""]
    if doc:
        out += ["```text", doc.strip(), "```", ""]
    rows = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            rows.append((signature(node), first_line(ast.get_docstring(node))))
            if isinstance(node, ast.ClassDef):
                for sub in node.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and not sub.name.startswith("__"):
                        rows.append((f"{node.name}." + signature(sub), first_line(ast.get_docstring(sub))))
    if rows and path.parts[-2] != "tests":
        out += ["| Function or class | Purpose (first line of its docstring) |", "|---|---|"]
        out += [f"| `{s.replace('|', chr(92) + '|')}` | {d.replace('|', chr(92) + '|')} |" for s, d in rows]
        out.append("")
    elif rows:
        names = [s.split("(")[0] for s, _ in rows if s.startswith("test_")]
        out += [f"{len(names)} test functions: " + ", ".join(f"`{n}`" for n in names) + ".", ""]
    return "\n".join(out)


def main() -> None:
    parts = ["# Code guide", "",
             "Written by `docs/build_code_guide.py` from the source files. One section per file: its header",
             "description as it stands in the file, then one line per function or class. An empty purpose",
             "cell means that the function has no docstring; its name and the header of the file describe it.",
             "The order follows the folders of the repository.", ""]
    for folder, title in GROUPS:
        files = sorted((ROOT / folder).glob("*.py"))
        if not files:
            continue
        parts += [f"## {folder}/", "", title + ".", ""]
        parts += [describe(f) for f in files]
    (ROOT / "docs" / "CODE_GUIDE.md").write_text("\n".join(parts) + "\n", encoding="utf-8")
    print("written", ROOT / "docs" / "CODE_GUIDE.md")


if __name__ == "__main__":
    main()
