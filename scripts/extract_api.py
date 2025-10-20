# scripts/extract_api.py
"""
Extract function/class/method signatures and docstrings from Python files.

Examples:
  python -m scripts.extract_api envs/core/generation.py --mode sig-docs
  python -m scripts.extract_api envs/core --names generate_level,has_path --mode sig
  python -m scripts.extract_api envs/core/mechanics.py --match '^step_' --mode all --max-body-lines 60
  python -m scripts.extract_api envs --classes --mode sig-docs --json

Modes:
  sig         -> signatures only
  docs        -> docstrings only
  sig-docs    -> signatures + docstrings
  all         -> signatures + docstrings + (first N lines of) body

Filters:
  --names a,b,c     exact names to include (functions or methods)
  --match REGEX     include names matching regex
  --functions       include free functions (default on)
  --classes         include classes and their methods
  --include-private include names starting with _
"""

from __future__ import annotations
import argparse, ast, json, os, re, textwrap
from typing import Any, Dict, List, Optional, Tuple

def _iter_py_files(path: str):
    if os.path.isdir(path):
        for root, _, files in os.walk(path):
            for f in files:
                if f.endswith(".py"):
                    yield os.path.join(root, f)
    else:
        yield path

def _get_doc(node: ast.AST) -> Optional[str]:
    raw = ast.get_docstring(node, clean=False)
    return raw

def _format_signature(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    def fmt_arg(a: ast.arg, default: Optional[ast.expr]=None, anno: Optional[ast.expr]=None):
        name = a.arg
        ann = ast.unparse(anno) if anno is not None else None
        part = name + (f": {ann}" if ann else "")
        if default is not None:
            part += f"={ast.unparse(default)}"
        return part

    args = fn.args
    parts = []

    # Positional-only (3.8+)
    if args.posonlyargs:
        for i, a in enumerate(args.posonlyargs):
            default = None
            # map defaults to end of positional list - skip for posonly for simplicity
            parts.append(fmt_arg(a))
        parts.append("/")

    # Positional-or-keyword
    total = len(args.args)
    num_defaults = len(args.defaults)
    defaults = [None] * (total - num_defaults) + list(args.defaults)
    for a, d in zip(args.args, defaults):
        parts.append(fmt_arg(a, d, a.annotation))

    # Varargs
    if args.vararg:
        part = "*" + args.vararg.arg
        if args.vararg.annotation:
            part += f": {ast.unparse(args.vararg.annotation)}"
        parts.append(part)

    # Keyword-only
    if args.kwonlyargs:
        if not args.vararg:
            parts.append("*")
        for a, d in zip(args.kwonlyargs, args.kw_defaults):
            parts.append(fmt_arg(a, d, a.annotation))

    # Kwvar (**kwargs)
    if args.kwarg:
        part = "**" + args.kwarg.arg
        if args.kwarg.annotation:
            part += f": {ast.unparse(args.kwarg.annotation)}"
        parts.append(part)

    ret = f"def {fn.name}({', '.join(parts)})"
    if fn.returns:
        ret += f" -> {ast.unparse(fn.returns)}"
    ret += ":"
    return ret

def _body_preview(fn: ast.FunctionDef | ast.AsyncFunctionDef, source: str, max_lines: int) -> str:
    if not fn.body:
        return ""
    first = fn.body[0]
    if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
        start = first.end_lineno or first.lineno
    else:
        start = fn.body[0].lineno
    end = min((fn.end_lineno or start), start + max_lines - 1)
    lines = source.splitlines()
    return "\n".join(lines[start-1:end])

def _include(name: str, names: Optional[List[str]], regex: Optional[re.Pattern], include_private: bool) -> bool:
    if not include_private and name.startswith("_"):
        return False
    ok = True
    if names is not None:
        ok = name in names
    if ok and regex is not None:
        ok = bool(regex.search(name))
    return ok

def process_file(path: str, args) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        source = f.read()
    tree = ast.parse(source, filename=path)
    out: List[Dict[str, Any]] = []
    names = args.names.split(",") if args.names else None
    regex = re.compile(args.match) if args.match else None

    def add_fn(fn: ast.FunctionDef | ast.AsyncFunctionDef, parent: Optional[str]=None):
        if not _include(fn.name, names, regex, args.include_private):
            return
        sig = _format_signature(fn)
        doc = _get_doc(fn)
        rec: Dict[str, Any] = {
            "file": path, "parent": parent, "name": fn.name, "kind": "method" if parent else "function",
            "signature": sig, "docstring": (doc or "").strip()
        }
        if args.mode == "sig":
            pass
        elif args.mode == "docs":
            rec = {"file": path, "parent": parent, "name": fn.name, "docstring": (doc or "").strip()}
        elif args.mode == "sig-docs":
            pass
        elif args.mode == "all":
            rec["body_preview"] = _body_preview(fn, source, args.max_body_lines)
        else:
            raise SystemExit(f"Unknown mode: {args.mode}")
        out.append(rec)

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and args.functions:
            add_fn(node, None)
        if isinstance(node, ast.ClassDef) and args.classes:
            cls_doc = _get_doc(node) or ""
            if _include(node.name, names, regex, args.include_private):
                out.append({"file": path, "name": node.name, "kind": "class", "docstring": cls_doc.strip()})
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    add_fn(item, parent=node.name)

    return out

def main():
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+", help="Files or directories")
    p.add_argument("--names", help="Comma-separated exact names to include")
    p.add_argument("--match", help="Regex to include names")
    p.add_argument("--mode", choices=["sig", "docs", "sig-docs", "all"], default="sig-docs")
    p.add_argument("--functions", action="store_true", default=True, help="Include free functions")
    p.add_argument("--classes", action="store_true", help="Include classes and their methods")
    p.add_argument("--include-private", action="store_true", help="Include names starting with _")
    p.add_argument("--json", action="store_true", help="Output JSON instead of text")
    p.add_argument("--max-body-lines", type=int, default=60)
    args = p.parse_args()

    results: List[Dict[str, Any]] = []
    for pth in args.paths:
        for file in _iter_py_files(pth):
            results.extend(process_file(file, args))

    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
    else:
        for r in results:
            hdr = f"{r.get('kind','function').upper()} {r['name']}"
            if r.get("parent"):
                hdr += f" (in {r['parent']})"
            print(f"\n=== {hdr} — {r['file']}")
            if "signature" in r:
                print(r["signature"])
            if "docstring" in r and r["docstring"]:
                print(textwrap.dedent(r["docstring"]).strip())
            if "body_preview" in r and r["body_preview"]:
                print("\n# body preview\n" + r["body_preview"])
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
