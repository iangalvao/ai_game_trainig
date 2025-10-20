#!/usr/bin/env python3
"""
Extract files from an LLM dump that may be either:
  A) Plain headers: "path/to/file.ext" (optionally " (something)") on its own line,
     followed by file content until the next header.
  B) Markdown sections: "## path/to/file.ext" followed by a fenced block:
         ```lang
         <content>
         ```

- Default behavior: warn & skip if a file does not already exist.
- Use --create-missing to create files and parent folders.
- --dry-run to preview actions.
- --pattern to customize the plain-header regex (group 1 must be the path).
"""

from __future__ import annotations
import argparse
import io
import re
from pathlib import Path
from typing import Optional, List

DEFAULT_PATTERN = r"""^([\w./\\-]+\.\w+)(?:\s*\(.*?\))?\s*$"""
MD_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*$")  # e.g., "## path/to/file.ext"

# A line starting a fenced block like ```python or ```txt or just ```
FENCE_START_RE = re.compile(r"^\s*```.*\s*$")
FENCE_END_RE   = re.compile(r"^\s*```\s*$")


# Add near top, with the other regexes
MD_HEADING_PATH_ONLY = re.compile(
    r"""^([A-Za-z0-9_./\\-]+\.\w+)\s*(?:\([^)]*\))?\s*$"""
)

def clean_md_heading_to_path(raw: str) -> str:
    """
    From a Markdown heading like:
      'envs/wrappers.py (stubs for later)'
    return just:
      'envs/wrappers.py'
    Also strips inline code backticks if present.
    """
    s = raw.strip()
    if s.startswith("`") and s.endswith("`") and len(s) >= 2:
        s = s[1:-1].strip()
    m = MD_HEADING_PATH_ONLY.match(s)
    return m.group(1) if m else s  # fall back (and let write step warn if invalid)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Write files from an LLM raw text dump (plain headers or Markdown with fenced code)."
    )
    p.add_argument("-i", "--input", required=True, help="Path to the LLM raw text file.")
    p.add_argument("-b", "--base-dir", default=".", help="Base directory for output files (default: .).")
    p.add_argument("-p", "--pattern", default=DEFAULT_PATTERN,
                   help="Regex for plain headers. Capture group 1 MUST be the filepath.")
    p.add_argument("--encoding", default="utf-8", help="Encoding for input & output files (default: utf-8).")
    behavior = p.add_mutually_exclusive_group()
    behavior.add_argument("--require-exist", action="store_true",
                          help="Only update files that already exist; skip & warn on missing (DEFAULT).")
    behavior.add_argument("--create-missing", action="store_true",
                          help="Create files that do not exist (and parent folders).")
    p.add_argument("--dry-run", action="store_true", help="Parse and report actions, but do NOT write.")
    p.add_argument("-v", "--verbose", action="count", default=0, help="Increase verbosity (-v, -vv).")
    return p.parse_args()


def log(msg: str, *, level: str = "INFO", verbose: int = 0) -> None:
    # levels: ERROR=0, WARN=1, INFO=2, DEBUG=3
    order = {"ERROR": 0, "WARN": 1, "INFO": 2, "DEBUG": 3}
    threshold = 2 if verbose == 0 else 3
    if order[level] <= threshold:
        print(f"[{level}] {msg}")



# --- Diff detection & application -------------------------------------------

def buffer_looks_like_unified_diff(buf: list[str]) -> bool:
    """Heuristic: detect unified diff hunks in a captured buffer."""
    for raw in buf:
        s = raw.lstrip()
        if not s:
            continue
        if s.startswith("@@"):
            return True
        if s.startswith("--- ") or s.startswith("+++ ") or s.startswith("diff --git"):
            return True
        # If most first non-empty lines start with +/-/space it might be a hunk fragment
        if s[0] in {"+", "-", " "}:
            # not definitive, but good enough if we see a few such lines
            return True
        break
    return False

def parse_unified_diff_blocks(diff_lines: list[str]) -> list[tuple[list[str], list[str]]]:
    """
    Parse a minimal unified-diff text into blocks of (old_lines, new_lines).
    Each block is bounded by a line beginning with '@@'.
    Inside a block:
      ' ' prefix -> same line in both old/new
      '-' prefix -> present in old, removed in new
      '+' prefix -> present in new, absent in old

    LLM robustness:
      - Lines that are purely blank *without* a prefix are ignored.
      - Trailing blank lines (exact '\\n') at the end of blocks are trimmed.
    """
    blocks: list[tuple[list[str], list[str]]] = []
    i = 0
    n = len(diff_lines)

    def _trim_trailing_blanks(lines: list[str]) -> None:
        while lines and lines[-1] == "\n":
            lines.pop()

    while i < n:
        if diff_lines[i].lstrip().startswith("@@"):
            i += 1
            old: list[str] = []
            new: list[str] = []
            while i < n and not diff_lines[i].lstrip().startswith("@@"):
                line = diff_lines[i]

                # Ignore naked blank lines (no prefix). These come from LLM formatting.
                if line.strip() == "":
                    i += 1
                    continue

                # Normal unified-diff prefixes
                if line.startswith(" "):
                    old.append(line[1:])
                    new.append(line[1:])
                elif line.startswith("-"):
                    old.append(line[1:])
                elif line.startswith("+"):
                    new.append(line[1:])
                else:
                    # Fallback: treat as context if we ever get a non-prefixed, non-blank line
                    old.append(line)
                    new.append(line)
                i += 1

            # Trim trailing pure blank lines added by formatting
            _trim_trailing_blanks(old)
            _trim_trailing_blanks(new)

            blocks.append((old, new))
        else:
            i += 1
    return blocks

def _find_sublist(hay: list[str], needle: list[str], start: int = 0) -> int:
    """Return first index where hay[start:] begins with needle, else -1."""
    # Simple sliding-window scan is fine for code-size hunks.
    max_i = len(hay) - len(needle)
    i = start
    while i <= max_i:
        print ("\n\n$$$$$$$$$$$$$$$$$$ HAY\n\n",hay[i:i + len(needle)],"\n\n$$$$$$$$$$$$$$$$$$ NEEDLE\n\n", needle)
        if hay[i:i + len(needle)] == needle:
            return i
        i += 1
    return -1


def apply_unified_diff_text(
    orig_lines: list[str],
    diff_lines: list[str],
    *,
    path: Path | None = None,
    verbose: int = 0,
) -> tuple[list[str], dict]:
    """
    Apply unified-diff hunks to a list of original file lines.
    Returns (new_lines, stats).
    """
    blocks = parse_unified_diff_blocks(diff_lines)
    stats = {"hunks": len(blocks), "applied": 0, "failed": 0}

    # Work on a copy we mutate
    out = list(orig_lines)
    cursor = 0  # moving start index to avoid re-matching earlier content

    for (old_block, new_block) in blocks:
        if not old_block and not new_block:
            # degenerate; ignore
            continue
        pos = _find_sublist(out, old_block, start=cursor)
        if pos < 0:
            # Try from beginning once (sometimes context shifts earlier)
            pos = _find_sublist(out, old_block, start=0)
        if pos < 0:
            log(f"Hunk did not match in '{path or '<buffer>'}' — skipping this hunk.", level="WARN", verbose=verbose)
            log(f"Failed Hunks:\n*************\n{old_block}\n**************\n")
            stats["failed"] += 1
            continue

        # Replace old_block with new_block
        out[pos:pos + len(old_block)] = new_block
        stats["applied"] += 1

        # Advance cursor to end of just-inserted block to maintain order
        cursor = pos + len(new_block)

    return out, stats

def write_file(
    path: Path,
    content_lines: List[str],
    *,
    create_missing: bool,
    dry_run: bool,
    encoding: str,
    verbose: int,
) -> str:
    """(Unchanged) Write raw content_lines to path."""
    exists_before = path.exists()
    if not exists_before and not create_missing:
        log(f"Skipping '{path}' — file does not exist.", level="WARN", verbose=verbose)
        return "skipped-missing"

    if dry_run:
        action = "create" if not exists_before else "update"
        log(f"[DRY-RUN] Would {action} '{path}' with {len(content_lines)} lines.", level="INFO", verbose=verbose)
        return f"dry-{action}"

    try:
        if not exists_before:
            path.parent.mkdir(parents=True, exist_ok=True)
        with io.open(path, "w", encoding=encoding, newline="") as f:
            f.writelines(content_lines)
        log(f"Wrote {len(content_lines)} lines to '{path}'", level="INFO", verbose=verbose)
        return "created" if not exists_before else "updated"
    except OSError as e:
        log(f"Failed writing '{path}': {e}", level="ERROR", verbose=verbose)
        return "error"


def write_or_patch_file(
    path: Path,
    content_lines: List[str],
    *,
    create_missing: bool,
    dry_run: bool,
    encoding: str,
    verbose: int,
) -> tuple[str, dict]:
    """
    If buffer looks like unified diff hunks, apply patch to existing file.
    Otherwise, write as-is (same semantics as write_file).

    Returns (status, meta) where meta may include:
      {"is_diff": bool, "hunks": int, "applied": int, "failed": int}
    """
    is_diff = buffer_looks_like_unified_diff(content_lines)

    if not is_diff:
        status = write_file(
            path, content_lines,
            create_missing=create_missing, dry_run=dry_run,
            encoding=encoding, verbose=verbose,
        )
        return status, {"is_diff": False}

    # DIFF path
    if not path.exists():
        if not create_missing:
            log(f"Skipping diff for '{path}' — file does not exist.", level="WARN", verbose=verbose)
            return "skipped-missing", {"is_diff": True, "hunks": 0, "applied": 0, "failed": 0}
        else:
            log(f"Cannot apply diff to new file '{path}'. Creating file with diff content verbatim.", level="WARN", verbose=verbose)
            status = write_file(
                path, content_lines,
                create_missing=True, dry_run=dry_run,
                encoding=encoding, verbose=verbose,
            )
            return status, {"is_diff": True, "hunks": 0, "applied": 0, "failed": 0}

    try:
        orig_text = path.read_text(encoding=encoding)
    except OSError as e:
        log(f"Failed reading '{path}': {e}", level="ERROR", verbose=verbose)
        return "error", {"is_diff": True, "hunks": 0, "applied": 0, "failed": 0}

    new_lines, patch_stats = apply_unified_diff_text(
        orig_text.splitlines(keepends=True),
        content_lines,
        path=path, verbose=verbose,
    )
    hunks = patch_stats.get("hunks", 0)
    applied = patch_stats.get("applied", 0)
    failed = patch_stats.get("failed", 0)

    log(
        f"Patch for '{path}': {applied}/{hunks} hunks applied, {failed} failed.",
        level=("WARN" if failed else "INFO"),
        verbose=verbose,
    )

    if dry_run:
        log(f"[DRY-RUN] Would update '{path}' after patch (lines: {len(new_lines)})", level="INFO", verbose=verbose)
        return "dry-update", {"is_diff": True, "hunks": hunks, "applied": applied, "failed": failed}

    try:
        path.write_text("".join(new_lines), encoding=encoding)
        return "updated", {"is_diff": True, "hunks": hunks, "applied": applied, "failed": failed}
    except OSError as e:
        log(f"Failed writing patched '{path}': {e}", level="ERROR", verbose=verbose)
        return "error", {"is_diff": True, "hunks": hunks, "applied": applied, "failed": failed}


def process_markdown_mode(
    lines: List[str],
    base_dir: Path,
    *,
    encoding: str,
    create_missing: bool,
    dry_run: bool,
    verbose: int,
) -> dict:
    """
    Parse Markdown style:
      ## path/to/file
      ```lang
      <content>
      ```
    Only content inside fences is written.
    """
    stats = {
        "headers": 0, "written": 0, "created": 0, "updated": 0,
        "dry_created": 0, "dry_updated": 0, "skipped_missing": 0, "errors": 0,
        # new:
        "diff_files": 0, "diff_hunks": 0, "diff_applied": 0, "diff_failed": 0,
    }


    pending_path: Optional[Path] = None
    in_fence = False
    buf: List[str] = []

    def flush_current():
        nonlocal buf, pending_path
        if pending_path is None:
            return
        status, meta = write_or_patch_file(
            base_dir / pending_path, buf,
            create_missing=create_missing, dry_run=dry_run,
            encoding=encoding, verbose=verbose,
        )
        # existing counters (written/created/updated/etc.)
        if status.startswith("dry-"):
            stats["written"] += 1
            if status == "dry-create": stats["dry_created"] += 1
            if status == "dry-update": stats["dry_updated"] += 1
        elif status == "created":
            stats["written"] += 1; stats["created"] += 1
        elif status == "updated":
            stats["written"] += 1; stats["updated"] += 1
        elif status == "skipped-missing":
            stats["skipped_missing"] += 1
        elif status == "error":
            stats["errors"] += 1

        # NEW: diff aggregation
        if meta.get("is_diff"):
            stats["diff_files"] += 1
            stats["diff_hunks"] += meta.get("hunks", 0)
            stats["diff_applied"] += meta.get("applied", 0)
            stats["diff_failed"] += meta.get("failed", 0)

        buf = []
        pending_path = None

    for idx, line in enumerate(lines, start=1):
        if not in_fence:
            # Look for "## file" style heading
            m = MD_HEADING_RE.match(line)
            if m:
                # Found a heading; capture file name
                raw_fname = m.group(1).strip()
                fname = clean_md_heading_to_path(raw_fname)
                try:
                    pending_path = Path(fname)
                    stats["headers"] += 1
                    log(f"Markdown header detected for '{fname}' (line {idx})", level="DEBUG", verbose=verbose)
                except Exception as e:
                    log(f"Invalid path at line {idx}: '{fname}' ({e})", level="WARN", verbose=verbose)
                    pending_path = None
                continue

            # If we have a pending path and see a fence start, begin capturing
            if pending_path is not None and FENCE_START_RE.match(line):
                in_fence = True
                buf = []
                # do not include the fence line
                continue

            # If we see another heading but never saw a fence for the previous header
            if pending_path is not None and MD_HEADING_RE.match(line):
                log(f"No fenced code block found after header for '{pending_path}'. Skipping.", level="WARN", verbose=verbose)
                pending_path = None
                # fall-through to treat this heading in next loop
        else:
            # Inside a fenced code block
            if FENCE_END_RE.match(line):
                # End of fenced block → flush to file
                in_fence = False
                flush_current()
            else:
                buf.append(line)

    # End of file: if we were inside a fence without closing, warn
    if in_fence and pending_path is not None:
        log(f"Unclosed fenced block for '{pending_path}'. Flushing anyway.", level="WARN", verbose=verbose)
        # still flush whatever we captured
        # simulate fence end
        in_fence = False
        flush_current()
    elif pending_path is not None:
        # Had a header but never saw a fence
        log(f"No fenced code block found for trailing header '{pending_path}'. Skipping.", level="WARN", verbose=verbose)

    return stats


def process_plain_mode(
    lines: List[str],
    base_dir: Path,
    header_re: re.Pattern,
    *,
    encoding: str,
    create_missing: bool,
    dry_run: bool,
    verbose: int,
) -> dict:
    """
    Parse original plain headers: "path/to/file.ext" (optionally with "(...)" after),
    then everything until the next header is file content.
    """
    stats = {
        "headers": 0, "written": 0, "created": 0, "updated": 0,
        "dry_created": 0, "dry_updated": 0, "skipped_missing": 0, "errors": 0,
        # new:
        "diff_files": 0, "diff_hunks": 0, "diff_applied": 0, "diff_failed": 0,
    }

    current_path: Optional[Path] = None
    buf: List[str] = []

    def flush_current():
        nonlocal buf, current_path
        if current_path is None: return
        status, meta = write_or_patch_file(
            base_dir / current_path, buf,
            create_missing=create_missing, dry_run=dry_run,
            encoding=encoding, verbose=verbose,
        )
        # existing counters...
        if status.startswith("dry-"):
            stats["written"] += 1
            if status == "dry-create": stats["dry_created"] += 1
            if status == "dry-update": stats["dry_updated"] += 1
        elif status == "created":
            stats["written"] += 1; stats["created"] += 1
        elif status == "updated":
            stats["written"] += 1; stats["updated"] += 1
        elif status == "skipped-missing":
            stats["skipped_missing"] += 1
        elif status == "error":
            stats["errors"] += 1

        # NEW: diff aggregation
        if meta.get("is_diff"):
            stats["diff_files"] += 1
            stats["diff_hunks"] += meta.get("hunks", 0)
            stats["diff_applied"] += meta.get("applied", 0)
            stats["diff_failed"] += meta.get("failed", 0)
        buf = []
        current_path = None

    saw_content_before_header = False

    for idx, line in enumerate(lines, start=1):
        m = header_re.match(line.strip("\n"))
        if m:
            # Flush previous
            flush_current()
            rel = m.group(1)
            try:
                current_path = Path(rel)
                stats["headers"] += 1
                log(f"Plain header detected for '{rel}' (line {idx})", level="DEBUG", verbose=verbose)
            except Exception as e:
                log(f"Invalid path on line {idx}: '{rel}' ({e})", level="WARN", verbose=verbose)
                current_path = None
            continue

        if current_path is None:
            if line.strip() and not saw_content_before_header:
                log(f"Content before first header at line {idx}; ignoring until a valid header appears.",
                    level="WARN", verbose=verbose)
                saw_content_before_header = True
            continue

        buf.append(line)

    # flush last
    flush_current()
    return stats


def main() -> None:
    args = parse_args()
    base_dir = Path(args.base_dir).resolve()
    raw_path = Path(args.input).resolve()

    try:
        data = raw_path.read_text(encoding=args.encoding)
    except FileNotFoundError:
        log(f"Input file not found: {raw_path}", level="ERROR", verbose=args.verbose)
        raise SystemExit(2)
    except OSError as e:
        log(f"Error reading input file '{raw_path}': {e}", level="ERROR", verbose=args.verbose)
        raise SystemExit(2)

    lines = data.splitlines(keepends=True)

    # Compile plain header regex
    try:
        header_re = re.compile(args.pattern)
    except re.error as e:
        log(f"Invalid plain-header regex: {e}", level="ERROR", verbose=args.verbose)
        raise SystemExit(2)

    # Heuristic: If we see at least one "## <something>" followed by a fence later,
    # prefer Markdown mode for the whole file; otherwise fall back to plain mode.
    md_heading_present = any(MD_HEADING_RE.match(l) for l in lines)
    fence_present = any(FENCE_START_RE.match(l) for l in lines)

    if md_heading_present and fence_present:
        log("Markdown mode detected (headings + fenced code).", level="INFO", verbose=args.verbose)
        stats = process_markdown_mode(
            lines, base_dir,
            encoding=args.encoding,
            create_missing=bool(args.create_missing),
            dry_run=args.dry_run,
            verbose=args.verbose,
        )
    else:
        log("Plain-header mode detected.", level="INFO", verbose=args.verbose)
        stats = process_plain_mode(
            lines, base_dir, header_re,
            encoding=args.encoding,
            create_missing=bool(args.create_missing),
            dry_run=args.dry_run,
            verbose=args.verbose,
        )
    # Show diff summary if any diffs were seen
    if stats.get("diff_hunks", 0) > 0 or stats.get("diff_files", 0) > 0:
        print("\n--- Diff summary ---")
        print(f"{'diff_files':16}: {stats.get('diff_files', 0)}")
        print(f"{'diff_hunks':16}: {stats.get('diff_hunks', 0)}")
        print(f"{'diff_applied':16}: {stats.get('diff_applied', 0)}")
        print(f"{'diff_failed':16}: {stats.get('diff_failed', 0)}")

    if stats["errors"] > 0:
        raise SystemExit(2)
    elif stats["skipped_missing"] > 0 and not args.create_missing:
        raise SystemExit(1)
    else:
        raise SystemExit(0)


if __name__ == "__main__":
    main()
