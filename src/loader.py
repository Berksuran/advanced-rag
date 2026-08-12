"""
Step 1: Automatic Loader
--------------------------------
FastAPI docs (in MkDocs Material format) aren't plain markdown; they contain a few
custom syntax extensions:

1. Code include: `{* ../../docs_src/foo/bar.py *}`  -> must be replaced with the actual
   Python file's content
2. Admonition blocks: `/// tip\n...\n///`             -> must be converted to a readable blockquote
3. Terminal simulation HTML: `<div class="termy">...<font color="...">...`  -> must be
   reduced to plain text
4. Heading id syntax: `# Title { #title-id }`          -> the `{ #title-id }` part must be stripped

This script reads the raw files under data/raw, writes clean markdown to data/processed,
and produces a manifest.json (metadata for each document).
"""

import re
import json
from pathlib import Path
from html import unescape

RAW_DIR = Path(__file__).parent.parent / "data" / "raw"
PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"
DOCS_SRC_DIR = RAW_DIR / "docs_src"
CATEGORIES = ["tutorial", "advanced", "how-to", "deployment"]

CODE_INCLUDE_RE = re.compile(r"\{\*\s*(.*?)\s*\*\}")
LEGACY_INCLUDE_RE = re.compile(r"\{!\s*>?\s*(.*?)\s*!\}")  # legacy `{!path!}` / `{!> path!}` syntax
# NOTE: the title group must be [^\n]* — under DOTALL, using `.*` for the title
# would greedily swallow the body too.
ADMONITION_RE = re.compile(
    r"^///\s*(\w+)(?:\s*\|\s*([^\n]*))?\n(.*?)\n///\s*$", re.DOTALL | re.MULTILINE
)
# `//// tab | Label ... ////`: nested tab blocks (e.g. "Python 3.10+" vs "non-Annotated" variants)
TAB_RE = re.compile(
    r"^////\s*tab\s*\|\s*([^\n]*)\n(.*?)\n////\s*$", re.DOTALL | re.MULTILINE
)
HEADING_ID_RE = re.compile(r"\s*\{\s*#[\w-]+\s*\}")
HTML_TAG_RE = re.compile(r"<[^>]+>")

LANG_BY_EXT = {".py": "python", ".sh": "bash", ".yml": "yaml", ".yaml": "yaml"}


def resolve_code_includes(text: str, current_file: Path) -> str:
    """`{* ../../docs_src/x/y.py *}` -> ```python\n<file content>\n``` """

    def _replace(match: re.Match) -> str:
        # There may be highlight params like `../../docs_src/foo/bar.py hl[3]`;
        # only the first token is the actual path.
        rel_path = match.group(1).split()[0]
        # rel_path is relative to the docs folder; normalize it to docs_src
        target = (DOCS_SRC_DIR / rel_path.split("docs_src/")[-1]).resolve()
        if not target.exists():
            return f"[code example not found: {rel_path}]"
        lang = LANG_BY_EXT.get(target.suffix, "")
        code = target.read_text(encoding="utf-8", errors="ignore").strip()
        return f"```{lang}\n{code}\n```"

    text = CODE_INCLUDE_RE.sub(_replace, text)
    return LEGACY_INCLUDE_RE.sub(_replace, text)


def convert_tabs(text: str) -> str:
    """`//// tab | Label\n...\n////` -> `**[Tab: Label]**\n...` (flattened to plain text)"""

    def _replace(match: re.Match) -> str:
        label, body = match.group(1), match.group(2)
        return f"**[Tab: {label.strip()}]**\n{body.strip()}"

    return TAB_RE.sub(_replace, text)


def convert_admonitions(text: str) -> str:
    """`/// tip\n...\n///` -> `> **Tip:** ...` blockquote"""

    def _replace(match: re.Match) -> str:
        kind, title, body = match.group(1), match.group(2), match.group(3)
        label = (title or kind).strip().capitalize()
        quoted_body = "\n".join(f"> {line}" if line.strip() else ">" for line in body.strip().splitlines())
        return f"> **{label}:**\n>\n{quoted_body}"

    return ADMONITION_RE.sub(_replace, text)


def strip_html(text: str) -> str:
    """Strips leftover HTML. Note: <div class="termy"> already contains its own
    ```console fence inside, so we just remove div/span/font/u/b tags without adding a fence."""
    text = HTML_TAG_RE.sub("", text)
    return unescape(text)


def clean_markdown(raw_text: str, file_path: Path) -> str:
    text = resolve_code_includes(raw_text, file_path)
    text = convert_tabs(text)
    text = convert_admonitions(text)
    text = strip_html(text)
    text = HEADING_ID_RE.sub("", text)
    # Collapse excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip() + "\n"


def extract_title(text: str, fallback: str) -> str:
    for line in text.splitlines():
        if line.startswith("# "):
            return line.lstrip("# ").strip()
    return fallback


def load_and_process() -> list[dict]:
    manifest = []
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    for category in CATEGORIES:
        category_dir = RAW_DIR / category
        if not category_dir.exists():
            continue
        for md_file in sorted(category_dir.rglob("*.md")):
            raw_text = md_file.read_text(encoding="utf-8", errors="ignore")
            cleaned = clean_markdown(raw_text, md_file)

            rel_path = md_file.relative_to(RAW_DIR)
            out_path = PROCESSED_DIR / rel_path
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(cleaned, encoding="utf-8")

            title = extract_title(cleaned, fallback=md_file.stem.replace("-", " ").title())
            manifest.append(
                {
                    "source_path": rel_path.as_posix(),
                    "category": category,
                    "title": title,
                    "char_count": len(cleaned),
                }
            )

    with open(PROCESSED_DIR / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    return manifest


if __name__ == "__main__":
    manifest = load_and_process()
    total_chars = sum(d["char_count"] for d in manifest)
    print(f"Processed {len(manifest)} documents, {total_chars:,} total characters.")
    print(f"Output: {PROCESSED_DIR}")
    from collections import Counter

    counts = Counter(d["category"] for d in manifest)
    for cat, n in counts.items():
        print(f"  {cat}: {n} files")
        