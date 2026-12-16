"""Push a Markdown file to Notion as a child page using the Notion API.

Requires environment variables:
    NOTION_API_KEY (or NOTION_TOKEN)
    NOTION_PARENT_PAGE_ID

Example:
    uv run python scripts/push_markdown_to_notion.py docs/RESEARCHIQ_MASTER_GUIDE.md

Use --dry-run to inspect the generated Notion blocks without calling the API.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

NOTION_API_URL = "https://api.notion.com/v1"
NOTION_VERSION = "2022-06-28"
MAX_BLOCKS_PER_REQUEST = 100

ALLOWED_CODE_LANGUAGES = {
    "bash": "bash",
    "shell": "shell",
    "python": "python",
    "json": "json",
    "yaml": "yaml",
    "yml": "yaml",
    "sql": "sql",
    "csv": "csv",
    "markdown": "markdown",
    "md": "markdown",
    "mermaid": "mermaid",
    "javascript": "javascript",
    "typescript": "typescript",
    "html": "html",
    "css": "css",
    "text": "plain text",
    "": "plain text",
}

_INLINE_PATTERN = re.compile(
    r"(\*\*.+?\*\*|`[^`]+`|\[[^\]]+\]\([^)]+\))"
)


def _annotation(**overrides: bool) -> dict[str, bool]:
    annotations = {
        "bold": False,
        "italic": False,
        "strikethrough": False,
        "underline": False,
        "code": False,
    }
    annotations.update(overrides)
    return annotations


def _text_object(
    content: str,
    *,
    bold: bool = False,
    code: bool = False,
    link: str | None = None,
) -> dict[str, Any]:
    text: dict[str, Any] = {"content": content}
    if link:
        text["link"] = {"url": link}
    return {
        "type": "text",
        "text": text,
        "annotations": _annotation(bold=bold, code=code),
    }


def _split_long_text(content: str, size: int = 2000) -> list[str]:
    if len(content) <= size:
        return [content]
    return [content[i : i + size] for i in range(0, len(content), size)]


def rich_text(text: str) -> list[dict[str, Any]]:
    """Convert simple inline Markdown to Notion rich_text objects."""
    objects: list[dict[str, Any]] = []
    position = 0
    for match in _INLINE_PATTERN.finditer(text):
        if match.start() > position:
            for chunk in _split_long_text(text[position : match.start()]):
                objects.append(_text_object(chunk))
        token = match.group(0)
        if token.startswith("**") and token.endswith("**"):
            value = token[2:-2]
            for chunk in _split_long_text(value):
                objects.append(_text_object(chunk, bold=True))
        elif token.startswith("`") and token.endswith("`"):
            value = token[1:-1]
            for chunk in _split_long_text(value):
                objects.append(_text_object(chunk, code=True))
        else:
            link_match = re.match(r"\[([^\]]+)\]\(([^)]+)\)", token)
            if link_match:
                label, url = link_match.group(1), link_match.group(2)
                for chunk in _split_long_text(label):
                    objects.append(_text_object(chunk, link=url))
            else:
                for chunk in _split_long_text(token):
                    objects.append(_text_object(chunk))
        position = match.end()
    if position < len(text):
        for chunk in _split_long_text(text[position:]):
            objects.append(_text_object(chunk))
    if not objects:
        objects.append(_text_object(""))
    return objects


def _block(block_type: str, content: dict[str, Any]) -> dict[str, Any]:
    return {"object": "block", "type": block_type, block_type: content}


def _paragraph(text: str) -> dict[str, Any]:
    return _block("paragraph", {"rich_text": rich_text(text)})


def _heading(level: int, text: str) -> dict[str, Any]:
    key = f"heading_{min(level, 3)}"
    return _block(key, {"rich_text": rich_text(text)})


def _list_item(ordered: bool, text: str) -> dict[str, Any]:
    key = "numbered_list_item" if ordered else "bulleted_list_item"
    return _block(key, {"rich_text": rich_text(text)})


def _quote(text: str) -> dict[str, Any]:
    return _block("quote", {"rich_text": rich_text(text)})


def _code_block(code: str, language: str) -> dict[str, Any]:
    key = language.strip().lower()
    notion_language = ALLOWED_CODE_LANGUAGES.get(key, "plain text")
    return _block(
        "code",
        {
            "rich_text": rich_text(code.rstrip("\n")),
            "language": notion_language,
        },
    )


def _divider() -> dict[str, Any]:
    return _block("divider", {})


def _is_table_separator(line: str) -> bool:
    stripped = line.strip()
    if not stripped.startswith("|"):
        return False
    cells = [cell.strip() for cell in stripped.strip("|").split("|")]
    return bool(cells) and all(
        re.fullmatch(r":?-{3,}:?", cell) for cell in cells
    )


def _parse_table_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def _table_block(rows: list[list[str]]) -> dict[str, Any]:
    width = max(len(row) for row in rows)
    normalized_rows = [
        row + [""] * (width - len(row)) for row in rows
    ]
    table_rows = []
    for row in normalized_rows:
        table_rows.append(
            {
                "object": "block",
                "type": "table_row",
                "table_row": {
                    "cells": [
                        rich_text(cell) if cell else []
                        for cell in row
                    ]
                },
            }
        )
    return _block(
        "table",
        {
            "table_width": width,
            "has_column_header": True,
            "has_row_header": False,
            "children": table_rows,
        },
    )


def markdown_to_blocks(markdown: str) -> tuple[str, list[dict[str, Any]]]:
    """Return (title, blocks) parsed from a Markdown document."""
    lines = markdown.splitlines()
    title = "Untitled"
    for line in lines:
        if line.startswith("# "):
            title = line[2:].strip()
            break

    blocks: list[dict[str, Any]] = []
    paragraph_lines: list[str] = []
    quote_lines: list[str] = []
    index = 0

    def flush_paragraph() -> None:
        nonlocal paragraph_lines
        if paragraph_lines:
            blocks.append(_paragraph("\n".join(paragraph_lines).strip()))
            paragraph_lines = []

    def flush_quote() -> None:
        nonlocal quote_lines
        if quote_lines:
            blocks.append(_quote("\n".join(quote_lines).strip()))
            quote_lines = []

    while index < len(lines):
        line = lines[index]
        stripped = line.strip()

        if stripped.startswith("```"):
            flush_paragraph()
            flush_quote()
            language = stripped[3:].strip()
            index += 1
            code_lines = []
            while index < len(lines) and not lines[index].strip().startswith("```"):
                code_lines.append(lines[index])
                index += 1
            index += 1  # skip closing fence
            blocks.append(_code_block("\n".join(code_lines), language))
            continue

        if not stripped:
            flush_paragraph()
            flush_quote()
            index += 1
            continue

        if stripped == "---" or stripped == "***":
            flush_paragraph()
            flush_quote()
            blocks.append(_divider())
            index += 1
            continue

        if stripped.startswith("#"):
            flush_paragraph()
            flush_quote()
            heading_match = re.match(r"^(#{1,6})\s+(.*)$", stripped)
            if heading_match:
                level = len(heading_match.group(1))
                heading_text = heading_match.group(2).strip()
                if level == 1 and heading_text == title and not blocks:
                    index += 1
                    continue
                blocks.append(_heading(level, heading_text))
                index += 1
                continue

        if stripped.startswith(">"):
            flush_paragraph()
            quote_lines.append(stripped.lstrip(">").strip())
            index += 1
            continue

        if stripped.startswith("|") and index + 1 < len(lines) and _is_table_separator(lines[index + 1]):
            flush_paragraph()
            flush_quote()
            rows = [_parse_table_row(lines[index])]
            index += 2
            while index < len(lines) and lines[index].strip().startswith("|"):
                rows.append(_parse_table_row(lines[index]))
                index += 1
            blocks.append(_table_block(rows))
            continue

        if re.match(r"^[-*]\s+", stripped):
            flush_paragraph()
            flush_quote()
            item_text = re.sub(r"^[-*]\s+", "", stripped)
            item_text = re.sub(r"^\[ \]\s*", "☐ ", item_text)
            item_text = re.sub(r"^\[x\]\s*", "☑ ", item_text, flags=re.IGNORECASE)
            blocks.append(_list_item(False, item_text))
            index += 1
            continue

        if re.match(r"^\d+\.\s+", stripped):
            flush_paragraph()
            flush_quote()
            item_text = re.sub(r"^\d+\.\s+", "", stripped)
            blocks.append(_list_item(True, item_text))
            index += 1
            continue

        flush_quote()
        paragraph_lines.append(line.rstrip())
        index += 1

    flush_paragraph()
    flush_quote()
    return title, blocks


def _notion_request(
    method: str,
    path: str,
    token: str,
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    url = f"{NOTION_API_URL}{path}"
    data = None
    headers = {
        "Authorization": f"Bearer {token}",
        "Notion-Version": NOTION_VERSION,
        "Content-Type": "application/json",
    }
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url, data=data, headers=headers, method=method
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"Notion API error {error.code}: {body}"
        ) from error


def push_markdown_to_notion(
    markdown_path: Path,
    parent_page_id: str,
    token: str,
    title: str | None = None,
) -> str:
    markdown = markdown_path.read_text(encoding="utf-8")
    parsed_title, blocks = markdown_to_blocks(markdown)
    page_title = title or parsed_title
    first_batch = blocks[:MAX_BLOCKS_PER_REQUEST]
    page = _notion_request(
        "POST",
        "/pages",
        token,
        {
            "parent": {"page_id": parent_page_id},
            "properties": {
                "title": {
                    "title": [
                        {
                            "type": "text",
                            "text": {"content": page_title[:2000]},
                        }
                    ]
                }
            },
            "children": first_batch,
        },
    )
    page_id = page["id"]
    for start in range(
        MAX_BLOCKS_PER_REQUEST,
        len(blocks),
        MAX_BLOCKS_PER_REQUEST,
    ):
        batch = blocks[start : start + MAX_BLOCKS_PER_REQUEST]
        _notion_request(
            "PATCH",
            f"/blocks/{page_id}/children",
            token,
            {"children": batch},
        )
    return page_id


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description="Push a Markdown file to Notion as a child page."
    )
    parser.add_argument("markdown_path", type=Path)
    parser.add_argument(
        "--title",
        default=None,
        help="Page title (default: first H1 in the Markdown file)",
    )
    parser.add_argument(
        "--parent-page-id",
        default=os.getenv("NOTION_PARENT_PAGE_ID"),
        help="Notion parent page ID (or NOTION_PARENT_PAGE_ID env var)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Parse Markdown and print block summary without calling Notion",
    )
    args = parser.parse_args(argv)

    if not args.markdown_path.exists():
        print(f"Markdown file not found: {args.markdown_path}", file=sys.stderr)
        return 1

    markdown = args.markdown_path.read_text(encoding="utf-8")
    parsed_title, blocks = markdown_to_blocks(markdown)

    if args.dry_run:
        summary: dict[str, Any] = {
            "title": args.title or parsed_title,
            "block_count": len(blocks),
            "block_types": {},
            "first_block_preview": blocks[:3],
        }
        for block in blocks:
            block_type = block["type"]
            summary["block_types"][block_type] = (
                summary["block_types"].get(block_type, 0) + 1
            )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    token = os.getenv("NOTION_API_KEY") or os.getenv("NOTION_TOKEN")
    if not token:
        print(
            "Missing NOTION_API_KEY (or NOTION_TOKEN) environment variable.",
            file=sys.stderr,
        )
        return 1
    if not args.parent_page_id:
        print(
            "Missing parent page ID (--parent-page-id or NOTION_PARENT_PAGE_ID).",
            file=sys.stderr,
        )
        return 1

    page_id = push_markdown_to_notion(
        args.markdown_path,
        args.parent_page_id,
        token,
        title=args.title,
    )
    print(f"Created Notion page: {page_id}")
    print(f"URL: https://www.notion.so/{page_id.replace('-', '')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
