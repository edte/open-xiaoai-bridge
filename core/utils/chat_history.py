"""Daily persistent chat history store (JSONL by YYYY-MM-DD)."""

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from core.utils.logger import logger

HISTORY_DIR = Path("/app/history")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def clean_user_text(text: str, rule_prompt: str = "") -> str:
    """Strip appended rule_prompt suffix from user text before saving."""
    marker = "\n[语音规则]\n"
    if marker in text:
        text = text.split(marker, 1)[0]
    if rule_prompt:
        suffix = "\n" + rule_prompt
        if text.endswith(suffix):
            text = text[: -len(suffix)]
        elif text.endswith(rule_prompt):
            text = text[: -len(rule_prompt)]
    return text.strip()


def append_turn(
    session_key: str,
    user_text: str,
    assistant_text: str,
    model: str = "",
    rule_prompt: str = "",
) -> None:
    """Append one Q&A turn to today's YYYY-MM-DD.jsonl file."""
    try:
        HISTORY_DIR.mkdir(parents=True, exist_ok=True)
        now = datetime.now()
        date_str = now.strftime("%Y-%m-%d")
        record = {
            "ts": now.strftime("%Y-%m-%d %H:%M:%S"),
            "time": now.strftime("%H:%M:%S"),
            "session": session_key,
            "model": model,
            "user": clean_user_text(user_text, rule_prompt),
            "assistant": assistant_text.strip(),
        }
        file_path = HISTORY_DIR / f"{date_str}.jsonl"
        with open(file_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception as exc:
        logger.error(f"[History] Failed to save turn: {exc}")


def list_dates() -> list[str]:
    """Return available YYYY-MM-DD dates sorted newest first."""
    if not HISTORY_DIR.is_dir():
        return []
    dates = [
        p.stem
        for p in HISTORY_DIR.glob("*.jsonl")
        if _DATE_RE.match(p.stem)
    ]
    dates.sort(reverse=True)
    return dates


def read_date(date_str: str) -> list[dict[str, Any]]:
    """Read all Q&A records for a validated YYYY-MM-DD date."""
    if not _DATE_RE.match(date_str):
        return []
    file_path = HISTORY_DIR / f"{date_str}.jsonl"
    if not file_path.is_file():
        return []
    items: list[dict[str, Any]] = []
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    items.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except Exception as exc:
        logger.error(f"[History] Failed to read {file_path}: {exc}")
    return items
