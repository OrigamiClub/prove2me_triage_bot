"""Bot state lives in hidden HTML-comment markers inside bot-authored comments/issue bodies."""
import hashlib
import json
import re

MARKER = "prove2me-triage-bot"
_RE = re.compile(r"<!--\s*" + MARKER + r"\s+(\{.*?\})\s*-->", re.S)


def render(state: dict) -> str:
    return f"<!-- {MARKER} {json.dumps(state, sort_keys=True)} -->"


def parse(text: str | None) -> dict | None:
    if not text:
        return None
    m = _RE.search(text)
    if not m:
        return None
    try:
        return json.loads(m.group(1))
    except json.JSONDecodeError:
        return None


def replace(text: str, state: dict) -> str:
    if _RE.search(text):
        return _RE.sub(lambda _: render(state), text, count=1)
    return f"{text}\n\n{render(state)}"


def has_marker(text: str | None) -> bool:
    return parse(text) is not None


def body_hash(issue: dict) -> str:
    content = f"{issue.get('title', '')}\n{issue.get('body') or ''}"
    return hashlib.sha256(content.encode()).hexdigest()[:16]
