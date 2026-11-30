"""Small stdlib download helpers (resumable, streamed to disk)."""

from __future__ import annotations

import json
import shutil
import urllib.request
from pathlib import Path

from cubebot.config import USER_AGENT


def _request(url: str, headers: dict[str, str] | None = None) -> urllib.request.Request:
    h = {"User-Agent": USER_AGENT, "Accept": "*/*"}
    if headers:
        h.update(headers)
    return urllib.request.Request(url, headers=h)


def get_json(url: str, timeout: float = 60) -> object:
    with urllib.request.urlopen(_request(url, {"Accept": "application/json"}), timeout=timeout) as r:
        return json.load(r)


def download(url: str, dest: Path, *, force: bool = False, timeout: float = 120) -> Path:
    """Stream ``url`` to ``dest``. Skips the download if ``dest`` already exists.

    Writes to ``dest.part`` first so an interrupted download never looks complete.
    """
    dest = Path(dest)
    if dest.exists() and not force:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(_request(url), timeout=timeout) as r, open(part, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    part.replace(dest)
    return dest
