"""Save each target cube's written guide and card list (``python -m cubebot.cube_guides``).

For every cube in ``config.CUBE_COBRA_TARGETS`` this writes
``cubebot/resources/cube_guides/<key>/``:

- ``guide.md``: the cube's Cube Cobra primer tabs (the overview text), followed by the
  text of the articles the primer links to off Cube Cobra. Linked pages on the same site
  as the primer's first link are followed one level deep, so a blog's overview post
  brings in its per-archetype posts.
- ``cards.json``: the mainboard, one entry per card: name, mana cost, cmc, type line,
  oracle text, colors, color identity, the cube owner's tags, and the oracle id.

These are inputs for writing archetype definitions from a cube's own guide instead of
training on that cube's drafts.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

from cubebot import config
from cubebot.data import cubecobra

OUT = Path(__file__).resolve().parent / "resources" / "cube_guides"
LINK = re.compile(r"\]\((https?://[^)\s]+)\)|(?<!\()(https?://[^\s)\]]+)")
MAX_PAGES = 40


class _Text(HTMLParser):
    """Article text (paragraphs, headings, list items) and links from an HTML page."""

    BLOCK = {"p", "h1", "h2", "h3", "h4", "li", "blockquote", "pre", "tr"}
    SKIP = {"script", "style", "nav", "header", "footer", "aside", "form", "noscript", "svg"}

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.links: list[str] = []
        self.title = ""
        self._skip = 0
        self._in_title = False
        self._in_article = 0
        self._saw_article = False
        self._buf: list[str] = []
        self._tag: str | None = None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag in self.SKIP:
            self._skip += 1
        if tag == "title":
            self._in_title = True
        if tag == "article" or "entry-content" in (a.get("class") or ""):
            self._in_article += 1
            self._saw_article = True
        if tag == "a" and a.get("href") and not self._skip:
            self.links.append(a["href"])
        if tag in self.BLOCK:
            self._flush()
            self._tag = tag

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip:
            self._skip -= 1
        if tag == "title":
            self._in_title = False
        if tag in self.BLOCK:
            self._flush()
        if tag == "article" and self._in_article:
            self._in_article -= 1

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self._skip:
            self._buf.append(data)

    def _flush(self):
        text = " ".join("".join(self._buf).split())
        self._buf = []
        if text:
            prefix = {"h1": "# ", "h2": "## ", "h3": "### ", "h4": "#### ", "li": "- "}.get(self._tag or "", "")
            self.parts.append((self._in_article > 0, prefix + text))
        self._tag = None

    def text(self) -> str:
        self._flush()
        keep = [t for inside, t in self.parts if inside] if self._saw_article else [t for _, t in self.parts]
        for i, t in enumerate(keep):  # blog comment form and everything after it
            if t.lstrip("# ").startswith(("Leave a Reply", "Share this:", "Like this:")):
                keep = keep[:i]
                break
        return "\n\n".join(keep)


def fetch_page(url: str) -> tuple[str, str, list[str]]:
    req = urllib.request.Request(url, headers={"User-Agent": config.USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as r:
        html = r.read().decode(r.headers.get_content_charset() or "utf-8", "replace")
    p = _Text()
    p.feed(html)
    links = [urllib.parse.urljoin(url, h).split("#")[0] for h in p.links]
    return " ".join(p.title.split()), p.text(), links


def _same_site_posts(start: str, links: list[str]) -> list[str]:
    """Links from the overview to other posts on the same site (no archives, tags, feeds, etc.)."""
    host = urllib.parse.urlparse(start).netloc
    out = []
    for u in links:
        pu = urllib.parse.urlparse(u)
        if pu.netloc != host or u.rstrip("/") == start.rstrip("/"):
            continue
        if any(s in pu.path for s in ("/tag/", "/category/", "/author/", "/feed", "/wp-", "/page/", "/comment")):
            continue
        if pu.query or not re.search(r"/\d{4}/\d{2}/", pu.path):  # dated posts only
            continue
        if u not in out:
            out.append(u)
    return out


def guide(cube: dict, log=print) -> tuple[str, dict]:
    parts = [f"# {cube.get('name')}", f"Cube Cobra id: {cube.get('shortId') or cube.get('id')}"]
    if cube.get("description"):
        parts += ["## Description", cube["description"]]
    links: list[str] = []
    for tab in cube.get("primerTabs") or []:
        parts += [f"## Cube Cobra primer: {tab.get('title') or 'Primer'}", tab.get("content") or ""]
        for a, b in LINK.findall(tab.get("content") or ""):
            u = (a or b).rstrip(".,")
            if "cubecobra.com" not in u and u not in links:
                links.append(u)
    stats = {"primer_chars": sum(len(t.get("content") or "") for t in cube.get("primerTabs") or []),
             "linked_pages": [], "failed": []}
    queue, seen = list(links), set()
    follow_from = links[0] if links else None
    while queue and len(seen) < MAX_PAGES:
        u = queue.pop(0)
        if u in seen:
            continue
        seen.add(u)
        try:
            title, text, out_links = fetch_page(u)
        except (urllib.error.URLError, TimeoutError, ValueError) as e:
            stats["failed"].append(f"{u}: {e}")
            continue
        log(f"  {u} ({len(text)} chars)")
        parts += [f"## Linked article: {title}", f"Source: {u}", text]
        stats["linked_pages"].append({"url": u, "title": title, "chars": len(text)})
        if u == follow_from:  # one level deep from the overview post
            queue += [x for x in _same_site_posts(u, out_links) if x not in seen]
        time.sleep(0.5)
    return "\n\n".join(parts) + "\n", stats


def cards(cube: dict) -> list[dict]:
    out = []
    for e in cubecobra.mainboard(cube):
        d = e.get("details") or {}
        out.append({
            "name": cubecobra.card_name(e),
            "mana_cost": d.get("parsed_cost") and "".join("{" + s.upper() + "}" for s in reversed(d["parsed_cost"])),
            "cmc": e.get("cmc", d.get("cmc")),
            "type_line": e.get("type_line") or d.get("type"),
            "oracle_text": d.get("oracle_text"),
            "colors": e.get("colors") or d.get("colors"),
            "color_identity": d.get("color_identity"),
            "tags": e.get("tags") or [],
            "oracle_id": d.get("oracle_id"),
        })
    return sorted(out, key=lambda c: c["name"] or "")


def run(keys: list[str] | None = None, log=print) -> dict:
    summary = OUT / "summary.json"
    report = json.loads(summary.read_text(encoding="utf-8")) if summary.exists() else {}
    for key, cube_id in config.CUBE_COBRA_TARGETS.items():
        if keys and key not in keys:
            continue
        log(f"{key}: fetching {cube_id}")
        cube = cubecobra.fetch_cube(cube_id, force=True)
        text, stats = guide(cube, log)
        cl = cards(cube)
        d = OUT / key
        d.mkdir(parents=True, exist_ok=True)
        (d / "guide.md").write_text(text, encoding="utf-8")
        (d / "cards.json").write_text(json.dumps({"cube": cube.get("name"), "cube_id": cube_id, "cards": cl},
                                                 indent=1, ensure_ascii=False), encoding="utf-8")
        report[key] = {"name": cube.get("name"), "cards": len(cl), "guide_chars": len(text),
                       "guide_words": len(text.split()), **stats}
        log(f"{key}: {len(cl)} cards, guide {len(text.split())} words, {len(stats['linked_pages'])} linked pages")
    summary.write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


if __name__ == "__main__":
    import sys

    run(sys.argv[1:] or None)
