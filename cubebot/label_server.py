"""Serve the labeling page and auto-save labels, so nobody has to press Export.

``python -m cubebot label-server [--port 8000] [--sync]``

- Serves ``labeling/`` like ``python -m http.server`` does.
- ``POST /api/labels`` with ``{"batch": ..., "labels": [...]}`` writes
  ``labeling/labels/<batch>.json`` (atomically), in the same shape as the page's export.
- ``--sync`` also commits changed label files to the ``labels`` branch and pushes it, at most once a
  minute, from a separate worktree (``<repo>-labels`` next to the repo). The main checkout and
  whatever branch it is on are never touched. Labels are the labeler's own notes; nothing else is pushed.

The page detects the server with ``GET /api/ping`` and falls back to browser-only storage when it
is served some other way (e.g. plain ``http.server``).
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import threading
import time
from datetime import datetime, timezone
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABELING = ROOT / "labeling"
BATCH_RE = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")
MAX_BODY = 5_000_000


def labels_dir(labeling: Path | None = None) -> Path:
    d = (labeling or LABELING) / "labels"
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_labels(payload: dict, labeling: Path | None = None) -> Path:
    batch = payload.get("batch")
    labels = payload.get("labels")
    if not isinstance(batch, str) or not BATCH_RE.match(batch) or batch.startswith("."):
        raise ValueError("bad batch name")
    if not isinstance(labels, list):
        raise ValueError("labels must be a list")
    out = {"batch": batch, "saved": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "n_items": payload.get("n_items"), "labels": labels}
    p = labels_dir(labeling) / f"{batch}.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)
    return p


class Syncer:
    """Commits labeling/labels/*.json to the ``labels`` branch from a side worktree and pushes it."""

    def __init__(self, repo: Path = ROOT, branch: str = "labels", every: float = 60.0, log=print):
        self.repo, self.branch, self.every, self.log = repo, branch, every, log
        self.wt = repo.parent / f"{repo.name}-labels"
        self.dirty = threading.Event()
        self.lock = threading.Lock()

    def git(self, *args, cwd: Path | None = None, check=True) -> subprocess.CompletedProcess:
        return subprocess.run(["git", *args], cwd=cwd or self.wt, capture_output=True, text=True, check=check)

    def ensure_worktree(self) -> None:
        if (self.wt / ".git").exists():
            return
        r = self.repo
        self.git("fetch", "origin", self.branch, cwd=r, check=False)
        has_remote = self.git("rev-parse", "--verify", "--quiet", f"origin/{self.branch}", cwd=r, check=False).returncode == 0
        has_local = self.git("rev-parse", "--verify", "--quiet", self.branch, cwd=r, check=False).returncode == 0
        if has_local:
            self.git("worktree", "add", str(self.wt), self.branch, cwd=r)
        elif has_remote:
            self.git("worktree", "add", "-b", self.branch, str(self.wt), f"origin/{self.branch}", cwd=r)
        else:  # first time: an orphan branch holding only labels
            self.git("worktree", "add", "--detach", str(self.wt), "HEAD", cwd=r)
            self.git("checkout", "--orphan", self.branch)
            self.git("rm", "-rf", "--quiet", ".", check=False)

    def sync_once(self) -> str:
        with self.lock:
            self.ensure_worktree()
            dst = self.wt / "labeling" / "labels"
            dst.mkdir(parents=True, exist_ok=True)
            for f in labels_dir().glob("*.json"):
                shutil.copy2(f, dst / f.name)
            self.git("add", "labeling/labels")
            if self.git("diff", "--cached", "--quiet", check=False).returncode == 0:
                return "unchanged"
            self.git("commit", "-q", "-m", f"labels: auto-save {datetime.now().isoformat(timespec='minutes')}")
            for i in range(4):
                if self.git("push", "-q", "-u", "origin", self.branch, check=False).returncode == 0:
                    return "pushed"
                time.sleep(2 ** (i + 1))
            return "push failed"

    def run(self) -> None:
        while True:
            self.dirty.wait()
            time.sleep(self.every)  # batch up saves
            self.dirty.clear()
            try:
                self.log(f"[labels] sync: {self.sync_once()}")
            except Exception as e:  # keep serving even if git is unhappy
                self.log(f"[labels] sync failed: {e}")


class Handler(SimpleHTTPRequestHandler):
    syncer: Syncer | None = None

    def _json(self, code: int, obj: dict) -> None:
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.split("?")[0] == "/api/ping":
            return self._json(200, {"ok": True, "sync": self.syncer is not None})
        return super().do_GET()

    def do_POST(self):
        if self.path.split("?")[0] != "/api/labels":
            return self._json(404, {"error": "not found"})
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0 or n > MAX_BODY:
            return self._json(413, {"error": "bad size"})
        try:
            p = save_labels(json.loads(self.rfile.read(n)), Path(self.directory))
        except (ValueError, json.JSONDecodeError) as e:
            return self._json(400, {"error": str(e)})
        if self.syncer:
            self.syncer.dirty.set()
        return self._json(200, {"ok": True, "file": p.name})

    def log_message(self, fmt, *args):  # quiet static-file noise, keep API lines
        if "/api/" in (args[0] if args else ""):
            super().log_message(fmt, *args)


def serve(port: int = 8000, sync: bool = False, host: str = "127.0.0.1") -> None:
    Handler.syncer = Syncer() if sync else None
    if Handler.syncer:
        threading.Thread(target=Handler.syncer.run, daemon=True).start()
    httpd = ThreadingHTTPServer((host, port), partial(Handler, directory=str(LABELING)))
    print(f"Labeling page: http://localhost:{port}/index.html  (labels auto-save to {labels_dir()}"
          + (f"; synced to the '{Handler.syncer.branch}' branch)" if sync else ")"))
    httpd.serve_forever()
