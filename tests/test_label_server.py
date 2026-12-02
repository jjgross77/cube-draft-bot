import json
import threading
import urllib.request
from functools import partial
from http.server import ThreadingHTTPServer

import pytest

from cubebot import label_server as ls


def test_save_labels_writes_file(tmp_path):
    p = ls.save_labels({"batch": "batch_003", "n_items": 30, "labels": [{"id": "x", "choice": "A"}]}, tmp_path)
    d = json.loads(p.read_text(encoding="utf-8"))
    assert p.name == "batch_003.json" and d["labels"][0]["choice"] == "A" and d["n_items"] == 30


@pytest.mark.parametrize("batch", ["../evil", "a/b", "", ".hidden", 3])
def test_save_labels_rejects_bad_batch(tmp_path, batch):
    with pytest.raises(ValueError):
        ls.save_labels({"batch": batch, "labels": []}, tmp_path)


def test_server_ping_and_post(tmp_path):
    (tmp_path / "index.html").write_text("hi")
    ls.Handler.syncer = None
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), partial(ls.Handler, directory=str(tmp_path)))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        assert json.load(urllib.request.urlopen(base + "/api/ping"))["ok"] is True
        req = urllib.request.Request(base + "/api/labels", method="POST", headers={"Content-Type": "application/json"},
                                     data=json.dumps({"batch": "b1", "labels": [{"id": "1"}]}).encode())
        assert json.load(urllib.request.urlopen(req))["ok"] is True
        saved = json.load(urllib.request.urlopen(base + "/labels/b1.json"))
        assert saved["labels"] == [{"id": "1"}]
    finally:
        httpd.shutdown()


def test_syncer_commits_to_labels_branch(tmp_path, monkeypatch):
    import subprocess

    def git(*a, cwd):
        subprocess.run(["git", *a], cwd=cwd, check=True, capture_output=True)

    remote, repo = tmp_path / "remote.git", tmp_path / "repo"
    git("init", "-q", "--bare", str(remote), cwd=tmp_path)
    git("init", "-q", str(repo), cwd=tmp_path)
    for k, v in (("user.email", "t@example.com"), ("user.name", "t")):
        git("config", k, v, cwd=repo)
    (repo / "README").write_text("x")
    git("add", ".", cwd=repo); git("commit", "-q", "-m", "init", cwd=repo)
    git("remote", "add", "origin", str(remote), cwd=repo)
    labeling = repo / "labeling"
    monkeypatch.setattr(ls, "LABELING", labeling)
    ls.save_labels({"batch": "b1", "labels": [{"id": "1"}]}, labeling)
    s = ls.Syncer(repo=repo, every=0)
    monkeypatch.setenv("GIT_AUTHOR_NAME", "t"); monkeypatch.setenv("GIT_AUTHOR_EMAIL", "t@example.com")
    monkeypatch.setenv("GIT_COMMITTER_NAME", "t"); monkeypatch.setenv("GIT_COMMITTER_EMAIL", "t@example.com")
    assert s.sync_once() == "pushed"
    assert s.sync_once() == "unchanged"
    out = subprocess.run(["git", "ls-tree", "-r", "--name-only", "labels"], cwd=remote, capture_output=True, text=True).stdout
    assert out.split() == ["labeling/labels/b1.json"]
    assert (repo / "README").exists()  # main checkout untouched
