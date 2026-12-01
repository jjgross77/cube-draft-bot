from cubebot import expert


def test_fetch_multiple_events_with_decks(tmp_path, monkeypatch):
    monkeypatch.setattr(expert, "out_dir", lambda name: tmp_path)
    events = [{"id": f"e{i}", "expansion": "Cube - Powered", "format": "PremierDraft", "has_picks": True,
               "deck_count": 1, "event_time": "2026-09-14", "wins": 0, "losses": 3} for i in range(2)]

    def fake_get(path):
        if path.startswith("/api/user_history"):
            return {"events": events, "next_cursor": None}
        return {"ok": path}

    monkeypatch.setattr(expert, "_get", fake_get)
    res = expert.fetch("u", log=lambda *_: None)
    assert res == {"events": 2, "cube_events": 2}
    assert sorted(p.name for p in (tmp_path / "drafts").glob("*.json")) == ["e0.json", "e1.json"]
