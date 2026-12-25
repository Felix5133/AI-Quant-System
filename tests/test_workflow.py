from concurrent.futures import ThreadPoolExecutor

import pytest

from quant.workflow import attempt, checked, reserve


def test_atomic_family_budget(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: reserve(), range(8)))
    assert len(set(results)) == 8
    with pytest.raises(RuntimeError):
        reserve()


def test_failed_attempt_is_preserved(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError):
        with attempt(tmp_path, "search") as root:
            raise ValueError()
    assert (root / "failed.json").is_file()
    assert not (root / "complete.json").exists()
    assert reserve() != root


def test_modified_parent_refused(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with attempt(tmp_path, "portfolio") as root:
        (root / "returns.csv").write_text("original")
    checked(root, "returns.csv").write_text("modified")
    with pytest.raises(ValueError):
        checked(root, "returns.csv")
