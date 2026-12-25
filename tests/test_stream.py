"""Synthetic public stream payloads. No network in the test suite."""
import json

import pytest

from quant import stream


def packet(symbol="BTCUSDT", start=stream.HOUR, closed=True):
    end = start+stream.HOUR-1
    k = dict(t=start, T=end, s=symbol, i="1h", x=closed, o="2", h="3", l="1", c="2", v="4")
    return dict(stream=stream.STREAMS[symbol], data=dict(e="kline", E=end+1, s=symbol, k=k))


def test_closed_only_and_missing_candle_rejected():
    last = {}
    now = 2*stream.HOUR
    assert stream.ingest(packet(closed=False),now,last) == ("forming",None)
    assert not last
    assert stream.ingest(packet(),now,last)[1]["close"] == 2.
    assert stream.ingest(packet(),now,last) == ("duplicate",None)
    with pytest.raises(ValueError):
        stream.ingest(packet(start=3*stream.HOUR),4*stream.HOUR,last)


@pytest.mark.parametrize("key,val", [("t",1),("x",1),("i","1d"),("v","nan"),("h","1"),("s","ETHUSDT")])
def test_bad_payload(key,val):
    p = packet()
    p["data"]["k"][key] = val
    with pytest.raises(ValueError):
        stream.ingest(p,2*stream.HOUR,{})


def test_expired():
    with pytest.raises(TimeoutError):
        stream.ingest(packet(),2*stream.HOUR+10001,{})


def test_snapshot_retry(tmp_path, monkeypatch):
    from io import BytesIO

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(stream, "time", lambda:7200)
    waits = []
    monkeypatch.setattr(stream, "sleep", waits.append)
    requests = []
    def fake(url, timeout):
        requests.append(url)
        if len(requests) == 1:
            raise TimeoutError()
        if url.endswith("/time"):
            return BytesIO(b'{"serverTime":7200000}')
        assert "endTime=7199999&limit=1" in url
        return BytesIO(b'[[3600000,"2","3","1","2","4",7199999]]')
    monkeypatch.setattr(stream, "urlopen", fake)
    root = stream.snapshot()
    assert waits == [1]
    assert len(json.loads((root/"closed.json").read_bytes())) == 2


def test_snapshot_stale(tmp_path, monkeypatch):
    from io import BytesIO

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(stream, "time", lambda:7220)
    monkeypatch.setattr(stream, "urlopen", lambda *a,**kw: BytesIO(b'{"serverTime":7200000}'))
    with pytest.raises(TimeoutError):
        stream.snapshot()
    assert not list(tmp_path.rglob("closed.json"))
    assert len(list(tmp_path.rglob("failed.json"))) == 1


def test_reconnect_and_budget(tmp_path, monkeypatch):
    from websockets.sync import client
    from contextlib import contextmanager

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(stream,"time",lambda:7200)
    monkeypatch.setattr(stream,"sleep",lambda _:None)
    events = iter([None, packet(), packet("ETHUSDT")])

    class Socket:
        def recv(self,timeout):
            p = next(events)
            if p is None:
                raise TimeoutError()
            return json.dumps(p)

    @contextmanager
    def connect(url,**kw):
        assert url == stream.URL
        yield Socket()

    monkeypatch.setattr(client,"connect",connect)
    root = stream.observe(limit=2)
    assert len(json.loads((root/"closed.json").read_bytes())) == 2
    assert json.loads((root/"health.json").read_bytes())["connections"] == 2


def test_windows_transport_uses_same_filter(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(stream, "time", lambda:7200)
    monkeypatch.setattr(stream, "_windows_packets", lambda seconds,limit: [
        (7200000,json.dumps(packet(closed=False))),
        (7200000,json.dumps(packet("ETHUSDT")))])
    root = stream.observe(limit=2,windows=True)
    assert len(json.loads((root/"closed.json").read_bytes())) == 1
    assert json.loads((root/"health.json").read_bytes())["events"] == {"forming":1,"closed":1}
    with pytest.raises(ValueError):
        stream.observe(seconds=61,windows=True)


def test_silent_symbol_is_not_healthy(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(stream, "time", lambda:7220)
    monkeypatch.setattr(stream, "_windows_packets", lambda seconds,limit: [
        (7200000,json.dumps(packet())),(7200000,json.dumps(packet("ETHUSDT")))])
    with pytest.raises(RuntimeError):
        stream.observe(limit=2,windows=True)
    assert len(list(tmp_path.rglob("failed.json"))) == 1
