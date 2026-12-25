"""Bounded public market observation only. No order or strategy callback."""
import argparse
from collections import Counter
import json
from math import isfinite
from pathlib import Path
import subprocess
from time import monotonic, sleep, time
from urllib.error import HTTPError
from urllib.request import urlopen

from .research import save
from .workflow import attempt


HOUR = 3_600_000
STREAMS = {s: s.lower()+"@kline_1h" for s in ("BTCUSDT", "ETHUSDT")}
URL = "wss://fstream.binance.com/market/stream?streams=" + "/".join(STREAMS.values())


def ingest(packet, now, last):
    """Filter forming candles, de-duplicate closed bars, refuse discontinuities."""
    data = packet["data"]
    symbol, k, event = data["s"], data["k"], data["E"]
    start, end = k["t"], k["T"]
    if (data["e"] != "kline" or packet["stream"] != STREAMS[symbol]
            or k["s"] != symbol or k["i"] != "1h" or type(k["x"]) is not bool
            or any(type(n) is not int for n in (event, start, end))
            or start % HOUR or end != start + HOUR - 1 or event < start
            or event > end + 30_000 or (k["x"] and event < end)):
        raise ValueError("invalid candle header")
    if not -2000 <= now-event <= 10_000:
        raise TimeoutError("stale event or clock skew")
    op, high, low, close, volume = values = [float(k[key]) for key in "ohlcv"]
    if (not all(map(isfinite, values)) or low <= 0 or high < max(op, close)
            or low > min(op, close) or volume < 0):
        raise ValueError("invalid candle data")
    if not k["x"]:
        return "forming", None
    if end > now:
        raise TimeoutError("close not reached")
    if symbol in last:
        if last[symbol] == start:
            return "duplicate", None
        if start != last[symbol] + HOUR:
            raise ValueError("out of order or missing closed candle")
    last[symbol] = start
    return "closed", dict(symbol=symbol, open_ms=start, close_ms=end, event_ms=event,
                          received_ms=now, open=op, high=high, low=low, close=close, volume=volume)


def snapshot():
    """Explicit REST fallback. Never treat a snapshot as a stream event."""
    def get(path):
        for attempt_no in range(3):
            try:
                with urlopen("https://fapi.binance.com/fapi/v1/"+path, timeout=6) as response:
                    return json.loads(response.read(65536))
            except OSError as exc:
                if attempt_no == 2 or (isinstance(exc, HTTPError) and exc.code < 500):
                    raise
                sleep(2**attempt_no)

    with attempt(Path("public-market"), "rest_snapshot") as root:
        now = get("time")["serverTime"]
        if type(now) is not int or abs(time()*1000-now) > 10000:
            raise TimeoutError("exchange clock skew")
        end = now//HOUR*HOUR-1
        bars = []
        for symbol in STREAMS:
            row, = get(f"klines?symbol={symbol}&interval=1h&endTime={end}&limit=1")
            start, op, high, low, close, volume, finish = row[:7]
            if start != end+1-HOUR or finish != end:
                raise ValueError("not the last closed hour")
            op, high, low, close, volume = values = list(map(float, row[1:6]))
            if (not all(map(isfinite, values)) or low <= 0 or high < max(op, close)
                    or low > min(op, close) or volume < 0):
                raise ValueError("invalid candle data")
            bars.append(dict(symbol=symbol,open_ms=start,close_ms=end,received_ms=int(time()*1000),
                             open=op,high=high,low=low,close=close,volume=volume))
        if int(time()*1000)//HOUR != now//HOUR:
            raise TimeoutError("snapshot crossed an hour boundary")
        save(root / "closed.json",bars)
        save(root / "health.json",dict(source="REST", server_ms=now,
                                        observation_only=True, closed=len(bars)))
    return root


def _windows_packets(seconds, limit):
    """Short, bounded Windows probe using the system TLS and default proxy."""
    script = r"""
    $ErrorActionPreference='Stop'
    $socket=[System.Net.WebSockets.ClientWebSocket]::new()
    $socket.Options.Proxy=[System.Net.Http.HttpClient]::DefaultProxy
    $timeout=[Threading.CancellationTokenSource]::new(SECONDS_MS)
    try {
        $null=$socket.ConnectAsync([uri]'PUBLIC_ENDPOINT',$timeout.Token).GetAwaiter().GetResult()
        $buf=[byte[]]::new(65536)
        for ($i=0; $i -lt MAX_PACKETS; $i++) {
            $size=0
            do {
                $slice=[ArraySegment[byte]]::new($buf,$size,$buf.Length-$size)
                $msg=$socket.ReceiveAsync($slice,$timeout.Token).GetAwaiter().GetResult()
                $size+=$msg.Count
                if ($msg.MessageType -ne 'Text' -or $size -ge $buf.Length) {throw 'invalid packet'}
            } until ($msg.EndOfMessage)
            $now=[DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()
            Write-Output "$now $([Text.Encoding]::UTF8.GetString($buf,0,$size))"
        }
    } catch {
        if (!$timeout.IsCancellationRequested) {exit 2}
    } finally {$socket.Dispose(); $timeout.Dispose()}
    """
    script = (script.replace("PUBLIC_ENDPOINT", URL).replace("SECONDS_MS", str(int(seconds*1000)))
              .replace("MAX_PACKETS", str(int(limit))))
    result = subprocess.run(["pwsh.exe","-NoProfile","-NonInteractive","-Command",script],
                            timeout=seconds+3, capture_output=True, check=True)
    for line in result.stdout.splitlines():
        stamp, raw = line.split(b" ",1)
        yield int(stamp), raw


def observe(seconds=10, limit=40, *, windows=False):
    from websockets.exceptions import WebSocketException
    from websockets.sync.client import connect

    if not 1 <= seconds <= 3600 or not 1 <= limit <= 30_000 or (windows and (seconds>60 or limit>100)):
        raise ValueError("observation budget out of bounds")
    with attempt(Path("public-market"), "observe") as root:
        counts, symbols, errors = Counter(), Counter(), Counter()
        bars, last, delays = [], {}, []
        deadline = monotonic()+seconds
        connections = received = 0
        recent = {}
        def accept(now, raw):
            nonlocal received
            received += 1
            packet = json.loads(raw)
            state, bar = ingest(packet, now, last)
            counts[state] += 1
            symbol = packet["data"]["s"]
            symbols[symbol] += 1
            recent[symbol] = now
            delays.append(now-packet["data"]["E"])
            if bar:
                bars.append(bar)
        try:
            while received < limit and connections < 4 and monotonic() < deadline:
                connections += 1
                try:
                    if windows:
                        for now, raw in _windows_packets(max(.01,deadline-monotonic()), limit-received):
                            accept(now,raw)
                        break
                    with connect(URL, open_timeout=min(5, max(.01, deadline-monotonic())),
                                 close_timeout=1, max_size=65536) as socket:
                        while received < limit and (left := deadline-monotonic()) > 0:
                            raw = socket.recv(timeout=min(left, 5))
                            accept(int(time()*1000),raw)
                except (OSError, WebSocketException, subprocess.SubprocessError) as exc:
                    if monotonic() >= deadline and delays and isinstance(exc, TimeoutError):
                        break
                    errors[type(exc).__name__] += 1
                    if connections < 4:
                        sleep(min(2**(connections-1), max(0, deadline-monotonic())))
            if (set(symbols) != set(STREAMS) or sum(errors.values()) == connections
                    or int(time()*1000)-min(recent.values()) > 10000):
                raise RuntimeError("unhealthy public feed")
        finally:
            save(root / "closed.json", bars)
            save(root / "health.json", dict(url=URL, seconds=seconds, limit=limit,
                 connections=connections, received=received, symbols=dict(symbols),
                 events=dict(counts), errors=dict(errors), max_delay_ms=max(delays, default=None),
                 transport="dotnet" if windows else "websockets", observation_only=True))
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=int, default=10)
    parser.add_argument("--limit", type=int, default=40)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--snapshot", action="store_true")
    modes.add_argument("--windows", action="store_true")
    options = parser.parse_args()
    if options.snapshot:
        snapshot()
    else:
        observe(options.seconds, options.limit, windows=options.windows)
