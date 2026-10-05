"""Closed-loop load generator: `concurrency` workers, each issuing back-to-back requests.

With identical prompt/output lengths the workers stay in lockstep, so the
server's running batch equals the concurrency (verified from /metrics).
"""
from __future__ import annotations

import asyncio
import json
import math
import time
from dataclasses import asdict, dataclass

from .server import parse_prometheus


@dataclass
class RequestRecord:
    worker: int
    seq: int
    t_send: float
    t_first: float | None = None
    t_last: float | None = None
    prompt_tokens: int = 0
    output_tokens: int = 0
    chunks: int = 0
    ok: bool = False
    error: str | None = None

    @property
    def ttft(self):
        return None if self.t_first is None else self.t_first - self.t_send

    @property
    def tpot(self):
        if self.t_first is None or self.output_tokens < 2:
            return None
        return (self.t_last - self.t_first) / (self.output_tokens - 1)

    def to_dict(self):
        return asdict(self)


class HttpBackend:
    """Streams /v1/completions from a vLLM server."""

    def __init__(self, base_url: str, model_name: str):
        self.base_url = base_url
        self.model = model_name
        self.session = None

    async def __aenter__(self):
        import aiohttp

        self.session = aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(limit=0),
            timeout=aiohttp.ClientTimeout(total=None, sock_read=1800))
        return self

    async def __aexit__(self, *exc):
        await self.session.close()

    async def request(self, rec: RequestRecord, prompt_ids: list[int], max_tokens: int):
        payload = {
            "model": self.model, "prompt": prompt_ids, "max_tokens": max_tokens,
            "min_tokens": max_tokens, "ignore_eos": True, "temperature": 0.0,
            "stream": True, "stream_options": {"include_usage": True},
        }
        try:
            async with self.session.post(self.base_url + "/v1/completions", json=payload) as resp:
                if resp.status != 200:
                    rec.error = f"HTTP {resp.status}: {(await resp.text())[:300]}"
                    return
                async for raw in resp.content:
                    line = raw.strip()
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        break
                    obj = json.loads(data)
                    now = time.perf_counter()
                    if obj.get("choices"):
                        rec.chunks += 1
                        if rec.t_first is None:
                            rec.t_first = now
                        rec.t_last = now
                    if obj.get("usage"):
                        rec.prompt_tokens = obj["usage"]["prompt_tokens"]
                        rec.output_tokens = obj["usage"]["completion_tokens"]
            rec.ok = rec.output_tokens == max_tokens and rec.prompt_tokens == len(prompt_ids)
            if not rec.ok and rec.error is None:
                rec.error = f"token mismatch: prompt {rec.prompt_tokens}/{len(prompt_ids)}, out {rec.output_tokens}/{max_tokens}"
        except Exception as e:
            rec.error = f"{type(e).__name__}: {e}"

    async def scrape_metrics(self) -> dict[str, float]:
        try:
            async with self.session.get(self.base_url + "/metrics") as r:
                return parse_prometheus(await r.text())
        except Exception:
            return {}


class MockBackend:
    """In-process stand-in for a batched decoder (laptop tests only)."""

    def __init__(self, step_s: float = 0.002, prefill_s_per_tok: float = 2e-5):
        self.step_s = step_s
        self.prefill = prefill_s_per_tok
        self.active = 0

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        pass

    async def request(self, rec: RequestRecord, prompt_ids: list[int], max_tokens: int):
        self.active += 1
        try:
            await asyncio.sleep(self.prefill * len(prompt_ids) * (1 + self.active / 8))
            for _ in range(max_tokens):
                now = time.perf_counter()
                rec.chunks += 1
                rec.t_first = rec.t_first or now
                rec.t_last = now
                await asyncio.sleep(self.step_s * (1 + self.active / 32))
            rec.prompt_tokens, rec.output_tokens, rec.ok = len(prompt_ids), max_tokens, True
        finally:
            self.active -= 1

    async def scrape_metrics(self) -> dict[str, float]:
        return {"vllm:num_requests_running": float(self.active), "vllm:num_requests_waiting": 0.0}


async def _scraper(backend, samples: list, stop: asyncio.Event, interval: float):
    while not stop.is_set():
        m = await backend.scrape_metrics()
        if m:
            samples.append((time.perf_counter(), m))
        try:
            await asyncio.wait_for(stop.wait(), timeout=interval)
        except asyncio.TimeoutError:
            pass


async def run_load(backend, pool, concurrency: int, max_tokens: int, min_duration_s: float,
                   min_waves: int = 1, max_waves: int = 10_000, fixed_waves: int | None = None,
                   scrape_interval_s: float = 1.0, on_start=None, on_end=None):
    """Run the closed loop. Returns (records, metric samples, t_start, t_end).

    The number of waves (requests per worker) is fixed once the first request of
    any worker completes: ceil(min_duration / first_request_time), clamped to
    [min_waves, max_waves]. Every worker then issues exactly that many, so the
    batch never runs partially empty except at the very end.
    """
    records: list[RequestRecord] = []
    samples: list = []
    state = {"rounds": fixed_waves}
    stop = asyncio.Event()

    t_start = on_start() if on_start else time.perf_counter()
    scraper = asyncio.create_task(_scraper(backend, samples, stop, scrape_interval_s))

    async def worker(w: int):
        k = 0
        while state["rounds"] is None or k < state["rounds"]:
            rec = RequestRecord(worker=w, seq=k, t_send=time.perf_counter())
            await backend.request(rec, pool.next(), max_tokens)
            records.append(rec)
            if rec.error:
                raise RuntimeError(f"request failed: {rec.error}")
            k += 1
            if state["rounds"] is None:
                first = time.perf_counter() - t_start
                state["rounds"] = int(min(max_waves, max(min_waves, math.ceil(min_duration_s / first))))

    try:
        await asyncio.gather(*(worker(w) for w in range(concurrency)))
    finally:
        t_end = on_end() if on_end else time.perf_counter()
        stop.set()
        await scraper
    return records, samples, t_start, t_end
