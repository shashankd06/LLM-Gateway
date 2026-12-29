"""Local gateway cache evaluation. Run with python -m benchmarks.run."""

import argparse
import asyncio
import csv
import json
import math
import os
import random
import secrets
import socket
import statistics
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from uuid import UUID

import httpx
import uvicorn
from sqlalchemy import select

from app.config import Settings
from app.db.models import RequestLog
from app.db.session import make_engine
from app.main import create_app

DATA = Path(__file__).with_name("questions.csv")
SEEDS = (11, 23, 37, 53)
MODES = ("off", "0.80", "0.92", "0.98")
MODEL = "qwen2.5-0.5b-instruct"


def workload(seed: int) -> list[tuple[str, str]]:
    with DATA.open() as f:
        rows = [
            (row[k], row["answer"])
            for row in csv.DictReader(f)
            for k in ("question", "question", "paraphrase")
        ]
    random.Random(seed).shuffle(rows)
    return rows


def correct(text: str, expected: str) -> bool:
    return text.strip().rstrip(".!").casefold() == expected.casefold()


@contextmanager
def serve(settings: Settings) -> Iterator[httpx.Client]:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(create_app(settings), log_level="warning"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            while not server.started:
                if not thread.is_alive():
                    raise RuntimeError("Gateway failed to start")
                time.sleep(0.01)
            with httpx.Client(
                base_url=f"http://127.0.0.1:{sock.getsockname()[1]}", timeout=150, trust_env=False
            ) as client:
                yield client
        finally:
            server.should_exit = True
            thread.join()


def new_key(client: httpx.Client, admin: str) -> str:
    res = client.post(
        "/admin/keys",
        headers={"Authorization": f"Bearer {admin}"},
        json={"name": "phase5-" + secrets.token_hex(6), "requests_per_minute": 500},
    )
    return res.raise_for_status().json()["api_key"]


def request(client: httpx.Client, key: str, question: str, cache: bool) -> dict:
    instruction = " Reply with only the answer, in one word or digits."
    payload = {
        "messages": [{"role": "user", "content": question + instruction}],
        "model": MODEL,
        "temperature": 0,
        "max_tokens": 12,
        "seed": 42,
        "cache": cache,
    }
    start = time.perf_counter_ns()
    res = client.post(
        "/v1/chat/completions", json=payload, headers={"Authorization": f"Bearer {key}"}
    )
    ms = (time.perf_counter_ns() - start) / 1e6
    body = res.raise_for_status().json()
    choice = body["choices"][0]
    return dict(
        request_id=res.headers["X-Request-ID"],
        ms=ms,
        status=res.headers["X-Cache"],
        attempts=int(res.headers["X-Provider-Attempts"]),
        output=choice["message"]["content"],
        finish=choice["finish_reason"],
        model=body["model"],
        **body["usage"],
    )


def run(path: Path) -> None:
    admin = secrets.token_urlsafe(32)
    settings = Settings(
        _env_file=None,
        database_url=os.environ["BENCH_DATABASE_URL"],
        admin_api_key=admin,
        default_provider="openai_compat",
        openai_compat_enabled=True,
        openai_compat_base_url="http://127.0.0.1:18081/v1",
        openai_compat_api_key=None,
        routing_enabled=False,
        cache_enabled=True,
        cache_share_across_keys=False,
        cache_ttl_seconds=3600,
    )
    with path.open("x") as f, serve(settings) as client:
        warm = new_key(client, admin)
        for expected in ("MISS", "HIT"):
            if request(client, warm, "Which animal barks?", True)["status"] != expected:
                raise RuntimeError("Cache warm-up failed")
        for i, seed in enumerate(SEEDS):
            for mode in MODES[i:] + MODES[:i]:
                # One outstanding request at a time. Each key starts with an empty namespace.
                settings.cache_similarity_threshold = float(mode) if mode != "off" else 0.92
                key = new_key(client, admin)
                for index, (question, answer) in enumerate(workload(seed)):
                    result = request(client, key, question, mode != "off")
                    print(
                        json.dumps(
                            dict(
                                seed=seed,
                                mode=mode,
                                index=index,
                                question=question,
                                answer=answer,
                                **result,
                            )
                        ),
                        file=f,
                        flush=True,
                    )
                print(seed, mode, flush=True)


def summarize(rows: list[dict]) -> dict:
    if len({r["request_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate request ID")
    summary = {}
    for mode in MODES:
        group = [r for r in rows if r["mode"] == mode]
        expected = [(s, i, q, a) for s in SEEDS for i, (q, a) in enumerate(workload(s))]
        if [(r["seed"], r["index"], r["question"], r["answer"]) for r in group] != expected:
            raise ValueError("Incomplete or mismatched workload")
        times = sorted(r["ms"] for r in group)
        hits = [r for r in group if r["status"] == "HIT"]
        seen = set()
        first_seen_hits = 0
        for r in group:
            key = (r["seed"], r["question"])
            if r["status"] == "HIT" and key not in seen:
                first_seen_hits += 1
            seen.add(key)
            if r["total_tokens"] != r["prompt_tokens"] + r["completion_tokens"] or (
                (r["total_tokens"] == 0) != (r["status"] == "HIT")
            ):
                raise ValueError("Inconsistent token usage")
            allowed = {"BYPASS"} if mode == "off" else {"MISS", "HIT"}
            if (
                r["status"] not in allowed
                or r["model"] != MODEL
                or r["attempts"] != int(r["status"] != "HIT")
                or not 0 < r["ms"] < math.inf
            ):
                raise ValueError("Invalid measurement or unexpected cache bypass")
        summary[mode] = dict(
            n=len(group),
            median_ms=statistics.median(times),
            p95_ms=times[math.ceil(0.95 * len(times)) - 1],
            hits=len(hits),
            first_seen_hits=first_seen_hits,
            correct=sum(correct(r["output"], r["answer"]) for r in group),
            incorrect_hits=sum(not correct(r["output"], r["answer"]) for r in hits),
            provider_attempts=sum(r["attempts"] for r in group),
            new_tokens=sum(r["total_tokens"] for r in group),
            seed_medians_ms=[
                statistics.median(r["ms"] for r in group if r["seed"] == s) for s in SEEDS
            ],
        )
    if sum(v["n"] for v in summary.values()) != len(rows):
        raise ValueError("Unexpected mode")
    return summary


async def audit(rows: list[dict]) -> None:
    engine = make_engine(os.environ["BENCH_DATABASE_URL"])
    try:
        async with engine.connect() as conn:
            result = await conn.execute(
                select(RequestLog).where(RequestLog.id.in_([UUID(r["request_id"]) for r in rows]))
            )
            logs = {str(log.id): log for log in result}
        for r in rows:
            log = logs[r["request_id"]]
            if (
                log.http_status,
                log.model,
                log.cache_status.upper(),
                log.attempts,
                log.input_tokens,
                log.output_tokens,
            ) != (
                200,
                r["model"],
                r["status"],
                r["attempts"],
                r["prompt_tokens"],
                r["completion_tokens"],
            ):
                raise ValueError(f"Audit mismatch for {log.id}")
    finally:
        await engine.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify:
        run(args.raw)
    records = [json.loads(line) for line in args.raw.read_text().splitlines()]
    summary = summarize(records)
    if not args.verify:
        asyncio.run(audit(records))
    print(json.dumps(summary, indent=2))
