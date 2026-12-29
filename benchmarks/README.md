# Reproduce the Phase 5 cache experiment

Run from the repository root on Linux. The recorded machine used Ubuntu 26.04,
a Core i5-12450HX, CPU inference, Python 3.13.13, PostgreSQL 17.11 and pgvector
0.8.7. The [environment snapshot](environment.txt) records the actual package
versions. The gateway source was unchanged from commit `6cc5df1`.

## Recompute without inference

With the project's Python dependencies installed, run:

```sh
python -m benchmarks.run benchmarks/raw.jsonl --verify
```

This validates unique IDs, all ordered questions and answer keys, modes,
cache statuses, provider attempts, token accounting and positive timings.
It prints the [summary](summary.json) without starting services. It cannot
authenticate the original measurements. During a fresh run the harness also
checks each response against its committed PostgreSQL audit row.

## Run again

Use a clean shell and a fresh, disposable database. The harness creates API
keys, audit rows and cached answers. Never point it at a production database.

1. Install the Python dependencies and migrate the database.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r benchmarks/environment.txt
export POSTGRES_PASSWORD="$(openssl rand -hex 18)"
docker run -d --rm --name phase5-db -e POSTGRES_PASSWORD -e POSTGRES_DB=phase5 \
  -p 127.0.0.1:15493:5432 pgvector/pgvector:pg17
export BENCH_DATABASE_URL="postgresql+asyncpg://postgres:${POSTGRES_PASSWORD}@127.0.0.1:15493/phase5"
until docker exec phase5-db pg_isready -U postgres -d phase5; do sleep 1; done
DATABASE_URL="$BENCH_DATABASE_URL" python -m alembic upgrade head
```

2. In a separate terminal use [llama.cpp b13792](https://github.com/ggml-org/llama.cpp/releases/tag/b13792)
and the [official Qwen GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF).
From a scratch directory with `llama-server` on PATH:

```sh
curl -fL https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf -o qwen.gguf
echo '74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db  qwen.gguf' | sha256sum -c -
llama-server -m qwen.gguf -a qwen2.5-0.5b-instruct --host 127.0.0.1 --port 18081 \
  -t 4 -tb 4 -np 1 -c 2048 --no-cache-prompt
```

3. In the original terminal run the benchmark. Allow the first run to fetch
`sentence-transformers/all-MiniLM-L6-v2` or preinstall it locally as in the
recorded run (model.safetensors SHA-256
`53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db`).

```sh
OMP_NUM_THREADS=2 python -m benchmarks.run fresh.jsonl
```

Choose a new filename each time. Stop the inference server with Ctrl+C and
run `docker stop phase5-db` when finished. The disposable database is removed.

## What is measured

- One persistent HTTP client sends sequential requests through a real Uvicorn
  server bound to a random loopback port. The timer spans the chat POST through
  the complete response, including authentication, quota handling, PostgreSQL
  settlement, cache writes and local provider HTTP. Key creation and a separate
  warm-up miss and hit are excluded. The provider uses greedy decoding, seed
  42, a 12-token cap and disabled prompt caching. Routing is disabled.
- Each of [16 questions](questions.csv) appears twice verbatim and once
  paraphrased. Each prompt ends with “Reply with only the answer, in one word
  or digits.” Four shuffle seeds (11, 23, 37, 53) give four paired runs.
  Mode order rotates so each mode runs first once. Every mode and seed gets
  a new isolated key. Bypass uses the same API with `cache: false`.
- Latencies pool all requests in each mode, including misses. The summary
  includes individual seed medians and nearest-rank p95. Hits use the gateway's
  X-Cache header. First-seen hits count hits on a question's first occurrence
  within a run, a lower bound on semantic reuse. A repeated question can also
  hit semantically. Provider attempts and new tokens come from the response.
- Accuracy is per-request exact match after trimming whitespace, dropping
  trailing periods and exclamation marks, and folding case. Extra explanation
  fails even if it contains the answer. Incorrect hits include reused model
  errors as well as possible false matches. Inspect the actual text in
  [raw.jsonl](raw.jsonl). The small, intentionally repetitive dataset includes
  similar questions with different answers. It cannot estimate production
  traffic, general model quality, concurrent capacity or financial savings.
