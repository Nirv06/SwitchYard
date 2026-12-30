"""Median time to first token and total latency per model, measured through the gateway.

Start the gateway first, then run:  python scripts/measure_latency.py
"""

import argparse
import json
import statistics
import time

import httpx2

PROMPT = "Explain what an API gateway does, in exactly three sentences."


def measure(client: httpx2.Client, model: str) -> tuple[float, float, int]:
    """One streaming call: (ms to first text, total ms, completion tokens)."""
    body = {
        "model": model,
        "stream": True,
        "stream_options": {"include_usage": True},
        "messages": [{"role": "user", "content": PROMPT}],
    }
    start = time.perf_counter()
    first = None
    tokens = 0
    done = False
    with client.stream("POST", "/v1/chat/completions", json=body) as response:
        if response.status_code != 200:
            raise RuntimeError(f"HTTP {response.status_code}: {response.read().decode()}")
        for line in response.iter_lines():
            if not line.startswith("data: "):
                continue
            if line == "data: [DONE]":
                done = True
                break
            chunk = json.loads(line[6:])
            if "error" in chunk:
                raise RuntimeError(chunk["error"]["message"])
            if chunk.get("usage"):
                tokens = chunk["usage"]["completion_tokens"]
            if first is None and any(c["delta"].get("content") for c in chunk["choices"]):
                first = time.perf_counter()
    end = time.perf_counter()
    if first is None or not done:
        raise RuntimeError("the answer was empty or cut off")
    return (first - start) * 1000, (end - start) * 1000, tokens


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--pause", type=float, default=4.0, help="seconds between rounds")
    parser.add_argument("--models", nargs="+", default=["gpt-oss-20b", "gemini-3.5-flash-lite"])
    args = parser.parse_args()

    results: dict[str, list[tuple[float, float, int]]] = {m: [] for m in args.models}
    failures = dict.fromkeys(args.models, 0)
    with httpx2.Client(base_url=args.url, timeout=90, trust_env=False) as client:
        # Alternate between models, so both see the same network conditions.
        for i in range(args.runs):
            if i:
                time.sleep(args.pause)  # stay under free-tier rate limits
            for model in args.models:
                try:
                    result = measure(client, model)
                except (RuntimeError, httpx2.TransportError) as exc:
                    failures[model] += 1
                    print(f"{i + 1:>2}/{args.runs} {model}: FAILED {exc}")
                    continue
                results[model].append(result)
                print(f"{i + 1:>2}/{args.runs} {model}: {result[0]:.0f} / {result[1]:.0f} ms")

    print("\n| Model | OK runs | Failed | Median TTFT | Median total | Median output tokens |")
    print("| --- | --- | --- | --- | --- | --- |")
    for model, runs in results.items():
        if runs:
            ttft, total, tokens = (statistics.median(column) for column in zip(*runs, strict=True))
            numbers = f"{ttft:.0f} ms | {total:.0f} ms | {tokens:.0f}"
        else:
            numbers = "- | - | -"
        print(f"| {model} | {len(runs)} | {failures[model]} | {numbers} |")


if __name__ == "__main__":
    main()
