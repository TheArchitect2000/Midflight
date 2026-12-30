"""Get the large model's answer for every question once, through an OpenAI-compatible API.

Set LARGE_API_BASE (e.g. https://host/v1), LARGE_API_KEY and LARGE_MODEL in the environment.
The large model restarts from the original prompt; it never sees the small model's reasoning.
Already-answered ids are skipped, so the script can be rerun after a failure.
"""
import argparse
import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from . import data


def ask(prompt, max_tokens):
    body = json.dumps({
        "model": os.environ["LARGE_MODEL"],
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0, "max_tokens": max_tokens,
    }).encode()
    req = urllib.request.Request(
        os.environ["LARGE_API_BASE"].rstrip("/") + "/chat/completions", data=body,
        headers={"Authorization": f"Bearer {os.environ['LARGE_API_KEY']}",
                 "Content-Type": "application/json"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=1800) as r:
                out = json.load(r)
            return out["choices"][0]["message"]["content"], out.get("usage", {})
        except Exception as e:  # rate limits and timeouts: back off and retry
            if attempt == 4:
                raise
            time.sleep(2 ** attempt * 5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split")
    ap.add_argument("out")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    with open(args.split) as f:
        examples = [json.loads(x) for x in f]
    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            done = {json.loads(x)["id"] for x in f}
    todo = [e for e in examples if e["id"] not in done]
    print(f"{len(todo)} to go ({len(done)} already done)")

    def work(ex):
        text, usage = ask(data.make_prompt(ex), args.max_tokens)
        return {"id": ex["id"], "correct": bool(data.grade(ex, text)),
                "n_prompt": usage.get("prompt_tokens", 0), "n_out": usage.get("completion_tokens", 0),
                "output": text}

    with open(args.out, "a") as f, ThreadPoolExecutor(args.workers) as pool:
        for i, row in enumerate(pool.map(work, todo), 1):
            f.write(json.dumps(row) + "\n")
            if i % 50 == 0:
                f.flush()
                print(i, flush=True)


if __name__ == "__main__":
    main()
