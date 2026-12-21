#!/usr/bin/env python3
"""Deterministic cold-prefill & decode A/B benchmark for Qwen4-35B-A3B v3-gsq-iq3xxs on Tesla P100.

Queries /v1/chat/completions with unique per-run nonce prefixes (guaranteeing reused == 0
for cold real prefill) and captures authoritative engine timings from /metrics.
"""

import argparse
import hashlib
import json
import sys
import time
import urllib.request
import uuid


def http_get_json(url: str, timeout: int = 30) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_post_json(url: str, payload: dict, timeout: int = 600) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_idle(base_url: str, timeout_s: int = 60) -> dict:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        m = http_get_json(f"{base_url}/metrics")
        if m.get("live", {}).get("state") == "idle":
            return m
        time.sleep(0.5)
    raise RuntimeError("Server did not return to idle before timeout")


def make_filler(approx_tokens: int, run_id: str, needle: str) -> str:
    """Build deterministic non-compressible prose with unique run_id so KV cache never hits."""
    paragraphs = []
    # Each paragraph ~58 tokens; embed needle near the 60% mark.
    n_para = max(4, approx_tokens // 58)
    needle_idx = (n_para * 3) // 5
    topics = [
        "GPU memory controller scheduling",
        "sparse attention block scoring",
        "Pascal register allocation",
        "asynchronous DMA queue coalescing",
        "quantized residual accumulation",
        "speculative verification trees",
        "tensor cache line alignment",
        "warp shuffle reduction latency",
    ]
    for i in range(n_para):
        topic = topics[i % len(topics)]
        h = hashlib.sha256(f"{run_id}:{i}".encode()).hexdigest()[:12]
        if i == needle_idx:
            paragraphs.append(
                f"Section {i} [ref={h}] on {topic}: Under controlled thermal lock at 1328 MHz, "
                f"the authoritative calibration token recorded by the probe is {needle}. "
                f"Keep this exact identifier verbatim while processing downstream telemetry frames."
            )
        else:
            paragraphs.append(
                f"Section {i} [ref={h}] on {topic}: Trace window {i * 17 + 3} observed "
                f"bandwidth {(i * 31) % 419 + 210} GB/s across SM bank {i % 56} with "
                f"occupancy {(i * 13) % 37 + 50}% and queue depth {(i * 7) % 16 + 1} "
                f"before retiring frame checksum {h[:8]}."
            )
    return "\n\n".join(paragraphs)


def build_cases(run_id: str, suite: str) -> list[dict]:
    cases = [
        {
            "name": "code_short",
            "prompt": (
                f"[bench-id:{run_id}:c1] Write a complete, self-contained C++17 LRU cache class "
                f"template using std::list and std::unordered_map with get, put, erase, and size "
                f"methods, plus a brief main() testing eviction order. Output code only."
            ),
            "max_tokens": 320,
            "reasoning_effort": "none",
            "needle": None,
        },
        {
            "name": "prose_short",
            "prompt": (
                f"[bench-id:{run_id}:c2] Explain in clear technical prose how NVIDIA Pascal GP100 "
                f"executes native FP16 HFMA2 instructions and how XMAD emulates int8 dot products "
                f"without dp4a hardware support. Write 5 concise paragraphs."
            ),
            "max_tokens": 320,
            "reasoning_effort": "none",
            "needle": None,
        },
        {
            "name": "code_think",
            "prompt": (
                f"[bench-id:{run_id}:c3] Design an O(N log N) algorithm to merge k sorted arrays "
                f"with minimal peak memory and write clean Python 3 code with a correctness proof."
            ),
            "max_tokens": 448,
            "reasoning_effort": "medium",
            "needle": None,
        },
        {
            "name": "cold_4k",
            "prompt": (
                f"[bench-id:{run_id}:c4] Read the telemetry log below.\n\n"
                + make_filler(4096, f"{run_id}:4k", "NEEDLE-P100-7391-ALPHA")
                + "\n\nQuestion: State the exact calibration token from the log, then summarize "
                "three architectural bottlenecks implied by the telemetry in 120 words."
            ),
            "max_tokens": 160,
            "reasoning_effort": "none",
            "needle": "NEEDLE-P100-7391-ALPHA",
        },
        {
            "name": "cold_10k",
            "prompt": (
                f"[bench-id:{run_id}:c5] Read the telemetry log below.\n\n"
                + make_filler(10240, f"{run_id}:10k", "NEEDLE-P100-4826-OMEGA")
                + "\n\nQuestion: State the exact calibration token from the log, then write a "
                "brief 100-word performance summary."
            ),
            "max_tokens": 160,
            "reasoning_effort": "none",
            "needle": "NEEDLE-P100-4826-OMEGA",
        },
    ]
    if suite == "full":
        cases.append(
            {
                "name": "cold_16k",
                "prompt": (
                    f"[bench-id:{run_id}:c6] Read the telemetry log below.\n\n"
                    + make_filler(16384, f"{run_id}:16k", "NEEDLE-P100-9153-SIGMA")
                    + "\n\nQuestion: State the exact calibration token from the log and give a "
                    "brief 80-word note."
                ),
                "max_tokens": 128,
                "reasoning_effort": "none",
                "needle": "NEEDLE-P100-9153-SIGMA",
            }
        )
    return cases


def run_case(base_url: str, model: str, case: dict) -> dict:
    before = wait_idle(base_url)
    prev_ids = {r.get("id") for r in before.get("requests", [])}

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": case["prompt"]}],
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": case["max_tokens"],
        "stream": False,
        "reasoning_effort": case["reasoning_effort"],
    }
    t0 = time.perf_counter()
    resp = http_post_json(f"{base_url}/v1/chat/completions", payload)
    wall_s = time.perf_counter() - t0

    after = wait_idle(base_url)
    new_reqs = [r for r in after.get("requests", []) if r.get("id") not in prev_ids]
    req_m = new_reqs[0] if new_reqs else (after.get("requests") or [{}])[0]

    msg = resp["choices"][0]["message"]
    content = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
    out_sha = hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]

    prompt_read = req_m.get("prompt_read", 0)
    reused = req_m.get("reused", 0)
    prompt_ms = req_m.get("prompt_ms", 0.0)
    decode_ms = req_m.get("decode_ms", 0.0)
    engine_gen = req_m.get("engine_generated", 0)
    decode_tok_s = req_m.get("decode_tok_s", 0.0)
    real_pp_tok_s = (prompt_read / (prompt_ms / 1000.0)) if prompt_ms > 0 else 0.0
    drafts_off = req_m.get("drafts_offered", 0)
    drafts_acc = req_m.get("drafts_accepted", 0)
    accept_rate = (drafts_acc / drafts_off) if drafts_off > 0 else 0.0
    needle_ok = None if case["needle"] is None else (case["needle"] in content)

    return {
        "name": case["name"],
        "prompt_total": req_m.get("prompt_total", 0),
        "prompt_read": prompt_read,
        "reused": reused,
        "prompt_ms": round(prompt_ms, 1),
        "real_pp_tok_s": round(real_pp_tok_s, 1),
        "engine_generated": engine_gen,
        "decode_ms": round(decode_ms, 1),
        "decode_tok_s": round(decode_tok_s, 1),
        "hit_rate": req_m.get("hit_rate"),
        "drafts_offered": drafts_off,
        "drafts_accepted": drafts_acc,
        "accept_rate": round(accept_rate, 3),
        "wall_s": round(wall_s, 2),
        "needle_ok": needle_ok,
        "sha16": out_sha,
        "preview": content[:140].replace("\n", " "),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--label", default="run")
    ap.add_argument("--suite", choices=["fast", "full"], default="full")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    run_id = args.run_id or uuid.uuid4().hex[:8]
    m0 = wait_idle(args.url)
    eng = m0.get("engine", {})
    model = eng.get("model", "qwen4")

    print(
        f"=== [{args.label}] engine={eng.get('version')} model={model} "
        f"experts={eng.get('expert_slots')}/{eng.get('experts')} "
        f"vram_free={eng.get('vram_free_mib')}MiB kv_res={eng.get('kv_resident')} "
        f"drafting={eng.get('drafting')} run_id={run_id} ===",
        flush=True,
    )

    results = []
    for case in build_cases(run_id, args.suite):
        r = run_case(args.url, model, case)
        results.append(r)
        needle_s = "-" if r["needle_ok"] is None else ("PASS" if r["needle_ok"] else "FAIL")
        print(
            f"  {r['name']:<12} pp={r['prompt_read']:>5} (reused={r['reused']:>2}) "
            f"pp_tps={r['real_pp_tok_s']:>7.1f}  dec={r['engine_generated']:>3} "
            f"dec_tps={r['decode_tok_s']:>6.1f}  acc={r['accept_rate']:.2f} "
            f"hit={r['hit_rate']}  needle={needle_s:<4}  sha={r['sha16']}",
            flush=True,
        )

    out_obj = {"label": args.label, "run_id": run_id, "engine": eng, "results": results}
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out_obj, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
