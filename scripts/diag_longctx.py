#!/usr/bin/env python3
"""
Long-context diagnostic for GLM-5.1-FP8 on a disaggregated endpoint.

Answers the three things we cannot get from a timed-out rate sweep:

  A. CORRECTNESS  Is 96k-token output actually coherent on this image?
     models.yaml warns the ROCM_AITER_MLA_SPARSE prefill indexer corrupts
     output past ~16-18k tokens; Recipe 9 claims PR#47766 fixes it. The rate
     sweep runs ignore_eos on random tokens, so it CANNOT tell the difference
     between healthy output and repetition collapse. Needle retrieval can.

  B. DECODE RATE  What is the real ms/token at 96k context?
     Completing 32000 output tokens inside Cohere's 1800 s budget needs
     <56 ms/tok. Everything we have so far is extrapolated from the 8k/1k
     shape. Measured by SLOPE across two output lengths, so the (large,
     fixed) prefill cost cancels out instead of polluting the estimate.

  C. CAPACITY     How does decode rate degrade with concurrency?
     Sets the max sustainable QPS, which is what actually decides completion %.

Usage:
  diag_longctx.py --base-url http://127.0.0.1:30000 --model <id> --tokenizer <path>
"""
import argparse
import json
import random
import statistics
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

NEEDLE_CODE = "SIERRA-7743-MERIDIAN"


def log(msg: str) -> None:
    print(msg, flush=True)


def post(base_url: str, path: str, payload: dict, timeout: float):
    req = urllib.request.Request(
        base_url.rstrip("/") + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = json.loads(r.read().decode())
        return time.perf_counter() - t0, body, None
    except urllib.error.HTTPError as e:
        return time.perf_counter() - t0, None, f"HTTP {e.code}: {e.read()[:200]!r}"
    except Exception as e:  # noqa: BLE001 - diagnostic, report anything
        return time.perf_counter() - t0, None, f"{type(e).__name__}: {e}"


def build_filler(tok, target_tokens: int, seed: int = 7):
    """Non-repetitive English filler. Repetitive filler would let a degenerate
    model look healthy by echoing its own input, so vary every sentence."""
    rng = random.Random(seed)
    subjects = ["the archivist", "a cartographer", "the quiet engineer", "one botanist",
                "the night courier", "a glassblower", "the ledger clerk", "an old pilot"]
    verbs = ["catalogued", "misplaced", "redrew", "questioned", "repaired", "annotated",
             "abandoned", "rewrote"]
    objects = ["the tidal charts", "a brass sextant", "the winter inventory",
               "seventeen letters", "the drainage survey", "a cracked lens",
               "the harbor manifest", "three field notebooks"]
    places = ["in Rotterdam", "near the salt flats", "beneath the viaduct",
              "at the border station", "in a rented attic", "along the eastern spur"]
    parts, n_tok = [], 0
    while n_tok < target_tokens:
        chunk = " ".join(
            f"{rng.choice(subjects).capitalize()} {rng.choice(verbs)} "
            f"{rng.choice(objects)} {rng.choice(places)}."
            for _ in range(50)
        )
        parts.append(chunk)
        n_tok = len(tok.encode(" ".join(parts), add_special_tokens=False))
    text = " ".join(parts)
    ids = tok.encode(text, add_special_tokens=False)[:target_tokens]
    return tok.decode(ids)


def make_needle_prompt(tok, total_tokens: int, depth: float = 0.5):
    needle = f" The secret access code is {NEEDLE_CODE}. Remember it. "
    question = (
        "\n\nQuestion: What is the secret access code mentioned in the text above? "
        "Answer with only the code.\nAnswer:"
    )
    overhead = len(tok.encode(needle + question, add_special_tokens=False)) + 16
    filler = build_filler(tok, max(total_tokens - overhead, 64))
    ids = tok.encode(filler, add_special_tokens=False)
    cut = int(len(ids) * depth)
    return tok.decode(ids[:cut]) + needle + tok.decode(ids[cut:]) + question


def unique_ratio(text: str) -> float:
    words = text.split()
    return len(set(words)) / len(words) if words else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--ctx", type=int, default=96000)
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    log(f"loading tokenizer: {args.tokenizer}")
    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    results: dict = {"model": args.model, "ctx": args.ctx}

    # ---- A. correctness across a context ladder -----------------------------
    log("\n" + "=" * 68)
    log("A. NEEDLE RETRIEVAL / COHERENCE vs CONTEXT LENGTH")
    log("=" * 68)
    ladder = [n for n in (8000, 16000, 32000, 64000, args.ctx) if n <= args.ctx]
    results["needle"] = []
    for n in sorted(set(ladder)):
        prompt = make_needle_prompt(tok, n)
        actual = len(tok.encode(prompt, add_special_tokens=False))
        dt, body, err = post(
            args.base_url, "/v1/completions",
            {"model": args.model, "prompt": prompt, "max_tokens": 48, "temperature": 0.0},
            args.timeout,
        )
        if err:
            log(f"  ctx={n:>6} ({actual:>6} tok)  ERROR after {dt:.1f}s: {err}")
            results["needle"].append({"ctx": n, "error": err})
            continue
        text = body["choices"][0]["text"]
        found = NEEDLE_CODE in text
        ur = unique_ratio(text)
        log(f"  ctx={n:>6} ({actual:>6} tok)  {dt:7.1f}s  needle={'HIT ' if found else 'MISS'}  "
            f"uniq={ur:.2f}  {text.strip()[:70]!r}")
        results["needle"].append(
            {"ctx": n, "actual_tokens": actual, "latency_s": dt,
             "needle_found": found, "unique_ratio": ur, "text": text[:300]}
        )

    # ---- B. decode rate by slope -------------------------------------------
    log("\n" + "=" * 68)
    log(f"B. DECODE RATE AT {args.ctx} CONTEXT (slope method)")
    log("=" * 68)
    prompt = make_needle_prompt(tok, args.ctx)
    pts = []
    for n_out in (256, 768):
        dt, body, err = post(
            args.base_url, "/v1/completions",
            {"model": args.model, "prompt": prompt, "max_tokens": n_out,
             "min_tokens": n_out, "ignore_eos": True, "temperature": 0.0},
            args.timeout,
        )
        if err:
            log(f"  out={n_out:>4}  ERROR after {dt:.1f}s: {err}")
            continue
        got = body.get("usage", {}).get("completion_tokens")
        log(f"  out={n_out:>4} (got {got})  total={dt:7.1f}s")
        pts.append((got or n_out, dt))

    results["decode"] = {}
    if len(pts) == 2:
        (n1, t1), (n2, t2) = pts
        tpot = (t2 - t1) / (n2 - n1)
        prefill = t1 - n1 * tpot
        budget_32k = prefill + 32000 * tpot
        results["decode"] = {
            "tpot_s": tpot, "prefill_s": prefill, "projected_32k_s": budget_32k,
        }
        log(f"\n  TPOT              {tpot*1000:8.1f} ms/token")
        log(f"  prefill ({args.ctx})  {prefill:8.1f} s")
        log(f"  => 32000 tokens   {budget_32k:8.0f} s   "
            f"({'FITS' if budget_32k < 1800 else 'EXCEEDS'} Cohere's 1800s budget)")
        log(f"  need <56 ms/tok for 1800s; we are at {tpot*1000:.1f} "
            f"({tpot*1000/56.1:.2f}x budget)")

    # ---- C. concurrency scaling --------------------------------------------
    log("\n" + "=" * 68)
    log(f"C. CONCURRENCY SCALING AT {args.ctx} CONTEXT (256 tok out)")
    log("=" * 68)
    results["concurrency"] = []
    n_out = 256
    for conc in (1, 4, 8, 16):
        payload = {"model": args.model, "prompt": prompt, "max_tokens": n_out,
                   "min_tokens": n_out, "ignore_eos": True, "temperature": 0.0}
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=conc) as ex:
            out = list(ex.map(
                lambda _: post(args.base_url, "/v1/completions", payload, args.timeout),
                range(conc)))
        wall = time.perf_counter() - t0
        lats = [d for d, b, e in out if e is None]
        fails = sum(1 for _, _, e in out if e is not None)
        if not lats:
            log(f"  conc={conc:>3}  ALL {conc} FAILED")
            results["concurrency"].append({"concurrency": conc, "failed": fails})
            continue
        agg = len(lats) * n_out / wall
        log(f"  conc={conc:>3}  wall={wall:7.1f}s  med_lat={statistics.median(lats):7.1f}s  "
            f"agg={agg:8.1f} tok/s  ok={len(lats)}/{conc}")
        results["concurrency"].append(
            {"concurrency": conc, "wall_s": wall,
             "median_latency_s": statistics.median(lats),
             "aggregate_out_tok_s": agg, "ok": len(lats), "failed": fails}
        )

    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
        log(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
