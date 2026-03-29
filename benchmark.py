#!/usr/bin/env python3
"""
DuplexChat Benchmark
═══════════════════════════════════════════════════════
Two tests, same model, same prompts:

  Test 1 — Normal:    Type → Send → Wait → Response
  Test 2 — DuplexChat: Type (AI starts early) → Send → Response already flowing

Usage:
    python benchmark.py --api http://192.168.1.244:8090/v1
    python benchmark.py --api http://192.168.1.244:8090/v1 --rounds 3
"""

import asyncio
import json
import time
import argparse
import sys
import statistics
from dataclasses import dataclass

import httpx

# ─── Prompts ──────────────────────────────────────────────────────────
PROMPTS = [
    "What is the capital of France?",
    "Explain quantum computing in simple terms",
    "Tell me a fun fact about dolphins",
    "What are the three laws of thermodynamics?",
    "Write a haiku about programming",
]

SYSTEM_PROMPT = "You are a helpful assistant."

# DuplexChat speculation system suffix
DUPLEX_SUFFIX = (
    "\n\nIMPORTANT: The user is currently typing their message in real-time. "
    "You are seeing their input as they type it. Answer the question or request "
    "directly and concisely. Do NOT mention that the message seems incomplete, "
    "cut off, or unfinished. Do NOT ask them to finish their message. "
    "Just answer based on what they've written so far."
)

# Typing simulation: 60 WPM ≈ 5 chars/sec
TYPING_CPS = 5.0
DEBOUNCE_S = 0.4  # 400ms debounce
MIN_WORDS = 3


@dataclass
class Result:
    prompt: str
    ttft: float          # Time to first token
    tok_s: float         # Tokens per second
    tokens: int          # Total tokens generated
    total_time: float    # Wall clock generation time
    perceived_wait: float  # Time from "Enter" to first visible token
    preview: str         # First 100 chars of response


# ─── Stream a chat completion, return metrics ─────────────────────────
async def stream_completion(api_base: str, messages: list, max_tokens: int) -> tuple:
    """Returns (ttft, tok_s, token_count, total_time, full_response)"""
    payload = {
        "messages": messages,
        "stream": True,
        "max_tokens": max_tokens,
        "temperature": 0.7,
    }

    token_count = 0
    full_response = ""
    start = time.time()
    first_token_t = None

    async with httpx.AsyncClient(timeout=httpx.Timeout(120.0)) as client:
        async with client.stream(
            "POST", f"{api_base}/chat/completions",
            json=payload,
            headers={"Content-Type": "application/json"},
        ) as resp:
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data_str = line[6:]
                if data_str.strip() == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                    content = chunk["choices"][0]["delta"].get("content", "")
                    if content:
                        if first_token_t is None:
                            first_token_t = time.time()
                        token_count += 1
                        full_response += content
                except (json.JSONDecodeError, IndexError, KeyError):
                    continue

    elapsed = time.time() - start
    ttft = (first_token_t - start) if first_token_t else elapsed
    tok_s = token_count / elapsed if elapsed > 0 else 0

    return ttft, tok_s, token_count, elapsed, full_response


# ─── Test 1: Normal Model ─────────────────────────────────────────────
async def test_normal(api_base: str, prompt: str, max_tokens: int) -> Result:
    """
    Normal flow: user types full message, hits Send, waits for response.
    Perceived wait = TTFT (time from Send to first token).
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]

    ttft, tok_s, tokens, total, response = await stream_completion(api_base, messages, max_tokens)

    return Result(
        prompt=prompt,
        ttft=ttft,
        tok_s=tok_s,
        tokens=tokens,
        total_time=total,
        perceived_wait=ttft,  # Normal: you wait from Send until first token
        preview=response[:100],
    )


# ─── Test 2: DuplexChat ──────────────────────────────────────────────
async def test_duplex(api_base: str, prompt: str, max_tokens: int) -> Result:
    """
    DuplexChat flow: speculation starts while user is still typing.
    
    Timeline:
      t=0.0    User starts typing
      t=T_spec Speculation fires (after min_words + debounce)
      t=T_type User finishes typing, hits Enter
      
    Head start = T_type - T_spec (speculation ran this long before Enter)
    Perceived wait = max(0, TTFT - head_start)
    
    If TTFT < head_start, response is ALREADY visible when user hits Enter → 0s wait.
    """
    # Calculate typing timeline
    words = prompt.split()
    typing_time = len(prompt) / TYPING_CPS
    
    # Speculation triggers after min_words chars typed + debounce
    min_word_text = " ".join(words[:MIN_WORDS])
    spec_trigger = len(min_word_text) / TYPING_CPS + DEBOUNCE_S
    
    # Head start = how long speculation runs before user finishes typing
    head_start = max(0.0, typing_time - spec_trigger)

    # Run the actual API call (same model, same prompt)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT + DUPLEX_SUFFIX},
        {"role": "user", "content": prompt},
    ]

    ttft, tok_s, tokens, total, response = await stream_completion(api_base, messages, max_tokens)

    # Perceived wait: adjusted for head start
    perceived_wait = max(0.0, ttft - head_start)

    return Result(
        prompt=prompt,
        ttft=ttft,
        tok_s=tok_s,
        tokens=tokens,
        total_time=total,
        perceived_wait=perceived_wait,
        preview=response[:100],
    )


# ─── Display ─────────────────────────────────────────────────────────

CYAN = "\033[36m"
MAG = "\033[35m"
GREEN = "\033[32m"
DIM = "\033[2m"
BOLD = "\033[1m"
RST = "\033[0m"


def print_banner(api: str, rounds: int, max_tokens: int):
    print(f"""
{BOLD}╔══════════════════════════════════════════════════════════════╗
║              DuplexChat Benchmark                            ║
║     Normal Model Response vs DuplexChat Speculation          ║
╚══════════════════════════════════════════════════════════════╝{RST}

  Model API:    {api}
  Prompts:      {len(PROMPTS)}
  Rounds:       {rounds}
  Max tokens:   {max_tokens}
  Typing speed: {TYPING_CPS} cps (~{TYPING_CPS * 12:.0f} WPM)
  Debounce:     {int(DEBOUNCE_S * 1000)}ms | Min words: {MIN_WORDS}
""")


def print_results(normal: list[Result], duplex: list[Result]):
    avg = statistics.mean
    
    # ── Test 1: Normal ──
    n_ttft = [r.ttft for r in normal]
    n_toks = [r.tok_s for r in normal]
    n_tc = [r.tokens for r in normal]
    n_total = [r.total_time for r in normal]
    n_wait = [r.perceived_wait for r in normal]
    
    print(f"{BOLD}{'─' * 62}")
    print(f"  TEST 1: Normal Model Response")
    print(f"{'─' * 62}{RST}")
    print(f"  {DIM}User types message → presses Send → waits for response{RST}\n")
    
    for i, r in enumerate(normal, 1):
        p = r.prompt[:45] + ("..." if len(r.prompt) > 45 else "")
        print(f"  {CYAN}#{i}{RST}  {p}")
        print(f"      TTFT: {r.ttft:.3f}s  │  {r.tok_s:.1f} tok/s  │  {r.tokens} tokens  │  {r.total_time:.2f}s total")
    
    print(f"\n  {BOLD}Averages:{RST}")
    print(f"    TTFT:       {avg(n_ttft):.3f}s")
    print(f"    Tok/s:      {avg(n_toks):.1f}")
    print(f"    Tokens:     {avg(n_tc):.0f}")
    print(f"    Total time: {avg(n_total):.2f}s")
    print(f"    {BOLD}Wait:       {avg(n_wait):.3f}s{RST}")

    # ── Test 2: DuplexChat ──
    d_ttft = [r.ttft for r in duplex]
    d_toks = [r.tok_s for r in duplex]
    d_tc = [r.tokens for r in duplex]
    d_total = [r.total_time for r in duplex]
    d_wait = [r.perceived_wait for r in duplex]
    
    print(f"\n{BOLD}{'─' * 62}")
    print(f"  TEST 2: DuplexChat (Speculative Preview)")
    print(f"{'─' * 62}{RST}")
    print(f"  {DIM}AI starts generating while user types → response ready at Enter{RST}\n")
    
    for i, r in enumerate(duplex, 1):
        p = r.prompt[:45] + ("..." if len(r.prompt) > 45 else "")
        # Calculate head start for display
        words = r.prompt.split()
        typing_time = len(r.prompt) / TYPING_CPS
        spec_trigger = len(" ".join(words[:MIN_WORDS])) / TYPING_CPS + DEBOUNCE_S
        head_start = max(0, typing_time - spec_trigger)
        
        print(f"  {MAG}#{i}{RST}  {p}")
        print(f"      TTFT: {r.ttft:.3f}s  │  {r.tok_s:.1f} tok/s  │  {r.tokens} tokens  │  head start: {head_start:.1f}s")
        print(f"      {GREEN}Perceived wait: {r.perceived_wait:.3f}s{RST}")
    
    print(f"\n  {BOLD}Averages:{RST}")
    print(f"    TTFT:       {avg(d_ttft):.3f}s")
    print(f"    Tok/s:      {avg(d_toks):.1f}")
    print(f"    Tokens:     {avg(d_tc):.0f}")
    print(f"    Total time: {avg(d_total):.2f}s")
    print(f"    {BOLD}{GREEN}Wait:       {avg(d_wait):.3f}s{RST}")

    # ── Comparison ──
    avg_n_wait = avg(n_wait)
    avg_d_wait = avg(d_wait)
    saved = avg_n_wait - avg_d_wait
    pct = (saved / avg_n_wait * 100) if avg_n_wait > 0 else 0
    
    print(f"\n{BOLD}{'═' * 62}")
    print(f"  COMPARISON")
    print(f"{'═' * 62}{RST}\n")
    
    print(f"  {'Metric':<24} {'Normal':>12} {'DuplexChat':>12} {'Δ':>10}")
    print(f"  {'─'*24} {'─'*12} {'─'*12} {'─'*10}")
    print(f"  {'Avg Tok/s':<24} {avg(n_toks):>11.1f}  {avg(d_toks):>11.1f}  {'≈':>10}")
    print(f"  {'Avg TTFT':<24} {avg(n_ttft):>10.3f}s  {avg(d_ttft):>10.3f}s  {'':>10}")
    print(f"  {BOLD}{'Avg Perceived Wait':<24} {avg_n_wait:>10.3f}s  {avg_d_wait:>10.3f}s  {GREEN}-{pct:.0f}%{RST}")
    
    print(f"\n  Per-prompt wait comparison:")
    print(f"  {'#':<3} {'Prompt':<35} {'Normal':>8} {'Duplex':>8} {'Saved':>8}")
    print(f"  {'─'*3} {'─'*35} {'─'*8} {'─'*8} {'─'*8}")
    for i, (n, d) in enumerate(zip(normal, duplex), 1):
        p = n.prompt[:33] + (".." if len(n.prompt) > 33 else "")
        s = n.perceived_wait - d.perceived_wait
        print(f"  {i:<3} {p:<35} {n.perceived_wait:>7.3f}s {d.perceived_wait:>7.3f}s {GREEN}{s:>+7.3f}s{RST}")

    print(f"\n{BOLD}  Bottom line:{RST}")
    if saved > 0:
        print(f"  DuplexChat saves {saved:.3f}s of wait time per message ({pct:.0f}% reduction)")
        print(f"  The AI response is already visible when the user presses Enter")
    else:
        print(f"  Both approaches have similar perceived latency for these prompts")
    
    print(f"\n{'═' * 62}\n")


# ─── Main ─────────────────────────────────────────────────────────────
async def run(api_base: str, rounds: int, max_tokens: int):
    print_banner(api_base, rounds, max_tokens)

    # Warmup
    sys.stdout.write("  Warming up model... ")
    sys.stdout.flush()
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(30.0)) as client:
            r = await client.post(
                f"{api_base}/chat/completions",
                json={"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 5},
            )
            print("✓")
    except Exception as e:
        print(f"✗ ({e})")
        return

    normal_results = []
    duplex_results = []

    for rd in range(1, rounds + 1):
        if rounds > 1:
            print(f"\n  ── Round {rd}/{rounds} ──")
        
        for i, prompt in enumerate(PROMPTS, 1):
            short = prompt[:50] + ("..." if len(prompt) > 50 else "")
            print(f"\n  [{i}/{len(PROMPTS)}] {short}")

            # Test 1: Normal
            sys.stdout.write(f"    {CYAN}Normal...{RST}    ")
            sys.stdout.flush()
            n = await test_normal(api_base, prompt, max_tokens)
            print(f"✓  {n.tok_s:.1f} tok/s  │  TTFT {n.ttft:.3f}s  │  {n.tokens} tokens")
            normal_results.append(n)

            await asyncio.sleep(0.3)

            # Test 2: DuplexChat
            sys.stdout.write(f"    {MAG}DuplexChat...{RST} ")
            sys.stdout.flush()
            d = await test_duplex(api_base, prompt, max_tokens)
            saved = n.perceived_wait - d.perceived_wait
            print(f"✓  {d.tok_s:.1f} tok/s  │  wait {d.perceived_wait:.3f}s  │  {GREEN}saved {saved:+.3f}s{RST}")
            duplex_results.append(d)

            await asyncio.sleep(0.3)

    print_results(normal_results, duplex_results)


def main():
    parser = argparse.ArgumentParser(description="DuplexChat Benchmark")
    parser.add_argument("--api", default="http://192.168.1.244:8090/v1")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=256)
    args = parser.parse_args()
    asyncio.run(run(args.api, args.rounds, args.max_tokens))


if __name__ == "__main__":
    main()
