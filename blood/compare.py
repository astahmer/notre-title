#!/usr/bin/env python3
"""Compare Blood's output with the PyTorch reference and report the numbers.

usage: compare.py <ref-prefix> <blood-prefix>
"""

import struct
import sys
from pathlib import Path

import numpy as np


def read_f32(path):
    return np.frombuffer(Path(path).read_bytes(), dtype="<f4")


def read_greedy(path):
    raw = Path(path).read_bytes()
    (count,) = struct.unpack_from("<I", raw, 0)
    pos = 4
    out = []
    for _ in range(count):
        (n,) = struct.unpack_from("<I", raw, pos)
        pos += 4
        out.append(list(struct.unpack_from("<" + "Q" * n, raw, pos)))
        pos += 8 * n
    return out


def read_times(path):
    raw = Path(path).read_bytes()
    (count,) = struct.unpack_from("<I", raw, 0)
    pos = 4
    out = []
    for _ in range(count):
        (ns,) = struct.unpack_from("<Q", raw, pos)
        pos += 8
        out.append(ns)
    return out


def read_case_lengths(path):
    raw = Path(path).read_bytes()
    (count,) = struct.unpack_from("<I", raw, 0)
    pos = 4
    enc, dec = [], []
    for _ in range(count):
        (n,) = struct.unpack_from("<I", raw, pos)
        pos += 4 + 8 * n
        (m,) = struct.unpack_from("<I", raw, pos)
        pos += 4 + 8 * m
        enc.append(n)
        dec.append(m)
    return enc, dec


def segment_max_abs_diff(a, b, lengths, width):
    """Largest absolute difference per case, over the case's own slice."""
    pos = 0
    worst = 0.0
    per_case = []
    for length in lengths:
        span = length * width
        diff = float(np.max(np.abs(a[pos : pos + span] - b[pos : pos + span]))) if span else 0.0
        per_case.append(diff)
        worst = max(worst, diff)
        pos += span
    return worst, per_case


def main():
    ref = Path(sys.argv[1])
    blood = Path(sys.argv[2])

    enc_lengths, dec_lengths = read_case_lengths(f"{ref}.cases.bin")
    ref_enc = read_f32(f"{ref}.enc.bin")
    got_enc = read_f32(f"{blood}.enc.bin")
    ref_logits = read_f32(f"{ref}.logits.bin")
    got_logits = read_f32(f"{blood}.logits.bin")

    print(f"encoder floats {ref_enc.size} vs {got_enc.size}")
    print(f"logit floats {ref_logits.size} vs {got_logits.size}")
    if ref_enc.size != got_enc.size or ref_logits.size != got_logits.size:
        raise SystemExit("size mismatch: cannot compare")

    vocab = ref_logits.size // sum(dec_lengths)
    enc_worst, enc_per_case = segment_max_abs_diff(ref_enc, got_enc, enc_lengths, 768)
    logit_worst, logit_per_case = segment_max_abs_diff(ref_logits, got_logits, dec_lengths, vocab)

    print(f"decoder logits per token: {vocab}")
    print(f"encoder max abs diff: {enc_worst:.3e}  (limit 1e-4)")
    print(f"logits  max abs diff: {logit_worst:.3e}  (limit 1e-3)")
    print(f"encoder worst case: {max(enc_per_case):.3e} at case {enc_per_case.index(max(enc_per_case))}")
    print(f"logits worst case:  {max(logit_per_case):.3e} at case {logit_per_case.index(max(logit_per_case))}")

    ref_titles = read_greedy(f"{ref}.greedy.bin")
    got_titles = read_greedy(f"{blood}.greedy.bin")
    same = 0
    for index, (a, b) in enumerate(zip(ref_titles, got_titles)):
        if a == b:
            same += 1
        else:
            first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            print(f"  case {index}: differs at token {first}: torch {a} vs blood {b}")
    print(f"greedy titles identical: {same}/{len(ref_titles)}")

    try:
        times = read_times(f"{blood}.time.bin")
    except FileNotFoundError:
        return
    mean_ms = 1000.0 * sum(times) / len(times) / 1e9
    print(f"one greedy title: mean {mean_ms:.1f} ms over {len(times)} runs "
          f"(min {min(times) / 1e6:.1f} ms, max {max(times) / 1e6:.1f} ms)")

    ok = enc_worst <= 1e-4 and logit_worst <= 1e-3 and same == len(ref_titles)
    print("PASS" if ok else "FAIL")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
