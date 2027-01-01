#!/usr/bin/env python3
"""Summarise a `bench` run of notre-t5-run: mean, min and max per title.

usage: bench_stats.py <bench.log> [<bench.log> …]

Each line is `run,case,ids,enc_ns,greedy_ns,beam_ns,greedy_tokens,beam_candidates`.
A title's time is the encoder plus the decode, so the sum is what the ONNX
figure (encoder and decoder together, per title) is compared with.
"""

import statistics
import sys
from pathlib import Path


def load(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or not line[0].isdigit():
            continue
        parts = line.split(',')
        if len(parts) != 8:
            continue
        run, case, ids, enc, greedy, beam, tokens, candidates = parts
        rows.append(
            {
                'run': int(run),
                'case': int(case),
                'ids': int(ids),
                'enc': int(enc) / 1e9,
                'greedy': int(greedy) / 1e9,
                'beam': int(beam) / 1e9,
                'tokens': int(tokens),
                'candidates': int(candidates),
            }
        )
    return rows


def summarise(label, values):
    mean = statistics.fmean(values)
    return f'{label}: mean {mean:.3f} s, min {min(values):.3f} s, max {max(values):.3f} s'


def main():
    rows = []
    for path in sys.argv[1:]:
        rows.extend(load(path))
    if not rows:
        raise SystemExit('no rows')

    runs = sorted({row['run'] for row in rows})
    cases = sorted({row['case'] for row in rows})
    print(f'{len(rows)} titles: {len(cases)} cases x {len(runs)} runs')

    encoders = [row['enc'] for row in rows]
    greedy = [row['enc'] + row['greedy'] for row in rows]
    beams = [row['enc'] + row['beam'] for row in rows]

    print(summarise('encoder', encoders))
    print(summarise('greedy decode', [row['greedy'] for row in rows]))
    print(summarise('4-beam decode', [row['beam'] for row in rows]))
    print(summarise('greedy title (encoder + decode)', greedy))
    print(summarise('4-beam title (encoder + decode)', beams))

    print()
    print('per case (mean over runs, encoder + decode):')
    for case in cases:
        mine = [row for row in rows if row['case'] == case]
        ids = mine[0]['ids']
        print(
            f'  case {case:2d} {ids:3d} ids: greedy {statistics.fmean([r["enc"] + r["greedy"] for r in mine]):.3f} s,'
            f' 4 beams {statistics.fmean([r["enc"] + r["beam"] for r in mine]):.3f} s'
        )

    print()
    print(f'tokens: greedy {min(r["tokens"] for r in rows)}..{max(r["tokens"] for r in rows)}'
          f' | candidates {sorted({r["candidates"] for r in rows})}')


if __name__ == '__main__':
    main()
