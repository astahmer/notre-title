#!/usr/bin/env python3
"""Compare the beam search and the picker with the reference, candidate by candidate.

usage: compare_beam.py <ref-prefix> <blood-prefix> [<ref-prefix>.beam.json]

Reads `<ref>.beam.bin` and `<blood>.beam.bin` (per case: the candidate ids, best
first) and, when the reference JSON is there, the picked titles of both sides.
Prints the candidate ids of every case that differs, then the counts.
"""

import json
import struct
import sys
from pathlib import Path


def read_beam(path):
    raw = Path(path).read_bytes()
    (count,) = struct.unpack_from('<I', raw, 0)
    pos = 4
    out = []
    for _ in range(count):
        (n,) = struct.unpack_from('<I', raw, pos)
        pos += 4
        case = []
        for _ in range(n):
            (length,) = struct.unpack_from('<I', raw, pos)
            pos += 4
            case.append(list(struct.unpack_from('<' + 'Q' * length, raw, pos)))
            pos += 8 * length
        out.append(case)
    return out


def read_picked(path):
    raw = Path(path).read_bytes()
    (count,) = struct.unpack_from('<I', raw, 0)
    pos = 4
    titles, passed = [], []
    for _ in range(count):
        (length,) = struct.unpack_from('<I', raw, pos)
        pos += 4
        titles.append(raw[pos : pos + length].decode())
        pos += length
        passed.append(raw[pos] != 0)
        pos += 1
    return titles, passed


def main():
    ref_prefix = Path(sys.argv[1])
    blood_prefix = Path(sys.argv[2])

    ref = read_beam(f'{ref_prefix}.beam.bin')
    got = read_beam(f'{blood_prefix}.beam.bin')
    if len(ref) != len(got):
        raise SystemExit(f'case count differs: {len(ref)} vs {len(got)}')

    same = 0
    same_order = 0
    for index, (a, b) in enumerate(zip(ref, got)):
        if a == b:
            same += 1
        else:
            if sorted(a) == sorted(b):
                same_order += 1
            first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            print(f'  case {index}: differs at candidate {first}')
            for i, (x, y) in enumerate(zip(a, b)):
                mark = ' ' if x == y else '*'
                print(f'   {mark} ref {x}')
                print(f'   {mark} got {y}')
    print(f'candidates identical, same order: {same}/{len(ref)}')
    if same_order:
        print(f'  of the differing cases, {same_order} hold the same candidates in another order')

    json_path = Path(f'{ref_prefix}.beam.json')
    if not json_path.exists():
        print('no reference JSON: picked titles not compared')
        return
    rows = json.loads(json_path.read_text())
    titles, passed = read_picked(f'{blood_prefix}.picked.bin')
    same_title = 0
    same_passed = 0
    for index, row in enumerate(rows):
        if titles[index] == row['picked']:
            same_title += 1
        else:
            print(f'  picked {index}: reference [{row["picked"]}] vs blood [{titles[index]}]')
        if passed[index] == row['passed']:
            same_passed += 1
    print(f'picked titles identical: {same_title}/{len(rows)}')
    print(f'passed flag identical: {same_passed}/{len(rows)}')

    ok = same == len(ref) and same_title == len(rows)
    print('PASS' if ok else 'FAIL')
    if not ok:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
