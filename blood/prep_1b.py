#!/usr/bin/env python3
"""Write the three input files stage 1b reads, from files that already exist.

  pieces.bin  the SentencePiece piece table of `spiece.model`, in id order, as
              `u32 count` then per id `u32 kind, u32 byte length, UTF-8`
  msgs.bin    the messages the beam cases were built from, as `u32 count` then
              per message `u32 byte length, UTF-8`
  picker.bin  the picker fixture, as `u32 count` then per case
              `u32 k, k * (u32 length, UTF-8)`, the message, the expected title,
              `u8 passed`

usage: prep_1b.py <model-dir> <messages.jsonl> <picker.json> <out-dir> [count]
"""

import json
import struct
import sys
from pathlib import Path

FIELD_PIECE = 1
FIELD_SCORE = 2
FIELD_TYPE = 3


def varint(raw, at):
    value = 0
    shift = 0
    while True:
        byte = raw[at]
        at += 1
        value += (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, at
        shift += 7


def read_pieces(path):
    """Fields 1 (piece), 2 (score) and 3 (type) of every SentencePiece of a ModelProto."""
    raw = Path(path).read_bytes()
    pieces = []
    at = 0
    while at < len(raw):
        key, at = varint(raw, at)
        field, wire = key >> 3, key & 7
        if wire == 2:
            length, at = varint(raw, at)
            body = raw[at : at + length]
            at += length
            if field != FIELD_PIECE:
                continue
            piece, score, kind = b'', 0.0, 1
            inner = 0
            while inner < len(body):
                ikey, inner = varint(body, inner)
                ifield, iwire = ikey >> 3, ikey & 7
                if ifield == 1 and iwire == 2:
                    ilen, inner = varint(body, inner)
                    piece = body[inner : inner + ilen]
                    inner += ilen
                elif ifield == FIELD_SCORE and iwire == 5:
                    (score,) = struct.unpack_from('<f', body, inner)
                    inner += 4
                elif ifield == FIELD_TYPE and iwire == 0:
                    kind, inner = varint(body, inner)
                elif iwire == 0:
                    _, inner = varint(body, inner)
                elif iwire == 1:
                    inner += 8
                elif iwire == 5:
                    inner += 4
                elif iwire == 2:
                    ilen, inner = varint(body, inner)
                    inner += ilen
                else:
                    raise SystemExit(f'unknown wire type {iwire}')
            pieces.append((kind, piece))
        elif wire == 0:
            _, at = varint(raw, at)
        elif wire == 1:
            at += 8
        elif wire == 5:
            at += 4
        else:
            raise SystemExit(f'unknown wire type {wire}')
    return pieces


def write_text(buf, text):
    raw = text.encode()
    buf.extend(struct.pack('<I', len(raw)))
    buf.extend(raw)


def main():
    model_dir = Path(sys.argv[1])
    messages_path = Path(sys.argv[2])
    picker_path = Path(sys.argv[3])
    out = Path(sys.argv[4])
    count = int(sys.argv[5]) if len(sys.argv) > 5 else 20

    pieces = read_pieces(model_dir / 'spiece.model')
    buf = struct.pack('<I', len(pieces))
    for kind, piece in pieces:
        buf += struct.pack('<II', kind, len(piece))
        buf += piece
    (out / 'pieces.bin').write_bytes(buf)

    messages = []
    with open(messages_path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                messages.append(json.loads(line))
    messages = messages[:count]

    buf = bytearray(struct.pack('<I', len(messages)))
    for message in messages:
        write_text(buf, message['text'])
    (out / 'msgs.bin').write_bytes(bytes(buf))

    fixture = json.loads(picker_path.read_text())
    cases = fixture['cases']
    buf = bytearray(struct.pack('<I', len(cases)))
    for case in cases:
        buf.extend(struct.pack('<I', len(case['candidates'])))
        for candidate in case['candidates']:
            write_text(buf, candidate)
        write_text(buf, case['message'])
        write_text(buf, case['title'])
        buf.extend(bytes([1 if case['passed'] else 0]))
    (out / 'picker.bin').write_bytes(bytes(buf))

    kinds = {}
    for kind, _ in pieces:
        kinds[kind] = kinds.get(kind, 0) + 1
    print(
        f'pieces {len(pieces)} (kinds {kinds}) | messages {len(messages)} | picker cases {len(cases)}'
    )
    print(f'wrote {out}/pieces.bin {(out / "pieces.bin").stat().st_size} B, '
          f'{out}/msgs.bin {(out / "msgs.bin").stat().st_size} B, '
          f'{out}/picker.bin {(out / "picker.bin").stat().st_size} B')


if __name__ == '__main__':
    main()
