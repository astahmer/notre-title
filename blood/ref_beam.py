#!/usr/bin/env python3
"""The reference for stage 1b: the 4-beam search of beam.ts, on PyTorch.

Extends ref.py, which dumps one greedy title per message. Here the search is the
one plugins/title-local/src/beam.ts runs and python/notre_title.py of the
notre-title repository runs, step for step:

  * input is 'title: ' + the message cut at 4000 code points, at most 200 tokens
    (head 149 + tail 50) plus EOS,
  * 4 beams, at most 24 tokens, EOS ends a candidate, START opens each one,
  * the 2 * 4 best (score, word) pairs of a step are taken, a finished candidate
    is scored as its log probability divided by len(seq) with START counted,
  * the search stops once the 4 best finished titles all score at least the best
    open one,
  * candidates left open at the end are scored by len(seq) - 1,
  * the finished list is sorted best first, a stable sort, and cut to 4.

The tokenizer is SentencePiece itself (`sp.encode`, `sp.decode`), like
notre_title.py, so the ids and the surfaces are the ones the port must match.

usage: ref_beam.py <model-dir> <messages.jsonl> <out-prefix> [count]
writes <out-prefix>.beam.bin  (candidate ids, best first)
       <out-prefix>.beam.json (the same, as text, plus the picker's choice)
       <out-prefix>.beam.cases.bin (the encoder ids the beam reads)
"""

import json
import struct
import sys
from pathlib import Path

import numpy as np
import torch
from sentencepiece import SentencePieceProcessor
from transformers import T5ForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutput

PREFIX = 'title: '
MAX_IN = 200
MAX_OUT = 24
BEAMS = 4
MAX_CHARS = 4000
EOS, START = 1, 0


def input_ids(sp, text):
    """The ids beam.ts reads: head 3/4 and tail 1/4 of at most 199 tokens, then EOS."""
    ids = sp.encode(PREFIX + text[:MAX_CHARS])
    room = MAX_IN - 1
    head = room * 3 // 4
    if len(ids) > room:
        ids = ids[:head] + ids[-(room - head):]
    return ids + [EOS]


def top_pairs(flat, count):
    """The `count` best (score, flat index) pairs, best first; an equal score keeps the lower index first."""
    picked = np.sort(np.argpartition(-flat, count - 1)[:count])
    return picked[np.argsort(-flat[picked], kind='stable')]


def candidates(model, ids, beams=BEAMS):
    """Up to `beams` titles as (ids, text) pairs, best first (length-normalised log probability)."""
    x = torch.tensor([ids], dtype=torch.long)
    with torch.no_grad():
        hidden = model.encoder(input_ids=x).last_hidden_state.repeat(beams, 1, 1)
        sequences = [[START] for _ in range(beams)]
        scores = np.array([0.0] + [-1e9] * (beams - 1), dtype=np.float32)
        finished = []
        for _ in range(MAX_OUT):
            decoder_ids = torch.tensor(sequences, dtype=torch.long)
            logits = model(
                decoder_input_ids=decoder_ids,
                encoder_outputs=BaseModelOutput(last_hidden_state=hidden),
            ).logits[:, -1, :].numpy()
            logits = logits - logits.max(-1, keepdims=True)
            log_probabilities = logits - np.log(np.exp(logits).sum(-1, keepdims=True)) + scores[:, None]
            flat = log_probabilities.reshape(-1)
            next_scores, next_sequences = [], []
            for index in top_pairs(flat, 2 * beams):
                beam, word = divmod(int(index), log_probabilities.shape[1])
                score = float(flat[index])
                if word == EOS:
                    finished.append((score / len(sequences[beam]), sequences[beam][1:]))
                else:
                    next_scores.append(score)
                    next_sequences.append(sequences[beam] + [word])
                if len(next_sequences) == beams:
                    break
            best_open = next_scores[0] / len(next_sequences[0])
            if len(finished) >= beams:
                kept = sorted((title[0] for title in finished), reverse=True)
                if kept[beams - 1] >= best_open:
                    break
            scores = np.array(next_scores, dtype=np.float32)
            sequences = next_sequences
        if len(finished) < beams:
            for score, sequence in zip(scores, sequences):
                finished.append((float(score) / (len(sequence) - 1), sequence[1:]))
    finished.sort(key=lambda title: -title[0])
    return [title[1] for title in finished[:beams]]


def write_beam(path, all_ids):
    with open(path, 'wb') as fh:
        fh.write(struct.pack('<I', len(all_ids)))
        for ids in all_ids:
            fh.write(struct.pack('<I', len(ids)))
            for candidate in ids:
                fh.write(struct.pack('<I', len(candidate)))
                fh.write(struct.pack('<' + 'Q' * len(candidate), *candidate))


def write_cases(path, all_ids):
    with open(path, 'wb') as fh:
        fh.write(struct.pack('<I', len(all_ids)))
        for ids in all_ids:
            fh.write(struct.pack('<I', len(ids)))
            fh.write(struct.pack('<' + 'Q' * len(ids), *ids))


def main():
    model_dir = Path(sys.argv[1])
    messages_path = Path(sys.argv[2])
    out_prefix = Path(sys.argv[3])
    count = int(sys.argv[4]) if len(sys.argv) > 4 else 20

    torch.set_num_threads(1)
    torch.manual_seed(0)

    sp = SentencePieceProcessor(model_file=str(model_dir / 'spiece.model'))
    model = T5ForConditionalGeneration.from_pretrained(model_dir, torch_dtype=torch.float32).eval()

    messages = []
    with open(messages_path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                messages.append(json.loads(line))
    messages = messages[:count]

    sys.path.insert(0, str(Path(__file__).parent.parent / 'python'))
    from picker import pick

    enc_ids = [input_ids(sp, message['text']) for message in messages]
    beams = [candidates(model, ids) for ids in enc_ids]
    rows = []
    for message, ids, titles in zip(messages, enc_ids, beams):
        texts = [sp.decode(candidate).strip() for candidate in titles]
        picked, passed = pick(texts, message['text'])
        rows.append({
            'id': message['id'],
            'input_tokens': len(ids),
            'candidates': titles,
            'texts': texts,
            'picked': picked,
            'passed': passed,
        })

    write_beam(f'{out_prefix}.beam.bin', [row['candidates'] for row in rows])
    write_cases(f'{out_prefix}.beam.cases.bin', enc_ids)
    Path(f'{out_prefix}.beam.json').write_text(json.dumps(rows, ensure_ascii=False, indent=1))

    lengths = [len(ids) for ids in enc_ids]
    counts = [len(row['candidates']) for row in rows]
    print(
        f'{len(rows)} messages | input tokens {min(lengths)}..{max(lengths)} | '
        f'candidates {min(counts)}..{max(counts)} | '
        f'titles {[len(row["candidates"][0]) for row in rows]}'
    )
    for row in rows:
        print(f'  {row["id"]}: {row["texts"]}')
    print(f'picked: {[row["picked"] for row in rows]}')


if __name__ == '__main__':
    main()
