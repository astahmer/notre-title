#!/usr/bin/env python3
"""Write the PyTorch reference for the Blood forward pass, plus the case file.

For the first N invented messages of the message file:

  * tokenize 'title: ' + text, truncate to 200 tokens, append EOS,
  * run the encoder, dump its last hidden state,
  * greedy-decode a title (argmax, at most 24 tokens, stop on EOS),
  * build a 5-token decoder input: the start token, then the first four tokens
    of PyTorch's own greedy title,
  * run the decoder on it and dump the logits.

usage: ref.py <model-dir> <messages.jsonl> <out-prefix> [count]
"""

import json
import struct
import sys
from pathlib import Path

import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer

PROMPT = "title: "
MAX_INPUT_TOKENS = 200
MAX_TITLE_TOKENS = 24
DECODER_PREFIX_TOKENS = 4
EOS = 1
START = 0


def write_cases(path, enc_ids, dec_ids):
    with open(path, "wb") as fh:
        fh.write(struct.pack("<I", len(enc_ids)))
        for enc, dec in zip(enc_ids, dec_ids):
            fh.write(struct.pack("<I", len(enc)))
            fh.write(struct.pack("<" + "Q" * len(enc), *enc))
            fh.write(struct.pack("<I", len(dec)))
            fh.write(struct.pack("<" + "Q" * len(dec), *dec))


def write_greedy(path, titles):
    with open(path, "wb") as fh:
        fh.write(struct.pack("<I", len(titles)))
        for title in titles:
            fh.write(struct.pack("<I", len(title)))
            fh.write(struct.pack("<" + "Q" * len(title), *title))


def main():
    model_dir = Path(sys.argv[1])
    messages_path = Path(sys.argv[2])
    out_prefix = Path(sys.argv[3])
    count = int(sys.argv[4]) if len(sys.argv) > 4 else 20

    torch.set_num_threads(1)
    torch.manual_seed(0)

    tokenizer = T5Tokenizer.from_pretrained(model_dir)
    model = T5ForConditionalGeneration.from_pretrained(model_dir, torch_dtype=torch.float32).eval()

    messages = []
    with open(messages_path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                messages.append(json.loads(line))
    messages = messages[:count]

    enc_ids_batch = []
    enc_out_batch = []
    logit_batch = []
    dec_ids_batch = []
    titles = []

    for message in messages:
        ids = tokenizer(PROMPT + message["text"], truncation=True, max_length=MAX_INPUT_TOKENS)["input_ids"]
        ids = ids + [EOS]
        input_ids = torch.tensor([ids], dtype=torch.long)

        with torch.no_grad():
            encoded = model.encoder(input_ids=input_ids).last_hidden_state
            generated = model.generate(
                input_ids,
                max_new_tokens=MAX_TITLE_TOKENS,
                num_beams=1,
                do_sample=False,
                eos_token_id=EOS,
                pad_token_id=EOS,
            )
            title = generated[0, 1:].tolist()
            if EOS in title:
                title = title[: title.index(EOS)]

            decoder_ids = [START] + title[:DECODER_PREFIX_TOKENS]
            decoder_input = torch.tensor([decoder_ids], dtype=torch.long)
            from transformers.modeling_outputs import BaseModelOutput

            logits = model(
                decoder_input_ids=decoder_input,
                encoder_outputs=BaseModelOutput(last_hidden_state=encoded),
            ).logits

        enc_ids_batch.append(ids)
        dec_ids_batch.append(decoder_ids)
        enc_out_batch.append(encoded.reshape(-1).numpy())
        logit_batch.append(logits.reshape(-1).numpy())
        titles.append(title)

    import numpy as np

    enc_all = np.concatenate(enc_out_batch).astype("<f4")
    logits_all = np.concatenate(logit_batch).astype("<f4")
    Path(f"{out_prefix}.enc.bin").write_bytes(enc_all.tobytes())
    Path(f"{out_prefix}.logits.bin").write_bytes(logits_all.tobytes())
    write_cases(f"{out_prefix}.cases.bin", enc_ids_batch, dec_ids_batch)
    write_greedy(f"{out_prefix}.greedy.bin", titles)

    lengths = [len(x) for x in enc_ids_batch]
    print(
        f"{len(messages)} messages | encoder tokens {min(lengths)}..{max(lengths)} | "
        f"enc floats {enc_all.size} | logit floats {logits_all.size} | "
        f"title tokens {[len(t) for t in titles]}"
    )


if __name__ == "__main__":
    main()
