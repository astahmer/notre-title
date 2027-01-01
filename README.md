# notre-title

A small local model that names a chat from its first message. It is Google's open
[flan-t5-base](https://huggingface.co/google/flan-t5-base) (250 M weights, Apache-2.0) fine-tuned for one job,
exported to ONNX with 8-bit weights, and run on the CPU. It writes titles in English, French and a few other European
languages, and nothing leaves the machine.

<p align="center"><img src="card/desktop.png" width="640" alt="The notre-title card: what it is, size, speed, score and examples"></p>

| | |
|---|---|
| Size | 256 MB (encoder and decoder share one file of weights); about 190 MB zipped |
| Speed | 0.38 s a title on one CPU core, 0.18 s on four (Apple M1 Pro, 4 beams) |
| Quality | 6.01 of 10 from a blind judge, 0.754 of the score of a large agent model's titles (7.97), 10 % bad titles |

The weights are not published yet. This repository holds everything else: how to run and export the model, the
title picker, the invented test set, the blind judge and its results, so the numbers above can be checked and other
title models compared on the same ground.

## How it works

1. The first message is cut to 200 word pieces (its head and its tail when it is long) and prefixed with `title: `.
2. The encoder reads it once; the decoder writes up to 24 pieces with a beam search that keeps the 4 best drafts.
3. [`python/picker.py`](python/picker.py) keeps the first draft that passes four plain checks: the language is the
   message's, no unknown piece (`⁇`) is left once broken words are repaired from the message, no word repeats, and
   it fits in 60 characters.

```sh
pip install -r python/requirements.txt
python python/notre_title.py path/to/model "salut, le build casse depuis la mise à jour de node 22, tu peux regarder ?"
# Build casse depuis la mise à jour de node 22
python python/notre_title.py path/to/model --file data/test.jsonl > my-titles.jsonl
```

## How it was made

- **Teacher titles.** flan-t5-large was fine-tuned first and labelled a pool of invented messages; base was trained on
  the half of them the large model was surest of, then one more epoch on messages written like a person types them.
- **Tiny from-scratch models lost.** Models of 3.7 M to 18.6 M weights written from zero stayed well below: they do not
  know enough language. Starting from a pretrained model mattered more than any amount of the same data.
- **Export.** [`python/export.py`](python/export.py) writes 8-bit weights only (8-bit compute). The usual dynamic 8-bit,
  which also rounds the activations, changed most titles of this T5 model; weight-only 8-bit kept 17 of 20 the same as
  full precision and runs 2× faster than full precision.

## Also in Blood

[`blood/`](blood/) runs the same model in a program written in Blood, on the bloodspark tensor library: the same
titles as PyTorch on 20 test messages, nearly 6 times slower than the ONNX build for now (2.18 s against 0.38 s a title). A trial; the ONNX build
stays the one to use.

## The test set and the judge

[`data/test.jsonl`](data/test.jsonl) holds 175 invented first messages: about half typed like a person (typos,
pasted logs, several asks), half written like a lead agent's brief to a helper; 116 in English and 59 in French,
German, Spanish, Italian, Portuguese and Dutch. None was used in training. Nothing in it is a real conversation.

[`judge/judge.mjs`](judge/judge.mjs) asks a judge model to score every title 0–10 ("would the writer find this chat
again among fifty others a week later, and does the title say what they asked, correctly?") without telling it which
model wrote which title, in a fresh random order per message. Judges disagree on raw scores, so compare titles only
inside one run, as a share of a reference:

```sh
node judge/judge.mjs marks.json agent=data/titles/agent.jsonl notre=data/titles/notre-title-280mb.jsonl mine=my-titles.jsonl
# JUDGE_CMD picks the judge: any command that reads the prompt on stdin (default: claude -p --model haiku)
```

Results, one blind run with Claude Haiku, all 175 messages:

| Titles | Score | Share of agent | 3 or less | 6 or more |
|---|---|---|---|---|
| Large agent model | 7.97 | 1.000 | 0 % | 99 % |
| notre-title (8-bit ONNX + picker) | 6.01 | 0.754 | 10 % | 69 % |
| notre-title, full precision + picker | 5.91 | 0.742 | 12 % | 66 % |
| Base model without the picker | 5.62 | 0.705 | 14 % | 61 % |

In an earlier run with the same judge, [chat-title](https://github.com/letstri/chat-title) (464 k weights, picks words
out of the message) scored 0.52 of the agent: far smaller and faster, clearly weaker titles. The titles of each model
are in [`data/titles/`](data/titles/).

Where notre-title still slips: on long briefs it sometimes names the symptom instead of the ask, or the wrong task;
now and then it mangles a word.

## Licence

Code, test set and card: Apache-2.0. The base model is © Google, Apache-2.0.
