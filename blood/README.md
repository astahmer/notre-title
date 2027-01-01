# notre-title in Blood

The same title model run by a program written in [Blood](https://github.com/anomalyco/blood) (v0.0.30) on
[bloodspark](https://github.com/gl00mt1t4n/bloodspark), a Blood tensor library, instead of ONNX Runtime. It is a
measured trial: the ONNX build stays the one to use.

What it holds:

- `convert.py` turns the model's safetensors weights into bloodspark's BSPK file (full precision, 944 MB).
- `ops.blood` and `model.blood`: T5's encoder and decoder with relative position bias, cross-attention and a key and
  value cache, so each decoder step reads one new token.
- `beam.blood`, `vocab.blood` and `picker.blood`: the 4-beam search, the SentencePiece decode and the title picker,
  ports of `python/notre_title.py` and `python/picker.py`.
- `run.blood`: `check` (writes what the comparisons read), `bench` (times the encoder and the decode apart) and
  `picker` (the picker alone over fixture cases). Its header gives the file formats.
- `ref.py`, `ref_beam.py`, `prep_1b.py`: the PyTorch reference and the input files; `compare.py`, `compare_beam.py`,
  `bench_stats.py`: the comparisons and the timing summary.

## Build and check

bloodspark must sit in `bloodspark/` inside this folder (a path dependency); `sync.sh` copies the folder to a build
host and mirrors a bloodspark clone in.

```sh
python convert.py path/to/model t5.bspk
python ref.py path/to/model ../data/test.jsonl ref 20
python ref_beam.py path/to/model ../data/test.jsonl ref 20
python prep_1b.py path/to/model ../data/test.jsonl picker.json . 20
blood build notre_t5.run.main --release -o notre-t5-run
./notre-t5-run check t5.bspk ref.cases.bin ref.beam.cases.bin msgs.bin pieces.bin out
python compare.py ref out && python compare_beam.py ref out
./notre-t5-run picker picker.bin
```

`picker.json` is the picker fixture of NOTREcode's local titles plugin (`plugins/title-local/test/fixtures/picker.json`):
invented messages and hand cases with the title `python/picker.py` picks.

## Results

On 20 invented messages of `data/test.jsonl`, on an Apple M1 Pro:

| | Result |
|---|---|
| Encoder output against PyTorch | within 1.4e-6 |
| Logits against PyTorch | within 3.2e-5 |
| Greedy titles | 20 of 20 the same |
| 4-beam candidates, same order | 20 of 20 |
| Picked title and its checks | 20 of 20 |
| Picker alone, fixture cases | 38 of 38 |

| Build | 4 beams | 1 beam | On disk |
|---|---|---|---|
| Blood, full precision | 2.18 s | 1.38 s | 944 MB + 0.5 MB program |
| ONNX, 8-bit weights | 0.38 s | — | 264 MB |
| PyTorch, full precision | 0.71 s | 0.36 s | 990 MB |

Seconds per title on one thread, on a shared machine. Each decoder step reads the whole decoder's weights (about
550 MB at full precision), so the decode is bound by memory bandwidth: 4 beams cost only 1.8 times one beam, and
8-bit weights are the next step, not faster arithmetic.

Limits: Blood reads full-precision weights only, so the gap to the ONNX build mixes precision and runtime; the encoder
runs once per title and is in the time.
