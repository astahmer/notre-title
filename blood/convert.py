#!/usr/bin/env python3
"""Convert a T5 safetensors checkpoint into bloodspark's BSPK v1 format.

Offline: reads the safetensors header, streams tensor payloads, writes BSPK with
the SHA-256 trailer the format requires.

Two layout facts drive the mapping:

  * bloodspark stores a Linear weight as [in_features, out_features] so the
    forward pass is `x @ w` with no transpose, while PyTorch stores
    [out_features, in_features]. Every Linear weight is transposed here.
  * An nn.Embedding weight (the token table and the relative-position bucket
    table) is already [rows, dim] in both, so it is passed through untouched.

usage: convert.py <model-dir> <out.bspk>
"""

import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np

BSPK_MAGIC = b"BSPK"
BSPK_VERSION = 1
DTYPE_F32 = 0
DTYPE_F64 = 1


class SafetensorsReader:
    def __init__(self, path: Path):
        self.fh = open(path, "rb")
        (header_len,) = struct.unpack("<Q", self.fh.read(8))
        self.header = json.loads(self.fh.read(header_len))
        self.header.pop("__metadata__", None)
        self.data_start = 8 + header_len

    def keys(self):
        return sorted(self.header)

    def shape(self, name):
        return tuple(self.header[name]["shape"])

    def read(self, name):
        entry = self.header[name]
        if entry["dtype"] != "F32":
            raise SystemExit(f"{name}: expected F32, found {entry['dtype']}")
        begin, end = entry["data_offsets"]
        self.fh.seek(self.data_start + begin)
        raw = self.fh.read(end - begin)
        return np.frombuffer(raw, dtype="<f4").reshape(entry["shape"]).copy()


def linear(reader, name):
    """PyTorch [out, in] -> bloodspark [in, out]."""
    return np.ascontiguousarray(reader.read(name).T)


def rows_first(reader, name):
    """Embedding-style weight: same layout on both sides."""
    return np.ascontiguousarray(reader.read(name))


def build_tensor_list(reader, cfg):
    tensors = [
        ("emb", rows_first(reader, "shared.weight")),
        ("head", linear(reader, "lm_head.weight")),
        ("enc.norm", rows_first(reader, "encoder.final_layer_norm.weight")),
        ("enc.rel", rows_first(reader, "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight")),
        ("dec.norm", rows_first(reader, "decoder.final_layer_norm.weight")),
        ("dec.rel", rows_first(reader, "decoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight")),
    ]
    for i in range(cfg["num_layers"]):
        enc = f"encoder.block.{i}"
        tensors += [
            (f"enc.{i}.n1", rows_first(reader, f"{enc}.layer.0.layer_norm.weight")),
            (f"enc.{i}.q", linear(reader, f"{enc}.layer.0.SelfAttention.q.weight")),
            (f"enc.{i}.k", linear(reader, f"{enc}.layer.0.SelfAttention.k.weight")),
            (f"enc.{i}.v", linear(reader, f"{enc}.layer.0.SelfAttention.v.weight")),
            (f"enc.{i}.o", linear(reader, f"{enc}.layer.0.SelfAttention.o.weight")),
            (f"enc.{i}.n2", rows_first(reader, f"{enc}.layer.1.layer_norm.weight")),
            (f"enc.{i}.wi0", linear(reader, f"{enc}.layer.1.DenseReluDense.wi_0.weight")),
            (f"enc.{i}.wi1", linear(reader, f"{enc}.layer.1.DenseReluDense.wi_1.weight")),
            (f"enc.{i}.wo", linear(reader, f"{enc}.layer.1.DenseReluDense.wo.weight")),
        ]
        dec = f"decoder.block.{i}"
        tensors += [
            (f"dec.{i}.n1", rows_first(reader, f"{dec}.layer.0.layer_norm.weight")),
            (f"dec.{i}.self.q", linear(reader, f"{dec}.layer.0.SelfAttention.q.weight")),
            (f"dec.{i}.self.k", linear(reader, f"{dec}.layer.0.SelfAttention.k.weight")),
            (f"dec.{i}.self.v", linear(reader, f"{dec}.layer.0.SelfAttention.v.weight")),
            (f"dec.{i}.self.o", linear(reader, f"{dec}.layer.0.SelfAttention.o.weight")),
            (f"dec.{i}.n2", rows_first(reader, f"{dec}.layer.1.layer_norm.weight")),
            (f"dec.{i}.cross.q", linear(reader, f"{dec}.layer.1.EncDecAttention.q.weight")),
            (f"dec.{i}.cross.k", linear(reader, f"{dec}.layer.1.EncDecAttention.k.weight")),
            (f"dec.{i}.cross.v", linear(reader, f"{dec}.layer.1.EncDecAttention.v.weight")),
            (f"dec.{i}.cross.o", linear(reader, f"{dec}.layer.1.EncDecAttention.o.weight")),
            (f"dec.{i}.n3", rows_first(reader, f"{dec}.layer.2.layer_norm.weight")),
            (f"dec.{i}.wi0", linear(reader, f"{dec}.layer.2.DenseReluDense.wi_0.weight")),
            (f"dec.{i}.wi1", linear(reader, f"{dec}.layer.2.DenseReluDense.wi_1.weight")),
            (f"dec.{i}.wo", linear(reader, f"{dec}.layer.2.DenseReluDense.wo.weight")),
        ]
    return tensors


def build_meta(cfg):
    eps_bits = struct.unpack("<Q", struct.pack("<d", cfg["layer_norm_epsilon"]))[0]
    return [
        ("d_model", cfg["d_model"]),
        ("d_kv", cfg["d_kv"]),
        ("d_ff", cfg["d_ff"]),
        ("num_heads", cfg["num_heads"]),
        ("num_layers", cfg["num_layers"]),
        ("vocab_size", cfg["vocab_size"]),
        ("num_buckets", cfg["relative_attention_num_buckets"]),
        ("max_distance", cfg["relative_attention_max_distance"]),
        ("eos_id", cfg["eos_token_id"]),
        ("start_id", cfg["decoder_start_token_id"]),
        ("eps_bits", eps_bits),
        ("act_gelu_new", 1),
        ("feed_forward_gated", 1),
        ("tie_word_embeddings", 1 if cfg["tie_word_embeddings"] else 0),
    ]


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: convert.py <model-dir> <out.bspk>")
    model_dir = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    cfg = json.loads((model_dir / "config.json").read_text())
    if cfg.get("feed_forward_proj") != "gated-gelu":
        raise SystemExit(f"unexpected feed_forward_proj {cfg.get('feed_forward_proj')}")
    if cfg.get("dense_act_fn") not in (None, "gelu_new"):
        raise SystemExit(f"unexpected dense_act_fn {cfg.get('dense_act_fn')}")
    if cfg.get("scale_decoder_outputs"):
        raise SystemExit("scale_decoder_outputs is not handled by the Blood head")

    reader = SafetensorsReader(model_dir / "model.safetensors")
    meta = build_meta(cfg)
    tensors = build_tensor_list(reader, cfg)

    expected = len(tensors)
    digest = hashlib.sha256()
    written = 0
    with open(out_path, "wb") as out:

        def emit(chunk):
            nonlocal written
            out.write(chunk)
            digest.update(chunk)
            written += len(chunk)

        emit(BSPK_MAGIC)
        emit(struct.pack("<III", BSPK_VERSION, len(meta), len(tensors)))
        for key, value in meta:
            encoded = key.encode()
            emit(struct.pack("<I", len(encoded)))
            emit(encoded)
            emit(struct.pack("<Q", value))
        for name, array in tensors:
            encoded = name.encode()
            emit(struct.pack("<I", len(encoded)))
            emit(encoded)
            emit(bytes([DTYPE_F32, array.ndim]))
            emit(struct.pack("<" + "Q" * array.ndim, *array.shape))
            emit(np.ascontiguousarray(array, dtype="<f4").tobytes())
        out.write(digest.digest())

    total = written + 32
    print(f"wrote {out_path} : {total} bytes, {len(meta)} meta keys, {expected} tensors")
    assert expected == len(reader.keys()), "tensor count mismatch against the source"


if __name__ == "__main__":
    main()
