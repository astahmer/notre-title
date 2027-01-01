"""export.py CHECKPOINT OUT: turn a fine-tuned T5 checkpoint into the shipped 8-bit ONNX model.

1. optimum exports encoder, decoder and decoder-with-past in full precision.
2. Every matrix product gets 8-bit weights only (MatMulNBits, symmetric, blocks of 128, 8-bit compute).
   The usual dynamic 8-bit (weights and activations) changes most titles of a T5 model: do not use it.
3. The embedding tables get 8-bit weights (Gather).
4. Each decoder is quantized before the two are merged: quantizers skip merged subgraphs.
5. Tensors stored twice (the word table of encoder and decoder) go once into one shared weights file.

Check the output against the full-precision model on a few messages before trusting it.
Note: a checkpoint saved by a newer transformers may mark the output layer as tied to the embeddings while
holding a separate one; if titles come out as fluent nonsense, set "tie_word_embeddings": false in its config.json.
"""
import glob
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile

import onnx
from onnx.external_data_helper import set_external_data
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
from optimum.onnx import merge_decoders

BLOCK = 128
KEEP = ('spiece.model', 'config.json', 'generation_config.json')


def quantize(src, dst, tmp):
    q = MatMulNBitsQuantizer(onnx.load(src), bits=8, block_size=BLOCK, is_symmetric=True, accuracy_level=4)
    q.process()
    mid = os.path.join(tmp, 'nbits.onnx')
    q.model.save_model_to_file(mid, use_external_data_format=False)
    quantize_dynamic(mid, dst, weight_type=QuantType.QInt8, op_types_to_quantize=['Gather'])


def initializers(g):
    yield from g.initializer
    for node in g.node:
        for a in node.attribute:
            if a.type == onnx.AttributeProto.GRAPH:
                yield from initializers(a.g)
            for sg in a.graphs:
                yield from initializers(sg)


def share(folder):
    """Rewrites the two models of `folder` so identical tensors are stored once, in weights.bin."""
    names = ['encoder_model.onnx', 'decoder_model_merged.onnx']
    models = {n: onnx.load(os.path.join(folder, n)) for n in names}
    seen, offset = {}, 0
    with open(os.path.join(folder, 'weights.bin'), 'wb') as blob:
        for n, m in models.items():
            for t in initializers(m.graph):
                raw = t.raw_data
                if len(raw) < 1024:
                    continue
                key = hashlib.sha256(raw + str(t.data_type).encode() + str(list(t.dims)).encode()).hexdigest()
                if key not in seen:
                    pad = (-offset) % 4096
                    blob.write(b'\0' * pad)
                    offset += pad
                    blob.write(raw)
                    seen[key] = (offset, len(raw))
                    offset += len(raw)
                set_external_data(t, 'weights.bin', *seen[key])
                t.ClearField('raw_data')
    for n, m in models.items():
        onnx.save_model(m, os.path.join(folder, n))


def main(ckpt, out):
    os.makedirs(out, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        fp = os.path.join(tmp, 'fp32')
        subprocess.run(['optimum-cli', 'export', 'onnx', '--model', ckpt, '--task', 'text2text-generation-with-past',
                        '--no-post-process', fp], check=True)
        for f in KEEP:
            if os.path.exists(os.path.join(fp, f)):
                shutil.copy(os.path.join(fp, f), out)
        quantize(os.path.join(fp, 'encoder_model.onnx'), os.path.join(out, 'encoder_model.onnx'), tmp)
        for f in ('decoder_model', 'decoder_with_past_model'):
            quantize(os.path.join(fp, f + '.onnx'), os.path.join(tmp, f + '-q.onnx'), tmp)
        merge_decoders(os.path.join(tmp, 'decoder_model-q.onnx'), os.path.join(tmp, 'decoder_with_past_model-q.onnx'),
                       save_path=os.path.join(out, 'decoder_model_merged.onnx'), strict=False)
    share(out)
    size = sum(os.path.getsize(p) for p in glob.glob(os.path.join(out, '*')))
    print(out, round(size / 1e6, 1), 'MB')


if __name__ == '__main__':
    main(*sys.argv[1:3])
