"""notre-title: name a chat from its first message with a small local T5 model.

Usage:
    python notre_title.py MODEL_DIR "first message of the chat"
    python notre_title.py MODEL_DIR --file data/test.jsonl > titles.jsonl

MODEL_DIR holds encoder_model.onnx, decoder_model_merged.onnx (with their weights file, if any),
spiece.model and config.json, as written by export.py. The search is a plain beam search over
onnxruntime sessions, the same algorithm a JavaScript runtime would run; picker.py then keeps the
first of the 4 candidates that passes its checks.
"""
import argparse
import json
import os
import sys

import numpy as np
import onnxruntime as ort
from sentencepiece import SentencePieceProcessor

from picker import pick

PREFIX = 'title: '
MAX_IN = 200   # tokens read from the message: its head (3/4) and its tail (1/4)
MAX_OUT = 24   # tokens written
EOS, START = 1, 0


class TitleModel:
    def __init__(self, folder, threads=4):
        self.sp = SentencePieceProcessor(model_file=os.path.join(folder, 'spiece.model'))
        cfg = json.load(open(os.path.join(folder, 'config.json')))
        self.heads, self.d_kv = cfg['num_heads'], cfg['d_kv']
        o = ort.SessionOptions()
        o.intra_op_num_threads = threads
        o.inter_op_num_threads = 1
        o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        load = lambda f: ort.InferenceSession(os.path.join(folder, f), o, providers=['CPUExecutionProvider'])
        self.enc, self.dec = load('encoder_model.onnx'), load('decoder_model_merged.onnx')
        self.dec_in = [i.name for i in self.dec.get_inputs()]
        self.dec_out = [o.name for o in self.dec.get_outputs()]

    def ids(self, text):
        i = self.sp.encode(PREFIX + text[:4000])
        n = MAX_IN - 1
        if len(i) > n:
            i = i[: n * 3 // 4] + i[-(n - n * 3 // 4):]
        return i + [EOS]

    def candidates(self, text, beams=4):
        """Up to `beams` titles, best first (length-normalised log probability)."""
        x = np.array([self.ids(text)], dtype=np.int64)
        mask = np.ones_like(x)
        h = self.enc.run(None, {'input_ids': x, 'attention_mask': mask})[0]
        k, L = beams, x.shape[1]
        hs, m = np.repeat(h, k, 0), np.repeat(mask, k, 0)
        past = {n: np.zeros((k, self.heads, 0 if '.decoder.' in n else L, self.d_kv), np.float32)
                for n in self.dec_in if n.startswith('past_key_values')}
        seqs = [[START] for _ in range(k)]
        scores = np.array([0.0] + [-1e9] * (k - 1))
        done, tok = [], np.zeros((k, 1), np.int64)
        for step in range(MAX_OUT):
            feed = {'encoder_attention_mask': m, 'input_ids': tok, 'encoder_hidden_states': hs,
                    'use_cache_branch': np.array([step > 0]), **past}
            r = dict(zip(self.dec_out, self.dec.run(None, feed)))
            logits = r['logits'][:, -1, :]
            logits = logits - logits.max(-1, keepdims=True)
            lp = logits - np.log(np.exp(logits).sum(-1, keepdims=True)) + scores[:, None]
            flat = lp.reshape(-1)
            top = np.argpartition(-flat, 2 * k)[: 2 * k]
            top = top[np.argsort(-flat[top])]
            nb, ns, nseq = [], [], []
            for t in top:
                b, w = divmod(int(t), lp.shape[1])
                if w == EOS:
                    done.append((flat[t] / len(seqs[b]), seqs[b][1:]))
                else:
                    nb.append(b); ns.append(flat[t]); nseq.append(seqs[b] + [w])
                if len(nb) == k:
                    break
            best_open = ns[0] / len(nseq[0])
            if len(done) >= k and all(d[0] >= best_open for d in sorted(done, reverse=True)[:k]):
                break
            idx, scores, seqs = np.array(nb), np.array(ns), nseq
            tok = np.array([[s[-1]] for s in seqs], np.int64)
            # decoder keys follow their beam; encoder keys are computed once, at the first step
            past = {n: (r[n.replace('past_key_values', 'present')][idx] if '.decoder.' in n or step == 0 else v)
                    for n, v in past.items()}
        if len(done) < k:
            done += [(s / (len(q) - 1), q[1:]) for s, q in zip(scores, seqs)]
        done.sort(key=lambda d: -d[0])
        return [self.sp.decode(q).strip() for _, q in done[:k]]

    def title(self, text):
        return pick(self.candidates(text), text)[0]


def main():
    a = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    a.add_argument('model')
    a.add_argument('text', nargs='?')
    a.add_argument('--file', help='a JSONL file with "id" and "text" on each line')
    a.add_argument('--threads', type=int, default=4)
    o = a.parse_args()
    tm = TitleModel(o.model, o.threads)
    if o.file:
        for line in open(o.file):
            r = json.loads(line)
            print(json.dumps({'id': r['id'], 'title': tm.title(r['text'])}, ensure_ascii=False), flush=True)
    elif o.text:
        print(tm.title(o.text))
    else:
        print(tm.title(sys.stdin.read()))


if __name__ == '__main__':
    main()
