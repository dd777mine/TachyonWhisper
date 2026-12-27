# [Wispher-Custom] scripts/ops/qat/torch_enc.py — эталонный энкодер whisper large-v3-turbo на torch (учитель для дообучения
# квантования). Веса — исходный fp16 ggml (models/ggml-large-v3-turbo.bin), считаются в fp32.
import os, sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from convert_w4p import scan   # noqa: E402

import os
FP16_MODEL = os.environ.get('TACHYON_FP16_MODEL', 'models/ggml-large-v3-turbo.bin')
NH, DH, D = 20, 64, 1280


class GGML:
    """Доступ к тензорам энкодера fp16/fp32 ggml по имени (torch [N,K] для линейных, как в PyTorch)."""

    def __init__(self, path=FP16_MODEL):
        self.tens = {n: (ne, tt, off, nb) for n, ne, tt, off, nb in scan(path) if n.startswith('encoder.')}
        self.f = open(path, 'rb')

    def np(self, name):
        ne, tt, off, nb = self.tens[name]
        self.f.seek(off)
        raw = self.f.read(nb)
        a = np.frombuffer(raw, dtype=np.float16 if tt == 1 else np.float32).astype(np.float32)
        return a.reshape(ne[::-1]) if len(ne) > 1 else a

    def t(self, name, dev='cuda'):
        return torch.from_numpy(self.np(name).copy()).to(dev)

    def has(self, name):
        return name in self.tens


def load_block(g, il, dev='cuda'):
    p = 'encoder.blocks.%d.' % il
    b = {}
    for k, n in (('ln1_w', 'attn_ln.weight'), ('ln1_b', 'attn_ln.bias'), ('wq', 'attn.query.weight'), ('bq', 'attn.query.bias'),
                 ('wk', 'attn.key.weight'), ('wv', 'attn.value.weight'), ('bv', 'attn.value.bias'),
                 ('wo', 'attn.out.weight'), ('bo', 'attn.out.bias'), ('ln2_w', 'mlp_ln.weight'), ('ln2_b', 'mlp_ln.bias'),
                 ('w1', 'mlp.0.weight'), ('b1', 'mlp.0.bias'), ('w2', 'mlp.2.weight'), ('b2', 'mlp.2.bias')):
        b[k] = g.t(p + n, dev)
        if k.startswith('b') or k.startswith('ln'): b[k] = b[k].reshape(-1)
    return b


def attention(q, k, v, nwin):
    """q,k,v [rows, D] (rows = nwin·1500) -> [rows, D]; внимание внутри окна, 20 голов."""
    def heads(x): return x.view(nwin, 1500, NH, DH).transpose(1, 2)
    o = F.scaled_dot_product_attention(heads(q), heads(k), heads(v))
    return o.transpose(1, 2).reshape(nwin * 1500, D)


def block_fp(x, b, eps=1e-5):
    """Слой энкодера в fp32: x [rows, 1280] -> [rows, 1280]."""
    nwin = x.shape[0] // 1500
    h = F.layer_norm(x, (D,), b['ln1_w'], b['ln1_b'], eps)
    q = h @ b['wq'].T + b['bq']
    k = h @ b['wk'].T
    v = h @ b['wv'].T + b['bv']
    x = x + attention(q, k, v, nwin) @ b['wo'].T + b['bo']
    h = F.layer_norm(x, (D,), b['ln2_w'], b['ln2_b'], eps)
    h = F.gelu(h @ b['w1'].T + b['b1'])
    return x + h @ b['w2'].T + b['b2']


def conv_fp(g, mel, dev='cuda'):
    """mel [nwin, 128, 3000] -> вход слоя 0 [nwin·1500, 1280]."""
    w1, b1 = g.t('encoder.conv1.weight', dev), g.t('encoder.conv1.bias', dev).reshape(-1)
    w2, b2 = g.t('encoder.conv2.weight', dev), g.t('encoder.conv2.bias', dev).reshape(-1)
    pe = g.t('encoder.positional_embedding', dev).reshape(1500, D)
    h = F.gelu(F.conv1d(mel, w1, b1, padding=1))
    h = F.gelu(F.conv1d(h, w2, b2, stride=2, padding=1))
    return (h.transpose(1, 2) + pe[None]).reshape(-1, D)


def load_dump(path, rows=None):
    a = np.fromfile(path, dtype=np.float16).astype(np.float32).reshape(-1, D)
    return torch.from_numpy(a[:rows] if rows else a).cuda()


def rel(a, b):
    return float((a - b).norm() / b.norm().clamp_min(1e-30))
