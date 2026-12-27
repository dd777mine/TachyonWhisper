# [Wispher-Custom] отладка ворот: какие округления torch-слоя расходятся с CUDA (выключаются по одному)
# usage: python gate_dbg.py <папка npz> <папка дампа W4A4> <слой>
import sys
import torch
import torch.nn.functional as F
import fakequant as fq
from fakequant import QLayer
from torch_enc import load_dump, rel, D

torch.backends.cuda.matmul.allow_tf32 = False
npz_dir, dump, i = sys.argv[1], sys.argv[2], int(sys.argv[3])
x = load_dump(dump + ('/x_in.bin' if i == 0 else '/l%02d.bin' % (i - 1)), 3000)
y = load_dump(dump + '/l%02d.bin' % i, 3000)
nrm = lambda t: F.layer_norm(t, (D,))
orig = dict(quant_act=fq.quant_act, quant_fc2_in=fq.quant_fc2_in, attn_int8=fq.attn_int8)


def attn_fp(qkv, nwin):
    q, k, v = qkv.split(D, 1)
    def hd(t): return t.view(nwin, 1500, fq.NH, fq.DH).transpose(1, 2)
    o = F.scaled_dot_product_attention(hd(q), hd(k), hd(v))
    return o.transpose(1, 2).reshape(nwin * 1500, D)


variants = {
    'всё как ядро': {},
    'без кванта активаций K1280': {'quant_act': lambda x, ln: (x if not ln else F.layer_norm(x, (x.shape[-1],), eps=fq.EPS)) @ torch.block_diag(*[fq.hadamard(256)] * (x.shape[-1] // 256))},
    'без кванта входа FC2': {'quant_fc2_in': lambda h: h},
    'внимание FP': {'attn_int8': attn_fp},
}
with torch.no_grad():
    ql = QLayer('%s/l%02d.npz' % (npz_dir, i))
    for nm, ov in variants.items():
        for k, v in orig.items(): setattr(fq, k, ov.get(k, v))
        print('%-28s %.4f' % (nm, rel(nrm(ql(x)), nrm(y))))
    for k, v in orig.items(): setattr(fq, k, v)
    # веса: непрерывные (до квантования) вместо сетки
    import numpy as np
    z = np.load('%s/l%02d.npz' % (npz_dir, i))
    for nm in ('qkv', 'out', 'fc1'):
        dq = ql.wq(nm)
        wf = torch.from_numpy(z[nm + '_w']).cuda()
        print('вес %s: отн. ошибка сетки к непрерывному %.4f' % (nm, rel(dq, wf)))
