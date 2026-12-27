# [Wispher-Custom] ворота по узлам одного слоя: каждый узел torch на ВХОДЕ ИЗ ДАМПА CUDA против выхода CUDA.
# usage: python gate_nodes.py <папка npz> <папка дампа с WENC_DUMP_LAYER=il> <il>
import sys
import numpy as np
import torch
import torch.nn.functional as F
import fakequant as fq
from fakequant import QLayer
from torch_enc import load_dump, rel, D

torch.backends.cuda.matmul.allow_tf32 = False
npz_dir, d, i = sys.argv[1], sys.argv[2], int(sys.argv[3])
R = 3000
def ld(name, cols): return torch.from_numpy(np.fromfile(d + '/' + name, dtype=np.float16).astype(np.float32).reshape(-1, cols)[:R]).cuda()
x = load_dump(d + ('/x_in.bin' if i == 0 else '/l%02d.bin' % (i - 1)), R)
qkv, o, s1, y = ld('qkv_l%02d.bin' % i, 3 * D), ld('o_l%02d.bin' % i, D), ld('s_attn_l%02d.bin' % i, D), load_dump(d + '/l%02d.bin' % i, R)
ql = QLayer('%s/l%02d.npz' % (npz_dir, i))
nrm = lambda t: F.layer_norm(t, (D,))
with torch.no_grad():
    t = fq.quant_act(x, True) @ ql.wq('qkv').T + ql.b['qkv']
    print('QKV GEMM            %.4f' % rel(t, qkv))
    t = fq.attn_int8(qkv, R // 1500)
    print('внимание            %.4f' % rel(t, o))
    t = x + fq.quant_act(o, False) @ ql.wq('out').T + ql.b['out']
    print('Out + остаток       %.4f (приращение %.4f)' % (rel(nrm(t), nrm(s1)), rel(t - x, s1 - x)))
    h = fq.gelu_tanh(fq.quant_act(s1, True) @ ql.wq('fc1').T + ql.b['fc1'])
    t = s1 + fq.quant_fc2_in(h, ql.k8) @ ql.wq('fc2').T + ql.b['fc2']
    print('MLP + остаток       %.4f (приращение %.4f)' % (rel(nrm(t), nrm(y)), rel(t - s1, y - s1)))
    print('макс |x| %.0f, макс |s1| %.0f, макс |y| %.0f' % (x.abs().max(), s1.abs().max(), y.abs().max()))
