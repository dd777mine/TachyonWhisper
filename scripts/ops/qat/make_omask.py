# [Wispher-Custom] маска выбросов входа FC2 (хвост INT8) по FP-цепочке torch: на слой — K8 каналов с наибольшим max|h| (h = gelu(FC1))
# на окнах калибровки.
# usage: python make_omask.py <mel.bin> <K8> <выход.txt> [окон, 16]
import sys, numpy as np, torch, torch.nn.functional as F
from torch_enc import GGML, load_block, block_fp, conv_fp, attention, D
mel_p, K8, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
NW = int(sys.argv[4]) if len(sys.argv) > 4 else 16
g = GGML()
mel = np.memmap(mel_p, dtype=np.float32, mode='r').reshape(-1, 128, 3000)
idx = np.linspace(0, mel.shape[0] - 1, NW).astype(int)
lines = []
with torch.no_grad():
    x = torch.cat([conv_fp(g, torch.from_numpy(np.ascontiguousarray(mel[i:i + 1])).cuda()) for i in idx])
    for il in range(32):
        b = load_block(g, il)
        mx = torch.zeros(5120, device='cuda')
        for r in range(0, x.shape[0], 1500):
            xr = x[r:r + 1500]
            q = F.layer_norm(xr, (D,), b['ln1_w'], b['ln1_b'], 1e-5)
            qq = q @ b['wq'].T + b['bq']; kk = q @ b['wk'].T; vv = q @ b['wv'].T + b['bv']
            xa = xr + attention(qq, kk, vv, 1) @ b['wo'].T + b['bo']
            h = F.gelu(F.layer_norm(xa, (D,), b['ln2_w'], b['ln2_b'], 1e-5) @ b['w1'].T + b['b1'])
            mx = torch.maximum(mx, h.abs().amax(0))
        top = torch.argsort(mx, descending=True)[:K8].tolist()
        lines.append('%d %s' % (il, ' '.join(map(str, top))))
        x = torch.cat([block_fp(x[r:r + 1500], b) for r in range(0, x.shape[0], 1500)])
        print('[Wispher-Custom] маска слой %d: порог max|h| %.2f' % (il, float(mx[top[-1]])), flush=True)
open(out, 'w', encoding='utf-8', newline='\n').write('\n'.join(lines) + '\n')
