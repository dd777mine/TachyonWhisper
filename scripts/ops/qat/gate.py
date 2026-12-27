# [Wispher-Custom] ворота дообучения: слой W4A4 на torch (fakequant.QLayer, веса npz) против боевого CUDA-слоя на том же входе.
# usage: python gate.py <папка npz> <папка дампа W4A4 (WENC_DUMP, WENC_A8_LAYERS= пусто)> [слои через запятую]
# Сравнение после LN без γ/β. «torch-W4A4 vs CUDA» должно быть много меньше «FP16 vs CUDA» (собственная ошибка квантования слоя).
import sys
import numpy as np
import torch
import torch.nn.functional as F
from torch_enc import GGML, load_block, block_fp, load_dump, rel, D
from fakequant import QLayer

torch.backends.cuda.matmul.allow_tf32 = False
npz_dir, dump = sys.argv[1], sys.argv[2]
layers = [int(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3 else list(range(32))
g = GGML()
nrm = lambda x: F.layer_norm(x, (D,))
print('слой | torch-W4A4 vs CUDA | FP16 vs CUDA | torch-W4A4 vs FP16')
res = []
with torch.no_grad():
    for i in layers:
        x = load_dump(dump + ('/x_in.bin' if i == 0 else '/l%02d.bin' % (i - 1)), 3000)
        y = load_dump(dump + '/l%02d.bin' % i, 3000)
        ql = QLayer('%s/l%02d.npz' % (npz_dir, i))
        ys = ql(x)
        yf = block_fp(x, load_block(g, i))
        r = (rel(nrm(ys), nrm(y)), rel(nrm(yf), nrm(y)), rel(nrm(ys), nrm(yf)))
        res.append(r)
        print('%4d | %.4f | %.4f | %.4f' % ((i,) + r), flush=True)
        del ql
        torch.cuda.empty_cache()
print('среднее: %.4f | %.4f | %.4f' % tuple(np.mean(res, 0)))
