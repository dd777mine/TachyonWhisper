# [Wispher-Custom] проверка эталона и замер расхождения по слоям против дампов CUDA (WENC_DUMP).
# usage: python check_ref.py <папка дампа> [ещё папки...]
# Сравнение — после LayerNorm без γ/β (то, что видит следующий слой; поток остатка на 20+ слоях несёт огромные выбросы,
# и сырая норма меряет только их). «Локально» — FP16-слой на входе из дампа (l[i-1]) против дампа l[i]: ошибка самого слоя;
# «накопленно» — цепочка FP16 от x_in против дампа l[i]; «выход» — после ln_post (вход декодера).
import sys
import numpy as np
import torch
import torch.nn.functional as F
from torch_enc import GGML, load_block, block_fp, conv_fp, load_dump, rel, D

torch.backends.cuda.matmul.allow_tf32 = False
g = GGML()
blocks = [load_block(g, i) for i in range(32)]
lnp_w, lnp_b = g.t('encoder.ln_post.weight').reshape(-1), g.t('encoder.ln_post.bias').reshape(-1)
nrm = lambda x: F.layer_norm(x, (D,))
for d in sys.argv[1:]:
    print('== %s' % d)
    x_in = load_dump(d + '/x_in.bin')
    nwin = x_in.shape[0] // 1500
    mel = torch.from_numpy(np.fromfile(d + '/mel.bin', dtype=np.float32).reshape(-1, 128, 3000)[:nwin].copy()).cuda()
    with torch.no_grad():
        print('conv: отн. ошибка входа слоя 0 (норм.) %.4f' % rel(nrm(x_in), nrm(conv_fp(g, mel))))
        xf, prev = x_in.clone(), x_in
        loc, acc = [], []
        for i in range(32):
            cur = load_dump(d + '/l%02d.bin' % i)
            loc.append(rel(nrm(cur), nrm(block_fp(prev, blocks[i]))))
            xf = block_fp(xf, blocks[i])
            acc.append(rel(nrm(cur), nrm(xf)))
            prev = cur
        out = rel(F.layer_norm(prev, (D,), lnp_w, lnp_b), F.layer_norm(xf, (D,), lnp_w, lnp_b))
        print('слой | локально | накопленно')
        for i in range(32):
            print('%4d | %.4f | %.4f' % (i, loc[i], acc[i]))
        print('среднее локально %.4f; выход энкодера (после ln_post) %.4f' % (np.mean(loc), out))
