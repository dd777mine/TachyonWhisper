# [Wispher-Custom] поблочное дообучение квантования W4A4 (BRECQ/GSQ-схема).
# Слой i: вход ученика — выход уже дообученных квантованных слоёв 0..i-1 (Xs), цель — выход FP16-слоя i на входе FP16-цепочки (Yt).
# Учатся непрерывные веса (STE на фиксированную сетку q·s_row·u), log s_row и bias; активации квантуются в прямом проходе как в ядре.
# Потеря — сырая разница выходов, делённая на σ строки эталона: (y − t)/σ_t. Потеря после LN без γ/β не годится — она не видит
# масштаба и среднего строки, а поток остатка их несёт дальше (слой 0 раздувал σ на 16% при «ошибке» 23% -> 10%, WER хуже).
# Слой принимается, только если ошибка на контроле упала.
# usage: python qat_blocks.py <npz вход> <mel обучения> <mel контроля> <npz выход>
# env: QAT_STEPS (на слой, 800), QAT_LRW (шаг весов в долях шага сетки, 0.01), QAT_LRS (log s, 2e-4), QAT_LRB (bias, 1e-4),
#      QAT_NVAL (окон контроля, 8), QAT_LAYERS (например 0-5; по умолчанию все — цепочка всегда считается с 0).
import os, sys, time, math, shutil
import numpy as np
import torch
import torch.nn.functional as F
from torch_enc import GGML, load_block, block_fp, conv_fp, D
from fakequant import QLayer

npz_in, mel_tr, mel_va, npz_out = sys.argv[1:5]
STEPS = int(os.environ.get('QAT_STEPS', 800))
LRW = float(os.environ.get('QAT_LRW', 0.05))
WARM = int(os.environ.get('QAT_WARM', 100))
EVAL = int(os.environ.get('QAT_EVAL', 200))
LRS = float(os.environ.get('QAT_LRS', 2e-4))
LRB = float(os.environ.get('QAT_LRB', 1e-4))
NVAL = int(os.environ.get('QAT_NVAL', 8))
lay = os.environ.get('QAT_LAYERS', '0-31').split('-')
L0, L1 = int(lay[0]), int(lay[-1])
os.makedirs(npz_out, exist_ok=True)
torch.manual_seed(0)
g = GGML()
nrm = lambda t: F.layer_norm(t, (D,))
T = 1500


def load_mel(path, idx=None):
    a = np.memmap(path, dtype=np.float32, mode='r').reshape(-1, 128, 3000)
    return a if idx is None else a[idx]


def conv_all(mel):
    out = torch.empty(mel.shape[0] * T, D, dtype=torch.float16)
    with torch.no_grad():
        for w in range(0, mel.shape[0], 4):
            m = torch.from_numpy(np.ascontiguousarray(mel[w:w + 4])).cuda()
            out[w * T:(w + m.shape[0]) * T] = conv_fp(g, m).half().cpu()
    return out


def run(f, X, nw=2):
    """f по окнам (по nw), без градиента -> fp16 на CPU."""
    Y = torch.empty_like(X)
    with torch.no_grad():
        for r in range(0, X.shape[0], nw * T):
            Y[r:r + nw * T] = f(X[r:r + nw * T].cuda().float()).half().cpu()
    return Y


def err(y, t):
    """Ошибка строки, ограниченная с обеих сторон: LN без γ/β (форма) + log σ_y/σ_t (масштаб) + сдвиг среднего / σ_t (до 1).
    Сырая (y − t)/σ_t неограниченна: ложный «массивный» выброс в строке ученика (слои 17+) давал потерю 5–10 и расходимость."""
    sd_t = t.std(1).clamp_min(1e-6); sd_y = y.std(1).clamp_min(1e-6)
    shape = ((F.layer_norm(y, (D,)) - F.layer_norm(t, (D,))) ** 2).mean(1)
    scale = torch.log(sd_y / sd_t) ** 2
    shift = (((y.mean(1) - t.mean(1)) / sd_t) ** 2).clamp(max=1.0)
    return (shape + scale + shift).sum() * D, float(t.shape[0] * D)


def loss_val(ql, Xs, Yt):
    num = den = 0.0
    with torch.no_grad():
        for r in range(0, Xs.shape[0], T):
            a, b_ = err(ql(Xs[r:r + T].cuda().float()), Yt[r:r + T].cuda().float())
            num += float(a); den += b_
    return math.sqrt(num / den)


t0 = time.time()
mtr = load_mel(mel_tr)
mva_all = load_mel(mel_va)
vidx = np.linspace(0, mva_all.shape[0] - 1, NVAL).astype(int)
Xt = conv_all(mtr); Xs = Xt.clone()
Vt = conv_all(mva_all[vidx]); Vs = Vt.clone()
NW = mtr.shape[0]
print('[Wispher-Custom] QAT: окон обучения %d, контроля %d, шагов на слой %d (%.0f с)' % (NW, NVAL, STEPS, time.time() - t0), flush=True)
log = open(os.path.join(npz_out, 'qat_log.txt'), 'a', encoding='utf-8')
for i in range(0, L1 + 1):
    b = load_block(g, i)
    fp = lambda x: block_fp(x, b)
    Yt, VYt = run(fp, Xt), run(fp, Vt)
    src = os.path.join(npz_in, 'l%02d.npz' % i)
    if i < L0:   # уже дообучен ранее: только продвигаем цепочку ученика
        ql = QLayer(os.path.join(npz_out, 'l%02d.npz' % i) if os.path.exists(os.path.join(npz_out, 'l%02d.npz' % i)) else src)
        Xs, Vs, Xt, Vt = run(ql, Xs), run(ql, Vs), Yt, VYt
        del ql; torch.cuda.empty_cache(); continue
    ql = QLayer(src)
    e0 = loss_val(ql, Vs, VYt)
    groups = []
    for nm in ('qkv', 'out', 'fc1', 'fc2'):
        step = float((ql.u[nm] * torch.exp(ql.s[nm])[:, None]).mean())
        groups.append({'params': [ql.w[nm]], 'lr': LRW * step, 'base': LRW * step})
    groups.append({'params': list(ql.s.values()), 'lr': LRS, 'base': LRS})
    groups.append({'params': list(ql.b.values()), 'lr': LRB, 'base': LRB})
    opt = torch.optim.Adam(groups, betas=(0.9, 0.999))
    run_l = 0.0
    best = (e0, None)
    for st in range(STEPS):
        w = int(torch.randint(NW, (1,)))
        x = Xs[w * T:(w + 1) * T].cuda().float(); t = Yt[w * T:(w + 1) * T].cuda().float()
        a, b_ = err(ql(x), t)
        loss = a / b_
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(ql.parameters(), 1.0)
        k = min(1.0, (st + 1) / WARM) * 0.5 * (1 + math.cos(math.pi * st / STEPS))   # разогрев + косинусный спад
        for gr in opt.param_groups: gr['lr'] = gr['base'] * k
        opt.step()
        run_l = 0.98 * run_l + 0.02 * float(loss) if st else float(loss)
        if st % EVAL == EVAL - 1 or st == STEPS - 1:   # лучшее состояние по контролю
            ev = loss_val(ql, Vs, VYt)
            print('  слой %d шаг %d: потеря %.4f, контроль %.4f' % (i, st + 1, math.sqrt(run_l), ev), flush=True)
            if ev < best[0]: best = (ev, {k_: v.detach().clone() for k_, v in ql.state_dict().items()})
    if best[1] is not None: ql.load_state_dict(best[1])
    e1 = best[0]
    keep = best[1] is not None
    if keep:
        z = dict(np.load(src)); z.update(ql.export())
        np.savez(os.path.join(npz_out, 'l%02d.npz' % i), **z)
    else:
        shutil.copy(src, os.path.join(npz_out, 'l%02d.npz' % i)); ql = QLayer(src)
    msg = '[Wispher-Custom] слой %2d: контроль %.4f -> %.4f %s (%.0f с)' % (i, e0, e1, 'принят' if keep else 'ОТКАТ', time.time() - t0)
    print(msg, flush=True); log.write(msg + '\n'); log.flush()
    Xs, Vs, Xt, Vt = run(ql, Xs), run(ql, Vs), Yt, VYt
    del ql, opt; torch.cuda.empty_cache()
