# [Wispher-Custom] scripts/ops/qat/fakequant.py — слой энкодера W4A4 на torch, округления как у боевого ядра
# (enc_w4a4_layer.cuh, enc_w4a4_quant.cuh, enc_attn_int8.cuh). Веса — в пространстве блоба (npz из make_w4a4.py, W4A_NPZ):
# γ/β LN вшиты, K повёрнут блочным Адамаром 256 (QKV/Out/FC1), Q/K повёрнуты H64 по выходам, FC2 — столбцы в порядке
# [4864 обычных | 256 выбросов]. Округления — со сквозным градиентом (STE): прямой проход как в ядре, обратный — как без них.
import numpy as np
import torch
import torch.nn.functional as F

D, NH, DH, N1, K8 = 1280, 20, 64, 5120, 256
EPS = 1e-5


def ste(x, xq):
    return x + (xq - x).detach()


def hadamard(n, dev='cuda'):
    H = torch.ones(1, 1)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return (H / n ** 0.5).to(dev)


H256 = None
AMUL = True   # масштаб групп K1280: целый множитель (ядро по умолчанию) / False — 2^-e (WENC_AMUL=0)


def quant_act(x, ln):
    """Вход GEMM K=1280: (LN без γ/β) -> Адамар 256 -> INT4, группа 64, масштаб rmax·m/(7·16) или rmax/7·2^-e (wenc_w4a_quant_k1280)."""
    global H256
    if H256 is None: H256 = hadamard(256, x.device)
    if ln: x = F.layer_norm(x, (x.shape[-1],), eps=EPS)
    r = x.shape[0]
    x = (x.view(r, -1, 256) @ H256).view(r, -1)
    with torch.no_grad():
        g = x.view(r, -1, 64).abs().amax(-1)                       # [r, K/64]
        rmax = g.amax(-1, keepdim=True)
        if AMUL:   # целый множитель m = ceil(16·g/rmax) (1..16), масштаб rmax·m/(7·16) (w4a_gscale, по умолчанию)
            mm = torch.ceil(g * 16.0 / rmax.clamp_min(1e-30)).clamp(1, 16)
            sc = (rmax * mm / (16.0 * 7.0)).clamp_min(1e-30)
        else:      # WENC_AMUL=0: наибольшее e <= 7 с g·2^e <= rmax (как цикл ядра); log2 на границе поправляется
            ratio = rmax / g.clamp_min(1e-30)
            e = torch.floor(torch.log2(ratio))
            e = torch.where(g * torch.exp2(e) > rmax, e - 1, e)
            e = torch.where(g * torch.exp2(e + 1) <= rmax, e + 1, e)
            e = torch.where(g > 0, e.clamp(0, 7), torch.zeros_like(e))
            sc = (rmax / torch.exp2(e) / 7.0).clamp_min(1e-30)
        sc = sc.repeat_interleave(64, -1)
    return ste(x, torch.round(x / sc) * sc)


def quant_fc2_in(h, k8=K8):
    """Вход FC2 [r, 5120] (порядок блоба): обычные — INT4 группа 128, масштаб fp16(max/7); выбросы (хвост k8 = 256..1024) —
    INT8 группа 64, fp16(max/127)."""
    r = h.shape[0]
    a, b = h[:, :N1 - k8], h[:, N1 - k8:]
    with torch.no_grad():
        sa = (a.view(r, -1, 128).abs().amax(-1) / 7.0).half().float().clamp_min(1e-30).repeat_interleave(128, -1)
        sb = (b.view(r, -1, 64).abs().amax(-1) / 127.0).half().float().clamp_min(1e-30).repeat_interleave(64, -1)
    qa = torch.round(a / sa) * sa
    qb = torch.clamp(torch.round(b / sb), -127, 127) * sb
    return ste(h, torch.cat([qa, qb], 1))


def h16(x):
    """Хранение в fp16 (c->s, c->qkv, c->o) — без градиента округления."""
    return ste(x, x.half().float())


def gelu_tanh(x):
    return F.gelu(x, approximate='tanh')


def attn_int8(qkv, nwin, chunk=None):
    """INT8-внимание (SageAttention-схема): Q, K-μ — INT8 на токен-голову, V — INT8 по каналам, P -> u8 (p·255, p <= 1)."""
    q, k, v = qkv.split(D, 1)
    def hd(x): return x.view(nwin, 1500, NH, DH).transpose(1, 2)   # [w, h, t, d]
    q, k, v = hd(q), hd(k), hd(v)
    k = k - k.mean(2, keepdim=True)
    def q8(x, dim):
        s = (x.abs().amax(dim, keepdim=True) / 127.0).clamp_min(1e-30).detach()
        return ste(x, torch.round(x / s) * s)
    q, k, v = q8(q, -1), q8(k, -1), q8(v, 2)
    outs = []
    for w in range(nwin):                                            # окно за окном: S [h, 1500, 1500]
        # ядро: P = round(255·2^(s·log2e − m_ref − DELTA)), DELTA = 1, опора m_ref — максимум строки (онлайн: обновляется
        # при росте > DELTA; здесь — итоговый максимум), знаменатель — сумма округлённых P (lint в wenc_ia_flash_kernel)
        s = (q[w] @ k[w].transpose(-1, -2)) * (DH ** -0.5 * 1.4426950408889634)   # [h, 1500, 1500] в log2-единицах
        with torch.no_grad():   # опора по тайлам 64 ключей: обновляется, если максимум тайла > опоры + 1
            tm = F.pad(s, (0, 36), value=-1e30).view(*s.shape[:2], 24, 64).amax(-1)   # [h, t, 24]
            ref = torch.empty_like(tm)
            r = tm[..., 0]
            for j in range(24):
                r = torch.where(tm[..., j] > r + 1.0, tm[..., j], r) if j else r
                ref[..., j] = r
            rk = ref.repeat_interleave(64, -1)[..., :1500]                 # опора ключа
            sc = torch.exp2(rk - ref[..., -1:])                            # пересчёт в итоговую опору (alpha во float)
        p = torch.exp2(s - rk - 1.0) * 255.0
        p = ste(p, torch.round(p)) * sc
        outs.append((p @ v[w]) / p.sum(-1, keepdim=True))
    o = torch.stack(outs)                                            # [w, h, t, d]
    return o.transpose(1, 2).reshape(nwin * 1500, D)


class QLayer(torch.nn.Module):
    """Слой W4A4: веса — непрерывные параметры в пространстве блоба, в прямом проходе округляются на сетку q·s_row·u (STE)."""

    def __init__(self, npz, dev='cuda'):
        super().__init__()
        z = np.load(npz)
        self.perm = z['perm']
        self.k8 = int(z['fc2_q8'].shape[1])   # хвост INT8 входа FC2 (из блоба)
        def P(a): return torch.nn.Parameter(torch.from_numpy(np.asarray(a, dtype=np.float32)).to(dev))
        def B(a): return torch.from_numpy(np.asarray(a, dtype=np.float32)).to(dev)
        self.w, self.u, self.s, self.b = torch.nn.ParameterDict(), {}, torch.nn.ParameterDict(), torch.nn.ParameterDict()
        for nm in ('qkv', 'out', 'fc1'):
            q, u, s = z[nm + '_q'].astype(np.float32), z[nm + '_u'].astype(np.float32), z[nm + '_s']
            self.u[nm] = B(np.repeat(u, 64, 1))
            self.s[nm] = P(np.log(s))
            self.w[nm] = P(q * np.repeat(u, 64, 1) * s[:, None])         # старт — точка сетки (GPTQ)
            self.b[nm] = P(z[nm + '_b'])
        q4, q8, u, s, sw8 = z['fc2_q4'].astype(np.float32), z['fc2_q8'].astype(np.float32), z['fc2_u'].astype(np.float32), z['fc2_s'], z['fc2_sw8']
        self.u['fc2'] = B(np.repeat(u, 32, 1))
        self.s['fc2'] = P(np.log(s))
        self.s['fc2_8'] = P(np.log(sw8))
        self.w['fc2'] = P(np.concatenate([q4 * np.repeat(u, 32, 1) * s[:, None], q8 * sw8[:, None]], 1))
        self.b['fc2'] = P(z['fc2_b'])

    def wq(self, nm):
        """Округлённые веса (STE по весам и масштабам)."""
        W = self.w[nm]
        if nm != 'fc2':
            sc = self.u[nm] * torch.exp(self.s[nm])[:, None]
            return ste(W, torch.clamp(torch.round(W / sc), -8, 7) * sc)
        K4 = N1 - self.k8
        sc4 = self.u['fc2'] * torch.exp(self.s['fc2'])[:, None]
        sc8 = torch.exp(self.s['fc2_8'])[:, None]
        w4, w8 = W[:, :K4], W[:, K4:]
        q4 = w4 + (torch.clamp(torch.round(w4 / sc4), -8, 7) * sc4 - w4).detach()
        q8 = w8 + (torch.clamp(torch.round(w8 / sc8), -127, 127) * sc8 - w8).detach()
        return torch.cat([q4, q8], 1)

    def forward(self, x):
        nwin = x.shape[0] // 1500
        a = quant_act(x, True)
        qkv = h16(a @ self.wq('qkv').T + self.b['qkv'])
        o = h16(attn_int8(qkv, nwin))
        x = h16(x + quant_act(o, False) @ self.wq('out').T + self.b['out'])
        h = gelu_tanh(quant_act(x, True) @ self.wq('fc1').T + self.b['fc1'])
        return h16(x + quant_fc2_in(h, self.k8) @ self.wq('fc2').T + self.b['fc2'])

    def export(self):
        """-> q/u/s в формате npz (u пересчитывается не здесь — сетка фиксирована: q = round(W / (s_row·u)))."""
        out = {}
        with torch.no_grad():
            for nm in ('qkv', 'out', 'fc1'):
                sc = self.u[nm] * torch.exp(self.s[nm])[:, None]
                out[nm + '_q'] = torch.clamp(torch.round(self.w[nm] / sc), -8, 7).to(torch.int8).cpu().numpy()
                out[nm + '_s'] = torch.exp(self.s[nm]).cpu().numpy()
            K4 = N1 - self.k8
            sc4 = self.u['fc2'] * torch.exp(self.s['fc2'])[:, None]
            out['fc2_q4'] = torch.clamp(torch.round(self.w['fc2'][:, :K4] / sc4), -8, 7).to(torch.int8).cpu().numpy()
            out['fc2_q8'] = torch.clamp(torch.round(self.w['fc2'][:, K4:] / torch.exp(self.s['fc2_8'])[:, None]), -127, 127).to(torch.int8).cpu().numpy()
            out['fc2_s'] = torch.exp(self.s['fc2']).cpu().numpy()
            out['fc2_sw8'] = torch.exp(self.s['fc2_8']).cpu().numpy()
            for nm in ('qkv', 'out', 'fc1', 'fc2'): out[nm + '_b'] = self.b[nm].detach().cpu().numpy()
        return out
