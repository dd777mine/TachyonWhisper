# [Wispher-Custom] scripts/ops/gptq_w4.py — GPTQ для весов W4A4 в формате ядра (INT4 G·u, u целое 1..16; хвост INT8 FC2).
#
# Калибровка — файлы WENC_CALIB (enc_calib.cuh): на узел H = XᵀX и Σx входа GEMM INT8-пути (LN с γ/β, исходный порядок каналов).
# Здесь H переводится во вход блоба: γ/β LN вшиты в веса (вход — нормированный n = (x − β)/γ), блочный Адамар по K
# (вход x·Bd -> H_r = Bd·H·Bd), перестановка каналов FC2. Затем GPTQ (Frantar et al.): столбцы по порядку, ошибка
# квантования столбца разносится на ещё не квантованные через обратный Холецкий H; масштаб группы (u) выбирается
# по MSE на текущих (уже поправленных) весах группы, s_row — по исходным весам строки.
import numpy as np

from make_w4g import hadamard, CLIPS

NODE = {"qkv": 0, "out": 1, "fc1": 2, "fc2": 3, "conv2": 4}


class Calib:
    """Индекс файла калибровки: (слой, узел) -> (число строк, Σx, H) через memmap (файл ~4 ГБ не читается целиком)."""

    def __init__(self, path):
        self.path, self.idx = path, {}
        raw = np.memmap(path, dtype=np.uint8, mode='r')
        off = 0
        while off + 16 <= raw.size:
            il, node, K, n = np.frombuffer(raw[off:off + 16].tobytes(), dtype=np.int32)
            o_sum = off + 16
            o_h = o_sum + 4 * int(K)
            self.idx[(int(il), int(node))] = (int(K), int(n), o_sum, o_h)
            off = o_h + 4 * int(K) * int(K)
        self.raw = raw

    def get(self, il, node):
        K, n, o_sum, o_h = self.idx[(il, node)]
        s = np.frombuffer(self.raw[o_sum:o_sum + 4 * K].tobytes(), dtype=np.float32).astype(np.float64)
        H = np.frombuffer(self.raw[o_h:o_h + 4 * K * K].tobytes(), dtype=np.float32).reshape(K, K).astype(np.float64)
        return n, s, H


def unfold_ln(H, s, n, gamma, beta):
    """H входа x = γ⊙n + β -> H нормированного n: Γ⁻¹ (H − s·βᵀ − β·sᵀ + n·β·βᵀ) Γ⁻¹."""
    Hn = H - np.outer(s, beta) - np.outer(beta, s) + n * np.outer(beta, beta)
    gi = np.where(np.abs(gamma) > 1e-6, 1.0 / gamma, 0.0)
    Hn = Hn * gi[:, None] * gi[None, :]
    # каналы с малым |γ| (в ранних слоях их сотни): вход калибровки — INT8 x ≈ β, шум квантования / γ² раздувает H до 1e8
    # и ломает положительную определённость. Их свёрнутые веса W·γ ≈ 0 — считаем вход таким каналом независимым
    # с типичной дисперсией (медиана диагонали остальных).
    ag = np.abs(gamma)
    bad = ag < 0.05 * np.median(ag)
    if bad.any():
        dmed = np.median(np.diag(Hn)[~bad])
        Hn[bad, :] = 0.0; Hn[:, bad] = 0.0
        Hn[bad, bad] = dmed
    return Hn


def rotate_h(H, hb):
    """H входа x -> H входа x·Bd (Bd — блочно-диагональный нормированный Адамар hb, симметричный)."""
    K = H.shape[0]
    Hh = hadamard(hb).astype(np.float64)
    A = H.reshape(K // hb, hb, K // hb, hb)
    A = np.einsum('ij,ajbk->aibk', Hh, A)
    A = np.einsum('aibk,kl->aibl', A, Hh)
    return A.reshape(K, K)


def _choose_u(g, s_row, U):
    """g [N, G] — группа текущих весов; u [N] по MSE из кандидатов (как quant_umult)."""
    amax = np.maximum(np.abs(g).max(axis=1), 1e-12)
    best_err = np.full(amax.shape, np.inf)
    best_u = np.full(amax.shape, U, dtype=np.int32)
    for c in CLIPS:
        u0 = np.clip(np.ceil(c * amax / (7.0 * s_row)), 1, U)
        for du in (0, -1):
            uu = np.clip(u0 + du, 1, U)
            s = s_row * uu
            q = np.clip(np.rint(g / s[:, None]), -8, 7)
            err = ((q * s[:, None] - g) ** 2).sum(axis=1)
            m = err < best_err
            best_err[m] = err[m]; best_u[m] = uu[m]
    return best_u


def gptq_umult(W, H, G, U=16, K4=None, sw8=None, damp=0.01, block=128):
    """W [N, K] (вход блоба), H [K, K]. Столбцы [0, K4) — INT4 группа G = s_row·u; [K4, K) — INT8 с масштабом строки sw8.
    -> q int8 [N, K], s_row f32 [N], u uint8 [N, K4/G], отн. ошибка выхода (RTN-эквивалент считает вызывающий)."""
    N, K = W.shape
    K4 = K if K4 is None else K4
    W = W.astype(np.float64).copy()
    H = H.copy()
    dead = np.diag(H) <= 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0
    H = 0.5 * (H + H.T)   # fp32-накопление и развёртка LN дают несимметрию/малые отрицательные собств. числа
    md = np.mean(np.diag(H))
    for d in (damp, 0.03, 0.1, 0.3, 1.0):
        try:
            Hd = H.copy(); Hd[np.diag_indices(K)] += d * md
            Hi = np.linalg.inv(Hd); Hi = 0.5 * (Hi + Hi.T)
            Hinv = np.linalg.cholesky(Hi).T   # верхний треугольник
            break
        except np.linalg.LinAlgError:
            print(f"[Wispher-Custom] GPTQ: H не положительно определена при демпфировании {d}, увеличиваю", flush=True)
    else:
        raise np.linalg.LinAlgError("[Wispher-Custom] GPTQ: H не положительно определена")
    g_all = np.abs(W[:, :K4]).reshape(N, K4 // G, G).max(axis=2)
    s_row = np.maximum(g_all.max(axis=1), 1e-12) / (7.0 * U)
    Q = np.zeros((N, K), dtype=np.int8)
    u_all = np.zeros((N, K4 // G), dtype=np.uint8)
    s_cur = None
    for i1 in range(0, K, block):
        i2 = min(i1 + block, K)
        W1 = W[:, i1:i2].copy()
        E1 = np.zeros_like(W1)
        Hb = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = i1 + i
            w = W1[:, i]
            if col < K4:
                if col % G == 0:
                    u = _choose_u(W1[:, i:i + G], s_row, U)
                    u_all[:, col // G] = u
                    s_cur = s_row * u
                q = np.clip(np.rint(w / s_cur), -8, 7)
                dq = q * s_cur
            else:
                q = np.clip(np.rint(w / sw8), -127, 127)
                dq = q * sw8
            Q[:, col] = q.astype(np.int8)
            e = (w - dq) / Hb[i, i]
            W1[:, i:] -= np.outer(e, Hb[i, i:])
            E1[:, i] = e
        W[:, i2:] -= E1 @ Hinv[i1:i2, i2:]
    return Q, s_row.astype(np.float32), u_all


def out_err(W, Wq, H):
    """Отн. ошибка выхода на калибровке: tr(ΔW·H·ΔWᵀ) / tr(W·H·Wᵀ)."""
    D = (Wq - W).astype(np.float64)
    W = W.astype(np.float64)
    return float(np.sqrt(((D @ H) * D).sum() / max(((W @ H) * W).sum(), 1e-30)))
