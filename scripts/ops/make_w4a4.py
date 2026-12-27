# [Wispher-Custom] scripts/ops/make_w4a4.py — блоб W4A1: веса энкодера для боевого INT4-GEMM (схема 3b + FC2), сразу в раскладке ядра.
#
# QKV (N=3840 = q|k|v), Out, FC1: W·H (блочный Адамар по K, блок 256), INT4 с масштабом группы 64 = srow[n]·u (u целое 1..16).
# FC2: без поворота; 256 выбросных каналов входа (маска из эмуляции, WENC_FC2_OMASK_DUMP) переставлены в конец:
#      каналы 0..4863 — INT4 группа 32 = srow[n]·u; 4864..5119 — INT8 с масштабом на строку sw8[n] (в блобе r8 = sw8/srow).
#      Строки FC1 (W и bias) переставлены той же перестановкой -> выход FC1 сразу в порядке [обычные | выбросы].
# Раскладка «группа-мажор» [K/128 (слоты)][N][64 Б]; внутри группы 128 слова по 4 Б транспонированы 4x4
#   (слово kk*4+c -> позиция c*4+kk), чтобы mma номер kk покрывал подгруппу k32 номер kk. Слоты INT8 — как есть.
# Масштабы u: 3b [K/128][N/64][r 8][ni 8][h 2]; FC2 [38][N/64][r 8][ni 8][kk 4] + 4 слота r8 (float [N/64][r][ni]).
#
# Формат (little-endian): 'W4A1' u32 n_layers, K, N1, K8, hb, флаги (бит 0 — Q/K повёрнуты H64, env W4A_QK_ROT=0 — выкл.); затем на слой 4 узла (qkv, out, fc1, fc2), у каждого:
#   u32 N, u32 Keff (FC2: число слотов*128), u64 размеры и данные: w (слоты), u, srow f32[N], bias f32[N].
# Использование: python make_w4a4.py <fp16 ggml> <маска выбросов> <out.w4a> [K8=256]
#
# Хвостовая секция cross-K|V декодера (необязательна): 'W4X1' u32 n_dec, затем на слой декодера один узел 3b
#   N=2560 (строки [K 1280 | V 1280]), K=1280, Адамар 256 по K, INT4 G64·u; bias = [0 | b_v]. Вход — выход энкодера после ln_post.
# Секция 'W4C1': conv2 энкодера как GEMM: u32 1, узел 3b N=1280, K=3840 (im2col [отвод 3][канал 1280]), Адамар 256, INT4 G64·u, bias b2.
#   Дописать обе секции в готовый блоб: python make_w4a4.py --cross <fp16 ggml> <блоб W4A1> (старые хвостовые секции заменяются).
import os, sys, struct, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_w4g import rotate, CLIPS, pack, hadamard
from convert_w4p import scan
import gptq_w4

# [Wispher-Custom] GPTQ вместо округления к ближайшему: W4A_GPTQ — калибровка слоёв (WENC_CALIB, INT8-путь),
# W4A_GPTQ_CONV — калибровка conv2 (путь W4A4). Без них — прежнее RTN с подбором u по MSE.
GPTQ = os.environ.get("W4A_GPTQ")
GPTQ_CONV = os.environ.get("W4A_GPTQ_CONV")
# [Wispher-Custom] W4A_NPZ=<папка> — сохранить по слоям q/u/s_row/bias (вход блоба) для дообучения квантования (scripts/ops/qat)
NPZ = os.environ.get("W4A_NPZ")

K8_DEF = 256
# флаги заголовка, бит 0: Q и K повёрнуты H64 по голове прямо в весах (по умолчанию; W4A_QK_ROT=0 — выкл.). Тогда эпилог
# QKV-GEMM слитого INT4-внимания не поворачивает (−0.6M тактов на слой); качество на всём файле то же (46.2% против 44.7% — шум)
QK_ROT = os.environ.get("W4A_QK_ROT", "1") != "0"
# флаги, бит 1: γ/β LayerNorm перед QKV (attn_ln) и FC1 (mlp_ln) вшиты в веса: W·(γ⊙n + β) = (W·diag γ)·n + W·β —
# ядро квантования только нормализует (−0.18 мс на вызов LN-квантования). W4A_LN_FOLD=0 — выкл.
LN_FOLD = os.environ.get("W4A_LN_FOLD", "1") != "0"


def quant_umult(W, G, U=16):
    """INT4, масштаб группы G = s_row·u (u целое 1..U), u — по MSE на группу. -> q int8 [N,K], s_row f32 [N], u uint8 [N, K/G]."""
    N, K = W.shape
    g = W.reshape(N, K // G, G)
    amax = np.maximum(np.abs(g).max(axis=2), 1e-12)
    s_row = (amax.max(axis=1) / (7.0 * U)).astype(np.float32)
    best_err = np.full(amax.shape, np.inf, dtype=np.float32)
    best_u = np.full(amax.shape, U, dtype=np.int32)
    for c in CLIPS:
        u0 = np.clip(np.ceil(c * amax / (7.0 * s_row[:, None])), 1, U)
        for du in (0, -1):
            uu = np.clip(u0 + du, 1, U)
            s = s_row[:, None] * uu
            q = np.clip(np.rint(g / s[..., None]), -8, 7)
            err = ((q * s[..., None] - g) ** 2).sum(axis=2)
            m = err < best_err
            best_err[m] = err[m]; best_u[m] = uu[m]
    s = (s_row[:, None] * best_u).astype(np.float32)
    q = np.clip(np.rint(g / s[..., None]), -8, 7).astype(np.int8).reshape(N, K)
    return q, s_row, best_u.astype(np.uint8)


def slots_int4(q):
    """q [N,K] (-8..7) -> [K/128][N][64] байт: упаковка полубайт + транспонирование слов 4x4 внутри группы."""
    N, K = q.shape
    b = pack(q).reshape(N, K // 128, 4, 4, 4)            # [N][группа][kk][c][4 Б] (исходное слово w = kk*4 + c)
    b = b.transpose(1, 0, 3, 2, 4)                        # -> [группа][N][c][kk][4 Б] (позиция c*4 + kk)
    return np.ascontiguousarray(b.reshape(K // 128, N, 64))


def slots_int8(q8):
    """q8 [N,K8] int8 -> [K8/64][N][64]."""
    N, K8 = q8.shape
    return np.ascontiguousarray(q8.view(np.uint8).reshape(N, K8 // 64, 64).transpose(1, 0, 2))


def pack_u3b(u):
    """u [N, K/64] -> [K/128][N/64][r 8][ni 8][h 2], n = nb*64 + ni*8 + r, k64 = 2g + h."""
    N, K64 = u.shape
    a = u.reshape(N // 64, 8, 8, K64 // 2, 2)            # [nb][ni][r][g][h]
    return np.ascontiguousarray(a.transpose(3, 0, 2, 1, 4))


def pack_u3a(u):
    """u [N, K/32] -> [K/128][N/64][r 8][ni 8][kk 4]."""
    N, K32 = u.shape
    a = u.reshape(N // 64, 8, 8, K32 // 4, 4)            # [nb][ni][r][g][kk]
    return np.ascontiguousarray(a.transpose(3, 0, 2, 1, 4))


def pack_r8(r8, ns):
    """r8 [N] f32 -> ns копий [N/64][r 8][ni 8]."""
    a = r8.reshape(-1, 8, 8).transpose(0, 2, 1)          # [nb][r][ni]
    return np.ascontiguousarray(np.broadcast_to(a, (ns,) + a.shape)).astype(np.float32)


def write_node(fo, N, keff, w, u, srow, bias):
    fo.write(struct.pack('<II', N, keff))
    for arr in (w, u, srow.astype(np.float32), bias.astype(np.float32)):
        b = np.ascontiguousarray(arr).tobytes()
        fo.write(struct.pack('<Q', len(b))); fo.write(b)


def cross_main(src, blob):
    """Дописывает (или заменяет) секцию 'W4X1' cross-K|V в конец блоба W4A1."""
    t0 = time.time()
    tens = {name: (ne, tt, off, nb) for name, ne, tt, off, nb in scan(src) if name.startswith("decoder.blocks.") or name.startswith("encoder.conv2.")}
    f = open(src, 'rb')

    def get(name):
        ne, tt, off, nb = tens[name]
        f.seek(off); raw = f.read(nb)
        if tt == 1: a = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
        elif tt == 0: a = np.frombuffer(raw, dtype=np.float32).copy()
        else: raise ValueError("тип %d у %s (нужен fp16/fp32-источник)" % (tt, name))
        return a.reshape(ne[::-1]) if len(ne) > 1 else a

    # конец основной части блоба: проходим заголовок и узлы слоёв
    with open(blob, 'rb') as fb:
        hdr = fb.read(28); assert hdr[:4] == b'W4A1', "не блоб W4A1"
        nl = struct.unpack('<I', hdr[4:8])[0]
        for _ in range(nl * 4):
            fb.seek(8, 1)
            for _a in range(4):
                sz = struct.unpack('<Q', fb.read(8))[0]; fb.seek(sz, 1)
        end = fb.tell()
    nd = 1 + max(int(n.split('.')[2]) for n in tens if n.startswith("decoder."))
    errs = []
    with open(blob, 'r+b') as fo:
        fo.seek(end); fo.truncate()
        fo.write(struct.pack('<4sI', b'W4X1', nd))
        for il in range(nd):
            pre = "decoder.blocks.%d.cross_attn." % il
            Wk, Wv = get(pre + "key.weight"), get(pre + "value.weight")
            D = Wk.shape[0]
            bv = get(pre + "value.bias") if pre + "value.bias" in tens else np.zeros(D, dtype=np.float32)
            W = np.concatenate([Wk, Wv]); b = np.concatenate([np.zeros(D, dtype=np.float32), bv])
            Wr = rotate(W, 256)
            q, sr, u = quant_umult(Wr, 64)
            deq = (q.reshape(W.shape[0], -1, 64) * (sr[:, None] * u)[..., None]).reshape(W.shape)
            errs.append(float(np.sqrt(((deq - Wr) ** 2).sum() / (Wr ** 2).sum())))
            write_node(fo, W.shape[0], W.shape[1], slots_int4(q), pack_u3b(u), sr, b)
        # conv2: [out][in][k] -> [out][k·1280 + in]
        Wc = get("encoder.conv2.weight")
        Wc = np.ascontiguousarray(Wc.transpose(0, 2, 1)).reshape(Wc.shape[0], -1)
        bc = get("encoder.conv2.bias").reshape(-1)
        Wr = rotate(Wc, 256)
        if GPTQ_CONV:
            _, _, Hc = gptq_w4.Calib(GPTQ_CONV).get(-1, gptq_w4.NODE["conv2"])
            Hc = gptq_w4.rotate_h(Hc, 256)
            q, sr, u = gptq_w4.gptq_umult(Wr, Hc, 64)
        else:
            q, sr, u = quant_umult(Wr, 64)
        deq = (q.reshape(Wc.shape[0], -1, 64) * (sr[:, None] * u)[..., None]).reshape(Wc.shape)
        ec = float(np.sqrt(((deq - Wr) ** 2).sum() / (Wr ** 2).sum()))
        if GPTQ_CONV: print("conv2: GPTQ, отн. ошибка выхода %.4f" % gptq_w4.out_err(Wr, deq, Hc))
        fo.write(struct.pack('<4sI', b'W4C1', 1))
        write_node(fo, Wc.shape[0], Wc.shape[1], slots_int4(q), pack_u3b(u), sr, bc)
    print("conv2: %s, отн. ошибка весов %.4f" % (str(Wc.shape), ec))
    print("cross-K|V: %d слоёв декодера, отн. ошибка весов %.4f -> %s (%.0f МБ, %.0f с)" %
          (nd, float(np.mean(errs)), blob, os.path.getsize(blob) / 2 ** 20, time.time() - t0))


def main():
    if sys.argv[1] == "--cross":
        return cross_main(sys.argv[2], sys.argv[3])
    src, mask_path, out_path = sys.argv[1:4]
    K8 = int(sys.argv[4]) if len(sys.argv) > 4 else K8_DEF
    t0 = time.time()
    masks = {}
    for ln in open(mask_path):
        p = [int(x) for x in ln.split()]
        if p: masks[p[0]] = p[1:1 + K8]
    tens = {name: (ne, tt, off, nb) for name, ne, tt, off, nb in scan(src) if name.startswith("encoder.blocks.")}
    f = open(src, 'rb')

    def get(name):
        ne, tt, off, nb = tens[name]
        f.seek(off); raw = f.read(nb)
        if tt == 1: a = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
        elif tt == 0: a = np.frombuffer(raw, dtype=np.float32).copy()
        else: raise ValueError("тип %d у %s (нужен fp16/fp32-источник)" % (tt, name))
        return a.reshape(ne[::-1]) if len(ne) > 1 else a

    def getb(name, n):
        return get(name) if name in tens else np.zeros(n, dtype=np.float32)

    nl = 1 + max(int(n.split('.')[2]) for n in tens)
    K = get("encoder.blocks.0.attn.query.weight").shape[1]
    N1 = get("encoder.blocks.0.mlp.0.weight").shape[0]
    HB = 256
    err = {"qkv": [], "out": [], "fc1": [], "fc2": []}
    oerr = {"qkv": [], "out": [], "fc1": [], "fc2": []}   # GPTQ: отн. ошибка выхода на калибровке
    cal = gptq_w4.Calib(GPTQ) if GPTQ else None
    with open(out_path, 'wb') as fo:
        fo.write(struct.pack('<4s6I', b'W4A1', nl, K, N1, K8, HB, (1 if QK_ROT else 0) | (2 if LN_FOLD else 0)))
        for il in range(nl):
            pre = "encoder.blocks.%d." % il
            outl = sorted(masks[il]); assert len(outl) == K8, (il, len(outl))
            so = set(outl)
            perm = np.array([c for c in range(N1) if c not in so] + outl, dtype=np.int64)
            npz = {"perm": perm}
            # QKV, Out, FC1: Адамар по K + INT4 G64·u
            Wqkv = np.concatenate([get(pre + "attn.%s.weight" % t) for t in ("query", "key", "value")])
            bqkv = np.concatenate([getb(pre + "attn.%s.bias" % t, K) for t in ("query", "key", "value")])
            W1 = get(pre + "mlp.0.weight"); b1 = getb(pre + "mlp.0.bias", N1)
            if LN_FOLD:   # γ/β LN в веса (до поворота H64 строк Q/K — он линеен по строкам и переносит и bias)
                g1, be1 = get(pre + "attn_ln.weight").reshape(-1), get(pre + "attn_ln.bias").reshape(-1)
                bqkv = bqkv + Wqkv @ be1; Wqkv = Wqkv * g1[None, :]
                g2, be2 = get(pre + "mlp_ln.weight").reshape(-1), get(pre + "mlp_ln.bias").reshape(-1)
                b1 = b1 + W1 @ be2; W1 = W1 * g2[None, :]
            if QK_ROT:   # выходы Q и K каждой головы повёрнуты H64: q·k не меняется, INT4-внимание без поворота в рантайме
                H64 = hadamard(64)
                Wqkv[:2 * K] = np.einsum('ij,hjk->hik', H64, Wqkv[:2 * K].reshape(-1, 64, K)).reshape(2 * K, K)
                bqkv[:2 * K] = (bqkv[:2 * K].reshape(-1, 64) @ H64).reshape(-1)
            nodes = [("qkv", Wqkv, bqkv),
                     ("out", get(pre + "attn.out.weight"), getb(pre + "attn.out.bias", K)),
                     ("fc1", W1[perm], b1[perm])]
            for nm, W, b in nodes:
                Wr = rotate(W, HB)
                if cal:
                    n_, s_, H_ = cal.get(il, gptq_w4.NODE[nm])
                    if LN_FOLD and nm == "qkv": H_ = gptq_w4.unfold_ln(H_, s_, n_, g1, be1)
                    if LN_FOLD and nm == "fc1": H_ = gptq_w4.unfold_ln(H_, s_, n_, g2, be2)
                    H_ = gptq_w4.rotate_h(H_, HB)
                    q, sr, u = gptq_w4.gptq_umult(Wr, H_, 64)
                else:
                    q, sr, u = quant_umult(Wr, 64)
                deq = (q.reshape(W.shape[0], -1, 64) * (sr[:, None] * u)[..., None]).reshape(W.shape)
                if cal: oerr[nm].append(gptq_w4.out_err(Wr, deq, H_))
                err[nm].append(float(np.sqrt(((deq - Wr) ** 2).sum() / (Wr ** 2).sum())))
                if NPZ: npz.update({nm + "_q": q, nm + "_u": u, nm + "_s": sr, nm + "_b": b, nm + "_w": Wr.astype(np.float32)})
                write_node(fo, W.shape[0], W.shape[1], slots_int4(q), pack_u3b(u), sr, b)
            # FC2: перестановка столбцов, INT4 G32·u + INT8-хвост
            W2 = get(pre + "mlp.2.weight")[:, perm]
            b2 = getb(pre + "mlp.2.bias", W2.shape[0])
            K4 = N1 - K8
            W8 = W2[:, K4:]
            sw8 = np.maximum(np.abs(W8).max(axis=1), 1e-12) / 127.0
            if cal:   # GPTQ по всем столбцам: ошибка INT4-части уходит и в INT8-хвост (он последний)
                _, _, H2 = cal.get(il, gptq_w4.NODE["fc2"])
                H2 = H2[np.ix_(perm, perm)]
                Q2, sr, u = gptq_w4.gptq_umult(W2, H2, 32, K4=K4, sw8=sw8)
                q4, q8 = Q2[:, :K4], Q2[:, K4:]
            else:
                q4, sr, u = quant_umult(W2[:, :K4], 32)
                q8 = np.clip(np.rint(W8 / sw8[:, None]), -127, 127).astype(np.int8)
            deq = np.concatenate([(q4.reshape(W2.shape[0], -1, 32) * (sr[:, None] * u)[..., None]).reshape(W2.shape[0], K4),
                                  q8 * sw8[:, None]], axis=1)
            err["fc2"].append(float(np.sqrt(((deq - W2) ** 2).sum() / (W2 ** 2).sum())))
            if cal: oerr["fc2"].append(gptq_w4.out_err(W2, deq, H2))
            r8 = (sw8 / sr).astype(np.float32)
            w_all = np.concatenate([slots_int4(q4), slots_int8(q8)], axis=0)
            u_all = np.concatenate([pack_u3a(u).reshape(-1), pack_r8(r8, K8 // 64).view(np.uint8).reshape(-1)])
            write_node(fo, W2.shape[0], (K4 // 128 + K8 // 64) * 128, w_all, u_all, sr, b2)
            if NPZ:
                npz.update({"fc2_q4": q4, "fc2_q8": q8, "fc2_u": u, "fc2_s": sr, "fc2_sw8": sw8.astype(np.float32), "fc2_b": b2, "fc2_w": W2.astype(np.float32)})
                os.makedirs(NPZ, exist_ok=True)
                np.savez(os.path.join(NPZ, "l%02d.npz" % il), **npz)
            print("  слой %d готов, %.0f с" % (il, time.time() - t0), flush=True)
    print("отн. ошибка весов (RMS): " + ", ".join("%s %.4f" % (k, np.mean(v)) for k, v in err.items()))
    if cal: print("GPTQ, отн. ошибка выхода на калибровке: " + ", ".join("%s %.4f" % (k, np.mean(v)) for k, v in oerr.items()))
    print("готово: %d слоёв -> %s (%.0f МБ, %.0f с)" % (nl, out_path, os.path.getsize(out_path) / 2 ** 20, time.time() - t0))


if __name__ == "__main__":
    main()
