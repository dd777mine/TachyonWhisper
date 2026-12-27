# [Wispher-Custom] scripts/ops/make_wdec.py — блоб 'WD41': веса декодера для своего шага декодера (W4A8 на INT4-тензорных ядрах).
#
# Все матрицы: W·H (блочный Адамар по K, блок 256), INT4 с масштабом группы 32 = srow[n]·u (u целое 1..16, подбор по MSE),
# раскладка «группа-мажор» [K/128][N][64 Б] со словами 4x4 (как у энкодера: mma номер kk = подгруппа k32 номер kk).
# Множители u: [K/128][N][4] байт (4 подгруппы k32 слота). Активации в рантайме — INT8 на строку после того же поворота,
# в IMMA s4 — двумя полубайтовыми плоскостями (hi s4, lo u4): веса не распаковываются.
# Вшито в веса: γ/β LayerNorm перед QKV, cross-Q, FC1 и логитами (W·diag γ, bias + W·β); масштаб 64^-0.25 у Q и K.
#
# Формат (little-endian): '<4s8I' 'WD41', n_layer, D, F, V, Vp (V дополнено до кратного 128), n_text_ctx, флаги 0, резерв 0;
# на слой 6 узлов (qkv N=3D, o, cq, co, f1 N=F, f2 K=F), затем узел логитов (N=Vp); у узла: u32 N, u32 K, затем u64 размер + данные
# для w, u, srow f32[N], bias f32[N]; в конце u64 + эмбеддинг токенов fp16 [V][D], u64 + позиционный f32 [n_text_ctx][D].
# Использование: python make_wdec.py <fp16 ggml> <out.wd4>
import os, sys, struct, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_w4g import rotate
from make_w4a4 import quant_umult, slots_int4
from convert_w4p import scan

HB = 256


def pack_u(u):
    """u [N, K/32] -> [K/128][N][4]."""
    N, K32 = u.shape
    return np.ascontiguousarray(u.reshape(N, K32 // 4, 4).transpose(1, 0, 2))


def write_node(fo, W, b, err, name):
    N, K = W.shape
    Wr = rotate(W.astype(np.float32), HB)
    q, sr, u = quant_umult(Wr, 32)
    deq = (q.reshape(N, -1, 32) * (sr[:, None] * u)[..., None]).reshape(N, K)
    err.setdefault(name, []).append(float(np.sqrt(((deq - Wr) ** 2).sum() / max((Wr ** 2).sum(), 1e-30))))
    fo.write(struct.pack('<II', N, K))
    for arr in (slots_int4(q), pack_u(u), sr.astype(np.float32), b.astype(np.float32)):
        bb = np.ascontiguousarray(arr).tobytes()
        fo.write(struct.pack('<Q', len(bb))); fo.write(bb)


def main():
    src, out_path = sys.argv[1:3]
    t0 = time.time()
    tens = {name: (ne, tt, off, nb) for name, ne, tt, off, nb in scan(src) if name.startswith("decoder.")}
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

    nl = 1 + max(int(n.split('.')[2]) for n in tens if n.startswith("decoder.blocks."))
    te = get("decoder.token_embedding.weight")          # [V][D]
    pe = get("decoder.positional_embedding")            # [n_ctx][D]
    V, D = te.shape
    F = get("decoder.blocks.0.mlp.0.weight").shape[0]
    Vp = (V + 127) // 128 * 128
    nctx = pe.shape[0]
    s = 64.0 ** -0.25
    err = {}

    def fold(W, b, pre):   # LayerNorm с весами γ/β перед матрицей W: W·(γ⊙n + β) = (W·diag γ)·n + W·β
        g, be = get(pre + ".weight"), get(pre + ".bias")
        return W * g[None, :], b + W @ be

    with open(out_path, 'wb') as fo:
        fo.write(struct.pack('<4s8I', b'WD41', nl, D, F, V, Vp, nctx, 0, 0))
        for il in range(nl):
            p = "decoder.blocks.%d." % il
            Wq, bq = fold(get(p + "attn.query.weight"), getb(p + "attn.query.bias", D), p + "attn_ln")
            Wk, bk = fold(get(p + "attn.key.weight"), getb(p + "attn.key.bias", D), p + "attn_ln")
            Wv, bv = fold(get(p + "attn.value.weight"), getb(p + "attn.value.bias", D), p + "attn_ln")
            write_node(fo, np.concatenate([Wq * s, Wk * s, Wv]), np.concatenate([bq * s, bk * s, bv]), err, "qkv")
            write_node(fo, get(p + "attn.out.weight"), getb(p + "attn.out.bias", D), err, "o")
            Wc, bc = fold(get(p + "cross_attn.query.weight"), getb(p + "cross_attn.query.bias", D), p + "cross_attn_ln")
            write_node(fo, Wc, bc, err, "cq")
            write_node(fo, get(p + "cross_attn.out.weight"), getb(p + "cross_attn.out.bias", D), err, "co")
            W1, b1 = fold(get(p + "mlp.0.weight"), getb(p + "mlp.0.bias", F), p + "mlp_ln")
            write_node(fo, W1, b1, err, "f1")
            write_node(fo, get(p + "mlp.2.weight"), getb(p + "mlp.2.bias", D), err, "f2")
            print("  слой %d готов, %.0f с" % (il, time.time() - t0), flush=True)
        Wl, bl = fold(te, np.zeros(V, dtype=np.float32), "decoder.ln")
        Wl = np.concatenate([Wl, np.zeros((Vp - V, D), dtype=np.float32)])
        bl = np.concatenate([bl, np.full(Vp - V, -1e30, dtype=np.float32)])
        write_node(fo, Wl, bl, err, "logits")
        for arr in (te.astype(np.float16), pe.astype(np.float32)):
            bb = np.ascontiguousarray(arr).tobytes()
            fo.write(struct.pack('<Q', len(bb))); fo.write(bb)
    print("отн. ошибка весов (RMS): " + ", ".join("%s %.4f" % (k, np.mean(v)) for k, v in err.items()))
    print("готово: %d слоёв -> %s (%.0f МБ, %.0f с)" % (nl, out_path, os.path.getsize(out_path) / 2 ** 20, time.time() - t0))


if __name__ == "__main__":
    main()
