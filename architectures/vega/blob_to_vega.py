# [Wispher-Custom] architectures/vega/blob_to_vega.py — разбор блоба W4A1 (энкодер, QAT) и перепаковка узлов в плитки GEMM W4A16 для Vega 8.
#
# Блоб W4A1 (см. scripts/ops/make_w4a4.py): 'W4A1' + 6 u32 (n_layers, K, N1, K8, HB, flags), на слой 4 узла [qkv, out, fc1, fc2];
# узел = u32 N, u32 Keff, затем 4 массива (u64 размер + данные): w (слоты), u (uint8), srow f32[N], bias f32[N].
# Здесь: parse -> q (знаковые nibble -8..7), масштаб группы = srow[n]*u[n,g] (G64 у qkv/out/fc1, G32 у fc2), INT8-хвост FC2 раскладывается
# на два INT4-прохода (v = 16*hi + lo, оба знаковые), хвост дублируется в колонках A: K' = K4 + 2*K8.
# Формат плиток Vega (gen_gemm_planB.py): W[NT][KT][128 пар столбцов][8 слов], слово = (kg, w): 4 k x 2 столбца, nibble c0 @ 4*kk, c1 @ 16+4*kk,
# значение nibble беззнаковое = q + 8; масштабы S[NT][KT][128 пар] = half2(s[c0], s[c1]) на плитку из 32 k (для G64 дублируются на 2 плитки).
# Использование: python blob_to_vega.py selftest <блоб> <слой> <узел: qkv|out|fc1|fc2> <каталог_вывода>
import os, struct, sys
import numpy as np

HB_ROWS = 64


def hadamard(n):
    """Ортонормированная матрица Адамара размера n (степень двойки)."""
    H = np.ones((1, 1), dtype=np.float32)
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H / np.sqrt(n)


def read_node(f):
    N, keff = struct.unpack('<II', f.read(8))
    arrs = []
    for _ in range(4):
        (sz,) = struct.unpack('<Q', f.read(8))
        arrs.append(f.read(sz))
    return N, keff, arrs


def parse(path):
    """-> (header dict, [layers], layer = {'qkv','out','fc1','fc2': (N, keff, [w,u,srow,bias] bytes)})."""
    f = open(path, 'rb')
    magic, nl, K, N1, K8, HB, flags = struct.unpack('<4s6I', f.read(28))
    assert magic == b'W4A1', magic
    hdr = dict(n_layers=nl, K=K, N1=N1, K8=K8, HB=HB, flags=flags)
    layers = []
    for _ in range(nl):
        layers.append({nm: read_node(f) for nm in ('qkv', 'out', 'fc1', 'fc2')})
    return hdr, layers, f


def unpack_slots_int4(w, N, K):
    """[K/128][N][64] байт -> q знаковый int8 [N,K] (обратное к slots_int4: перестановка осей (1,0,3,2,4) — инволюция)."""
    b = np.frombuffer(w, dtype=np.uint8).reshape(K // 128, N, 4, 4, 4)     # [g][N][c][kk][4Б]
    b = b.transpose(1, 0, 3, 2, 4).reshape(N, K // 2)                       # [N][g][kk][c][4Б] -> байты строки
    lo = (b & 0xF).astype(np.int8); hi = (b >> 4).astype(np.int8)
    q = np.empty((N, K), dtype=np.int8); q[:, 0::2] = lo; q[:, 1::2] = hi
    return np.where(q > 7, q - 16, q).astype(np.int8)


def unpack_u(u, N, kgroups, per_slot):
    """u (uint8) [slots][N/64][r 8][ni 8][per_slot] -> [N, kgroups] (n = nb*64 + ni*8 + r, k-группа = per_slot*slot + h)."""
    a = np.frombuffer(u, dtype=np.uint8).reshape(kgroups // per_slot, N // 64, 8, 8, per_slot)   # [g][nb][r][ni][h]
    return np.ascontiguousarray(a.transpose(1, 3, 2, 0, 4).reshape(N, kgroups))                  # [nb][ni][r][g][h]


def dequant_node(name, node, K, K8):
    """-> dict: q4 [N,K4] int8, s4 [N,K4/G] f32 (масштаб группы), G, tail (q8 [N,K8] int8, sw8 [N] f32) | None, bias [N] f32."""
    N, keff, (w, u, srow, bias) = node
    srow = np.frombuffer(srow, dtype=np.float32); bias = np.frombuffer(bias, dtype=np.float32)
    if name != 'fc2':
        q = unpack_slots_int4(w, N, K)
        uu = unpack_u(u, N, K // 64, 2).astype(np.float32)
        return dict(q4=q, s4=srow[:, None] * uu, G=64, tail=None, bias=bias.copy(), N=N, K=K)
    K4 = K * 4 - K8                                                    # 5120 - K8
    nslot4 = K4 // 128
    w4 = w[:nslot4 * N * 64]; w8 = w[nslot4 * N * 64:]
    q4 = unpack_slots_int4(w4, N, K4)
    ub = np.frombuffer(u, dtype=np.uint8)
    n_u = nslot4 * N * 4
    uu = unpack_u(ub[:n_u].tobytes(), N, K4 // 32, 4).astype(np.float32)
    r8 = np.frombuffer(ub[n_u:n_u + N * 4].tobytes(), dtype=np.float32).reshape(N // 64, 8, 8).transpose(0, 2, 1).reshape(N)  # первая копия
    q8 = np.frombuffer(w8, dtype=np.int8).reshape(K8 // 64, N, 64).transpose(1, 0, 2).reshape(N, K8)
    sw8 = (r8 * srow).astype(np.float32)
    return dict(q4=q4, s4=srow[:, None] * uu, G=32, tail=(q8, sw8), bias=bias.copy(), N=N, K=K4 + K8)


def effective_matrix(d):
    """Плотная матрица dequant [N, K] (как её видит эталон: INT8-хвост — q8*sw8) для сверки."""
    q4, s4, G = d['q4'], d['s4'], d['G']
    N, K4 = q4.shape
    W = (q4.reshape(N, K4 // G, G).astype(np.float32) * s4[..., None]).reshape(N, K4)
    if d['tail'] is not None:
        q8, sw8 = d['tail']
        W = np.concatenate([W, q8.astype(np.float32) * sw8[:, None]], axis=1)
    return W


def vega_columns(d):
    """-> (q_u [N,K'] uint8 0..15 (= nibble+8), s_group [N,K'/32] float32 scale на 32-k плитку, a_index [K'] — какие колонки A читает каждый k'),
    хвост INT8 раскладывается на hi- и lo-проходы (масштабы 16*sw8' и sw8', sw8' = sw8*127/119)."""
    q4, s4, G = d['q4'], d['s4'], d['G']
    N, K4 = q4.shape
    s32 = np.repeat(s4, G // 32, axis=1)                                 # на 32-k группу
    qs = [q4]; ss = [s32]; idx = [np.arange(K4)]
    if d['tail'] is not None:
        q8, sw8 = d['tail']
        K8 = q8.shape[1]
        # По-плиточное (32-k) кодирование INT8 -> 2xINT4: 16*hi + lo покрывает [-136, 119] без потерь.
        # Если в плитке max > 119 и min >= -119, инвертируем знак масштаба (-sw8): диапазон становится [-119, 136].
        # Лишь в редких плитках (<0.1%), где есть и <-119, и >119 одновременно, берём минимальный по MSE масштаб.
        v = q8.reshape(N, K8 // 32, 32).astype(np.int32)
        mn, mx = v.min(axis=2), v.max(axis=2)
        sg = np.ones((N, K8 // 32), dtype=np.float32)
        neg_only = (mx > 119) & (mn >= -119)
        sg[neg_only] = -1.0
        both = (mx > 119) & (mn < -119)
        if np.any(both):
            sg_p = np.maximum(-mn[both] / 136.0, mx[both] / 119.0)
            sg_n = -np.maximum(mx[both] / 136.0, -mn[both] / 119.0)
            vp = np.clip(np.rint(v[both] / sg_p[:, None]), -136, 119) * sg_p[:, None] - v[both]
            vn = np.clip(np.rint(v[both] / sg_n[:, None]), -136, 119) * sg_n[:, None] - v[both]
            sg[both] = np.where((vp ** 2).sum(axis=1) <= (vn ** 2).sum(axis=1), sg_p, sg_n)
        vv = np.clip(np.rint(v / sg[..., None]), -136, 119).astype(np.int32)
        hi_t = np.floor((vv + 8) / 16).astype(np.int32)
        lo_t = vv - 16 * hi_t
        hi, lo = hi_t.reshape(N, K8), lo_t.reshape(N, K8)
        assert hi.min() >= -8 and hi.max() <= 7 and lo.min() >= -8 and lo.max() <= 7
        s_hi = (sg * 16.0 * sw8[:, None]).astype(np.float32)
        s_lo = (sg * 1.0 * sw8[:, None]).astype(np.float32)
        qs.extend([hi.astype(np.int8), lo.astype(np.int8)])
        ss.extend([s_hi, s_lo])
        idx.extend([K4 + np.arange(K8), K4 + np.arange(K8)])
    q = np.concatenate(qs, axis=1); s = np.concatenate(ss, axis=1); a_idx = np.concatenate(idx)
    return (q.astype(np.int16) + 8).astype(np.uint8), s.astype(np.float32), a_idx


def pack_tiles_real(qu, s32):
    """qu [N,K'] 0..15, s32 [N,K'/32] f32 -> W uint32 [NT*KT*1024], S uint32 [NT*KT*128] (формат gen_gemm_planB.py; N%256==0, K'%128==0)."""
    N, K = qu.shape
    NT, KT = N // 256, K // 32
    q = qu.reshape(NT, 128, 2, KT, 4, 2, 4).astype(np.uint32)             # [nt][p][c][kt][kg][w][kk]
    sh = (4 * np.arange(4, dtype=np.uint32))
    c0 = (q[:, :, 0] << sh).sum(axis=-1, dtype=np.uint32)                  # [nt][p][kt][kg][w]
    c1 = (q[:, :, 1] << (sh + 16)).sum(axis=-1, dtype=np.uint32)
    word = (c0 | c1).transpose(0, 2, 1, 3, 4).reshape(NT, KT, 128, 8)      # [nt][kt][p][kg*2+w]
    h = s32.astype(np.float16).view(np.uint16).astype(np.uint32).reshape(NT, 128, 2, KT)
    S = (h[:, :, 0] | (h[:, :, 1] << 16)).transpose(0, 2, 1)                # [nt][kt][p]
    return np.ascontiguousarray(word).reshape(-1), np.ascontiguousarray(S).reshape(-1)


def selftest(blob, il, name, outdir, M=192):
    hdr, layers, _ = parse(blob)
    d = dequant_node(name, layers[il][name], hdr['K'], hdr['K8'])
    Wd = effective_matrix(d)                                                # [N,K] эталон (в повёрнутом базисе)
    qu, s32, a_idx = vega_columns(d)
    # самопроверка раскладки: восстановление из qu/s32 должно совпасть с Wd (кроме INT8 -> hi/lo округления)
    Wv = ((qu.astype(np.float32) - 8) * np.repeat(s32, 32, axis=1))
    N = Wd.shape[0]; K = Wd.shape[1]
    Wrec = Wv[:, :d['q4'].shape[1]]
    if d['tail'] is not None:
        K4 = d['q4'].shape[1]; K8 = d['tail'][0].shape[1]
        Wrec = np.concatenate([Wrec, Wv[:, K4:K4 + K8] + Wv[:, K4 + K8:]], axis=1)
    rel = np.sqrt(((Wrec - Wd) ** 2).sum() / (Wd ** 2).sum())
    print("узел %s слой %d: N=%d K=%d K'=%d  | отн. ошибка перепаковки (INT8-хвост -> 2xINT4) = %.2e" % (name, il, N, K, qu.shape[1], rel))
    W, S = pack_tiles_real(qu, s32)
    rng = np.random.default_rng(1)
    A = (rng.standard_normal((M, K)) * 0.5).astype(np.float16)
    Aex = A[:, a_idx]                                                       # [M, K'] — колонки хвоста дублируются
    ref = (A.astype(np.float32) @ Wd.T) + d['bias'][None, :]                # [M, N] эталон fp32 на плотной матрице + bias
    os.makedirs(outdir, exist_ok=True)
    if name in ('out', 'fc2'):                                              # узлы с остатком (in-place в C)
        res = (rng.standard_normal((M, N)) * 0.5).astype(np.float16)
        ref = ref + res.astype(np.float32); res.tofile(os.path.join(outdir, 'res.bin'))
    os.makedirs(outdir, exist_ok=True); d['bias'].astype(np.float32).tofile(os.path.join(outdir, 'bias.bin'))
    os.makedirs(outdir, exist_ok=True)
    W.tofile(os.path.join(outdir, 'W.bin')); S.tofile(os.path.join(outdir, 'S.bin'))
    Aex.tofile(os.path.join(outdir, 'A.bin')); ref.astype(np.float32).tofile(os.path.join(outdir, 'ref.bin'))
    open(os.path.join(outdir, 'dims.txt'), 'w').write("%d %d %d\n" % (M, N, qu.shape[1]))
    print("записано в", outdir, "(M N K')")


if __name__ == '__main__':
    if sys.argv[1] == 'selftest':
        selftest(sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5])
