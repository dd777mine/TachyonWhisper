# [Wispher-Custom] scripts/ops/convert_w4p.py — конвертер модели в формат W4P («прогрессивная W4») для INT8-GEMM энкодера.
#
# Берёт боевую модель Q4_K (источник всех прочих тензоров) и Q5_0 той же базовой модели (почти-FP источник весов),
# заменяет в Q4_K-файле 6 линейных весов каждого слоя энкодера (query/key/value/out, mlp.0, mlp.2) нагрузкой W4P:
#   [заголовок 16 Б: 'W4P1', N, K, 0] [Wq: N*K/2] [Wm: N*K/32] [sn: 4*N float] [нули до размера слота Q4_K].
# Тип тензора в файле остаётся Q4_K (12), размер слота не меняется — загрузчик и VRAM-бюджет те же.
# Формат и деквантизация описаны в ggml/src/ggml-cuda/whisper/encoder/enc_gemm_w4p.cuh.
# Использование: python convert_w4p.py <q4k.bin> <q5_0.bin> <out.bin> [G=32]
import sys, struct, shutil, time
import numpy as np

sys.path.insert(0, __file__.replace('\\', '/').rsplit('/scripts/ops/', 1)[0] + '/scripts/polygon')
from w4prog_analysis import dequant_q5_0, QK_K

MAGIC = 0x31503457  # 'W4P1'
TARGETS = ("attn.query.weight", "attn.key.weight", "attn.value.weight", "attn.out.weight", "mlp.0.weight", "mlp.2.weight")

def scan(path):
    """Список тензоров: (имя, ne, ttype, смещение данных, размер данных)."""
    res = []
    with open(path, 'rb') as f:
        f.read(4); f.read(44)
        n_mel, n_fft = struct.unpack('<2i', f.read(8)); f.seek(n_mel * n_fft * 4, 1)
        nv = struct.unpack('<i', f.read(4))[0]
        for _ in range(nv):
            ln = struct.unpack('<I', f.read(4))[0]; f.seek(ln, 1)
        while True:
            hdr = f.read(12)
            if len(hdr) < 12: break
            n_dims, length, ttype = struct.unpack('<3i', hdr)
            ne = list(struct.unpack('<%di' % n_dims, f.read(4 * n_dims)))
            name = f.read(length).decode()
            n = int(np.prod(ne))
            nbytes = {12: n // QK_K * 144, 6: n // 32 * 22, 0: n * 4, 1: n * 2}[ttype]
            res.append((name, ne, ttype, f.tell(), nbytes))
            f.seek(nbytes, 1)
    return res

def quantize_w4p(W, G=32, lvl1=119):
    """W [N,K] float32 -> (Wq bytes [N, K/2], meta [N,K/32], sn [N]). Алгоритм = prog_w4 из w4prog_analysis.py."""
    N, K = W.shape
    sn = np.maximum(np.abs(W).max(axis=1), 1e-12) / lvl1
    w8 = np.rint(W / sn[:, None])
    g = w8.reshape(N, K // G, G)
    mx, mn = g.max(axis=2), g.min(axis=2)
    u = np.clip(np.ceil((mx - mn) / 15.0), 1, 16)
    z = np.clip(np.rint(-mn / u), 0, 15)
    q = np.clip(np.rint(g / u[..., None]) + z[..., None], 0, 15).astype(np.uint8)   # [N, K/32, 32]
    deq = (q.astype(np.int32) - z[..., None].astype(np.int32)) * u[..., None].astype(np.int32)
    assert np.abs(deq).max() <= 127, "деквант вышел за INT8"
    e = q.reshape(N, K // 32, 4, 2, 4)                       # [слово w][половина][i]: байт i = e_i | e_{i+4} << 4
    packed = (e[:, :, :, 0, :] | (e[:, :, :, 1, :] << 4)).astype(np.uint8).reshape(N, K // 2)
    meta = (((u - 1).astype(np.uint8) << 4) | z.astype(np.uint8))
    return packed, meta, sn.astype(np.float32)

if __name__ == "__main__":
    q4_path, q5_path, out_path = sys.argv[1:4]
    t0 = time.time()
    shutil.copyfile(q4_path, out_path)
    t4 = {t[0]: t for t in scan(q4_path)}
    t5 = {t[0]: t for t in scan(q5_path)}
    done = 0
    with open(q5_path, 'rb') as f5, open(out_path, 'r+b') as fo:
        for name, (nm, ne, tt, off, nbytes) in t4.items():
            if not (name.startswith("encoder.blocks.") and name.endswith(TARGETS)):
                continue
            assert tt == 12 and t5[name][2] == 6 and t5[name][1] == ne, name
            K, N = ne[0], ne[1]
            f5.seek(t5[name][3]); raw = f5.read(t5[name][4])
            W = dequant_q5_0(raw, ne)
            wq, meta, sn = quantize_w4p(W)
            payload = struct.pack('<4I', MAGIC, N, K, 0) + wq.tobytes() + meta.tobytes() + sn.tobytes()
            assert len(payload) <= nbytes, (name, len(payload), nbytes)
            fo.seek(off); fo.write(payload + b'\x00' * (nbytes - len(payload)))
            done += 1
            if done % 12 == 0: print("  %d тензоров, %.0f с" % (done, time.time() - t0), flush=True)
    print("готово: %d тензоров W4P -> %s (%.0f с)" % (done, out_path, time.time() - t0))
