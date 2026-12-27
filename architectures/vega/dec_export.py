# [Wispher-Custom] architectures/vega/dec_export.py — перепаковка декодера WD41 + W4X1 (cross-KV) в формат VGD1 для Vega 8.
# Использование: python dec_export.py <wdec.wd4> <w4a4_enc.bin> <out_vega_dec.bin>
import os, struct, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blob_to_vega import parse, dequant_node, vega_columns, pack_tiles_real, unpack_slots_int4


def rd_arr(f):
    sz = struct.unpack('<Q', f.read(8))[0]
    return f.read(sz)


def wr_arr(f, arr):
    b = np.ascontiguousarray(arr).tobytes()
    f.write(struct.pack('<Q', len(b)))
    f.write(b)


def unpack_wd41_node(f):
    N, K = struct.unpack('<II', f.read(8))
    w = rd_arr(f)
    u = rd_arr(f)
    sr = np.frombuffer(rd_arr(f), dtype=np.float32).copy()
    bias = np.frombuffer(rd_arr(f), dtype=np.float32).copy()
    q = unpack_slots_int4(w, N, K)
    uu = np.frombuffer(u, dtype=np.uint8).reshape(K // 128, N, 4).transpose(1, 0, 2).reshape(N, K // 32).astype(np.float32)
    s32 = sr[:, None] * uu
    qu = (q.astype(np.int16) + 8).astype(np.uint8)
    W, S = pack_tiles_real(qu, s32)
    return N, K, W, S, bias


def read_w4x1(blob_path):
    _, _, fb = parse(blob_path)
    m2, nd = struct.unpack('<4sI', fb.read(8))
    assert m2 == b'W4X1', m2
    nodes = []
    for _ in range(nd):
        N, keff = struct.unpack('<II', fb.read(8))
        arrs = [rd_arr(fb) for _ in range(4)]
        nodes.append((N, keff, arrs))
    fb.close()
    return nodes


def export_decoder(wd4_path, enc_blob_path, out_path):
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    xkv_raw = read_w4x1(enc_blob_path)
    with open(wd4_path, 'rb') as fw, open(out_path, 'wb') as fo:
        magic, nl, D, F, V, Vp, nctx, flags, res = struct.unpack('<4s8I', fw.read(36))
        assert magic == b'WD41' and len(xkv_raw) == nl, (magic, nl, len(xkv_raw))
        assert D == 1280 and F == 5120 and Vp % 256 == 0, (D, F, Vp)
        fo.write(struct.pack('<4s6I', b'VGD1', nl, D, F, V, Vp, nctx))
        # 4 слоя * 6 узлов (qkv, o, cq, co, f1, f2) + 1 узел logits
        for _ in range(nl * 6 + 1):
            _, _, W, S, bias = unpack_wd41_node(fw)
            wr_arr(fo, W)
            wr_arr(fo, S)
            wr_arr(fo, bias)
        te = np.frombuffer(rd_arr(fw), dtype=np.float16).reshape(V, D).copy()
        pe = np.frombuffer(rd_arr(fw), dtype=np.float32).reshape(nctx, D).copy()
        # 4 узла cross-K|V из W4X1 (G=64)
        for N, keff, arrs in xkv_raw:
            d = dequant_node('conv2', (N, keff, arrs), keff, 0)
            qu, s32, _ = vega_columns(d)
            W, S = pack_tiles_real(qu, s32)
            wr_arr(fo, W)
            wr_arr(fo, S)
            wr_arr(fo, d['bias'].astype(np.float32))
        wr_arr(fo, te)
        wr_arr(fo, pe)
    print("[Wispher-Custom] экспортирован VGD1: %s (%.1f МБ)" % (out_path, os.path.getsize(out_path) / (1 << 20)))


if __name__ == '__main__':
    export_decoder(sys.argv[1], sys.argv[2], sys.argv[3])
