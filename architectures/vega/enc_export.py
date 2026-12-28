# [Wispher-Custom] architectures/vega/enc_export.py — экспорт полного энкодера Vega 8 (формат VEG1)
# и эталонов из блоба W4A4-QAT + исходного fp16 ggml (conv1, e_pe, ln_post).
# Использование: python enc_export.py <блоб W4A1> <fp16 ggml> <out_vega_enc.bin> [--ref <mel.bin> <ref_dir>]
import os, struct, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'scripts', 'ops'))
from blob_to_vega import parse, dequant_node, effective_matrix, vega_columns, pack_tiles_real, hadamard


def read_tail_w4c1(f):
    """Читает секцию W4C1 (conv2) после секции W4X1 в открытом потоке блоба W4A1."""
    m2, nd = struct.unpack('<4sI', f.read(8))
    assert m2 == b'W4X1', m2
    for _ in range(nd):
        f.seek(8, 1)
        for _ in range(4):
            sz = struct.unpack('<Q', f.read(8))[0]
            f.seek(sz, 1)
    m3, nc = struct.unpack('<4sI', f.read(8))
    assert m3 == b'W4C1' and nc == 1, (m3, nc)
    N, keff = struct.unpack('<II', f.read(8))
    arrs = []
    for _ in range(4):
        sz = struct.unpack('<Q', f.read(8))[0]
        arrs.append(f.read(sz))
    return N, keff, arrs


def write_arr(fo, arr):
    b = np.ascontiguousarray(arr).tobytes()
    fo.write(struct.pack('<Q', len(b)))
    fo.write(b)


def scan(path):
    """Тензоры fp16 ggml: (имя, ne, тип, смещение данных, размер данных). Только типы fp32 (0) и fp16 (1)."""
    res = []
    with open(path, 'rb') as f:
        f.read(48)  # магия и гиперпараметры
        n_mel, n_fft = struct.unpack('<2i', f.read(8)); f.seek(n_mel * n_fft * 4, 1)
        for _ in range(struct.unpack('<i', f.read(4))[0]):
            f.seek(struct.unpack('<I', f.read(4))[0], 1)
        while True:
            hdr = f.read(12)
            if len(hdr) < 12:
                return res
            n_dims, length, ttype = struct.unpack('<3i', hdr)
            ne = list(struct.unpack('<%di' % n_dims, f.read(4 * n_dims)))
            name = f.read(length).decode()
            if ttype not in (0, 1):
                raise SystemExit("[Wispher-Custom] нужна модель fp16 (ggml-large-v3-turbo.bin), а не квантованная")
            nbytes = int(np.prod(ne)) * (4 if ttype == 0 else 2)
            res.append((name, ne, ttype, f.tell(), nbytes))
            f.seek(nbytes, 1)


def load_ggml_tensors(ggml_path):
    tens = {n: (ne, tt, off, nb) for n, ne, tt, off, nb in scan(ggml_path) if n.startswith('encoder.')}
    fg = open(ggml_path, 'rb')

    def get(name):
        ne, tt, off, nb = tens[name]
        fg.seek(off)
        raw = fg.read(nb)
        a = np.frombuffer(raw, dtype=np.float16 if tt == 1 else np.float32).astype(np.float32)
        return a.reshape(ne[::-1]) if len(ne) > 1 else a

    return get, fg


def export_model(blob_path, ggml_path, out_path):
    hdr, layers, fb = parse(blob_path)
    N_c, K_c, arrs_c = read_tail_w4c1(fb)
    fb.close()

    get, fg = load_ggml_tensors(ggml_path)
    # conv1: [1280, 128, 3] -> [1280, 3, 128] -> [1280, 384] fp16
    w1 = np.ascontiguousarray(get('encoder.conv1.weight').transpose(0, 2, 1)).reshape(1280, 384).astype(np.float16)
    b1 = get('encoder.conv1.bias').reshape(-1).astype(np.float32)
    pe = get('encoder.positional_embedding').reshape(1500, 1280).astype(np.float32)
    lnw = get('encoder.ln_post.weight').reshape(-1).astype(np.float32)
    lnb = get('encoder.ln_post.bias').reshape(-1).astype(np.float32)
    fg.close()

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, 'wb') as fo:
        fo.write(struct.pack('<4s5I', b'VEG1', hdr['n_layers'], hdr['K'], hdr['N1'], hdr['K'] * 4 + hdr['K8'], 1500))
        write_arr(fo, w1)
        write_arr(fo, b1)
        # conv2 (W4C1)
        dc = dequant_node('conv2', (N_c, K_c, arrs_c), K_c, 0)
        qu, s32, _ = vega_columns(dc)
        W, S = pack_tiles_real(qu, s32)
        write_arr(fo, W)
        write_arr(fo, S)
        write_arr(fo, dc['bias'].astype(np.float32))
        write_arr(fo, pe)
        write_arr(fo, lnw)
        write_arr(fo, lnb)
        # 32 слоя: qkv, out, fc1, fc2
        for il in range(hdr['n_layers']):
            for nm in ('qkv', 'out', 'fc1', 'fc2'):
                d = dequant_node(nm, layers[il][nm], hdr['K'], hdr['K8'])
                qu, s32, _ = vega_columns(d)
                W, S = pack_tiles_real(qu, s32)
                write_arr(fo, W)
                write_arr(fo, S)
                write_arr(fo, d['bias'].astype(np.float32))
    print("[Wispher-Custom] экспортирован VEG1: %s (%.1f МБ)" % (out_path, os.path.getsize(out_path) / (1 << 20)))


def export_ref(blob_path, ggml_path, mel_path, ref_dir):
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'scripts', 'ops', 'qat'))
    from torch_enc import GGML, load_block, block_fp, conv_fp, D

    os.makedirs(ref_dir, exist_ok=True)
    mel_np = np.fromfile(mel_path, dtype=np.float32)[:128 * 3000].reshape(1, 128, 3000).copy()
    mel_np.tofile(os.path.join(ref_dir, 'mel.bin'))

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    mel = torch.from_numpy(mel_np).to(dev)
    g = GGML(ggml_path)
    lnp_w, lnp_b = g.t('encoder.ln_post.weight', dev).reshape(-1), g.t('encoder.ln_post.bias', dev).reshape(-1)
    H256 = torch.from_numpy(hadamard(256)).float().to(dev)
    h256 = lambda x: (x.view(x.shape[0], -1, 256) @ H256).view(x.shape)

    hdr, layers, fb = parse(blob_path)
    N_c, K_c, arrs_c = read_tail_w4c1(fb)
    fb.close()
    dc = dequant_node('conv2', (N_c, K_c, arrs_c), K_c, 0)

    with torch.no_grad():
        # FP32 учитель
        xt = conv_fp(g, mel, dev)
        for il in range(32):
            xt = block_fp(xt, load_block(g, il, dev))
        out_t = F.layer_norm(xt, (D,), lnp_w, lnp_b).cpu().numpy().astype(np.float32)
        out_t.tofile(os.path.join(ref_dir, 'out_teacher.bin'))

        # Эталон Vega W4A16 (W4C1 + fp16 активации + dequant веса блоба)
        w1 = g.t('encoder.conv1.weight', dev).half().float()
        b1 = g.t('encoder.conv1.bias', dev).reshape(-1)
        pe = g.t('encoder.positional_embedding', dev).reshape(1500, D)
        Wc = torch.from_numpy(effective_matrix(dc)).to(dev)
        bc = torch.from_numpy(dc['bias'].copy()).to(dev)

        h1 = F.gelu(F.conv1d(mel, w1, b1, padding=1), approximate='tanh').half().float()
        h1p = F.pad(h1, (1, 1))
        cols = torch.cat([h1p[0, :, 0:3000:2], h1p[0, :, 1:3001:2], h1p[0, :, 2:3002:2]], dim=0).T
        xv = (F.gelu(h256(cols) @ Wc.T + bc, approximate='tanh') + pe).half().float()
        xv.cpu().numpy().astype(np.float32).tofile(os.path.join(ref_dir, 'x_in_vega.bin'))

        for il in range(32):
            Wm, Bm = {}, {}
            for nm in ('qkv', 'out', 'fc1', 'fc2'):
                d = dequant_node(nm, layers[il][nm], hdr['K'], hdr['K8'])
                Wm[nm] = torch.from_numpy(effective_matrix(d)).to(dev)
                Bm[nm] = torch.from_numpy(d['bias'].copy()).to(dev)
            qkv = (h256(F.layer_norm(xv, (D,))) @ Wm['qkv'].T + Bm['qkv']).half().float()
            q, k, v = [qkv[:, i * D:(i + 1) * D].view(1500, 20, 64).transpose(0, 1) for i in range(3)]
            o = F.scaled_dot_product_attention(q, k, v).transpose(0, 1).reshape(1500, D).half().float()
            x1 = (xv + h256(o) @ Wm['out'].T + Bm['out']).half().float()
            y = (h256(F.layer_norm(x1, (D,))) @ Wm['fc1'].T + Bm['fc1']).half().float()
            xv = (x1 + F.gelu(y, approximate='tanh').half().float() @ Wm['fc2'].T + Bm['fc2']).half().float()
        out_v = F.layer_norm(xv, (D,), lnp_w, lnp_b).cpu().numpy().astype(np.float32)
        out_v.tofile(os.path.join(ref_dir, 'out_vega.bin'))
    print("[Wispher-Custom] экспортированы эталоны в %s" % ref_dir)


if __name__ == '__main__':
    blob, ggml, out = sys.argv[1:4]
    export_model(blob, ggml, out)
    if len(sys.argv) >= 7 and sys.argv[4] == '--ref':
        export_ref(blob, ggml, sys.argv[5], sys.argv[6])
