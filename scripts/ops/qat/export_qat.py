# [Wispher-Custom] экспорт дообученных слоёв (npz из qat_blocks.py) в блоб W4A1: копия исходного блоба,
# узлы слоёв, для которых есть npz, переписываются на месте (размеры узлов не меняются; хвост cross-K|V и conv2 — как был).
# usage: python export_qat.py <исходный блоб W4A1> <папка npz> <выходной блоб>
import os, sys, struct, shutil
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from make_w4a4 import slots_int4, slots_int8, pack_u3b, pack_u3a, pack_r8, write_node
import io

src, npz_dir, out = sys.argv[1:4]
shutil.copy(src, out)
with open(out, 'r+b') as fo:
    hdr = fo.read(28); assert hdr[:4] == b'W4A1'
    nl, K, N1, K8 = struct.unpack('<4I', hdr[4:20])
    n_done = 0
    for il in range(nl):
        start = fo.tell()
        for _ in range(4):   # конец слоя
            fo.seek(8, 1)
            for _a in range(4):
                sz = struct.unpack('<Q', fo.read(8))[0]; fo.seek(sz, 1)
        end = fo.tell()
        p = os.path.join(npz_dir, 'l%02d.npz' % il)
        if not os.path.exists(p): continue
        z = np.load(p)
        buf = io.BytesIO()
        for nm in ('qkv', 'out', 'fc1'):
            q = z[nm + '_q']
            write_node(buf, q.shape[0], q.shape[1], slots_int4(q), pack_u3b(z[nm + '_u']), z[nm + '_s'], z[nm + '_b'])
        q4, q8, sr, sw8 = z['fc2_q4'], z['fc2_q8'], z['fc2_s'].astype(np.float32), z['fc2_sw8'].astype(np.float32)
        r8 = (sw8 / sr).astype(np.float32)
        w_all = np.concatenate([slots_int4(q4), slots_int8(q8)], axis=0)
        u_all = np.concatenate([pack_u3a(z['fc2_u']).reshape(-1), pack_r8(r8, K8 // 64).view(np.uint8).reshape(-1)])
        write_node(buf, q4.shape[0], ((N1 - K8) // 128 + K8 // 64) * 128, w_all, u_all, sr, z['fc2_b'])
        b = buf.getvalue()
        assert len(b) == end - start, ('размер слоя', il, len(b), end - start)
        fo.seek(start); fo.write(b); fo.seek(end)
        n_done += 1
print('[Wispher-Custom] экспорт: переписано слоёв %d из %d -> %s' % (n_done, nl, out))
