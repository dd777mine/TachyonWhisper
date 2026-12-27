#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# [Wispher-Custom] Оценка префиксов слоев QAT: k in [0, 5, 10, 15, 20, 25, 31]
import os
import sys
import re
import time
import shutil
import subprocess

GIT_BASH = r"C:\Program Files\Git\bin\bash.exe"
REF_PLAIN = "scratch/review/stock_bs5.plain"
SRC_BLOB = "scratch/w4a4_k1024.bin"
NPZ_QAT = "scratch/qat/npz_k1024_qat"
TEMP_NPZ = "scratch/qat/npz_prefix"
OUT_BLOB = "scratch/qat/sub.bin"

def check_gpu():
    subprocess.run(["powershell", "-Command", "Get-Process whisper-cli -ErrorAction SilentlyContinue | Stop-Process -Force"], check=False)
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,temperature.gpu", "--format=csv,noheader,nounits"], text=True)
    parts = out.strip().split(',')
    return int(parts[0].strip()), int(parts[1].strip())

def norm(t):
    t = t.lower().replace('ё', 'е')
    return re.findall(r"[\w']+", t)

def ed(a, b):
    n, m = len(a), len(b)
    if n == 0: return (0, 0, m)
    if m == 0: return (0, n, 0)
    prev = [(j, 0, 0, j) for j in range(m + 1)]
    for i in range(1, n + 1):
        cur = [(i, 0, i, 0)]
        for j in range(1, m + 1):
            p = prev[j - 1]
            if a[i - 1] == b[j - 1]: best = p
            else: best = (p[0] + 1, p[1] + 1, p[2], p[3])
            d = prev[j]
            if d[0] + 1 < best[0]: best = (d[0] + 1, d[1], d[2] + 1, d[3])
            ins = cur[j - 1]
            if ins[0] + 1 < best[0]: best = (ins[0] + 1, ins[1], ins[2], ins[3] + 1)
            cur.append(best)
        prev = cur
    c = prev[m]
    return (c[1], c[2], c[3])

def compute_wer(hyp_plain_path):
    import difflib
    r = norm(open(REF_PLAIN, encoding='utf-8', errors='replace').read())
    h = norm(open(hyp_plain_path, encoding='utf-8', errors='replace').read())
    nc = len(' '.join(r))
    S = D = I = C = 0
    sm = difflib.SequenceMatcher(None, r, h, autojunk=False)
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == 'equal': continue
        s, d, ins = ed(r[i1:i2], h[j1:j2])
        S += s; D += d; I += ins
        C += sum(ed(list(' '.join(r[i1:i2])), list(' '.join(h[j1:j2]))))
    wer = 100.0 * (S + D + I) / len(r)
    cer = 100.0 * C / nc
    return wer, cer, len(h)

def run_single(tag, blob, a8_layers):
    used, temp = check_gpu()
    if used > 1000:
        subprocess.run(["powershell", "-Command", "Get-Process whisper-cli -ErrorAction SilentlyContinue | Stop-Process -Force"], check=False)
        time.sleep(2)

    cmd = f'export WENC_W4A4_FILE="{blob}"; export WENC_A8_LAYERS="{a8_layers}"; bash scratch/run_full.sh {tag}'
    res = subprocess.run([GIT_BASH, "-c", cmd], capture_output=True, text=True, errors="replace")
    
    wall_time = None
    for line in res.stdout.splitlines():
        if "wall" in line and "s" in line:
            m = re.search(r'wall\s+([0-9.]+)\s+s', line)
            if m:
                wall_time = float(m.group(1))

    txt_path = f"scratch/{tag}.txt"
    plain_path = f"scratch/{tag}.plain"
    with open(txt_path, "r", encoding="utf-8", errors="replace") as f_in:
        cleaned = "".join(re.sub(r'^\[[^]]*\]\s*', '', line) for line in f_in)
    with open(plain_path, "w", encoding="utf-8") as f_out:
        f_out.write(cleaned)

    wer, cer, nwords = compute_wer(plain_path)
    return wall_time, wer, cer, nwords

def main():
    print("[Wispher-Custom] Старт оценки префиксов слоев QAT...")
    prefixes = [0, 5, 10, 15, 20, 25, 31]
    a8_modes = [
        ("all", ""),
        ("l31", "31"),
        ("031", "0,31")
    ]
    
    results = []

    for k in prefixes:
        print(f"\n==========================================")
        print(f"Экспорт префикса слоев 0..{k}...")
        print(f"==========================================")
        if os.path.exists(TEMP_NPZ):
            shutil.rmtree(TEMP_NPZ)
        os.makedirs(TEMP_NPZ, exist_ok=True)
        for i in range(k + 1):
            src_npz = os.path.join(NPZ_QAT, f"l{i:02d}.npz")
            dst_npz = os.path.join(TEMP_NPZ, f"l{i:02d}.npz")
            shutil.copy(src_npz, dst_npz)

        # Экспорт в sub.bin
        res_exp = subprocess.run([sys.executable, "scripts/ops/qat/export_qat.py", SRC_BLOB, TEMP_NPZ, OUT_BLOB], capture_output=True, text=True)
        print(res_exp.stdout.strip())

        for a8_name, a8_val in a8_modes:
            tag = f"pref_k{k:02d}_{a8_name}"
            used, temp = check_gpu()
            print(f"[{tag}] GPU: {used} MB, {temp}°C | Старт префикс k={k}, A8='{a8_val}'...", end="", flush=True)
            wall, wer, cer, words = run_single(tag, OUT_BLOB, a8_val)
            print(f" Готово! Время: {wall:.2f} с | WER: {wer:.1f}% | CER: {cer:.1f}%")
            results.append((k, a8_name, a8_val, wall, wer, cer, words))
            time.sleep(2)

    print("\n" + "="*80)
    print("СВОДНАЯ ТАБЛИЦА ПРЕФИКСОВ QAT")
    print("="*80)
    header = f"{'Префикс (k)':<12} | {'A8 Режим':<10} | {'WER (%)':<10} | {'CER (%)':<10} | {'Время (с)':<10} | {'Слов':<8}"
    print(header)
    print("-" * len(header))
    lines = [header, "-" * len(header)]
    for k, a8_name, a8_val, wall, wer, cer, words in results:
        row = f"слои 0..{k:<4} | {a8_name:<10} | {wer:>9.2f}% | {cer:>9.2f}% | {wall:>9.2f}s | {words:>6}"
        print(row)
        lines.append(row)

    with open("scratch/qat_prefixes_table.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\nРезультаты сохранены в scratch/qat_prefixes_table.txt")

if __name__ == "__main__":
    main()
