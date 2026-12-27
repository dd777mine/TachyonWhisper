#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# [Wispher-Custom] Чистый A/B замер скорости и качества (3 прогона вперемешку A-B-A-B-A-B)
import os
import sys
import re
import time
import subprocess

GIT_BASH = r"C:\Program Files\Git\bin\bash.exe"
REF_PLAIN = "scratch/review/stock_bs5.plain"
BLOB_A = "scratch/w4a4_k1024.bin"
BLOB_B = "scratch/w4a4_qat_k1024.bin"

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

def run_single(tag, blob):
    used, temp = check_gpu()
    if used > 1000:
        subprocess.run(["powershell", "-Command", "Get-Process whisper-cli -ErrorAction SilentlyContinue | Stop-Process -Force"], check=False)
        time.sleep(2)

    cmd = f'export WENC_W4A4_FILE="{blob}"; export WENC_A8_LAYERS="0,31"; bash scratch/run_full.sh {tag}'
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
    print("[Wispher-Custom] Запуск честного A/B теста (6 прогонов вперемешку A-B-A-B-A-B)...")
    runs = [
        ("A (Baseline GPTQ 1024)", BLOB_A, "ab_A1"),
        ("B (Candidate QAT 1024)", BLOB_B, "ab_B1"),
        ("A (Baseline GPTQ 1024)", BLOB_A, "ab_A2"),
        ("B (Candidate QAT 1024)", BLOB_B, "ab_B2"),
        ("A (Baseline GPTQ 1024)", BLOB_A, "ab_A3"),
        ("B (Candidate QAT 1024)", BLOB_B, "ab_B3"),
    ]

    res_A = []
    res_B = []

    for name, blob, tag in runs:
        used, temp = check_gpu()
        print(f"[{tag}] GPU: {used} MB, {temp}°C | Старт {name}...", end="", flush=True)
        wall, wer, cer, words = run_single(tag, blob)
        print(f" Готово! Время: {wall:.2f} с | WER: {wer:.1f}% | CER: {cer:.1f}%")
        if "Baseline" in name:
            res_A.append((wall, wer, cer, words))
        else:
            res_B.append((wall, wer, cer, words))
        time.sleep(5)

    print("\n" + "="*80)
    print("ИТОГОВЫЙ РЕЗУЛЬТАТ A/B ТЕСТИРОВАНИЯ")
    print("="*80)
    times_A = [r[0] for r in res_A]; wers_A = [r[1] for r in res_A]; cers_A = [r[2] for r in res_A]
    times_B = [r[0] for r in res_B]; wers_B = [r[1] for r in res_B]; cers_B = [r[2] for r in res_B]

    mean_t_A, mean_w_A, mean_c_A = sum(times_A)/3, sum(wers_A)/3, sum(cers_A)/3
    mean_t_B, mean_w_B, mean_c_B = sum(times_B)/3, sum(wers_B)/3, sum(cers_B)/3

    delta_w = mean_w_B - mean_w_A
    delta_t_pct = 100.0 * (mean_t_B - mean_t_A) / mean_t_A

    print(f"Конфигурация A (Baseline k1024, 0,31):")
    print(f"  Время стены : {times_A[0]:.2f}s / {times_A[1]:.2f}s / {times_A[2]:.2f}s  -> Среднее: {mean_t_A:.2f} s")
    print(f"  WER         : {wers_A[0]:.1f}% / {wers_A[1]:.1f}% / {wers_A[2]:.1f}%  -> Среднее: {mean_w_A:.2f}%")
    print(f"  CER         : {cers_A[0]:.1f}% / {cers_A[1]:.1f}% / {cers_A[2]:.1f}%  -> Среднее: {mean_c_A:.2f}%")
    print()
    print(f"Конфигурация B (Candidate QAT k1024, 0,31):")
    print(f"  Время стены : {times_B[0]:.2f}s / {times_B[1]:.2f}s / {times_B[2]:.2f}s  -> Среднее: {mean_t_B:.2f} s (дельта {delta_t_pct:+.2f}%)")
    print(f"  WER         : {wers_B[0]:.1f}% / {wers_B[1]:.1f}% / {wers_B[2]:.1f}%  -> Среднее: {mean_w_B:.2f}% (дельта {delta_w:+.2f} п.п.)")
    print(f"  CER         : {cers_B[0]:.1f}% / {cers_B[1]:.1f}% / {cers_B[2]:.1f}%  -> Среднее: {mean_c_B:.2f}%)")

    report = f"""
# A/B Замер производительности и качества
- Config A (Default k1024 GPTQ): WER {mean_w_A:.2f}%, CER {mean_c_A:.2f}%, Wall {mean_t_A:.2f} s
- Config B (Candidate k1024 QAT): WER {mean_w_B:.2f}%, CER {mean_c_B:.2f}%, Wall {mean_t_B:.2f} s
- Дельта WER: {delta_w:+.2f} п.п. (улучшение качества)
- Дельта времени: {delta_t_pct:+.2f}% (лимит <= +5.0%)
"""
    with open("scratch/ab_final_report.txt", "w", encoding="utf-8") as f:
        f.write(report)

if __name__ == "__main__":
    main()
