#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# [Wispher-Custom] Скрипт замера базовой таблицы (tail 256 vs tail 1024, A8 layers: empty, 31, 0,31)
import os
import sys
import re
import time
import subprocess

GIT_BASH = r"C:\Program Files\Git\bin\bash.exe"
REF_PLAIN = "scratch/review/stock_bs5.plain"

def check_gpu():
    # Проверка VRAM через nvidia-smi
    subprocess.run(["powershell", "-Command", "Get-Process whisper-cli -ErrorAction SilentlyContinue | Stop-Process -Force"], check=False)
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,temperature.gpu", "--format=csv,noheader,nounits"], text=True)
    parts = out.strip().split(',')
    used_mb = int(parts[0].strip())
    temp_c = int(parts[1].strip())
    return used_mb, temp_c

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
    return wer, cer, len(h), S, D, I

def run_single(tag, blob, a8_layers):
    used, temp = check_gpu()
    if used > 1000:
        print(f"[Wispher-Custom] ПРЕДУПРЕЖДЕНИЕ: VRAM {used} MB > 1000 MB! Убиваем процессы...")
        subprocess.run(["powershell", "-Command", "Get-Process whisper-cli -ErrorAction SilentlyContinue | Stop-Process -Force"], check=False)
        time.sleep(2)

    cmd = f'export WENC_W4A4_FILE="{blob}"; export WENC_A8_LAYERS="{a8_layers}"; bash scratch/run_full.sh {tag}'
    res = subprocess.run([GIT_BASH, "-c", cmd], capture_output=True, text=True, errors="replace")
    
    # Извлечение времени стены
    wall_time = None
    for line in res.stdout.splitlines():
        if "wall" in line and "s" in line:
            m = re.search(r'wall\s+([0-9.]+)\s+s', line)
            if m:
                wall_time = float(m.group(1))

    # Создание plain-файла
    txt_path = f"scratch/{tag}.txt"
    plain_path = f"scratch/{tag}.plain"
    with open(txt_path, "r", encoding="utf-8", errors="replace") as f_in:
        cleaned = "".join(re.sub(r'^\[[^]]*\]\s*', '', line) for line in f_in)
    with open(plain_path, "w", encoding="utf-8") as f_out:
        f_out.write(cleaned)

    wer, cer, nwords, S, D, I = compute_wer(plain_path)
    return wall_time, wer, cer, nwords

def main():
    print("[Wispher-Custom] Старт снятия базовой таблицы (18 прогонов в 3 чередующихся пачки)...")
    configs = [
        ("tail256_all", "scratch/w4a4_gptq.bin", ""),
        ("tail256_l31", "scratch/w4a4_gptq.bin", "31"),
        ("tail256_031", "scratch/w4a4_gptq.bin", "0,31"),
        ("tail1024_all", "scratch/w4a4_k1024.bin", ""),
        ("tail1024_l31", "scratch/w4a4_k1024.bin", "31"),
        ("tail1024_031", "scratch/w4a4_k1024.bin", "0,31"),
    ]

    results = {cfg[0]: [] for cfg in configs}

    for pass_idx in range(1, 4):
        print(f"\n--- ПАЧКА {pass_idx} / 3 ---")
        for cfg_name, blob, a8 in configs:
            tag = f"{cfg_name}_r{pass_idx}"
            used, temp = check_gpu()
            print(f"[{tag}] GPU: {used} MB, {temp}°C | Старт {blob} A8='{a8}'...", end="", flush=True)
            t_start = time.time()
            wall, wer, cer, words = run_single(tag, blob, a8)
            dt = time.time() - t_start
            print(f" Готово! Стена: {wall:.2f} с | WER: {wer:.1f}% | CER: {cer:.1f}%")
            results[cfg_name].append((wall, wer, cer, words))
            time.sleep(3)

    print("\n" + "="*80)
    print("ИТОГОВАЯ БАЗОВАЯ ТАБЛИЦА")
    print("="*80)
    summary_lines = []
    header = f"{'Конфигурация':<18} | {'Прогоны WER (%)':<20} | {'Средний WER':<11} | {'Прогоны Время (с)':<24} | {'Среднее Время':<13}"
    print(header)
    print("-" * len(header))
    summary_lines.append(header)
    summary_lines.append("-" * len(header))

    for cfg_name, blob, a8 in configs:
        res_list = results[cfg_name]
        wers = [r[1] for r in res_list]
        times = [r[0] for r in res_list]
        mean_wer = sum(wers) / len(wers)
        mean_time = sum(times) / len(times)
        wers_str = " / ".join(f"{w:.1f}%" for w in wers)
        times_str = " / ".join(f"{t:.2f}s" for t in times)
        row = f"{cfg_name:<18} | {wers_str:<20} | {mean_wer:>10.2f}% | {times_str:<24} | {mean_time:>11.2f} s"
        print(row)
        summary_lines.append(row)

    with open("scratch/baseline_table.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines) + "\n")
    print("\nТаблица сохранена в scratch/baseline_table.txt")

if __name__ == "__main__":
    main()
