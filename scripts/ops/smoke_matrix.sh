#!/usr/bin/env bash
# [Wispher-Custom] Дымовая матрица запуска на samples/jfk.wav: режимы -p, GPU/CPU, подходящая и неподходящая модель.
# Запуск из корня репозитория (машина с NVIDIA Turing):
#   bash scripts/ops/smoke_matrix.sh <модель W4P рядом с файлами весов> <обычная ggml-модель, напр. q5_0>
B="${WHISPER_CLI:-build-cuda/bin/whisper-cli.exe}"
OURS="$1"; STOCK="$2"
mkdir -p scratch
fail=0
run() { # ожидание (text|refuse), имя, модель, аргументы...
    local want="$1" name="$2" model="$3"; shift 3
    local out code ok=0
    out=$(timeout 300 "$B" -m "$model" -f samples/jfk.wav -l en -nt "$@" 2>"scratch/smoke_${name}.log"); code=$?
    if [ "$want" = text ]; then
        [ $code -eq 0 ] && echo "$out" | grep -qi "ask not what your country can do for you" && ok=1
    else # понятный отказ: код 3 и объяснение в журнале, не мусор и не падение
        [ $code -eq 3 ] && grep -qa "Wispher-Custom\].*модел" "scratch/smoke_${name}.log" && ok=1
    fi
    if [ $ok = 1 ]; then echo "PASS  $name"; else echo "FAIL  $name (код $code): $(echo "$out" | tr -d '\n' | cut -c1-80)"; fail=1; fi
}
run text   ours_default  "$OURS"
run text   ours_p1       "$OURS"  -p 1
run text   ours_p4       "$OURS"  -p 4
run text   ours_beam5    "$OURS"  -bs 5
run text   ours_autolang "$OURS"  -l auto
run refuse ours_cpu      "$OURS"  -ng
run refuse stock_gpu     "$STOCK"
run text   stock_cpu     "$STOCK" -ng
# -nt в пакетном режиме ломал текст (WER 26% -> 93%): охранник должен сработать и текст остаться верным
run text   ours_nt       "$OURS"  -nt -p 64
if grep -qa "no_timestamps в пакетном режиме не поддерживается" scratch/smoke_ours_nt.log; then echo "PASS  ours_nt_guard"; else echo "FAIL  ours_nt_guard (охранник -nt не сработал)"; fail=1; fi
exit $fail
