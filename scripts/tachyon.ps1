# [Wispher-Custom] scripts/tachyon.ps1 — TachyonWhisper: расшифровка одной командой, без настроек.
#
# Проще всего — перетащить файл или папку мышкой на tachyon.cmd в корне проекта.
# Из консоли:  .\tachyon.cmd <файл или папка> [...] [-Lang ru] [-OutDir <папка>] [-Formats txt,srt]
# Любой формат (mkv, mp4, ogg, m4a ...) переводится ffmpeg в WAV 16 кГц моно во временный файл; WAV 16 кГц читается как есть.
# Выход — рядом с исходником (или в -OutDir): <имя>.txt / <имя>.srt.
# Файлы моделей ищутся в TACHYON_MODELS, затем в models\ проекта, затем в %USERPROFILE%\whisper.
param(
    [Parameter(Position = 0, ValueFromRemainingArguments = $true)] [string[]] $Inputs,
    [string] $Lang = "auto",
    [string] $OutDir = "",
    [string[]] $Formats = @("txt", "srt")
)
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = New-Object Text.UTF8Encoding $false   # сообщения движка — UTF-8
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Cli = Join-Path $Root "build-cuda\bin\whisper-cli.exe"
$ModelDirs = @($env:TACHYON_MODELS, (Join-Path $Root "models"), (Join-Path $env:USERPROFILE "whisper")) |
    Where-Object { $_ -and (Test-Path $_) }
function Find-ModelFile([string] $name) {
    foreach ($d in $ModelDirs) { $p = Join-Path $d $name; if (Test-Path $p) { return $p } }
    return $null
}
$Exts = @(".wav", ".mp3", ".ogg", ".oga", ".opus", ".m4a", ".aac", ".flac", ".mkv", ".mp4", ".webm", ".mov", ".avi")

function Write-Msg([string] $m) { Write-Host "[TachyonWhisper] $m" }

if (-not $Inputs) {
    Write-Msg "перетащите аудио- или видеофайл на tachyon.cmd, либо:  .\tachyon.cmd запись.mp3"
    Write-Msg "параметры: -Lang ru|en|auto (по умолчанию auto), -OutDir <папка>, -Formats txt,srt,vtt,json"
    exit 1
}
if (-not (Test-Path $Cli)) { Write-Msg "движок не собран: выполните scripts\build\build_turing_cuda.bat"; exit 1 }
$need = "Whisper-Turbo-W4P.bin", "Whisper-Turbo-W4A4-QAT.bin", "Whisper-Turbo-WDEC.wd4", "ggml-silero-v5.1.2.bin"
$found = @{}
foreach ($n in $need) { $found[$n] = Find-ModelFile $n }
$missing = $need | Where-Object { -not $found[$_] }
if ($missing) {
    Write-Msg "не хватает файлов моделей: $($missing -join ', ')"
    Write-Msg "положите их в папку $(Join-Path $Root 'models')"
    exit 1
}
$Model = $found[$need[0]]; $Enc = $found[$need[1]]; $Dec = $found[$need[2]]; $Vad = $found[$need[3]]
if (Get-Process whisper-cli -ErrorAction SilentlyContinue) {
    Write-Msg "уже работает другой whisper-cli — два процесса не помещаются в 8 ГБ видеопамяти; дождитесь его завершения"; exit 1
}
$ffmpeg = (Get-Command ffmpeg -ErrorAction SilentlyContinue)

# список файлов: папки раскрываются по расширениям
$files = @()
foreach ($i in $Inputs) {
    if (Test-Path $i -PathType Container) {
        $files += Get-ChildItem -Path $i -File | Where-Object { $Exts -contains $_.Extension.ToLower() } | ForEach-Object { $_.FullName }
    } elseif (Test-Path $i) { $files += (Resolve-Path $i).Path }
    else { Write-Msg "не найдено: $i" }
}
if ($files.Count -eq 0) { Write-Msg "нечего расшифровывать"; exit 1 }

$env:WENC_W4A4_FILE = $Enc
$env:WDEC_FILE = $Dec
$fmtArgs = @()
foreach ($f in $Formats) { $fmtArgs += "-o$f" }

$fail = 0
foreach ($f in $files) {
    $base = [IO.Path]::GetFileNameWithoutExtension($f)
    $dir = if ($OutDir) { $OutDir } else { Split-Path $f -Parent }
    if (-not (Test-Path $dir)) { New-Item -ItemType Directory -Force $dir | Out-Null }
    $outBase = Join-Path $dir $base
    $wav = $f; $tmp = $null
    $isWav16 = $false
    if ([IO.Path]::GetExtension($f).ToLower() -eq ".wav") {
        # WAV 16 кГц моно PCM16 — как есть (байты 22..27 заголовка: каналы и частота)
        $h = New-Object byte[] 44
        $fs = [IO.File]::OpenRead($f); try { [void]$fs.Read($h, 0, 44) } finally { $fs.Close() }
        $isWav16 = ([BitConverter]::ToUInt16($h, 22) -eq 1) -and ([BitConverter]::ToUInt32($h, 24) -eq 16000) -and ([BitConverter]::ToUInt16($h, 34) -eq 16)
    }
    if (-not $isWav16) {
        if (-not $ffmpeg) { Write-Msg "нужен ffmpeg для $f"; $fail++; continue }
        $tmp = Join-Path $env:TEMP ("wispher_" + [Guid]::NewGuid().ToString("N") + ".wav")
        & $ffmpeg.Source -nostdin -loglevel error -y -i $f -vn -ac 1 -ar 16000 -c:a pcm_s16le $tmp
        if ($LASTEXITCODE -ne 0) { Write-Msg "ffmpeg не смог прочитать $f"; $fail++; continue }
        $wav = $tmp
    }
    Write-Msg "расшифровка: $f"
    $t0 = Get-Date
    # stderr whisper-cli -> лог (PowerShell 5.1 при Stop считает строки stderr внешней программы ошибкой)
    $log = Join-Path $env:TEMP "wispher_last.log"
    $ErrorActionPreference = "Continue"
    & $Cli -m $Model -f $wav -p 64 -t 12 -bo 1 -bs 1 -l $Lang --vad -vm $Vad @fmtArgs -of $outBase -np 2>&1 | ForEach-Object { "$_" } | Out-File -FilePath $log -Encoding utf8
    $rc = $LASTEXITCODE
    $ErrorActionPreference = "Stop"
    if ($tmp) { Remove-Item $tmp -Force -ErrorAction SilentlyContinue }
    if ($rc -ne 0) { Write-Msg "ошибка whisper-cli (код $rc) на $f, лог: $log"; Get-Content $log -Encoding utf8 | Where-Object { $_ -match "не поддерживается|только на видеокарте|out of memory|failed|error:" } | Select-Object -Last 4 | ForEach-Object { Write-Host ($_ -replace "^.*?whisper-cli\.exe : ", "") }; $fail++; continue }
    Write-Msg ("готово за {0:N1} с -> {1}.{2}" -f ((Get-Date) - $t0).TotalSeconds, $outBase, ($Formats -join "/"))
}
if ($fail -gt 0) { Write-Msg "с ошибками: $fail из $($files.Count)"; exit 1 }
