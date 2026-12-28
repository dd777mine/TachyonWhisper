# [TachyonWhisper] Установка на Windows одной командой: проверяет железо и нужные программы, собирает движок и окно.
#   .\scripts\install\install.ps1            # проверить, предложить недостающее, собрать
#   .\scripts\install\install.ps1 -Check     # только проверить, ничего не ставить и не собирать
#   .\scripts\install\install.ps1 -Yes       # на все вопросы отвечать «да»
param([switch]$Check, [switch]$Yes, [switch]$SkipEngine, [switch]$SkipApp)

$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
Set-Location $root

function Say($t, $c = 'Gray') { Write-Host $t -ForegroundColor $c }
function Ask($q) {
    if ($Yes) { return $true }
    return ((Read-Host "$q [y/N]") -match '^(y|д)')
}
function Have($cmd) { return [bool](Get-Command $cmd -ErrorAction SilentlyContinue) }

# --- видеокарта -> режим -----------------------------------------------------------------
$gpuName = ''; $cc = ''
if (Have 'nvidia-smi') {
    $line = (& nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader 2>$null | Select-Object -First 1)
    if ($line) { $p = $line -split ','; $gpuName = $p[0].Trim(); $cc = $p[1].Trim() }
}
$turing = ($cc -eq '7.5' -or $cc -like '8.*')   # быстрый режим: Turing (проверен), Ampere и Ada (не проверены)
$arch = $cc -replace '\.', ''
Say "=== TachyonWhisper: установка ===" 'Cyan'
if ($turing) {
    Say "Видеокарта: $gpuName (compute $cc) -> быстрый режим, нужна сборка с CUDA" 'Green'
    if ($cc -ne '7.5') { Say "  На этой видеокарте быстрый режим не проверялся, но должен работать." 'Yellow' }
} elseif ($gpuName) {
    Say "Видеокарта: $gpuName (compute $cc). Быстрый режим только для RTX 20xx, 30xx и 40xx." 'Yellow'
    Say "  Будет собран движок для процессора: работает везде, медленнее." 'Yellow'
} else {
    Say "Видеокарта NVIDIA не найдена -> движок для процессора." 'Yellow'
}

# --- программы -----------------------------------------------------------------------------
function VsDevCmd {
    $vw = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path $vw)) { return $null }
    $all = @(& $vw -all -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -sort -property installationPath 2>$null)
    # несколько Visual Studio: берём ту, где CMake и Ninja идут в комплекте, иначе самую новую
    $inst = $all | Where-Object { Test-Path (Join-Path $_ 'Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe') } | Select-Object -First 1
    if (-not $inst) { $inst = $all | Select-Object -First 1 }
    if (-not $inst) { return $null }
    $bat = Join-Path $inst 'VC\Auxiliary\Build\vcvars64.bat'
    if (Test-Path $bat) { return $bat } else { return $null }
}
$vcvars = VsDevCmd
if ($vcvars) {
    # CMake и Ninja, которые идут вместе с Visual Studio, подходят: добавим их в PATH на время установки
    $vsRoot = Split-Path (Split-Path (Split-Path (Split-Path $vcvars)))
    foreach ($sub in @('Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin', 'Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja')) {
        $d = Join-Path $vsRoot $sub
        if (Test-Path $d) { $env:PATH = "$d;$env:PATH" }
    }
}
$need = @()   # @(название, команда winget)
if (-not $vcvars) { $need += ,@('Visual Studio Build Tools (C++)', 'winget install --id Microsoft.VisualStudio.2022.BuildTools --override "--add Microsoft.VisualStudio.Workload.VCTools --passive"') }
if (-not (Have 'cmake')) { $need += ,@('CMake', 'winget install --id Kitware.CMake') }
if (-not (Have 'ninja')) { $need += ,@('Ninja', 'winget install --id Ninja-build.Ninja') }
if ($turing -and -not (Have 'nvcc')) { $need += ,@('CUDA Toolkit', 'winget install --id Nvidia.CUDA') }
if (-not $SkipApp -and -not (Have 'cargo')) { $need += ,@('Rust', 'winget install --id Rustlang.Rustup') }
if (-not (Have 'ffmpeg')) { $need += ,@('ffmpeg (для mp3, mp4 и т. п.; WAV 16 кГц без него)', 'winget install --id Gyan.FFmpeg') }

foreach ($t in @('Visual Studio Build Tools (C++)', 'CMake', 'Ninja', 'CUDA Toolkit', 'Rust', 'ffmpeg')) {
    $missing = $need | Where-Object { $_[0] -like "$t*" }
    if ($missing) { Say "  [нет] $t" 'Yellow' } elseif ($t -ne 'CUDA Toolkit' -or $turing) { Say "  [ок]  $t" 'Green' }
}

# --- модели --------------------------------------------------------------------------------
$models = Join-Path $root 'models'
# модели ищем там же, где и окно: TACHYON_MODELS, models в проекте, ~\whisper
$modelDirs = @($env:TACHYON_MODELS, $models, (Join-Path $env:USERPROFILE 'whisper')) | Where-Object { $_ -and (Test-Path $_) }
function FindModel($name) { foreach ($d in $modelDirs) { if (Test-Path (Join-Path $d $name)) { return $true } } return $false }
$haveFast = (FindModel 'Whisper-Turbo-W4P.bin') -and (FindModel 'Whisper-Turbo-W4A4-QAT.bin') -and (FindModel 'Whisper-Turbo-WDEC.wd4')
$haveStock = (FindModel 'ggml-large-v3-turbo-q5_0.bin') -or (FindModel 'ggml-large-v3-turbo-q8_0.bin') -or (FindModel 'ggml-large-v3-turbo.bin')
$haveVad = FindModel 'ggml-silero-v5.1.2.bin'
if ($turing) {
    if ($haveFast) { Say "  [ок]  модель и веса быстрого режима" 'Green' } else { Say "  [нет] файлы быстрого режима в models\ (4 файла со страницы Releases, см. README)" 'Yellow' }
} else {
    if ($haveStock) { Say "  [ок]  обычная модель Whisper" 'Green' } else { Say "  [нет] обычная модель ggml-large-v3-turbo-q5_0.bin (574 МБ), предложу скачать" 'Yellow' }
}
if (-not $haveVad) { Say "  [нет] ggml-silero-v5.1.2.bin (детектор речи, 0,9 МБ)" 'Yellow' }

if ($Check) { Say "`nПроверка закончена, ничего не изменено." 'Cyan'; exit 0 }

# --- установка недостающих программ ---------------------------------------------------------
if ($need.Count -gt 0) {
    if (-not (Have 'winget')) {
        Say "`nНет winget. Поставьте вручную:" 'Red'
        $need | ForEach-Object { Say "  $($_[0])" }
        exit 1
    }
    Say "`nНедостающие программы:" 'Cyan'
    $need | ForEach-Object { Say "  $($_[1])" }
    if (Ask "Установить их сейчас через winget? (потребуется подтверждение Windows, после этого откройте окно PowerShell заново и запустите установку ещё раз)") {
        $need | ForEach-Object { Say "-> $($_[0])" 'Cyan'; Invoke-Expression $_[1] }
        Say "Готово. Откройте НОВОЕ окно PowerShell и запустите install.ps1 ещё раз." 'Green'
        exit 0
    }
    Say "Без этих программ сборка невозможна. Поставьте их и запустите установку снова." 'Red'
    exit 1
}

# --- движок --------------------------------------------------------------------------------
if (-not $SkipEngine) {
    $dir = if ($turing) { 'build-cuda' } else { 'build-cpu' }
    $cuda = if ($turing) { "-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=$arch -DGGML_CUDA_GRAPHS=ON" } else { '-DGGML_CUDA=OFF' }
    Say "`nСборка движка в $dir\bin (несколько минут)..." 'Cyan'
    $cmd = "call `"$vcvars`" >nul && cmake -S . -B $dir -G Ninja $cuda -DCMAKE_BUILD_TYPE=Release && cmake --build $dir --config Release"
    & cmd /c $cmd
    if ($LASTEXITCODE -ne 0) { Say "Сборка движка не удалась (см. вывод выше)." 'Red'; exit 1 }
}

# --- окно ----------------------------------------------------------------------------------
if (-not $SkipApp) {
    Say "`nСборка окна..." 'Cyan'
    Push-Location (Join-Path $root 'app')
    & cargo build --release
    $rc = $LASTEXITCODE
    Pop-Location
    if ($rc -ne 0) { Say "Сборка окна не удалась (см. вывод выше)." 'Red'; exit 1 }
}

# --- недостающие модели ---------------------------------------------------------------------
New-Item -ItemType Directory -Force $models | Out-Null
function Download($name, $url, $size) {
    if (Ask "Скачать $name ($size) с $(([uri]$url).Host)?") {
        Say "-> $name" 'Cyan'
        Invoke-WebRequest -Uri $url -OutFile (Join-Path $models $name) -UseBasicParsing
    }
}
if (-not $haveVad) { Download 'ggml-silero-v5.1.2.bin' 'https://huggingface.co/ggml-org/whisper-vad/resolve/main/ggml-silero-v5.1.2.bin' '0,9 МБ' }
if (-not $turing -and -not $haveStock) {
    Download 'ggml-large-v3-turbo-q5_0.bin' 'https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin' '574 МБ'
}

Say "`n=== Готово ===" 'Green'
$exe = Join-Path $root 'app\target\release\tachyon.exe'
if (Test-Path $exe) {
    & $exe info
    Say "`nЗапуск: $exe   (или перетащите файл на этот exe)" 'Cyan'
}
if ($turing -and -not $haveFast) {
    Say "Осталось положить в models\ четыре файла быстрого режима (страница Releases)." 'Yellow'
}
