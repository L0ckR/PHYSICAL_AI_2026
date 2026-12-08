# Dot-source from the project root. The MuJoCo GLFW context is off-screen.
$env:MUJOCO_GL = 'glfw'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:HF_HOME = Join-Path (Get-Location) '.runtime/huggingface-windows'
# Datasets derives lock names from the full cache path. A short temporary
# junction keeps those paths within Win32 limits and the cache inside the project.
$datasetCache = Join-Path $env:HF_HOME 'datasets'
$cacheAlias = Join-Path ([System.IO.Path]::GetTempPath()) 'pai-ur5e-ds'
New-Item -ItemType Directory -Force $datasetCache | Out-Null
if (-not (Test-Path -LiteralPath $cacheAlias)) {
    New-Item -ItemType Junction -Path $cacheAlias -Target $datasetCache | Out-Null
}
if ((Get-Item -LiteralPath $cacheAlias).Target -ne $datasetCache) {
    throw "Dataset cache alias already belongs to a different directory: $cacheAlias"
}
$env:HF_DATASETS_CACHE = $cacheAlias
$env:HF_HUB_OFFLINE = '1'
$env:HF_DATASETS_OFFLINE = '1'
$env:HF_HUB_DISABLE_TELEMETRY = '1'
$env:WANDB_MODE = 'offline'
$env:MPLCONFIGDIR = Join-Path (Get-Location) '.runtime/matplotlib-windows'
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONUTF8 = '1'
