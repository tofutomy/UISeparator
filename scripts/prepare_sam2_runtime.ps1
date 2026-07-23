param(
    [string]$ComfyRoot = 'I:\Stable diffusion\ComfyUI-aki-v3\ComfyUI'
)

$ErrorActionPreference = 'Stop'
$resolvedRoot = [System.IO.Path]::GetFullPath($ComfyRoot)
$distributionRoot = Split-Path -Parent $resolvedRoot
$candidates = @(
    (Join-Path $distributionRoot 'python_embeded\python.exe'),
    (Join-Path $distributionRoot 'python\python.exe'),
    (Join-Path $distributionRoot 'venv\Scripts\python.exe'),
    (Join-Path $resolvedRoot '.venv\Scripts\python.exe')
)
$gpuPython = $candidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
if (-not $gpuPython) {
    throw "No ComfyUI GPU Python was found beside: $resolvedRoot"
}

& $gpuPython -c "import torch, torchvision; assert torch.cuda.is_available(), 'CUDA is unavailable'"
if ($LASTEXITCODE -ne 0) {
    throw 'The detected Python does not have a working CUDA PyTorch/Torchvision pair. Repair the ComfyUI runtime first.'
}

& $gpuPython -c "from transformers import Sam2Model, Sam2Processor; from transformers.pipelines import MaskGenerationPipeline"
if ($LASTEXITCODE -ne 0) {
    & $gpuPython -m pip install 'transformers>=4.57.6,<6'
    if ($LASTEXITCODE -ne 0) {
        throw "Transformers installation failed: $LASTEXITCODE"
    }
}

& $gpuPython -c "import torch; from transformers import Sam2Model, Sam2Processor; from transformers.pipelines import MaskGenerationPipeline; print(f'SAM2 runtime ready: {torch.__version__}, CUDA={torch.cuda.is_available()}')"
if ($LASTEXITCODE -ne 0) {
    throw "SAM2 runtime verification failed: $LASTEXITCODE"
}
