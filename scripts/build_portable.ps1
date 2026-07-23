param(
    [switch]$SkipRuntimeFetch,
    [switch]$Clean
)

$ErrorActionPreference = 'Stop'
$scriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot = [System.IO.Path]::GetFullPath((Join-Path $scriptRoot '..'))
$runtimeRoot = Join-Path $repoRoot 'runtime\llama\win-x64-cuda12'
$executable = Join-Path $runtimeRoot 'llama-server.exe'
$hashes = Join-Path $runtimeRoot 'files.json'

if (-not $SkipRuntimeFetch -and (-not (Test-Path -LiteralPath $executable) -or -not (Test-Path -LiteralPath $hashes))) {
    & (Join-Path $scriptRoot 'fetch_llama_runtime.ps1')
}
if (-not (Test-Path -LiteralPath $executable) -or -not (Test-Path -LiteralPath $hashes)) {
    throw 'Bundled llama-server runtime is incomplete. Run scripts\fetch_llama_runtime.ps1 first.'
}

Push-Location $repoRoot
try {
    python -m pip install -e '.[dev,psd]'
    if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed: $LASTEXITCODE" }
    python -m pytest
    if ($LASTEXITCODE -ne 0) { throw "Test suite failed: $LASTEXITCODE" }
    $arguments = @('-m', 'PyInstaller', 'packaging\uisep.spec', '--noconfirm')
    if ($Clean) {
        $arguments += '--clean'
    }
    & python @arguments
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed: $LASTEXITCODE" }
    & (Join-Path $scriptRoot 'verify_portable.ps1') -PortableRoot (Join-Path $repoRoot 'dist\UISeparator')
    if ($LASTEXITCODE -ne 0) { throw "Portable verification failed: $LASTEXITCODE" }
}
finally {
    Pop-Location
}
