param(
    [switch]$SkipRuntimeFetch,
    [switch]$Clean,
    [ValidateSet('All', 'UISeparator', 'UIRenamer')]
    [string]$Tool = 'All'
)

$ErrorActionPreference = 'Stop'
$scriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot = [System.IO.Path]::GetFullPath((Join-Path $scriptRoot '..'))
$runtimeRoot = Join-Path $repoRoot 'runtime\llama\win-x64-cuda12'
$executable = Join-Path $runtimeRoot 'llama-server.exe'
$hashes = Join-Path $runtimeRoot 'files.json'
$globalSettings = Join-Path ([Environment]::GetFolderPath('LocalApplicationData')) 'UISeparator\settings.json'

if (-not (Test-Path -LiteralPath $globalSettings)) {
    $legacySettings = @(
        (Join-Path $repoRoot 'dist\UISeparator\data\settings.json'),
        (Join-Path $repoRoot '.uisep-data\settings.json')
    ) | Where-Object { Test-Path -LiteralPath $_ } |
        Sort-Object { (Get-Item -LiteralPath $_).LastWriteTimeUtc } -Descending |
        Select-Object -First 1
    if ($legacySettings) {
        $globalSettingsDirectory = Split-Path -Parent $globalSettings
        New-Item -ItemType Directory -Path $globalSettingsDirectory -Force | Out-Null
        Copy-Item -LiteralPath $legacySettings -Destination $globalSettings
        Write-Host "Migrated settings to $globalSettings"
    }
}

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
    if ($Tool -in ('All', 'UISeparator')) {
        $arguments = @('-m', 'PyInstaller', 'packaging\uisep.spec', '--noconfirm')
        if ($Clean) {
            $arguments += '--clean'
        }
        & python @arguments
        if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed: $LASTEXITCODE" }
        & (Join-Path $scriptRoot 'verify_portable.ps1') -PortableRoot (Join-Path $repoRoot 'dist\UISeparator')
        if ($LASTEXITCODE -ne 0) { throw "Portable verification failed: $LASTEXITCODE" }
    }
    if ($Tool -in ('All', 'UIRenamer')) {
        $renameArguments = @('-m', 'PyInstaller', 'packaging\uisep_rename.spec', '--noconfirm')
        if ($Clean) {
            $renameArguments += '--clean'
        }
        & python @renameArguments
        if ($LASTEXITCODE -ne 0) { throw "PyInstaller (UIRenamer) failed: $LASTEXITCODE" }
        & (Join-Path $scriptRoot 'verify_portable.ps1') -PortableRoot (Join-Path $repoRoot 'dist\UIRenamer')
        if ($LASTEXITCODE -ne 0) { throw "UIRenamer verification failed: $LASTEXITCODE" }
    }
}
finally {
    Pop-Location
}
