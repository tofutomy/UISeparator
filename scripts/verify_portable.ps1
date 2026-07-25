param(
    [Parameter(Mandatory = $true)]
    [string]$PortableRoot
)

$ErrorActionPreference = 'Stop'

function Get-Sha256Hex {
    param([Parameter(Mandatory = $true)][string]$Path)
    $stream = [System.IO.File]::OpenRead($Path)
    try {
        $sha256 = [System.Security.Cryptography.SHA256]::Create()
        try {
            return ([BitConverter]::ToString($sha256.ComputeHash($stream))).Replace('-', '').ToLowerInvariant()
        }
        finally {
            $sha256.Dispose()
        }
    }
    finally {
        $stream.Dispose()
    }
}

$portable = [System.IO.Path]::GetFullPath($PortableRoot)
$runtime = Join-Path $portable '_internal\runtime\llama\win-x64-cuda12'
if (-not (Test-Path -LiteralPath $runtime)) {
    $runtime = Join-Path $portable 'runtime\llama\win-x64-cuda12'
}
$manifest = Get-Content -LiteralPath (Join-Path $runtime 'manifest.json') -Raw | ConvertFrom-Json
$files = Get-Content -LiteralPath (Join-Path $runtime 'files.json') -Raw | ConvertFrom-Json

if ($files.runtimeVersion -ne $manifest.version) {
    throw "Runtime version mismatch: $($files.runtimeVersion) != $($manifest.version)"
}
foreach ($item in $files.files) {
    $path = Join-Path $runtime $item.name
    if (-not (Test-Path -LiteralPath $path)) {
        throw "Missing bundled file: $($item.name)"
    }
    $actual = Get-Sha256Hex -Path $path
    if ($actual -ne $item.sha256.ToLowerInvariant()) {
        throw "Bundled file hash mismatch: $($item.name)"
    }
}
Write-Host "Portable $(Split-Path -Leaf $portable) verified with llama.cpp $($manifest.version)."
