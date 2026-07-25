param(
    [switch]$Force
)

$ErrorActionPreference = 'Stop'
$scriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot = [System.IO.Path]::GetFullPath((Join-Path $scriptRoot '..'))
$runtimeRoot = [System.IO.Path]::GetFullPath((Join-Path $repoRoot 'runtime\llama\win-x64-cuda12'))
$manifestPath = Join-Path $runtimeRoot 'manifest.json'
$downloadRoot = [System.IO.Path]::GetFullPath((Join-Path $repoRoot 'runtime\llama\.downloads'))

if (-not $runtimeRoot.StartsWith($repoRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Runtime target escaped repository root: $runtimeRoot"
}
if (-not (Test-Path -LiteralPath $manifestPath)) {
    throw "Missing runtime manifest: $manifestPath"
}

$manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json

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

$required = @($manifest.requiredFiles | ForEach-Object { Join-Path $runtimeRoot $_ })
if (-not $Force -and ($required | Where-Object { -not (Test-Path -LiteralPath $_) }).Count -eq 0) {
    Write-Host "llama.cpp runtime is already present. Use -Force to refresh it."
    exit 0
}

$staging = Join-Path ([System.IO.Path]::GetTempPath()) ("uisep-llama-" + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $staging | Out-Null
New-Item -ItemType Directory -Path $downloadRoot -Force | Out-Null

try {
    foreach ($archive in $manifest.archives) {
        $archivePath = Join-Path $downloadRoot $archive.name
        $validCached = $false
        if (Test-Path -LiteralPath $archivePath) {
            $cachedHash = Get-Sha256Hex -Path $archivePath
            $validCached = $cachedHash -eq $archive.sha256.ToLowerInvariant()
        }
        if (-not $validCached) {
            Write-Host "Downloading $($archive.name) with resume and retry support..."
            & curl.exe --fail --location --retry 8 --retry-delay 2 --retry-all-errors --continue-at - --output $archivePath $archive.url
            if ($LASTEXITCODE -ne 0) {
                throw "Download failed for $($archive.name) with curl exit code $LASTEXITCODE"
            }
        }
        $actual = Get-Sha256Hex -Path $archivePath
        if ($actual -ne $archive.sha256.ToLowerInvariant()) {
            Write-Host "Cached archive hash mismatch; retrying a fresh download..."
            Remove-Item -LiteralPath $archivePath -Force
            & curl.exe --fail --location --retry 8 --retry-delay 2 --retry-all-errors --output $archivePath $archive.url
            if ($LASTEXITCODE -ne 0) {
                throw "Fresh download failed for $($archive.name) with curl exit code $LASTEXITCODE"
            }
            $actual = Get-Sha256Hex -Path $archivePath
            if ($actual -ne $archive.sha256.ToLowerInvariant()) {
                throw "SHA256 mismatch for $($archive.name): $actual"
            }
        }
        $extractRoot = Join-Path $staging ([System.IO.Path]::GetFileNameWithoutExtension($archive.name))
        Expand-Archive -LiteralPath $archivePath -DestinationPath $extractRoot -Force
        Get-ChildItem -LiteralPath $extractRoot -Recurse -File | ForEach-Object {
            $target = Join-Path $runtimeRoot $_.Name
            Copy-Item -LiteralPath $_.FullName -Destination $target -Force
        }
    }

    @($manifest.version, $manifest.commit) | Set-Content -LiteralPath (Join-Path $runtimeRoot 'VERSION') -Encoding ASCII
    $files = Get-ChildItem -LiteralPath $runtimeRoot -File | Where-Object {
        $_.Name -notin @('manifest.json', 'files.json', 'README.md', '.gitkeep')
    } | Sort-Object Name | ForEach-Object {
        [pscustomobject]@{
            name = $_.Name
            size = $_.Length
            sha256 = Get-Sha256Hex -Path $_.FullName
        }
    }
    [pscustomobject]@{
        schemaVersion = 1
        runtimeVersion = $manifest.version
        generatedAt = [DateTime]::UtcNow.ToString('o')
        files = @($files)
    } | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $runtimeRoot 'files.json') -Encoding UTF8

    foreach ($path in $required) {
        if (-not (Test-Path -LiteralPath $path)) {
            throw "Official archives did not provide required file: $path"
        }
    }
    Write-Host "Bundled llama.cpp runtime $($manifest.version) is ready."
    foreach ($archive in $manifest.archives) {
        $cached = Join-Path $downloadRoot $archive.name
        if (Test-Path -LiteralPath $cached) {
            Remove-Item -LiteralPath $cached -Force
        }
    }
}
finally {
    if (Test-Path -LiteralPath $staging) {
        Remove-Item -LiteralPath $staging -Recurse -Force
    }
}
