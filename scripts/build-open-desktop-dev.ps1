# Thin launcher for the "Build & Open Desktop App (Dev)" task on Windows.
# Extends PATH for editor-launched shells, then locates Python 3.12+ or uv.
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Add-PathDirectory {
    param([string]$Directory)

    if ([string]::IsNullOrEmpty($Directory) -or -not (Test-Path -LiteralPath $Directory -PathType Container)) {
        return
    }
    $entries = $env:PATH -split ';'
    if ($entries -contains $Directory) {
        return
    }
    $env:PATH = "$Directory;$env:PATH"
}

function Test-Python312 {
    param([string[]]$Command)

    $exe = $Command[0]
    $prefix = @($Command | Select-Object -Skip 1)
    if (-not (Get-Command $exe -ErrorAction SilentlyContinue)) {
        return $false
    }
    try {
        & $exe @prefix -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)' *> $null
        return $LASTEXITCODE -eq 0
    } catch {
        return $false
    }
}

$userHome = if ($env:HOME) { $env:HOME } else { $env:USERPROFILE }
$toolDirs = @()
if ($userHome) {
    $toolDirs += Join-Path $userHome '.cargo\bin'
    $toolDirs += Join-Path $userHome '.local\bin'
    $toolDirs += Join-Path $userHome '.volta\bin'
}
if ($env:LOCALAPPDATA) {
    $toolDirs += Join-Path $env:LOCALAPPDATA 'mise\shims'
}
# Prepend in reverse so the listed order is the priority order.
for ($i = $toolDirs.Count - 1; $i -ge 0; $i--) {
    Add-PathDirectory $toolDirs[$i]
}

$devScript = Join-Path $PSScriptRoot 'dev_desktop.py'

$pythonCandidates = @(
    @('py', '-3.12'),
    @('py', '-3.13'),
    @('py', '-3.14'),
    @('py', '-3'),
    @('python')
)
foreach ($candidate in $pythonCandidates) {
    if (Test-Python312 $candidate) {
        $exe = $candidate[0]
        $prefix = @($candidate | Select-Object -Skip 1)
        & $exe @prefix $devScript @args
        exit $LASTEXITCODE
    }
}
if (Get-Command uv -ErrorAction SilentlyContinue) {
    & uv run --no-project --python '>=3.12' $devScript @args
    exit $LASTEXITCODE
}

[Console]::Error.WriteLine('Error: Python 3.12 or newer (or uv) is required to build Ragtime Desktop.')
exit 2
