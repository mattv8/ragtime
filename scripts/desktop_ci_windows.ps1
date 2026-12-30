# The hosted Windows build account is elevated. Only this one-job fixture account
# executes the extracted service, PostgreSQL, folder grants and native supervisor.
[CmdletBinding()]
param(
    [string]$ProbeSid,
    [string]$Revision = $env:GITHUB_SHA,
    [string]$Python,
    [string]$ProbeActions,
    [string]$ProbeRunner
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
if (-not $IsWindows) { throw 'This verifier requires Windows' }

function Assert-VisibleDirectory([string]$Path) {
    $directory = Get-Item -LiteralPath $Path -Force
    $forbidden = [IO.FileAttributes]::Hidden -bor [IO.FileAttributes]::System -bor [IO.FileAttributes]::ReparsePoint
    while ($directory.Parent) {
        if ($directory.Attributes -band $forbidden) { throw 'Hidden, system or linked test root' }
        $directory = $directory.Parent
    }
}

function Set-ProbeRunnerContext {
    param([string]$Actions, [string]$Runner)
    if ($env:GITHUB_ACTIONS -or $env:RUNNER_ENVIRONMENT -or $env:GITHUB_WORKSPACE) {
        throw 'The secondary logon inherited the build account environment'
    }
    if ($Actions -cne 'true' -or $Runner -cne 'github-hosted') {
        throw 'Missing or invalid hosted runner context'
    }
    $env:GITHUB_ACTIONS = $Actions
    $env:RUNNER_ENVIRONMENT = $Runner
}

function Assert-DisposableUserProfile {
    param([hashtable]$Expected = @{
        USERPROFILE  = [Environment]::GetFolderPath('UserProfile')
        APPDATA      = [Environment]::GetFolderPath('ApplicationData')
        LOCALAPPDATA = [Environment]::GetFolderPath('LocalApplicationData')
    })
    $problems = @()
    foreach ($name in @('USERPROFILE', 'APPDATA', 'LOCALAPPDATA')) {
        $actual = [Environment]::GetEnvironmentVariable($name)
        $want = [string]$Expected[$name]
        if (!$actual -and !$want) {
            $problems += "$name=both-missing"
        } elseif (!$actual) {
            $problems += "$name=missing"
        } elseif (!$want) {
            $problems += "$name=folder-missing"
        } elseif ($actual -ne $want) {
            $problems += "$name=mismatch"
        }
    }
    if ($problems.Count -gt 0) {
        throw "Expected the disposable user profile ($($problems -join ', '))"
    }
}

# Same list as TELEMETRY_HOSTS in desktop_ci.py.
$telemetryHosts = @(
    'events.data.microsoft.com', 'dc.services.visualstudio.com', 'ingest.sentry.io',
    'api.segment.io', 'google-analytics.com', 'posthog.com',
    'bugsnag.com', 'api.mixpanel.com', 'amplitude.com',
    'checkpoint.prisma.io'
)
$dnsLog = 'Microsoft-Windows-DNS-Client/Operational'

function Start-NameWatch {
    & wevtutil.exe set-log $dnsLog /enabled:true /maxsize:67108864 /quiet:true
    if ($LASTEXITCODE) { throw 'Cannot enable the name lookup log' }
    $script:watchStart = Get-Date
    $null = Register-CimIndicationEvent -ClassName Win32_ProcessStartTrace -SourceIdentifier RagtimeProcesses
}

# Lists what the test user's processes looked up. WebView2 sends its own diagnostic data, so its names are
# only listed; any other process that asks for a reporting service fails the job.
function Write-NameWatch([string]$Sid) {
    $programs = @{}
    foreach ($started in Get-Event -SourceIdentifier RagtimeProcesses -ErrorAction SilentlyContinue) {
        $process = $started.SourceEventArgs.NewEvent
        $programs[[int]$process.ProcessID] = [string]$process.ProcessName
    }
    Unregister-Event -SourceIdentifier RagtimeProcesses
    $filter = @{ LogName = $dnsLog; Id = 3006; StartTime = $script:watchStart }
    $lookups = @(Get-WinEvent -FilterHashtable $filter -ErrorAction SilentlyContinue |
        Where-Object { $_.UserId -and $_.UserId.Value -eq $Sid } |
        ForEach-Object {
            $program = $programs[[int]$_.ProcessId]
            [pscustomobject]@{ Program = $program ? $program : 'unknown'; Name = ([string]$_.Properties[0].Value).TrimEnd('.') }
        })
    $lines = @($lookups | Group-Object Program, Name | Sort-Object Name | ForEach-Object { "- $($_.Name): $($_.Count)" })
    $proven = @($lookups | Where-Object Name -eq 'ragtime-watch-selftest.invalid').Count -gt 0
    $title = $proven ? 'Names looked up by the Windows test user' : 'Name watch NOT PROVEN: its self-test did not appear'
    @("### $title", '') + $lines | Tee-Object -FilePath $env:GITHUB_STEP_SUMMARY -Append
    if (-not $proven) { throw 'The name lookup watch did not record its own self-test' }
    foreach ($lookup in $lookups) {
        $reporting = $telemetryHosts | Where-Object { $lookup.Name -eq $_ -or $lookup.Name.EndsWith(".$_") }
        if ($reporting -and $lookup.Program -ne 'msedgewebview2.exe') { throw "$($lookup.Program) looked up $($lookup.Name)" }
    }
}

function Invoke-Probe {
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    $principal = [Security.Principal.WindowsPrincipal]::new($identity)
    if ($identity.User.Value -ne $ProbeSid -or $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
        throw 'Expected the disposable standard user'
    }
    $base = $PSScriptRoot
    $work = Join-Path $base 'work'
    try {
        Assert-VisibleDirectory $work
        $acl = Get-Acl -LiteralPath $work
        $rules = $acl.GetAccessRules($true, $true, [Security.Principal.SecurityIdentifier])
        if (-not $acl.AreAccessRulesProtected -or $rules.Count -ne 1 -or $rules[0].IdentityReference.Value -ne $ProbeSid) {
            throw 'Test root is not private to the standard user'
        }
        Assert-DisposableUserProfile
        Set-ProbeRunnerContext $ProbeActions $ProbeRunner
        $env:TEMP = $env:TMP = $env:TMPDIR = $work
        $env:PATH = "$env:SystemRoot\System32;$env:SystemRoot;$env:ProgramFiles\7-Zip"
        Set-Location -LiteralPath $work
        Copy-Item -Path "$base\source\*" -Destination $work -Recurse
        & $Python -I -B -c 'import os, pathlib, tempfile; p = pathlib.Path.cwd(); assert all(pathlib.Path(os.environ[k]) == p for k in ("TMPDIR", "TMP", "TEMP")); assert pathlib.Path(tempfile.gettempdir()) == p'
        if ($LASTEXITCODE) { throw 'Invalid working directory or temporary-directory access' }
        # Expected to fail; the name must then appear in the watch.
        & $Python -I -B -c 'import socket; socket.getaddrinfo("ragtime-watch-selftest.invalid", 443)' 2>$null
        & $Python -I -B scripts/desktop_ci.py verify windows-x64 "$base\artifact" $Revision --lifecycle "$base\lifecycle.exe"
        if ($LASTEXITCODE) { throw 'Standard-user verification failed' }
        & $Python -I -B scripts/desktop_ci_window.py windows-x64 "$base\artifact" $Revision
        if ($LASTEXITCODE) { throw 'Packaged desktop window check failed' }
    } finally {
        Set-Location -LiteralPath $base
        Remove-Item -LiteralPath $work -Recurse -Force
    }
}

if ($ProbeSid) {
    Invoke-Probe
    exit 0
}
if ($env:GITHUB_ACTIONS -ne 'true' -or $env:RUNNER_ENVIRONMENT -ne 'github-hosted' -or $env:RUNNER_OS -ne 'Windows') {
    throw 'Account creation is limited to disposable GitHub-hosted Windows runners'
}

$name = 'rtci' + [guid]::NewGuid().ToString('N').Substring(0, 12)
$base = Join-Path ([IO.Path]::GetPathRoot($env:RUNNER_TEMP)) $name
$account = $null
$created = $false
$work = Join-Path $base 'work'
# One ephemeral logon, generated in memory. Never place its value in arguments or runner outputs.
$password = ConvertTo-SecureString ('Q2!' + [guid]::NewGuid().ToString('N')) -AsPlainText -Force
try {
    $account = New-LocalUser -Name $name -Password $password -AccountExpires (Get-Date).AddHours(2) -UserMayNotChangePassword
    $sid = $account.SID.Value
    $users = [Security.Principal.SecurityIdentifier]::new('S-1-5-32-545')
    if ($sid -notin (Get-LocalGroupMember -SID $users).SID.Value) {
        Add-LocalGroupMember -SID $users -Member $account
    }
    $owner = [Security.Principal.WindowsIdentity]::GetCurrent().User.Value
    $null = New-Item -ItemType Directory -Path $base
    $created = $true
    & icacls.exe $base /inheritance:r /grant:r "*${owner}:(OI)(CI)F" "*${sid}:(OI)(CI)RX"
    if ($LASTEXITCODE) { throw 'Cannot isolate build inputs' }
    $source = Join-Path $base 'source'
    $artifact = Join-Path $base 'artifact'
    $null = New-Item -ItemType Directory -Path $source, $artifact, $work
    foreach ($path in @('scripts/desktop_ci.py', 'scripts/desktop_ci_window.py', 'desktop/packaging/host_paths.py', 'desktop/packaging/sources.json',
                        'desktop/packaging/locks/windows-x64.txt', 'desktop/packaging/locks/cuda/windows-x64.txt', 'desktop/src-tauri/tauri.conf.json',
                        'dotnet/third-party-hashes.txt', 'dotnet/LICENSES.txt', 'prisma/schema.prisma', 'prisma/migrations')) {
        $dest = Join-Path $source $path
        $null = New-Item -ItemType Directory -Path (Split-Path $dest) -Force
        Copy-Item -LiteralPath $path -Destination $dest -Recurse
    }
    $null = New-Item -ItemType Directory -Path "$source\tests"
    Copy-Item -Path 'tests\test_desktop*.py' -Destination "$source\tests"
    Copy-Item -LiteralPath 'tests\__init__.py', 'tests\desktop_provider_fakes.py' -Destination "$source\tests"
    foreach ($entry in @('payload', 'packages', 'manifest.json', 'verification-roots.json')) {
        Copy-Item -LiteralPath "$env:RUNNER_TEMP\desktop\$entry" -Destination $artifact -Recurse
    }
    foreach ($entry in @('inputs', 'wheel-evidence')) {
        $evidence = Join-Path "$env:RUNNER_TEMP\desktop" $entry
        if (Test-Path -LiteralPath $evidence -PathType Container) {
            Copy-Item -LiteralPath $evidence -Destination $artifact -Recurse
        }
    }
    Copy-Item -LiteralPath "$env:RUNNER_TEMP\desktop\lifecycle.exe" -Destination $base
    Copy-Item -LiteralPath $PSCommandPath -Destination "$base\probe.ps1"
    & icacls.exe $work /inheritance:r /grant:r "*${sid}:(OI)(CI)F"
    if ($LASTEXITCODE) { throw 'Cannot secure test workspace' }
    $credential = [PSCredential]::new("$env:COMPUTERNAME\$name", $password)
    $pythonPath = (Get-Command python.exe).Source
    # PowerShell 7 passes the build account's environment block to CreateProcessWithLogonW unless
    # -UseNewEnvironment is set (which passes NULL so Windows builds it from the target user's profile).
    # Do not use -Environment, which overlays onto the build account's environment.
    $arguments = "-NoProfile -NonInteractive -File `"$base\probe.ps1`" -ProbeSid $sid -Revision $Revision -Python `"$pythonPath`""
    $arguments += " -ProbeActions $env:GITHUB_ACTIONS -ProbeRunner $env:RUNNER_ENVIRONMENT"
    Start-NameWatch
    $probe = Start-Process -FilePath "$PSHOME\pwsh.exe" -Credential $credential -LoadUserProfile -UseNewEnvironment -WorkingDirectory $base `
        -ArgumentList $arguments -Wait -PassThru -RedirectStandardOutput "$base\out.log" -RedirectStandardError "$base\err.log"
    Get-Content -LiteralPath "$base\out.log", "$base\err.log"
    try { Write-NameWatch $sid } finally { if ($probe.ExitCode -ne 0) { throw 'Non-elevated Windows checks failed' } }
} finally {
    $password.Dispose()
    try {
        if ($account) { Remove-LocalUser -SID $account.SID }
    } finally {
        if ($created) {
            # On failed secondary logon, the child never got a chance to clean up.
            if (Get-ChildItem -LiteralPath $base -Filter 'work' -Force) {
                & icacls.exe $work /grant:r "*${owner}:(OI)(CI)F" /L
                if ($LASTEXITCODE) { throw 'Cannot reclaim the disposable test directory' }
            }
            Remove-Item -LiteralPath $base -Recurse -Force
        }
    }
}
