# Windows PowerShell 5.1 runs on .NET Framework 4, like the shipped helper. The unit tests do not cover how the built
# DLLs use the registry, the CLR and the shared assembly cache. This does, with a stand-in for the CAD program:
# it needs no SOLIDWORKS and no licence. It changes machine registrations, so run it only on a disposable runner.
param([ValidateSet('', 'installed', 'cached')][string]$Scenario = '')
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$Release = 'SldWorks.Application.30'
$ClassId = '{5E1B7E0C-3F0B-4B55-9C0E-7D6C1D9A2F41}'
$InteropNames = 'SolidWorks.Interop.sldworks', 'SolidWorks.Interop.swconst', 'SolidWorks.Interop.swpublished'

function Get-PrivateMethod([Reflection.Assembly]$Assembly, [string]$Type, [string]$Method) {
    $found = $Assembly.GetType("Ragtime.SolidWorks.Runtime.$Type", $true).GetMethod($Method, [Reflection.BindingFlags]'Static, NonPublic')
    if (-not $found) { throw "Missing method $Type.$Method" }
    return $found
}

function Assert-StrongNameCheck([Reflection.MethodInfo]$Require, [string]$Signed, [string]$Changed) {
    $null = $Require.Invoke($null, [object[]]@($Signed))
    $bytes = [IO.File]::ReadAllBytes($Signed)
    $middle = [int][Math]::Floor($bytes.Length / 2)
    $bytes[$middle] = $bytes[$middle] -bxor 1
    [IO.File]::WriteAllBytes($Changed, $bytes)
    try {
        $null = $Require.Invoke($null, [object[]]@($Changed))
    } catch {
        $cause = $_.Exception.GetBaseException()
        # Another code means that the check could not run, which must not count as a refusal.
        if ($cause.GetType().Name -cne 'InteropLoadException' -or $cause.Message -cne 'bad_signature') {
            throw "The changed DLL failed for another reason: $cause"
        }
        return
    }
    throw 'The strong-name check accepted a changed DLL'
}

function Assert-LongPath([Reflection.MethodInfo]$LongPath, [string]$Short, [string]$Long) {
    if ($Short -notmatch '~\d' -or $Short -eq $Long) {
        throw "This drive creates no short 8.3 names, so the path check cannot run: $Short"
    }
    $actual = $LongPath.Invoke($null, [object[]]@($Short))
    if ($actual -ne $Long) { throw "Expected the long path $Long for $Short, got: $actual" }
}

function Open-Interops([Reflection.Assembly]$Runtime, [Reflection.Assembly]$Helper) {
    $method = $Helper.GetType('Ragtime.SolidWorks.Host.HostLog', $true).GetMethod('ReportApiLoadFailure')
    $report = [Delegate]::CreateDelegate([Action[string]], $method)
    return $Runtime.GetType('Ragtime.SolidWorks.Runtime.DesktopInterops', $true).GetMethod('Open').Invoke($null, [object[]]@($report))
}

function Assert-LoggedRefusal([scriptblock]$Open, [string]$Log, [string]$Code) {
    $before = if (Test-Path -LiteralPath $Log) { @(Get-Content -LiteralPath $Log).Count } else { 0 }
    try {
        $null = & $Open
    } catch {
        $lines = @(if (Test-Path -LiteralPath $Log) { Get-Content -LiteralPath $Log | Select-Object -Skip $before })
        if ($lines.Count -ne 1 -or -not $lines[0].EndsWith(" solidworks_api_load_failed reason=$Code")) {
            throw "Expected one new log line with $Code, got: $($lines -join ' | ') after: $($_.Exception.GetBaseException())"
        }
        return
    }
    throw "The loader accepted a registration that should fail with $Code"
}

function Assert-OpenedInterops($Interops, [string]$Redist, [bool]$Cached) {
    $expected = $InteropNames | ForEach-Object { Join-Path $Redist "$_.dll" }
    if (Compare-Object @($expected) @($Interops.CompilerReferences)) { throw "Unexpected files: $($Interops.CompilerReferences)" }
    foreach ($file in $expected) {
        $name = [Reflection.AssemblyName]::GetAssemblyName($file).FullName
        $loaded = [Reflection.Assembly]::Load($name)
        if ($loaded.FullName -ne $name -or $loaded.GlobalAssemblyCache -ne $Cached) {
            throw "Loaded $($loaded.FullName), shared cache: $($loaded.GlobalAssemblyCache), expected $Cached"
        }
    }
}

function Set-Registration([Microsoft.Win32.RegistryKey]$Classes, [string]$Command) {
    $key = $Classes.CreateSubKey("$Release\CLSID")
    $key.SetValue('', $ClassId)
    $key.Close()
    if (-not $Command) { return }
    $key = $Classes.CreateSubKey("CLSID\$ClassId\LocalServer32")
    $key.SetValue('', $Command)
    $key.Close()
}

function Assert-CleanMachine([Microsoft.Win32.RegistryKey]$Classes) {
    # GacRemove reports no failure. A leftover would change what the later installer checks load.
    $cached = @(Get-ChildItem "$env:windir\Microsoft.NET\assembly\GAC_*\SolidWorks.Interop.*\*\*.dll", "$env:windir\assembly\GAC*\SolidWorks.Interop.*\*\*.dll" -ErrorAction SilentlyContinue)
    $keys = @($Release, "CLSID\$ClassId" | Where-Object { $Classes.OpenSubKey($_) })
    if ($cached.Count -or $keys.Count) { throw "Left behind after the check: $($cached.FullName) $keys" }
}

function Invoke-Scenario([string]$Name) {
    # The loader binds once per process.
    & "$PSHOME\powershell.exe" -NoProfile -NonInteractive -ExecutionPolicy Bypass -File $PSCommandPath -Scenario $Name
    if ($LASTEXITCODE -ne 0) { throw "The $Name check failed" }
}

function Invoke-InteropCheck {
    if ($PSVersionTable.PSEdition -ne 'Desktop' -or -not [Environment]::Is64BitProcess) { throw 'This check needs 64-bit Windows PowerShell 5.1' }
    if ($env:GITHUB_ACTIONS -ne 'true') { throw 'Run this only on a disposable GitHub runner' }
    $built = Join-Path (Split-Path $PSScriptRoot) 'dotnet\src\Ragtime.SolidWorks.Host\bin\Release\net48'
    $runtime = [Reflection.Assembly]::LoadFrom("$built\Ragtime.SolidWorks.Runtime.dll")
    $helper = [Reflection.Assembly]::LoadFrom("$built\ragtime-solidworks-host.exe")
    # GetFolderPath gives the long profile path; TEMP itself may be a short one. Runners keep it on the system drive.
    $local = [Environment]::GetFolderPath('LocalApplicationData')
    $folder = Join-Path $local 'Temp\Ragtime interop check'
    $redist = "$folder\api\redist"
    if ($Scenario) {
        $interops = Open-Interops $runtime $helper
        Assert-OpenedInterops $interops $redist ($Scenario -eq 'cached')
        $interops.Dispose()
        return "Registry lookup and loading passed: $Scenario"
    }

    $packages = $env:NUGET_PACKAGES
    if (-not $packages) { $packages = Join-Path $env:USERPROFILE '.nuget\packages' }
    $signed = Join-Path $packages 'xarial.xcad.solidworks.interops\0.4.0\lib\net40'
    $log = Join-Path $local 'RagtimeSolidWorks\logs\host.log'
    $machine = [Microsoft.Win32.RegistryKey]::OpenBaseKey('LocalMachine', 'Registry64')
    $classes = $machine.OpenSubKey('SOFTWARE\Classes', $true)
    if ($classes.GetSubKeyNames() -like 'SldWorks.Application*') { throw 'This machine already has a SOLIDWORKS registration' }
    Add-Type -AssemblyName System.EnterpriseServices
    $cache = New-Object System.EnterpriseServices.Internal.Publish
    $null = New-Item -ItemType Directory -Path $redist
    try {
        Assert-StrongNameCheck (Get-PrivateMethod $runtime 'StrongNameSignature' 'Require') "$signed\$($InteropNames[0]).dll" "$folder\changed.dll"
        $short = (New-Object -ComObject Scripting.FileSystemObject).GetFolder($folder).ShortPath
        Assert-LongPath (Get-PrivateMethod $runtime 'SolidWorksInstallations' 'LongPath') $short $folder

        $open = { Open-Interops $runtime $helper }
        Assert-LoggedRefusal $open $log 'not_registered'
        Set-Registration $classes ''
        Assert-LoggedRefusal $open $log 'registration_unusable'
        $null = New-Item -ItemType File -Path "$folder\SLDWORKS.exe"
        Set-Registration $classes "`"$short\SLDWORKS.exe`" /Embedding"
        Assert-LoggedRefusal $open $log 'file_missing'
        foreach ($name in $InteropNames) { Copy-Item -LiteralPath "$signed\$name.dll" -Destination $redist }
        Invoke-Scenario 'installed'
        foreach ($name in $InteropNames) { $cache.GacInstall("$redist\$name.dll") }
        Invoke-Scenario 'cached'
    } finally {
        foreach ($name in $InteropNames) { if (Test-Path "$redist\$name.dll") { $cache.GacRemove("$redist\$name.dll") } }
        $classes.DeleteSubKeyTree($Release, $false)
        $classes.DeleteSubKeyTree("CLSID\$ClassId", $false)
        Remove-Item -LiteralPath $folder -Recurse -Force
    }
    Assert-CleanMachine $classes
    'Signature, long path, registry, log and shared cache checks passed'
}

Invoke-InteropCheck
