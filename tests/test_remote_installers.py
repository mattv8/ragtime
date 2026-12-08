import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).parents[1] / "ragtime" / "remote_client" / "scripts"


def test_posix_installer_uses_material_before_authorizing_key_and_retries_nonce():
    script = (SCRIPTS / "install.sh").read_text()
    material = script.index("enroll/material")
    authorization = script.index('touch "$KEY_FILE"')
    assert material < authorization
    assert "nonce_file" in script
    assert "attempt" in script
    assert "Authorization: Bearer %s" in script
    assert '--config "$curl_config"' in script


def test_posix_installer_preserves_ssh_policy_and_owned_uninstall_boundary():
    script = (SCRIPTS / "install.sh").read_text()
    assert "TAG_PREFIX='# ragtime-remote:'" in script
    assert 'grep -Fv "${TAG_PREFIX}$PAIRING_ID"' in script
    assert "--proto =https" in script
    assert "--insecure" not in script
    assert "apt-get" in script and "rc-service" in script
    assert "sha256_file" in script
    assert "tunnel.json" in script


def test_posix_openrc_tunnel_service_is_supervised_and_owned_uninstall_removes_it():
    script = (SCRIPTS / "install.sh").read_text()
    assert "#!/sbin/openrc-run" in script
    assert "supervisor=supervise-daemon" in script
    assert 'command_user="$TARGET_USER"' in script
    assert 'rc-update add "$(basename "$unit")" default' in script
    assert 'rc-service "ragtime-remote-$PAIRING_ID" stop' in script
    assert 'rc-update del "ragtime-remote-$PAIRING_ID" default' in script


def test_posix_user_systemd_unit_restarts_at_login_without_claiming_boot_persistence():
    script = (SCRIPTS / "install.sh").read_text()
    user_unit = script.split('unit="$TARGET_HOME/.config/systemd/user/', 1)[1].split("  elif command -v rc-service", 1)[0]
    assert "[Install]" in user_unit
    assert "WantedBy=default.target" in user_unit
    assert "systemctl --user enable --now" in user_unit


def test_posix_openrc_tunnel_install_and_uninstall_generate_owned_unit(tmp_path):
    init_dir = tmp_path / "init.d"
    log_dir = tmp_path / "log"
    init_dir.mkdir()
    log_dir.mkdir()
    installer = tmp_path / "install.sh"
    installer.write_text(
        (SCRIPTS / "install.sh").read_text().replace("command -v systemctl", "false").replace("/etc/init.d", str(init_dir)).replace("/var/log", str(log_dir))
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    host_key_dir = tmp_path / "ssh"
    host_key_dir.mkdir()
    (host_key_dir / "ssh_host_ed25519_key.pub").write_text("ssh-ed25519 AAAAHOST host\n")
    trace = tmp_path / "openrc-trace"
    commands = {
        "curl": '#!/bin/sh\nfor arg in "$@"; do case $arg in *enroll/material) printf \'%s\' \'{"pairing_id":"pair_openrc","public_key":"ssh-ed25519 AAAA test","ws_url":"wss://example/tunnel"}\'; exit;; esac; done\nprintf \'%s\' \'{"pairing_id":"pair_openrc","status":"consumed","transport":"tunnel","credential":"credential"}\'\n',
        "sshd": "#!/bin/sh\n[ \"$1\" = -T ] && printf 'port 22\\n'\n",
        "uname": "#!/bin/sh\nprintf 'Linux\\n'\n",
        "id": "#!/bin/sh\ncase \"$1\" in -u) printf '0\\n';; -un) printf 'root\\n';; *) printf 'root\\n';; esac\n",
        "rc-service": '#!/bin/sh\nprintf \'service %s\\n\' "$*" >> "$OPENRC_TRACE"\n',
        "rc-update": '#!/bin/sh\nprintf \'update %s\\n\' "$*" >> "$OPENRC_TRACE"\n',
        "chown": "#!/bin/sh\nexit 0\n",
    }
    for name, content in commands.items():
        command = bin_dir / name
        command.write_text(content)
        command.chmod(0o755)
    client = tmp_path / "tunnel-client"
    client.write_text("#!/bin/sh\n")
    client.chmod(0o755)
    environment = {
        **_installer_environment(),
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "XDG_STATE_HOME": str(tmp_path / "state"),
        "OPENRC_TRACE": str(trace),
        "RAGTIME_SSH_HOST_KEY_DIR": str(host_key_dir),
    }
    result = subprocess.run(
        ["sh", str(installer), "--server-url", "https://example", "--token", "token", "--mode", "tunnel", "--tunnel-client", str(client)],
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Paired" not in result.stdout
    assert "pending" in result.stdout
    unit = init_dir / "ragtime-remote-pair_openrc"
    assert "supervisor=supervise-daemon" in unit.read_text()
    subprocess.run(["sh", str(installer), "--uninstall", "pair_openrc"], env=environment, check=True, capture_output=True, text=True)
    assert not unit.exists()
    assert "update add ragtime-remote-pair_openrc default" in trace.read_text()
    assert "update del ragtime-remote-pair_openrc default" in trace.read_text()


def test_windows_installer_uses_exact_sid_and_never_rewrites_account_names():
    script = (SCRIPTS / "install.ps1").read_text()
    assert "SecurityIdentifier($Sid)" in script
    assert "Get-OriginalIdentity" in script
    assert "administrators_authorized_keys" in script
    assert "ProfileList\\$($sid.Value)" in script
    assert "sshd AuthorizedKeysFile" in script
    assert "cannot be enrolled from this elevated session" not in script
    assert "DOMAIN/" not in script
    assert "-SkipCertificateCheck" not in script


def test_windows_non_elevated_fallback_uses_readable_config_for_current_standard_user_only():
    script = (SCRIPTS / "install.ps1").read_text()
    assert "return Get-NonElevatedAuthorizedKeyPath $Identity" in script
    assert "Cannot validate a different target account without elevation" in script
    assert "function Test-AdministratorMembership" in script
    assert "ClaimTypes]::DenyOnlySid" in script
    assert "may use sshd administrators_authorized_keys. Re-run elevated" in script
    assert "Get-Content -LiteralPath $configPath" in script


def test_offline_payloads_include_supplied_public_key_and_bounded_facts_fields():
    sh = (SCRIPTS / "install.sh").read_text()
    ps = (SCRIPTS / "install.ps1").read_text()
    for script in (sh, ps):
        assert "pairing_id" in script
        assert "public_key" in script
        assert "host_keys" in script
        assert "python_available" in script


def test_generated_offline_commands_supply_pairing_material_without_an_online_token():
    routes = (SCRIPTS.parent / "routes.py").read_text()
    assert '"offline_sh": f"sh ./install.sh' in routes
    assert '"offline_powershell": f"powershell.exe' in routes
    assert "iwr -UseBasicParsing" not in routes.split('"offline_powershell"', 1)[1].split("\n", 1)[0]
    assert "--mode offline --pairing-id" in routes
    assert "--public-key" in routes


def test_windows_acl_helpers_use_set_acl_and_harden_system_owned_directories():
    script = (SCRIPTS / "install.ps1").read_text()
    assert "[IO.File]::SetAccessControl" not in script
    assert "Set-Acl -LiteralPath $Path -AclObject $Acl" in script
    assert "$acl.SetOwner($administrators)" in script
    assert "FileAttributes]::ReparsePoint" in script
    assert "Get-ItemProperty -LiteralPath" in script
    assert "GetFullPath((Join-Path $Identity.Profile '.ssh\\authorized_keys'))" in script
    assert "Invoke-OpenSshConfigurationProbe $OpenSsh @('-T', '-C'" in script


def test_powershell_runtime_exposes_the_portable_acl_extension_api():
    pwsh = _pwsh()
    result = subprocess.run(
        [
            str(pwsh),
            "-NoProfile",
            "-Command",
            "[IO.FileSystemAclExtensions].GetMethods() | Where-Object Name -eq SetAccessControl | Measure-Object | Select-Object -ExpandProperty Count",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert int(result.stdout.strip()) >= 2


def test_posix_online_rerun_reuses_nonce_and_adds_one_tagged_key(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    host_key_dir = tmp_path / "ssh"
    host_key_dir.mkdir()
    (host_key_dir / "ssh_host_ed25519_key.pub").write_text("ssh-ed25519 AAAAHOST host\n")
    calls = tmp_path / "calls"
    (bin_dir / "curl").write_text(
        "#!/bin/sh\n"
        'for arg in "$@"; do case $arg in *enroll/material) '
        'printf \'%s\' \'{"pairing_id":"pair_1","public_key":"ssh-ed25519 AAAA test","ws_url":"wss://example/tunnel","tunnel_client_sha256":"00"}\'; exit;; esac; done\n'
        'printf \'%s\\n\' "$@" >> "$CALLS"\nprintf \'%s\' \'{"pairing_id":"pair_1","status":"paired","transport":"direct"}\'\n'
    )
    (bin_dir / "sshd").write_text("#!/bin/sh\n[ \"$1\" = -T ] && printf 'port 2222\\n'\n")
    (bin_dir / "uname").write_text("#!/bin/sh\nprintf 'Linux\\n'\n")
    for command in bin_dir.iterdir():
        command.chmod(0o755)
    environment = {
        **_installer_environment(),
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "XDG_STATE_HOME": str(tmp_path / "state"),
        "CALLS": str(calls),
        "RAGTIME_SSH_HOST_KEY_DIR": str(host_key_dir),
    }
    command = ["sh", str(SCRIPTS / "install.sh"), "--server-url", "https://example", "--token", "token", "--mode", "direct"]
    subprocess.run(command, env=environment, check=True, capture_output=True, text=True)
    result = subprocess.run(command, env=environment, check=True, capture_output=True, text=True)
    assert result.stdout.startswith("Paired pair_1 ")
    assert (tmp_path / ".ssh" / "authorized_keys").read_text().count("# ragtime-remote:pair_1") == 1
    payloads = [line for line in calls.read_text().splitlines() if line.startswith('{"nonce"')]
    assert len(payloads) == 2
    assert payloads[0] == payloads[1]
    assert '"mode":"direct"' in payloads[0]


def _write_fake_command(bin_dir: Path, name: str, content: str) -> None:
    command = bin_dir / name
    command.write_text(content)
    command.chmod(0o755)


def _nonroot_linux_commands(keyscan_output: str) -> dict[str, str]:
    keyscan_lines = "\n".join(f"127.0.0.1 {line}" for line in keyscan_output.splitlines())
    return {
        "curl": (
            "#!/bin/sh\n"
            'for arg in "$@"; do case $arg in *enroll/material) '
            'printf \'%s\' \'{"pairing_id":"pair_nonroot","public_key":"ssh-ed25519 AAAA test"}\'; exit;; esac; done\n'
            'printf \'%s\\n\' "$@" >> "$CALLS"\nprintf \'%s\' \'{"pairing_id":"pair_nonroot","status":"paired","transport":"direct"}\'\n'
        ),
        "ssh-keyscan": (
            f"#!/bin/sh\nprintf '%s\\n' \"$*\" >> \"$KEYSCAN_TRACE\"\nprintf '%s\\n' '# 127.0.0.1:2222 SSH-2.0-OpenSSH_8.0'\nprintf '%s\\n' '{keyscan_lines}'\n"
        ),
        "uname": "#!/bin/sh\nprintf 'Linux\\n'\n",
        "id": "#!/bin/sh\ncase \"$1\" in -u) printf '1000\\n';; -un) printf 'user\\n';; *) printf 'user\\n';; esac\n",
    }


def _installer_environment() -> dict[str, str]:
    environment = os.environ.copy()
    environment.pop("SSH_CONNECTION", None)
    environment.pop("SUDO_USER", None)
    return environment


def _nonroot_environment(tmp_path: Path, bin_dir: Path, host_key_dir: Path, calls: Path) -> dict[str, str]:
    return {
        **_installer_environment(),
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "XDG_STATE_HOME": str(tmp_path / "state"),
        "CALLS": str(calls),
        "KEYSCAN_TRACE": str(tmp_path / "keyscan-trace"),
        "RAGTIME_SSH_HOST_KEY_DIR": str(host_key_dir),
        "RAGTIME_SSHD_PATH": "",
    }


def test_posix_nonroot_ssh_connection_uses_port_address_and_loopback_keys(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    host_key_dir = tmp_path / "ssh"
    host_key_dir.mkdir()
    calls = tmp_path / "calls"
    keyscan_output = "ssh-ed25519 AAAAED key\necdsa-sha2-nistp256 AAAAECDSA key"
    for name, content in _nonroot_linux_commands(keyscan_output).items():
        _write_fake_command(bin_dir, name, content)
    _write_fake_command(bin_dir, "ip", "#!/bin/sh\nprintf '1: lo    inet 127.0.0.1/8\\n2: eth0    inet 10.0.0.2/24\\n'\n")
    apt_trace = tmp_path / "apt-trace"
    _write_fake_command(bin_dir, "apt-get", '#!/bin/sh\nprintf \'%s\\n\' "$*" >> "$APT_TRACE"\n')
    environment = _nonroot_environment(tmp_path, bin_dir, host_key_dir, calls)
    environment.update({"SSH_CONNECTION": "1.2.3.4 5555 9.9.9.9 2222", "APT_TRACE": str(apt_trace)})

    subprocess.run(
        ["sh", str(SCRIPTS / "install.sh"), "--server-url", "https://example", "--token", "token", "--mode", "direct"],
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )

    payload = next(line for line in calls.read_text().splitlines() if line.startswith('{"nonce"'))
    assert '"sshd_port":2222' in payload
    assert '"addresses":["9.9.9.9"' in payload
    assert '"ssh-ed25519 AAAAED"' in payload
    assert '"ecdsa-sha2-nistp256 AAAAECDSA"' in payload
    assert not apt_trace.exists()
    assert (tmp_path / "keyscan-trace").read_text() == "-T 5 -p 2222 127.0.0.1\n"


def test_posix_nonroot_without_service_does_not_create_authorized_keys(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    host_key_dir = tmp_path / "ssh"
    host_key_dir.mkdir()
    calls = tmp_path / "calls"
    for name, content in _nonroot_linux_commands("").items():
        _write_fake_command(bin_dir, name, content)
    environment = _nonroot_environment(tmp_path, bin_dir, host_key_dir, calls)

    result = subprocess.run(
        ["sh", str(SCRIPTS / "install.sh"), "--server-url", "https://example", "--token", "token", "--mode", "direct"],
        env=environment,
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert "No running SSH service detected" in result.stderr
    assert not (tmp_path / ".ssh").exists()
    assert not (tmp_path / "state" / "ragtime-remote").exists()


def test_posix_ssh_connection_address_is_kept_before_eight_address_cap(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    host_key_dir = tmp_path / "ssh"
    host_key_dir.mkdir()
    calls = tmp_path / "calls"
    for name, content in _nonroot_linux_commands("ssh-ed25519 AAAAED key").items():
        _write_fake_command(bin_dir, name, content)
    ip_output = "".join(f"{index}: eth0    inet 10.0.0.{index}/24\\n" for index in range(1, 10))
    _write_fake_command(bin_dir, "ip", f"#!/bin/sh\nprintf '{ip_output}'\n")
    environment = _nonroot_environment(tmp_path, bin_dir, host_key_dir, calls)
    environment["SSH_CONNECTION"] = "1.2.3.4 5555 9.9.9.9 2222"

    subprocess.run(
        ["sh", str(SCRIPTS / "install.sh"), "--server-url", "https://example", "--token", "token", "--mode", "direct"],
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )

    payload = next(line for line in calls.read_text().splitlines() if line.startswith('{"nonce"'))
    assert '"addresses":["9.9.9.9","10.0.0.1","10.0.0.2","10.0.0.3","10.0.0.4","10.0.0.5","10.0.0.6","10.0.0.7"]' in payload


def test_posix_root_without_service_installs_openssh(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    host_key_dir = tmp_path / "ssh"
    host_key_dir.mkdir()
    (host_key_dir / "ssh_host_ed25519_key.pub").write_text("ssh-ed25519 AAAAHOST host\n")
    calls = tmp_path / "calls"
    commands = _nonroot_linux_commands("")
    commands["id"] = "#!/bin/sh\ncase \"$1\" in -u) printf '0\\n';; -un) printf 'root\\n';; *) printf 'root\\n';; esac\n"
    commands["apt-get"] = '#!/bin/sh\nprintf \'%s\\n\' "$*" >> "$APT_TRACE"\n'
    commands["systemctl"] = "#!/bin/sh\nexit 0\n"
    for name, content in commands.items():
        _write_fake_command(bin_dir, name, content)
    apt_trace = tmp_path / "apt-trace"
    environment = _nonroot_environment(tmp_path, bin_dir, host_key_dir, calls)
    environment["APT_TRACE"] = str(apt_trace)

    subprocess.run(
        ["sh", str(SCRIPTS / "install.sh"), "--server-url", "https://example", "--token", "token", "--mode", "direct"],
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )

    assert "update" in apt_trace.read_text()
    assert "install -y openssh-server" in apt_trace.read_text()


def test_posix_port_mismatch_does_not_trust_loopback_keys_or_create_authorized_keys(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    host_key_dir = tmp_path / "ssh"
    host_key_dir.mkdir()
    calls = tmp_path / "calls"
    for name, content in _nonroot_linux_commands("ssh-ed25519 AAAAED key").items():
        _write_fake_command(bin_dir, name, content)
    environment = _nonroot_environment(tmp_path, bin_dir, host_key_dir, calls)
    environment["SSH_CONNECTION"] = "1.2.3.4 5555 9.9.9.9 22"

    result = subprocess.run(
        ["sh", str(SCRIPTS / "install.sh"), "--server-url", "https://example", "--token", "token", "--mode", "direct", "--port", "2200"],
        env=environment,
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert "Cannot trust loopback SSH host keys" in result.stderr
    assert not (tmp_path / "keyscan-trace").exists()
    assert not calls.exists()
    assert not (tmp_path / ".ssh").exists()
    assert not (tmp_path / "state" / "ragtime-remote").exists()


def test_posix_auto_without_tunnel_prerequisites_enrolls_direct_instead_of_failing(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    host_key_dir = tmp_path / "ssh"
    host_key_dir.mkdir()
    (host_key_dir / "ssh_host_ed25519_key.pub").write_text("ssh-ed25519 AAAAHOST host\n")
    calls = tmp_path / "calls"
    (bin_dir / "curl").write_text(
        "#!/bin/sh\n"
        'for arg in "$@"; do case $arg in *enroll/material) '
        'printf \'%s\' \'{"pairing_id":"pair_auto","public_key":"ssh-ed25519 AAAA test"}\'; exit;; esac; done\n'
        'printf \'%s\\n\' "$@" >> "$CALLS"\nprintf \'%s\' \'{"pairing_id":"pair_auto","status":"paired","transport":"direct"}\'\n'
    )
    (bin_dir / "sshd").write_text("#!/bin/sh\n[ \"$1\" = -T ] && printf 'port 22\\n'\n")
    (bin_dir / "uname").write_text("#!/bin/sh\nprintf 'Linux\\n'\n")
    (bin_dir / "python3").write_text("#!/bin/sh\nexit 1\n")
    for command in bin_dir.iterdir():
        command.chmod(0o755)
    environment = {
        **_installer_environment(),
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "XDG_STATE_HOME": str(tmp_path / "state"),
        "CALLS": str(calls),
        "RAGTIME_SSH_HOST_KEY_DIR": str(host_key_dir),
    }
    result = subprocess.run(
        ["sh", str(SCRIPTS / "install.sh"), "--server-url", "https://example", "--token", "token", "--mode", "auto"],
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Auto mode will enroll direct SSH only" in result.stderr
    payload = calls.read_text()
    assert '"mode":"direct"' in payload
    assert "Bundled tunnel mode requires Python 3.8" in payload


def test_posix_replaces_rotated_key_for_its_pairing_tag(tmp_path):
    script = (SCRIPTS / "install.sh").read_text()
    assert "awk -v tag=" in script
    assert "if (!done++) print key" in script


def _pwsh() -> Path:
    configured_pwsh = os.environ.get("RAGTIME_TEST_PWSH") or shutil.which("pwsh")
    if not configured_pwsh:
        pytest.skip("PowerShell runtime integration test requires pwsh or RAGTIME_TEST_PWSH")
    pwsh = Path(configured_pwsh)
    if not pwsh.is_file():
        pytest.skip("RAGTIME_TEST_PWSH does not point to an executable")
    return pwsh


def _installer_functions() -> str:
    installer = (SCRIPTS / "install.ps1").read_text()
    functions, marker, _ = installer.partition("# RAGTIME_INSTALLER_ENTRYPOINT")
    assert marker, "install.ps1 must delimit its function library from its entrypoint"
    return functions


@pytest.mark.parametrize("caller_sid", ["caller-sid", "S-1-5-18"])
@pytest.mark.parametrize("key_location", ["administrators", "profile", "ambiguous"])
def test_windows_cross_account_only_uses_a_protected_shared_key(tmp_path, caller_sid, key_location):
    harness = tmp_path / "cross-account-probe.ps1"
    harness.write_text(
        _installer_functions()
        + f"""
$env:ProgramData = '{tmp_path / "program-data"}'
$identity = [pscustomobject]@{{ Name = 'machine\\target'; Sid = 'target-sid'; Profile = '{tmp_path / "profile"}' }}
$location = '{key_location}'
$callerSid = '{caller_sid}'
$sharedKey = '__PROGRAMDATA__/ssh/administrators_authorized_keys'
function Invoke-OpenSshConfigurationProbe {{
    if ($callerSid -ne 'S-1-5-18') {{ throw 'Cross-account check ran in the caller account' }}
    $key = switch ($location) {{
        'administrators' {{ $sharedKey }}
        'profile' {{ '.ssh/authorized_keys' }}
        'ambiguous' {{ " $sharedKey" }}
    }}
    [pscustomobject]@{{ Succeeded = $true; Output = @("authorizedkeysfile $key") }}
}}
function Test-Elevated {{ $true }}
function Get-CurrentUserSid {{ $callerSid }}
function Get-InboxOpenSshServicePath {{ 'sshd' }}
function Test-AccountOnlyOpenSshConfiguration {{ $true }}
function Invoke-SystemAuthorizedKeyProbe {{
    param($Identity, $OpenSsh)
    if ($callerSid -eq 'S-1-5-18') {{ throw 'Unnecessary task created when already SYSTEM' }}
    if ($location -eq 'ambiguous') {{ return 'unsupported' }}
    $location
}}
function Assert-ProtectedAdministratorKeyPath {{ param($Path) $script:protectedPath = $Path }}
$actual = try {{
    Get-AuthorizedKeyPath $identity ([pscustomobject]@{{ Path = 'sshd' }})
}} catch {{
    if ($_.Exception.Message -match 'profile-owned AuthorizedKeysFile') {{ 'profile-refused' }}
    elseif ($_.Exception.Message -match 'not a supported target profile') {{ 'ambiguous-refused' }}
    else {{ throw }}
}}
if ($location -ne 'administrators') {{
    if ($actual -ne "$location-refused") {{ throw "Wrong key-file disposition: $actual" }}
    exit
}}
$expected = [IO.Path]::GetFullPath((Join-Path $env:ProgramData 'ssh\\administrators_authorized_keys'))
if ($actual -ne $expected -or $script:protectedPath -ne $expected) {{ throw "SYSTEM result was not protected and used: $actual" }}
"""
    )
    subprocess.run([str(_pwsh()), "-NoProfile", "-File", str(harness)], check=True, capture_output=True, text=True)


def test_windows_same_account_key_check_stays_in_the_caller_process(tmp_path):
    harness = tmp_path / "same-account-probe.ps1"
    harness.write_text(
        _installer_functions()
        + f"""
$env:COMPUTERNAME = 'MACHINE'
$env:ProgramData = '{tmp_path / "program-data"}'
$identity = [pscustomobject]@{{ Name = 'MACHINE\\Admin'; Sid = 'caller-sid'; Profile = '{tmp_path / "profile"}' }}
$openSsh = [pscustomobject]@{{ Path = 'sshd' }}
function Test-Elevated {{ $true }}
function Get-CurrentUserSid {{ 'caller-sid' }}
function Invoke-SystemAuthorizedKeyProbe {{ throw 'Same-account check created a SYSTEM task' }}
function Invoke-OpenSshConfigurationProbe {{
    param($OpenSsh, $Arguments)
    if ($Arguments[2] -ne 'user=admin,host=MACHINE,addr=127.0.0.1') {{ throw 'Not the effective OpenSSH account name' }}
    if ($script:probeFailed) {{ return [pscustomobject]@{{ Succeeded = $false; Output = @() }} }}
    [pscustomobject]@{{ Succeeded = $true; Output = @('authorizedkeysfile .ssh/authorized_keys') }}
}}
$expected = [IO.Path]::GetFullPath((Join-Path $identity.Profile '.ssh\\authorized_keys'))
if ((Get-AuthorizedKeyPath $identity $openSsh) -ne $expected) {{ throw 'Normal key-file path changed' }}
$script:probeFailed = $true
try {{
    Get-AuthorizedKeyPath $identity $openSsh
    throw 'Failed probe was accepted'
}} catch {{
    if ($_.Exception.Message -notmatch 'Cannot determine the effective sshd AuthorizedKeysFile') {{ throw }}
}}
"""
    )
    subprocess.run([str(_pwsh()), "-NoProfile", "-File", str(harness)], check=True, capture_output=True, text=True)


@pytest.mark.parametrize(
    ("key_configuration", "match_rule", "expected_location"),
    [
        (".ssh/authorized_keys", "Match User target", "profile"),
        ("__PROGRAMDATA__/ssh/administrators_authorized_keys", "Match Group administrators", "administrators"),
        ("keys/custom", "", "unsupported"),
        ("prefix __PROGRAMDATA__/ssh/administrators_authorized_keys", "", "unsupported"),
        (" __PROGRAMDATA__/ssh/administrators_authorized_keys", "", "unsupported"),
        ("__PROGRAMDATA__/ssh/administrators_authorized_keys", "Match=Address 127.0.0.1", "connection-rules"),
        ("", "", "failure"),
    ],
)
def test_windows_system_probe_runs_only_the_key_check_and_removes_the_task(tmp_path, key_configuration, match_rule, expected_location):
    pwsh = _pwsh()
    system_directory = tmp_path / "system"
    sshd = system_directory / "OpenSSH" / "sshd.exe"
    sshd.parent.mkdir(parents=True)
    sshd.write_text(
        "#!/bin/sh\n"
        '[ "$1" = -T ] && [ "$2" = -C ] && [ "$3" = \'user=target,host=machine,addr=127.0.0.1\' ] || exit 2\n'
        + (f"printf '%s\\n' 'authorizedkeysfile {key_configuration}'\n" if key_configuration else "exit 1\n")
    )
    sshd.chmod(0o755)
    windows_powershell = system_directory / "WindowsPowerShell" / "v1.0" / "powershell.exe"
    windows_powershell.parent.mkdir(parents=True)
    windows_powershell.touch()
    sshd_config = tmp_path / "program-data" / "ssh" / "sshd_config"
    sshd_config.parent.mkdir(parents=True)
    sshd_config.write_text(f"{match_rule}\n")
    harness = tmp_path / "system-probe.ps1"
    harness.write_text(
        _installer_functions()
        + f"""
$env:COMPUTERNAME = 'machine'
$env:ProgramData = '{tmp_path / "program-data"}'
[cultureinfo]::CurrentCulture = [cultureinfo]'th-TH'
$identity = [pscustomobject]@{{ Name = 'MACHINE\\Target'; Profile = '{tmp_path / "profile"}' }}
$openSsh = [pscustomobject]@{{ Path = '{sshd}' }}
$script:trace = @()
$script:result = $null
function Join-Path {{
    param([AllowEmptyString()][string]$Path, [string]$ChildPath)
    if ($Path -eq [Environment]::SystemDirectory) {{ $Path = '{system_directory}' }}
    Microsoft.PowerShell.Management\\Join-Path $Path $ChildPath
}}
function Get-CimInstance {{ [pscustomobject]@{{ StartName = 'LocalSystem'; PathName = '{sshd}' }} }}
function New-ScheduledTaskAction {{
    param($Execute, $Argument, $WorkingDirectory)
    if ($Execute -ne '{windows_powershell}') {{ throw 'Unexpected task executable' }}
    $script:encodedProbe = ($Argument -split ' ')[-1]
}}
function New-ScheduledTaskTrigger {{ param([switch]$Once, $At) [pscustomobject]@{{ StartTime = $At; EndBoundary = $null }} }}
function New-ScheduledTaskSettingsSet {{
    param($ExecutionTimeLimit, $DeleteExpiredTaskAfter, [switch]$AllowStartIfOnBatteries, [switch]$DontStopIfGoingOnBatteries)
    if (-not $ExecutionTimeLimit -or -not $DeleteExpiredTaskAfter) {{ throw 'Task does not expire' }}
}}
function Register-ScheduledTask {{
    param($TaskName, $Action, $Trigger, $Settings, $User, $RunLevel)
    if ($User -ne 'SYSTEM' -or $RunLevel -ne 'Highest') {{ throw 'Unexpected task principal' }}
    $expectedBoundary = $Trigger.StartTime.AddMinutes(1).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ', [cultureinfo]::InvariantCulture)
    if ($Trigger.EndBoundary -ne $expectedBoundary) {{ throw "Invalid task end boundary: $($Trigger.EndBoundary)" }}
    $script:taskRunTime = $Trigger.StartTime
    $script:trace += 'register'
}}
function Get-ScheduledTaskInfo {{
    if ($null -eq $script:result) {{
        $script:trace += 'probe'
        & '{pwsh}' -NoProfile -NonInteractive -EncodedCommand $script:encodedProbe
        $script:result = $LASTEXITCODE
        return [pscustomobject]@{{ LastRunTime = $script:taskRunTime; LastTaskResult = 0x41301 }}
    }}
    [pscustomobject]@{{ LastRunTime = $script:taskRunTime; LastTaskResult = $script:result }}
}}
function Get-ScheduledTask {{ [pscustomobject]@{{ State = 'Ready' }} }}
function Stop-ScheduledTask {{ $script:trace += 'stop' }}
function Unregister-ScheduledTask {{ param([switch]$Confirm) $script:trace += 'unregister' }}
$actual = try {{
    Invoke-SystemAuthorizedKeyProbe $identity $openSsh
}} catch {{
    if ($_.Exception.Message -match 'LocalSystem failed') {{ 'failure' }}
    elseif ($_.Exception.Message -match 'connection-dependent Match') {{ 'connection-rules' }}
    else {{ throw }}
}}
if ($actual -ne '{expected_location}') {{ throw "Unexpected key check result: $actual" }}
if (($script:trace -join ',') -ne 'register,probe,stop,unregister') {{ throw "Unexpected task lifecycle: $script:trace" }}
"""
    )
    subprocess.run([str(pwsh), "-NoProfile", "-File", str(harness)], check=True, capture_output=True, text=True)


def test_powershell_key_replacement_function_preserves_unrelated_key_layouts(tmp_path):
    pwsh = _pwsh()
    functions = _installer_functions()
    target = tmp_path / "authorized_keys"
    harness = tmp_path / "key-test.ps1"
    for initial, expected in [
        ("", "ssh-ed25519 NEW # ragtime-remote:pair\n"),
        ("ssh-ed25519 OTHER user\n", "ssh-ed25519 OTHER user\nssh-ed25519 NEW # ragtime-remote:pair\n"),
        ("ssh-ed25519 OTHER one\nssh-rsa OTHER two\n", "ssh-ed25519 OTHER one\nssh-rsa OTHER two\nssh-ed25519 NEW # ragtime-remote:pair\n"),
    ]:
        target.write_bytes(initial.encode())
        harness.write_text(
            functions
            + f"\nSet-AuthorizedKey '{target}' '# ragtime-remote:pair' 'ssh-ed25519 OLD'\nSet-AuthorizedKey '{target}' '# ragtime-remote:pair' 'ssh-ed25519 NEW'\n"
        )
        subprocess.run([str(pwsh), "-NoProfile", "-File", str(harness)], check=True, capture_output=True, text=True)
        assert target.read_text(encoding="utf-8") == expected
        assert not target.read_bytes().startswith(b"\xef\xbb\xbf")


def test_powershell_admin_membership_handles_deny_only_sid_and_blocks_profile_fallback(tmp_path):
    pwsh = _pwsh()
    functions = _installer_functions()
    profile = tmp_path / "profile"
    program_data = tmp_path / "program-data"
    harness = tmp_path / "deny-only-test.ps1"
    harness.write_text(
        functions
        + f"""
$env:ProgramData = '{program_data}'
$profile = '{profile}'
$sid = 'S-1-5-21-1000'
$identity = [pscustomobject]@{{ Name = 'user'; Sid = $sid; Profile = $profile }}
$user = [pscustomobject]@{{ Value = $sid }}
$normal = [pscustomobject]@{{ User = $user; Groups = @(); Claims = @() }}
if (Test-AdministratorMembership $normal) {{ throw 'normal user was classified as administrator' }}
$enabledAdmin = [pscustomobject]@{{ User = $user; Groups = @([pscustomobject]@{{ Value = 'S-1-5-32-544' }}); Claims = @() }}
if (-not (Test-AdministratorMembership $enabledAdmin)) {{ throw 'enabled administrator group was missed' }}
$unrelatedDeny = [pscustomobject]@{{ User = $user; Groups = @(); Claims = @([Security.Claims.Claim]::new([Security.Claims.ClaimTypes]::DenyOnlySid, 'S-1-5-32-545')) }}
if (Test-AdministratorMembership $unrelatedDeny) {{ throw 'unrelated deny-only SID was accepted' }}
$filteredAdmin = [pscustomobject]@{{ User = $user; Groups = @(); Claims = @([Security.Claims.Claim]::new([Security.Claims.ClaimTypes]::DenyOnlySid, 'S-1-5-32-544')) }}
if (-not (Test-AdministratorMembership $filteredAdmin)) {{ throw 'deny-only administrators SID was missed' }}
$profileKey = Join-Path $profile '.ssh\\authorized_keys'
try {{ Get-NonElevatedAuthorizedKeyPath $identity $filteredAdmin; throw 'filtered admin selected a profile key' }} catch {{ if ($_.Exception.Message -notmatch 'Re-run elevated') {{ throw }} }}
if (Test-Path -LiteralPath $profileKey) {{ throw 'filtered admin wrote profile authorized_keys' }}
$configPath = Join-Path $env:ProgramData 'ssh\\sshd_config'
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $configPath) | Out-Null
Set-Content -LiteralPath $configPath -Value 'AuthorizedKeysFile .ssh/authorized_keys'
if ((Get-NonElevatedAuthorizedKeyPath $identity $normal) -ne [IO.Path]::GetFullPath($profileKey)) {{ throw 'standard user did not use the configured profile key' }}
"""
    )
    subprocess.run([str(pwsh), "-NoProfile", "-File", str(harness)], check=True, capture_output=True, text=True)


def test_windows_openssh_bootstrap_starts_before_refreshing_configuration(tmp_path):
    pwsh = _pwsh()
    functions = _installer_functions()
    sshd = tmp_path / "sshd"
    sshd.write_text('#!/bin/sh\nif [ "$1" = -T ]; then printf \'port %s\\n\' "${RAGTIME_TEST_PORT:-22}"; fi\n')
    sshd.chmod(0o755)
    harness = tmp_path / "bootstrap-test.ps1"
    harness.write_text(
        functions
        + f"""
$trace = @()
$env:RAGTIME_TEST_PORT = '22'
function Get-Service {{ param($Name, $ErrorAction) [pscustomobject]@{{ Status = 'Stopped' }} }}
function Test-Elevated {{ $true }}
function Set-Service {{ $script:trace += 'set' }}
function Start-Service {{ $script:trace += 'start'; $env:RAGTIME_TEST_PORT = '2222' }}
$openSsh = [pscustomobject]@{{ Path = '{sshd}' }}
Ensure-OpenSshServer $openSsh | Out-Null
$configuration = Get-OpenSshConfiguration $openSsh
if (($trace -join ',') -ne 'set,start') {{ throw "service was not started: $($trace -join ',')" }}
if ($configuration.Port -ne 2222) {{ throw "configuration was not refreshed after startup: $($configuration.Port)" }}
"""
    )
    subprocess.run([str(pwsh), "-NoProfile", "-File", str(harness)], check=True, capture_output=True, text=True)


def test_windows_native_configuration_probe_handles_stderr_without_changing_stop_preference(tmp_path):
    pwsh = _pwsh()
    functions = _installer_functions()
    sshd = tmp_path / "sshd"
    sshd.write_text("#!/bin/sh\nprintf 'missing sshd_config\\n' >&2\nexit 1\n")
    sshd.chmod(0o755)
    harness = tmp_path / "native-error-test.ps1"
    harness.write_text(
        functions
        + f"""
$ErrorActionPreference = 'Stop'
$probe = Invoke-OpenSshConfigurationProbe ([pscustomobject]@{{ Path = '{sshd}' }}) @('-T')
if ($probe.Succeeded -or $probe.Output.Count -ne 0) {{ throw 'native failure was treated as configuration' }}
if ($ErrorActionPreference -ne 'Stop') {{ throw "caller preference was changed to $ErrorActionPreference" }}
"""
    )
    subprocess.run([str(pwsh), "-NoProfile", "-File", str(harness)], check=True, capture_output=True, text=True)


def test_windows_openssh_discovery_uses_system32_fallback_and_running_service_is_unchanged(tmp_path):
    pwsh = _pwsh()
    functions = _installer_functions()
    fallback = tmp_path / "Windows" / "System32" / "OpenSSH" / "sshd.exe"
    fallback.parent.mkdir(parents=True)
    fallback.write_text("#!/bin/sh\nexit 0\n")
    fallback.chmod(0o755)
    harness = tmp_path / "discovery-test.ps1"
    harness.write_text(
        functions
        + f"""
$env:WINDIR = '{tmp_path / "Windows"}'
$trace = @()
function Get-Command {{ param($Name, $ErrorAction) $null }}
function Get-Service {{ param($Name, $ErrorAction) [pscustomobject]@{{ Status = 'Running' }} }}
function Set-Service {{ $script:trace += 'set' }}
function Start-Service {{ $script:trace += 'start' }}
$openSsh = Get-OpenSshExecutable
if ($openSsh.Path -ne '{fallback}') {{ throw "fallback path was not used: $($openSsh.Path)" }}
Ensure-OpenSshServer $openSsh | Out-Null
if ($trace.Count -ne 0) {{ throw 'running service was changed' }}
"""
    )
    subprocess.run([str(pwsh), "-NoProfile", "-File", str(harness)], check=True, capture_output=True, text=True)


def _enrollment_outcome(tmp_path: Path, response: str) -> str:
    pwsh = _pwsh()
    harness = tmp_path / "outcome-test.ps1"
    harness.write_text(_installer_functions() + f"\nWrite-Output (Get-EnrollmentOutcomeMessage ({response}) 'pair_win' 'user' 2222)\n")
    result = subprocess.run([str(pwsh), "-NoProfile", "-File", str(harness)], check=True, capture_output=True, text=True)
    return result.stdout.strip()


def test_windows_tunnel_enrollment_before_ssh_verification_is_reported_pending_not_paired(tmp_path):
    output = _enrollment_outcome(tmp_path, "[pscustomobject]@{ status = 'consumed'; transport = 'tunnel' }")
    assert not output.startswith("Paired")
    assert "pending" in output
    assert "wizard" in output


@pytest.mark.parametrize(
    "response",
    ["[pscustomobject]@{ status = 'paired'; transport = 'direct' }", "[pscustomobject]@{ status = 'paired'; transport = 'tunnel' }"],
    ids=["direct", "tunnel"],
)
def test_windows_verified_enrollment_keeps_paired_success(tmp_path, response):
    output = _enrollment_outcome(tmp_path, response)
    assert output.startswith("Paired pair_win ")
    assert "pending" not in output
