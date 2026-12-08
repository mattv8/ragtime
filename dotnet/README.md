# SolidWorks agent

The program is called the SolidWorks agent in Ragtime's interface and docs. Its project, file, folder, task and JSON
field names still say "host" (`Ragtime.SolidWorks.Host`, `ragtime-solidworks-host.exe`, `host_version`); they are unchanged.

`RagtimeSolidWorks.sln` contains Core, Host, Runtime, Readers and Pdm projects in
`src/`, and their tests in `tests/`. The agent (the Host project's executable) targets .NET Framework 4.8. The agent
version comes from `Directory.Build.props` and is copied into `manifest.json` as `host_version`.

`Ragtime.SolidWorks.Pdm` links the agent to the SOLIDWORKS PDM client API. It uses the PDM interop types embedded
from the compile-time NuGet reference `SolidWorks.EPDM.Interop.epdm` 32.1.0; nothing from that package is
redistributed, so the zip contains no `EPDM*.dll` (`build-host-zip.sh` fails if one appears). The PDM client must be
installed on the target computer for the `pdm.*` operations; without it they answer `client_missing` and
`status` reports `client_installed: false`.

The PDM claims file, `%LOCALAPPDATA%\RagtimeSolidWorks\pdm-claims.txt`, holds one JSON record per claim: the vault,
file id, the tool id, the lock owner, the computer, the local lock path and `ClaimedUtc` (ISO 8601, UTC). A claim is
bound to the tool and to the exact check-out: it is valid only while the file is still checked out by the same user
on the same computer at the same local path, and it expires 24 hours after it was made. Check-in with
`keep_checked_out` renews it. Only valid claims let the tool check in, change or undo a file; anything else is refused
with `not_checked_out_by_tool`. Records that do not parse, including the old `vault|fileId` lines, are skipped, so
those files have no claim. A missing or corrupt file starts empty; the agent keeps at most 10,000 claims and drops the
oldest.

Residual limit: a person who undoes and checks out the same file again on the same computer, at the same local path,
within 24 hours and without a tool call in between, looks the same as the tool's own check-out.

The work folder, `%LOCALAPPDATA%\RagtimeSolidWorks\work\`, is created when `serve` starts. `pdm.file.add` may read
from it as well as from the local view of an approved vault folder; any other source path is refused with
`invalid_arguments`. Save new models there or straight into an approved vault folder. If the folder cannot be created,
the agent logs it and `pdm.status` reports `work_folder: null`.

Security note: approved folders and the work folder protect against mistakes by the AI. They do not protect against
other programs running as the same Windows user, which can talk to the agent's pipe directly.

## Scripts

`script.run` executes C# in a separate worker process. Each run uses a user-only folder under
`%LOCALAPPDATA%\RagtimeSolidWorks\scripts\`; completed runs are removed immediately and other runs are retained for
up to 24 hours for diagnosis. On timeout the worker and its children are killed; a script may already have changed
open documents, so re-read them before retrying. Scripts are **not sandboxed**: they run with the Windows user's
file, network and PDM rights.

Build and test in a private copy so concurrent builds do not share `obj/`:

```sh
docker run --rm -v "$PWD/dotnet":/src:ro -v ragtime-sw-nuget:/root/.nuget/packages mcr.microsoft.com/dotnet/sdk:8.0 bash -c 'cp -r /src /build && cd /build && dotnet restore RagtimeSolidWorks.sln --locked-mode && dotnet test RagtimeSolidWorks.sln -c Release --no-restore && bash build-host-zip.sh'
```

To retain the zip and manifest, mount an output directory and pass its path to
`build-host-zip.sh`; its default is `dotnet/artifacts`.

When updating dependencies, regenerate all `packages.lock.json` files with a restore in a private SDK-container copy.
Update `third-party-hashes.txt` from the pinned NuGet DLLs and review the changed hashes.

On Windows, unzip the agent package into `%LOCALAPPDATA%\RagtimeSolidWorks\host` and run
`ragtime-solidworks-host.exe install` as the SolidWorks user in their desktop session.

`ragtime-solidworks-host.exe stop --if-idle <seconds>` (0 to 86400) stops the agent only when no work is running, no instance is busy, no background instance it owns has documents open, no PDM item is still running, and the agent has been idle for that many seconds. Exit codes: 0 stopped, or not running; 3 busy, with the reasons printed as JSON and the agent still running; 2 error, when the agent was not confirmed idle or stopped. Plain `stop` ignores the idle rules.

`ragtime-solidworks-host.exe version` prints `host_version`, `protocol` and `features`. Ragtime uses the idle gate only when `features` lists `stop-if-idle`.

## Development

The development stack mounts `dotnet/artifacts/` read-only at `/opt/ragtime/solidworks-host`. Until the package
exists there, the SolidWorks wizard shows "Installer missing". Build it once; the output lands in `dotnet/artifacts/`:

```sh
mkdir -p dotnet/artifacts
docker run --rm -v "$PWD/dotnet":/src:ro -v "$PWD/dotnet/artifacts":/out -v ragtime-sw-nuget:/root/.nuget/packages mcr.microsoft.com/dotnet/sdk:8.0 bash -c 'cp -r /src /build && cd /build && dotnet restore RagtimeSolidWorks.sln --locked-mode && bash build-host-zip.sh /out'
```

Then recreate the dev `ragtime` service (`docker compose -f docker/docker-compose.dev.yml up -d ragtime`) so the mount appears.

## Qualifying a candidate package

1. Give each candidate a unique `N.N.N` version in both version fields in `Directory.Build.props`. The automatic updater
   accepts only this version format; for a running agent with the same version as the package, the wizard offers no
   install button. Do not commit the candidate version. Build the zip and manifest into a separate directory with the
   Docker command in [Development](#development), mounting that directory as `/out`.
2. Run a dedicated qualification Ragtime instance with separate tool configuration from production. Mount the
   candidate directory read-only if Ragtime runs in a container, and set `SOLIDWORKS_HOST_ARTIFACT_DIR` to the path
   Ragtime sees. Configure only the target host's SolidWorks tool and turn off **Keep the agent up to date**.
   Use a disposable host. If it also serves production, disable its production SolidWorks tool for the window:
   Ragtime instances do not share a lock, and manual installs have no idle gate.
   Before installing, use `status` and `documents.list` to check that a running agent is idle and no documents
   are open. If the agent is unavailable, check for open documents and active work in the Windows SolidWorks session.
3. Select **Install agent**, **Update agent** or **Reinstall agent** in the wizard, or use the admin
   `POST /indexes/solidworks/tools/{tool_id}/host/install` route. Ragtime checks the package against the manifest SHA-256,
   uploads the zip by SFTP to `%LOCALAPPDATA%\RagtimeSolidWorks\staging\host-<sha16>.zip`, and checks the hash on the
   host. If installation fails, it attempts to restore the previous agent where possible; check the result for
   confirmation. It attempts to remove the staged zip after success. Do not push packages through shell commands
   or chunked base64.
4. Check `host_version` in `status` and use `Get-FileHash` to compare the installed executable and other packaged files
   in `%LOCALAPPDATA%\RagtimeSolidWorks\host` with the extracted package. Status does not report file hashes.
   If the host serves production, install the production package through the same flow from an instance whose
   artifact directory holds it. Verify the restored version and hashes before re-enabling the production tool.
   The automatic updater won't replace a higher-version candidate with the production package.
