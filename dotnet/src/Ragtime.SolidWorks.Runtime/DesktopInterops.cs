using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using Ragtime.SolidWorks.Core;

namespace Ragtime.SolidWorks.Runtime
{
    /// <summary>One CAD action or worker, never the multi-version server pool. No interop types before binding.</summary>
    public sealed class DesktopInterops : IDisposable
    {
        private readonly List<CopyFileIdentity> _pins = new List<CopyFileIdentity>();
        private readonly InteropBindings _bindings;
        private readonly Action<string> _report;
        internal InstalledSolidWorks Installation { get; }
        public IReadOnlyList<string> CompilerReferences => _bindings.CompilerReferences;

        /// <param name="report">Receives one fixed reason code when loading fails, for the local log only.</param>
        public static DesktopInterops Open(Action<string> report) => InteropLoadException.Guard(
            () => new DesktopInterops(SolidWorksInstallations.Desktop(null), report), report);

        public static DesktopInterops ForProcess(int pid, DateTime started, Action<string> report) => InteropLoadException.Guard(
            () => new DesktopInterops(SolidWorksInstallations.Desktop(ProcessPath(pid, started)), report), report);

        private static string ProcessPath(int pid, DateTime started) => InteropLoadException.Step("process_mismatch", () =>
        {
            using var process = Process.GetProcessById(pid);
            if (process.StartTime.ToUniversalTime() != started.ToUniversalTime()) throw new InteropLoadException("process_mismatch");
            return process.MainModule.FileName;
        });

        private DesktopInterops(InstalledSolidWorks installation, Action<string> report)
        {
            Installation = installation;
            _report = report;
            try
            {
                _pins.Add(InteropLoadException.OpenFile(installation.ExePath, CopyFileIdentity.OpenRead));
                var redist = Path.Combine(Path.GetDirectoryName(installation.ExePath)!, "api", "redist");
                var references = InteropBindings.BuildReferences();
                foreach (var reference in references)
                {
                    var name = reference.Name;
                    var local = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, name);
                    if (File.Exists(local + ".dll") || File.Exists(local + ".exe") || Directory.Exists(local))
                        throw new InteropLoadException("adjacent_copy");

                    var path = Path.Combine(redist, name + ".dll");
                    _pins.Add(InteropLoadException.OpenFile(path, CopyFileIdentity.OpenRead));
                    // A public key token alone is metadata. Require the CLR to verify the signature
                    // even for a fully trusted local assembly. Keep the file pinned through CodeDOM.
                    StrongNameSignature.Require(path);
                }
                _bindings = InteropBindings.Bind(redist, installation.Year, references);
            }
            catch
            {
                foreach (var pin in _pins) pin.Dispose();
                throw;
            }
        }

        public void RequireRevision(string revision)
        {
            if (SolidWorksVersions.RevisionToYear(revision) == Installation.Year) return;
            _report("release_mismatch");
            throw InteropLoadException.Unavailable();
        }

        public void Dispose()
        {
            _bindings.Dispose();
            foreach (var pin in _pins) pin.Dispose();
        }
    }
}
