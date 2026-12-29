using System;
using System.Diagnostics;
using System.IO;
using System.Runtime.CompilerServices;
using System.Threading;
using Newtonsoft.Json.Linq;
using Ragtime.SolidWorks.Core;
using Ragtime.SolidWorks.Pdm;
using Ragtime.SolidWorks.Readers;
using Ragtime.SolidWorks.Runtime;

namespace Ragtime.SolidWorks.Host
{
    internal static class DesktopCad
    {
        private const long MaxPartBytes = 512L * 1024 * 1024;

        public static JObject Execute(DesktopRequest request, string account, CancellationToken cancellation, out byte[]? data)
        {
            data = null;
            using var api = DesktopInterops.Open(HostLog.ReportApiLoadFailure);
            if (request.Document == null)
                return new JObject { ["installed"] = true, ["busy"] = HasOtherInstance(null) };

            using var source = OpenPart(request.Document);
            var identity = DesktopConnection.Fingerprint(account, request.Document, source.Identity, source.Sha256());
            if (request.Identity != null && identity != request.Identity) throw Changed();
            if (request.Operation == "status") return new JObject { ["identity"] = identity };

            using var gate = new Mutex(false, @"Local\Ragtime.Desktop.SolidWorks." + account);
            if (!gate.WaitOne(0)) throw Busy();
            try
            {
                if (HasOtherInstance(null)) throw Busy();
                var work = Directory.GetCurrentDirectory();
                using var pin = CopyFileIdentity.PinDirectoryChain(work);
                var result = RunOwned(request, work, cancellation, api);
                DesktopPdmSession.RequireOutsideVault(request.Document);
                if (request.Operation == "model.export" || request.Operation == "model.preview")
                {
                    var path = DesktopPart.TransferPath(request, result, work);
                    using var artifact = CopyFileIdentity.OpenRead(path);
                    data = DesktopPart.ReadArtifact(result, artifact.Stream);
                    result.Remove("path");
                }
                return result;
            }
            finally { gate.ReleaseMutex(); }
        }

        private static CopyFileIdentity OpenPart(string path)
        {
            try
            {
                LocalFileCheck.Require(path);
                DesktopPdmSession.RequireOutsideVault(path);
                var guard = CopyFileIdentity.OpenRead(path);
                if (guard.Stream.Length is > 0 and <= MaxPartBytes) return guard;
                guard.Dispose();
                throw Changed();
            }
            catch (Exception) { throw Changed(); }
        }

        // The JIT must not resolve typed CAD locals until the installed assemblies have been bound.
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static JObject RunOwned(DesktopRequest request, string work, CancellationToken cancellation, DesktopInterops api)
        {
            var deadline = new Deadline(DesktopPart.Context.DeadlineSeconds, new SystemMonotonicClock());
            using var instance = new DesktopCadApplication(new SolidWorksSessionFactory(), deadline, api);
            return DesktopCadLifetime.Run(instance, request.Document!, cancellation, ownership =>
            {
                if (HasOtherInstance(instance.Session.ProcessId)) throw Busy();
                return DesktopPartReader.Inspect(request, instance.Session, deadline, work, cancellation, ownership);
            });
        }

        private static bool HasOtherInstance(int? owned)
        {
            using var current = Process.GetCurrentProcess();
            var processes = Process.GetProcessesByName("SLDWORKS");
            try
            {
                foreach (var process in processes)
                    if (process.Id != owned && process.SessionId == current.SessionId) return true;
                return false;
            }
            catch (Exception) { return true; }
            finally { foreach (var process in processes) process.Dispose(); }
        }

        private static HostErrorException Busy() => HostError.Coded("solidworks_busy", "SolidWorks is busy.");
        private static HostErrorException Changed() => HostError.Coded("selection_changed", "Choose the part again.");
    }
}
