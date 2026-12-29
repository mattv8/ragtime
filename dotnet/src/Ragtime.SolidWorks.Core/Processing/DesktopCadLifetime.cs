using System;
using System.Collections.Generic;
using System.Threading;

namespace Ragtime.SolidWorks.Core
{
    /// <summary>The desktop application can request a graceful exit, never force termination.</summary>
    public interface IDesktopCadApplication
    {
        bool? OutsideJob { get; }
        bool OwnsProcess { get; }
        bool Interactive { get; }
        void Start(CancellationToken cancellation);
        bool RecoverStartup();
        IReadOnlyList<SessionDocumentInfo> Documents();
        void Preserve();
        void CloseCleanDocuments(DesktopPartOwnership ownership);
        void RequestExit();
    }

    /// <summary>One invocation's receipt. A matching path alone never establishes document ownership.</summary>
    public sealed class DesktopPartOwnership
    {
        private Func<bool>? _isCurrent;
        public bool OpenAttempted { get; private set; }
        public bool IsCurrent => _isCurrent?.Invoke() == true;

        internal void BeginOpen()
        {
            if (OpenAttempted) throw new InvalidOperationException("A desktop operation can open only one part.");
            OpenAttempted = true;
        }

        internal void Confirm(Func<bool> isCurrent) => _isCurrent = isCurrent;
    }

    public static class DesktopCadLifetime
    {
        public static T Run<T>(IDesktopCadApplication app, string part, CancellationToken cancellation, Func<DesktopPartOwnership, T> inspect)
        {
            if (app.OutsideJob != true) throw HostError.Coded("cad_isolation_failed", "CAD requires an independent process.");
            cancellation.ThrowIfCancellationRequested();
            var ownership = new DesktopPartOwnership();
            var preserve = true;
            T result;
            try
            {
                try { app.Start(cancellation); }
                catch (OperationCanceledException) when (cancellation.IsCancellationRequested)
                {
                    try { preserve = !app.RecoverStartup(); }
                    catch (Exception) { preserve = true; }
                    throw;
                }
                if (!app.OwnsProcess || app.Interactive) throw Busy();
                preserve = false;
                cancellation.ThrowIfCancellationRequested();
                result = inspect(ownership);
                cancellation.ThrowIfCancellationRequested();
                preserve = !KnownClean(app, part, ownership);
            }
            finally
            {
                // EOF, cancellation and failures take exactly the same save-aware path as a normal return.
                if (!Finish(app, part, ownership, preserve)) preserve = true;
            }
            if (preserve) throw Busy();
            return result;
        }

        private static bool KnownClean(IDesktopCadApplication app, string part, DesktopPartOwnership ownership)
        {
            try
            {
                if (!app.OwnsProcess || app.Interactive) return false;
                var documents = app.Documents();
                if (!ownership.OpenAttempted) return documents.Count == 0;
                if (documents.Count != 1 || !ownership.IsCurrent) return false;
                var current = documents[0];
                return current.ReadOnly && !current.Modified && current.Type == ProtocolInfo.DocumentTypes.Part
                    && string.Equals(current.Path, part, StringComparison.OrdinalIgnoreCase);
            }
            catch (Exception) { return false; }
        }

        private static bool Finish(IDesktopCadApplication app, string part, DesktopPartOwnership ownership, bool preserve)
        {
            try
            {
                if (!app.OwnsProcess) return false;
                if (!preserve && KnownClean(app, part, ownership) && !app.Interactive && app.OwnsProcess)
                {
                    if (ownership.OpenAttempted) app.CloseCleanDocuments(ownership);
                    if (app.OwnsProcess && app.Documents().Count == 0 && !app.Interactive)
                    {
                        app.RequestExit();
                        return true;
                    }
                }
                if (app.OwnsProcess) app.Preserve();
            }
            catch (Exception)
            {
                // A stuck/failed COM close is not permission to kill or discard a document.
                try { if (app.OwnsProcess) app.Preserve(); }
                catch (Exception) { }
            }
            return false;
        }

        /// <summary>After cancellation, retry only registration of the already-launched process, never launch or hide.</summary>
        public static bool RecoverRegistration(Func<bool> ready, IMonotonicClock clock, Action<int> wait)
        {
            var limit = new Deadline(5, clock);
            while (!limit.Expired)
            {
                if (ready()) return !limit.Expired;
                wait(Math.Min(200, (int)limit.Remaining.TotalMilliseconds));
            }
            return false;
        }

        private static HostErrorException Busy() => HostError.Coded("solidworks_busy", "Exclusive CAD access could not be confirmed.");
    }
}
