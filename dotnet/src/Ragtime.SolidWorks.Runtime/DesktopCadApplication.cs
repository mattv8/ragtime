using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Threading;
using Ragtime.SolidWorks.Core;
using SW = global::SolidWorks.Interop.sldworks;

namespace Ragtime.SolidWorks.Runtime
{
    /// <summary>
    /// One desktop read on the caller's STA. Unlike the server pool this process must not kill CAD on
    /// cancellation, startup failure, a stuck COM call or shutdown. Only the exact new process can be controlled.
    /// </summary>
    public sealed class DesktopCadApplication(ISolidWorksSessionFactory factory, Deadline deadline, DesktopInterops api) : IDesktopCadApplication, IDisposable
    {
        private Process? _process;
        private SW.ISldWorks? _application;
        private DateTime _started;
        private ISolidWorksSession? _session;
        private bool _interactive;
        private bool _independentLaunch;
        private bool _background;

        public ISolidWorksSession Session => _session ?? throw Busy();

        public bool? OutsideJob
        {
            get
            {
                using var self = Process.GetCurrentProcess();
                return OutsideAllJobs(self);
            }
        }

        public bool OwnsProcess => _process != null && _application != null && !_process.HasExited
            && _application.GetProcessID() == _process.Id && _process.StartTime.ToUniversalTime() == _started
            && !_process.HasExited;

        public bool Interactive
        {
            get
            {
                if (!OwnsProcess) return true;
                _interactive |= _application!.Visible || !_application.UserControlBackground
                    || WindowControl.VisibleTitledWindows(_process!.Id).Count != 0;
                return _interactive;
            }
        }

        public void Start(CancellationToken cancellation)
        {
            cancellation.ThrowIfCancellationRequested();
            _process = ProcessControl.Launch(api.Installation.ExePath);
            _started = _process.StartTime.ToUniversalTime();
            if (OutsideAllJobs(_process) != true) throw Busy();
            _independentLaunch = true;

            while (true)
            {
                cancellation.ThrowIfCancellationRequested();
                if (deadline.Expired) throw HostError.Coded(ErrorCodes.OperationTimeout, "SolidWorks did not become ready.");
                if (BindLaunchedProcess()) break;
                cancellation.WaitHandle.WaitOne(200);
            }

            cancellation.ThrowIfCancellationRequested();
            if (_application == null || !OwnsProcess) throw Busy();
            api.RequireRevision(_application.RevisionNumber());
            if (_application.GetDocumentCount() != 0 || _application.GetFirstDocument() != null) throw Busy();
            // Keep user ownership even while hidden. Losing the COM controller must not close an edited model.
            _background = true;
            _application.UserControlBackground = true;
            if (!_application.UserControlBackground) throw Busy();
            _application.Visible = false;
            _session = factory.Create(_application, new SessionOptions(false, () => { }));
            if (Session.ProcessId != _process.Id || Session.ProcessStartUtc != _started || Session.IsAttached) throw Busy();
        }

        public IReadOnlyList<SessionDocumentInfo> Documents()
        {
            if (_session == null)
            {
                if (OwnsProcess && _application!.GetDocumentCount() == 0 && _application.GetFirstDocument() == null)
                    return Array.Empty<SessionDocumentInfo>();
                throw Busy();
            }
            var documents = Session.ListOpenDocuments();
            if (documents.Count != _application!.GetDocumentCount()) throw Busy();
            return documents;
        }

        public bool RecoverStartup()
        {
            if (!_independentLaunch || _process == null) return false;
            return DesktopCadLifetime.RecoverRegistration(BindLaunchedProcess, new SystemMonotonicClock(), Thread.Sleep)
                && OwnsProcess && !Interactive && Documents().Count == 0;
        }

        private bool BindLaunchedProcess()
        {
            if (!_independentLaunch || _process == null || _process.HasExited || _process.StartTime.ToUniversalTime() != _started)
                throw Busy();
            _application ??= RunningObjectTable.FindApplication(_process.Id);
            if (_application == null) return false;
            try
            {
                if (!OwnsProcess) throw Busy();
                return _application.StartupProcessCompleted;
            }
            catch (COMException)
            {
                // The PID-specific ROT entry can appear before the application begins accepting calls.
                return false;
            }
        }

        public void Preserve()
        {
            // A registration discovered only during recovery must not have its UI changed.
            if (_background && OwnsProcess) _application!.UserControl = true;
        }

        public void CloseCleanDocuments(DesktopPartOwnership ownership)
        {
            if (!OwnsProcess || !ownership.IsCurrent || Interactive || _application!.GetDocumentCount() != 1) throw Busy();
            // The receipt proves exactly one original document; the native call also excludes newly dirty work.
            if (!_application!.CloseAllDocuments(false)) throw Busy();
        }

        public void RequestExit()
        {
            if (!OwnsProcess || Interactive || _application!.GetDocumentCount() != 0 || _application.GetFirstDocument() != null)
                throw Busy();
            _application!.ExitApp();
        }

        public void Dispose()
        {
            _session = null;
            try { if (_application != null) Marshal.ReleaseComObject(_application); }
            finally { _process?.Dispose(); }
        }

        private static bool? OutsideAllJobs(Process process) =>
            IsProcessInJob(process.Handle, IntPtr.Zero, out var assigned) ? !assigned : (bool?)null;

        [DllImport("kernel32.dll")]
        private static extern bool IsProcessInJob(IntPtr process, IntPtr job, out bool assigned);

        private static HostErrorException Busy() => HostError.Coded("solidworks_busy", "Cannot verify the new CAD instance.");
    }
}
