using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.IO;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using Microsoft.Win32.SafeHandles;

namespace Ragtime.SolidWorks.Core
{
    /// <summary>A local copy input that is a link, a folder where a file is expected, or has more than one hard link.</summary>
    public sealed class CopyPathRejectedException : IOException
    {
        public CopyPathRejectedException(string message) : base(message)
        {
        }
    }

    /// <summary>Windows handle-based identity and read protection for local copy inputs.</summary>
    public sealed class CopyFileIdentity : IDisposable
    {
        private const uint GenericRead = 0x80000000;
        private const uint GenericWrite = 0x40000000;
        private const uint DeleteAccess = 0x00010000;
        private const uint ListDirectory = 0x00000001;
        private const uint ReadAttributes = 0x00000080;
        private const uint ShareRead = 1;
        private const uint ShareWrite = 2;
        private const uint ShareDelete = 4;
        private const uint BackupSemantics = 0x02000000;
        private const uint OpenReparsePoint = 0x00200000;
        private const uint DirectoryAttribute = 0x10;
        private const uint ReadOnlyAttribute = 0x01;
        private const uint ReparseAttribute = 0x400;
        private const int FileDispositionInfo = 4;
        private const int SharingViolation = 32;
        private readonly IDisposable parents;

        private CopyFileIdentity(Stream stream, string identity, IDisposable parents)
        {
            Stream = stream;
            Identity = identity;
            this.parents = parents;
        }

        public Stream Stream { get; }
        public string Identity { get; }

        public static CopyFileIdentity OpenRead(string path) => OpenRead(path, ShareRead);

        /// <summary>Checks a syntactically valid source drive without opening files or starting SolidWorks.</summary>
        internal static void RequireSourceDrive(string path)
        {
            if (!RuntimeInformation.IsOSPlatform(OSPlatform.Windows) || !CopyReferenceGraph.IsPlainPath(path)) return;
            var failure = CopyGuardDiagnostic.DriveReason(GetDriveType(path.Substring(0, 3)));
            if (failure != null)
                throw CopyGuardDiagnostic.Create(path, "source_guard", new CopyDriveException(failure.Value));
        }

        /// <summary>Opens a shared reader; it does not itself prevent external writes or deletion.</summary>
        public static CopyFileIdentity OpenSharedRead(string path) => OpenRead(path, ShareRead | ShareWrite | ShareDelete);

        private static CopyFileIdentity OpenRead(string path, uint sharing)
        {
            var fullPath = ValidatePath(path);
            var parents = PinDirectoryChain(Path.GetDirectoryName(fullPath)!);
            try
            {
                var handle = OpenChecked(fullPath, false, GenericRead, sharing, out var identity);
                try
                {
                    return new CopyFileIdentity(new FileStream(handle, FileAccess.Read), identity, parents);
                }
                catch
                {
                    handle.Dispose();
                    throw;
                }
            }
            catch
            {
                parents.Dispose();
                throw;
            }
        }

        public static string ReadIdentity(string path) => ReadIdentity(path, directory: false);

        /// <summary>Identifies one local plain directory. This observation does not replace a directory pin.</summary>
        public static string ReadDirectoryIdentity(string path) => ReadIdentity(path, directory: true);

        /// <summary>Observes current sharing exclusion; the external writer must continue holding its handle after this returns.</summary>
        public static void RequireExternalWritesDenied(string path, string identity)
        {
            var fullPath = ValidatePath(path);
            using (PinDirectoryChain(Path.GetDirectoryName(fullPath)!))
            {
                RequireIdentity(fullPath, identity);
                RequireSharingViolation(fullPath, GenericWrite);
                RequireSharingViolation(fullPath, DeleteAccess);
                RequireIdentity(fullPath, identity);
            }
        }

        private static void RequireIdentity(string path, string identity)
        {
            using (OpenChecked(path, false, ReadAttributes, ShareRead | ShareWrite | ShareDelete, out var actual))
                if (!string.Equals(identity, actual, StringComparison.Ordinal))
                    throw new IOException("The file identity changed.");
        }

        private static void RequireSharingViolation(string path, uint access)
        {
            using (var handle = CreateFile(path, access, ShareRead | ShareWrite | ShareDelete, IntPtr.Zero, 3, OpenReparsePoint, IntPtr.Zero))
            {
                if (!handle.IsInvalid)
                    throw new IOException("External write or delete access is not excluded.");
                var error = Marshal.GetLastWin32Error();
                if (error != SharingViolation)
                    throw new IOException("Could not confirm a sharing violation.", new Win32Exception(error));
            }
        }

        private static string ReadIdentity(string path, bool directory)
        {
            var fullPath = ValidatePath(path);
            using (PinDirectoryChain(Path.GetDirectoryName(fullPath)!))
            using (OpenChecked(fullPath, directory, ReadAttributes, ShareRead | ShareWrite | ShareDelete, out var identity))
                return identity;
        }

        /// <summary>Opens a verified entry for same-handle deletion. The caller must keep all ancestors validated and pinned.</summary>
        public static RetentionEntry OpenRetentionEntry(string path, bool directory)
        {
            var fullPath = ValidatePath(path);
            var handle = OpenChecked(fullPath, directory, DeleteAccess | ReadAttributes, ShareRead, out var identity, out var attributes);
            return new RetentionEntry(handle, identity, (attributes & ReadOnlyAttribute) != 0);
        }

        /// <summary>A verified retention entry, held without write or delete sharing.</summary>
        public sealed class RetentionEntry : IDisposable
        {
            private readonly SafeFileHandle handle;

            internal RetentionEntry(SafeFileHandle handle, string identity, bool isReadOnly)
            {
                this.handle = handle;
                Identity = identity;
                IsReadOnly = isReadOnly;
            }

            public string Identity { get; }
            public bool IsReadOnly { get; }

            /// <summary>Marks this exact handle for deletion; read-only attributes are never changed.</summary>
            public void Delete()
            {
                byte delete = 1;
                if (!SetFileInformationByHandle(handle, FileDispositionInfo, ref delete, 1))
                    throw new IOException("Could not delete the verified entry.", new Win32Exception(Marshal.GetLastWin32Error()));
            }

            public void Dispose() { handle.Dispose(); }
        }

        /// <summary>
        /// A new file held open with no sharing and marked delete-pending: nothing else can open it, and closing it without
        /// <see cref="Commit"/> deletes it. Commit cancels the pending delete on the same handle, so no rename is involved.
        /// </summary>
        public sealed class PendingFile : IDisposable
        {
            private const uint CreateNewDisposition = 1;
            private bool attempted;
            private bool disposed;

            private PendingFile(FileStream stream)
            {
                Stream = stream;
            }

            /// <summary>Writable stream over the pending file.</summary>
            public FileStream Stream { get; }

            /// <summary>Creates the file exclusively and marks it delete-pending before anything is written.</summary>
            public static PendingFile CreateNew(string path)
            {
                var fullPath = ValidatePath(path);
                var handle = CreateFile(fullPath, GenericWrite | DeleteAccess, 0, IntPtr.Zero, CreateNewDisposition, 0, IntPtr.Zero);
                if (handle.IsInvalid)
                {
                    var error = Marshal.GetLastWin32Error();
                    handle.Dispose();
                    throw new IOException("Could not create the pending file.", new Win32Exception(error));
                }

                byte delete = 1;
                if (!SetFileInformationByHandle(handle, FileDispositionInfo, ref delete, 1))
                {
                    var error = Marshal.GetLastWin32Error();
                    handle.Dispose();
                    throw new IOException("Could not mark the pending file for deletion.", new Win32Exception(error));
                }

                try
                {
                    return new PendingFile(new FileStream(handle, FileAccess.Write, 4096));
                }
                catch
                {
                    handle.Dispose();
                    throw;
                }
            }

            /// <summary>Cancels the pending delete on this handle. At most once; a refusal leaves the file to be deleted on close.</summary>
            public void Commit()
            {
                if (disposed || attempted) throw new InvalidOperationException("The pending file cannot be committed.");
                attempted = true;
                byte keep = 0;
                if (!SetFileInformationByHandle(Stream.SafeFileHandle, FileDispositionInfo, ref keep, 1))
                    throw new IOException("Could not keep the pending file.", new Win32Exception(Marshal.GetLastWin32Error()));
                Stream.Dispose();
            }

            /// <summary>Closes the handle. A file that was not committed is deleted by the operating system. Never throws.</summary>
            public void Dispose()
            {
                if (disposed) return;
                disposed = true;
                try { Stream.Dispose(); }
                catch (Exception) { /* Closing cannot be acted on; an uncommitted file is still removed when its handle closes. */ }
            }
        }

        public static IDisposable PinDirectoryChain(string folder)
        {
            var fullPath = ValidatePath(folder);
            var root = Path.GetPathRoot(fullPath)!;
            var handles = new List<SafeFileHandle>();
            try
            {
                var current = root;
                handles.Add(OpenChecked(current, true, ListDirectory | ReadAttributes, ShareRead, out _));
                foreach (var component in fullPath.Substring(root.Length).Split(new[] { '\\' }, StringSplitOptions.RemoveEmptyEntries))
                {
                    current = Path.Combine(current, component);
                    handles.Add(OpenChecked(current, true, ListDirectory | ReadAttributes, ShareRead, out _));
                }
                return new DirectoryPins(handles);
            }
            catch
            {
                DisposeReverse(handles);
                throw;
            }
        }

        public string Sha256()
        {
            Stream.Position = 0;
            try
            {
                using (var sha = SHA256.Create())
                    return BitConverter.ToString(sha.ComputeHash(Stream)).Replace("-", "").ToLowerInvariant();
            }
            finally { Stream.Position = 0; }
        }

        public void Dispose()
        {
            try { Stream.Dispose(); }
            finally { parents.Dispose(); }
        }

        private static string ValidatePath(string path)
        {
            if (!RuntimeInformation.IsOSPlatform(OSPlatform.Windows))
                throw new PlatformNotSupportedException("Windows file handles are required.");
            if (string.IsNullOrEmpty(path) || path.Length < 3 ||
                !((path[0] >= 'A' && path[0] <= 'Z') || (path[0] >= 'a' && path[0] <= 'z')) ||
                path[1] != ':' || path[2] != '\\' || path.IndexOf(':', 2) >= 0 || path.IndexOf('/') >= 0)
                throw new ArgumentException("A local absolute DOS path is required.", nameof(path));
            if (path.Length > 259)
                throw new ArgumentException("The path is too long.", nameof(path));
            var components = path.Substring(3).TrimEnd('\\');
            if (components.Length > 0)
                foreach (var component in components.Split('\\'))
                    if (!IsPlainComponent(component))
                        throw new ArgumentException("The path contains an unsafe component.", nameof(path));
            var fullPath = Path.GetFullPath(path);
            if (!string.Equals(path.TrimEnd('\\'), fullPath.TrimEnd('\\'), StringComparison.OrdinalIgnoreCase))
                throw new ArgumentException("The path must be canonical.", nameof(path));
            var driveReason = CopyGuardDiagnostic.DriveReason(GetDriveType(Path.GetPathRoot(fullPath)!));
            if (driveReason != null)
                throw new IOException("A fixed local drive is required.", new CopyDriveException(driveReason.Value));
            return fullPath;
        }

        private static bool IsPlainComponent(string component)
        {
            if (component.Length == 0 || component.Length > 255 || component[0] == ' ' ||
                component.EndsWith(".", StringComparison.Ordinal) || component.EndsWith(" ", StringComparison.Ordinal) ||
                component.IndexOfAny(new[] { '/', ':', '*', '?', '"', '<', '>', '|', '~' }) >= 0)
                return false;
            for (var i = 0; i < component.Length; i++)
            {
                var c = component[i];
                if (char.IsControl(c) || char.IsLowSurrogate(c)) return false;
                if (char.IsHighSurrogate(c) && (++i >= component.Length || !char.IsLowSurrogate(component[i]))) return false;
            }
            var stem = component.Split('.')[0];
            if (stem.EndsWith(" ", StringComparison.Ordinal) ||
                string.Equals(stem, "CON", StringComparison.OrdinalIgnoreCase) ||
                string.Equals(stem, "PRN", StringComparison.OrdinalIgnoreCase) ||
                string.Equals(stem, "AUX", StringComparison.OrdinalIgnoreCase) ||
                string.Equals(stem, "NUL", StringComparison.OrdinalIgnoreCase) ||
                string.Equals(stem, "CONIN$", StringComparison.OrdinalIgnoreCase) ||
                string.Equals(stem, "CONOUT$", StringComparison.OrdinalIgnoreCase))
                return false;
            return !(stem.Length == 4 &&
                (stem.StartsWith("COM", StringComparison.OrdinalIgnoreCase) || stem.StartsWith("LPT", StringComparison.OrdinalIgnoreCase)) &&
                ((stem[3] >= '0' && stem[3] <= '9') || stem[3] == '¹' || stem[3] == '²' || stem[3] == '³'));
        }

        private static SafeFileHandle OpenChecked(string path, bool directory, uint access, uint sharing, out string identity)
        {
            return OpenChecked(path, directory, access, sharing, out identity, out _);
        }

        private static SafeFileHandle OpenChecked(string path, bool directory, uint access, uint sharing, out string identity, out uint attributes)
        {
            var handle = CreateFile(path, access, sharing, IntPtr.Zero, 3,
                OpenReparsePoint | (directory ? BackupSemantics : 0), IntPtr.Zero);
            if (handle.IsInvalid)
            {
                var error = Marshal.GetLastWin32Error();
                handle.Dispose();
                throw new IOException("Could not open the requested path.", new Win32Exception(error));
            }
            try
            {
                if (GetFileType(handle) != 1 || !GetFileInformationByHandle(handle, out var info))
                    throw new IOException("Could not inspect the requested path.", new Win32Exception(Marshal.GetLastWin32Error()));
                if ((info.Attributes & ReparseAttribute) != 0 ||
                    ((info.Attributes & DirectoryAttribute) != 0) != directory ||
                    (!directory && info.NumberOfLinks != 1))
                    throw new CopyPathRejectedException("The path is a reparse point, wrong type, or multiply linked file.");

                var fileSystem = new StringBuilder(32);
                if (!GetVolumeInformationByHandle(handle, IntPtr.Zero, 0, out _, out _, out _, fileSystem, (uint)fileSystem.Capacity) ||
                    !string.Equals(fileSystem.ToString(), "NTFS", StringComparison.OrdinalIgnoreCase))
                    throw new IOException("An NTFS volume is required.");

                var buffer = new StringBuilder(32768);
                var length = GetFinalPathNameByHandle(handle, buffer, (uint)buffer.Capacity, 0);
                if (length == 0 || length >= buffer.Capacity)
                    throw new IOException("Could not resolve the requested path.", new Win32Exception(Marshal.GetLastWin32Error()));
                var finalPath = buffer.ToString();
                if (!finalPath.StartsWith(@"\\?\", StringComparison.Ordinal))
                    throw new IOException("Unexpected final path format.");
                finalPath = finalPath.Substring(4);
                if (!string.Equals(finalPath.TrimEnd('\\'), path.TrimEnd('\\'), StringComparison.OrdinalIgnoreCase))
                    throw new IOException("The requested path resolves to a different path.");
                identity = info.VolumeSerialNumber.ToString("X8") + info.FileIndexHigh.ToString("X8") + info.FileIndexLow.ToString("X8");
                attributes = info.Attributes;
                return handle;
            }
            catch
            {
                handle.Dispose();
                throw;
            }
        }

        private static void DisposeReverse(List<SafeFileHandle> handles)
        {
            for (var i = handles.Count - 1; i >= 0; i--) handles[i].Dispose();
        }

        private sealed class DirectoryPins : IDisposable
        {
            private readonly List<SafeFileHandle> handles;
            public DirectoryPins(List<SafeFileHandle> handles) { this.handles = handles; }
            public void Dispose() { DisposeReverse(handles); }
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct FileInformation
        {
            public uint Attributes;
            public System.Runtime.InteropServices.ComTypes.FILETIME CreationTime;
            public System.Runtime.InteropServices.ComTypes.FILETIME LastAccessTime;
            public System.Runtime.InteropServices.ComTypes.FILETIME LastWriteTime;
            public uint VolumeSerialNumber;
            public uint FileSizeHigh;
            public uint FileSizeLow;
            public uint NumberOfLinks;
            public uint FileIndexHigh;
            public uint FileIndexLow;
        }

        [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true, EntryPoint = "CreateFileW")]
        private static extern SafeFileHandle CreateFile(string path, uint access, uint sharing, IntPtr security, uint creation, uint flags, IntPtr template);
        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool GetFileInformationByHandle(SafeFileHandle handle, out FileInformation information);
        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern uint GetFileType(SafeFileHandle handle);
        [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true, EntryPoint = "GetFinalPathNameByHandleW")]
        private static extern uint GetFinalPathNameByHandle(SafeFileHandle handle, StringBuilder path, uint length, uint flags);
        [DllImport("kernel32.dll", CharSet = CharSet.Unicode, EntryPoint = "GetDriveTypeW")]
        private static extern uint GetDriveType(string root);
        [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true, EntryPoint = "GetVolumeInformationByHandleW")]
        private static extern bool GetVolumeInformationByHandle(SafeFileHandle handle, IntPtr volumeName, uint volumeNameSize,
            out uint serial, out uint maxComponentLength, out uint fileSystemFlags, StringBuilder fileSystemName, uint fileSystemNameSize);
        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool SetFileInformationByHandle(SafeFileHandle handle, int informationClass, ref byte information, uint size);
    }
}
