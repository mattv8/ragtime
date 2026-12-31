using System;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;
using Ragtime.SolidWorks.Core;
using Xunit;

namespace Ragtime.SolidWorks.Core.Tests
{
    [Collection("WindowsDirectoryPins")]
    public class CopyFileIdentityTests
    {
        [NonWindowsFact]
        public void NonWindowsFailsClosed()
        {
            Assert.Throws<PlatformNotSupportedException>(() => CopyFileIdentity.OpenRead("C:\\file"));
            Assert.Throws<PlatformNotSupportedException>(() => CopyFileIdentity.OpenSharedRead("C:\\file"));
            Assert.Throws<PlatformNotSupportedException>(() => CopyFileIdentity.RequireExternalWritesDenied("C:\\file", "identity"));
            Assert.Throws<PlatformNotSupportedException>(() => CopyFileIdentity.ReadIdentity("C:\\file"));
            Assert.Throws<PlatformNotSupportedException>(() => CopyFileIdentity.PinDirectoryChain("C:\\folder"));
            Assert.Throws<PlatformNotSupportedException>(() => CopyFileIdentity.OpenRetentionEntry("C:\\file", false));
        }

        [Fact]
        public void ComponentRulesRejectAliasesAndMalformedUnicode()
        {
            var method = typeof(CopyFileIdentity).GetMethod("IsPlainComponent", BindingFlags.NonPublic | BindingFlags.Static)!;
            foreach (var name in new[] { " leading", "COM0.txt", "lpt0", "CONIN$", "conout$.txt", "bad\ud800", "bad\udc00", "a~b" })
                Assert.False((bool)method.Invoke(null, new object[] { name })!);
            foreach (var name in new[] { "part.sldprt", "COM10.txt", "emoji\ud83d\ude00" })
                Assert.True((bool)method.Invoke(null, new object[] { name })!);
        }

        [WindowsFact]
        public void AbsentDriveRetainsExactIOException()
        {
            var present = DriveInfo.GetDrives().Select(drive => char.ToUpperInvariant(drive.Name[0])).ToHashSet();
            var absent = Enumerable.Range('D', 'Z' - 'D' + 1).Select(value => (char)value).FirstOrDefault(letter => !present.Contains(letter));
            if (absent == default) return;
            var error = Assert.Throws<IOException>(() => CopyFileIdentity.OpenRead(absent + @":\part.sldprt"));
            Assert.Equal("A fixed local drive is required.", error.Message);
            Assert.IsType<CopyDriveException>(error.InnerException);
        }

        [WindowsFact]
        public void ReadGuardBlocksWritesAndDeleteAndHashesFromStart()
        {
            var root = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N"));
            var folder = Path.Combine(root, "target");
            Directory.CreateDirectory(folder);
            var path = Path.Combine(folder, "part.sldprt");
            File.WriteAllText(path, "abc");
            try
            {
                using (var guard = CopyFileIdentity.OpenRead(path))
                {
                    Assert.Matches("^[0-9A-F]{24}$", guard.Identity);
                    Assert.Equal(guard.Identity, CopyFileIdentity.ReadIdentity(path));
                    guard.Stream.ReadByte();
                    Assert.Equal("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", guard.Sha256());
                    Assert.Equal(0, guard.Stream.Position);
                    Assert.ThrowsAny<IOException>(() => File.WriteAllText(path, "changed"));
                    Assert.ThrowsAny<IOException>(() => File.Delete(path));
                    Assert.ThrowsAny<IOException>(() => Directory.Move(folder, folder + "-moved"));
                }
                File.WriteAllText(path, "changed");
            }
            finally { Directory.Delete(root, true); }
        }

        [WindowsFact]
        public void MetadataCanReadIdentityWhileFileIsOpenForWriting()
        {
            var path = Path.GetTempFileName();
            try
            {
                var expected = CopyFileIdentity.ReadIdentity(path);
                using (var writer = new FileStream(path, FileMode.Open, FileAccess.Write, FileShare.ReadWrite))
                    Assert.Equal(expected, CopyFileIdentity.ReadIdentity(path));
            }
            finally { File.Delete(path); }
        }

        [WindowsFact]
        public void SharedReadHashesWhileExclusiveWriterDeniesBothProbes()
        {
            var path = Path.GetTempFileName();
            File.WriteAllText(path, "abc");
            try
            {
                var identity = CopyFileIdentity.ReadIdentity(path);
                using (var writer = new FileStream(path, FileMode.Open, FileAccess.Write, FileShare.Read))
                using (var reader = CopyFileIdentity.OpenSharedRead(path))
                {
                    Assert.Equal(identity, reader.Identity);
                    Assert.Equal("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", reader.Sha256());
                    CopyFileIdentity.RequireExternalWritesDenied(path, identity);
                    Assert.Throws<IOException>(() => CopyFileIdentity.RequireExternalWritesDenied(path, new string('0', 24)));
                }
                Assert.Throws<IOException>(() => CopyFileIdentity.RequireExternalWritesDenied(path, identity));
                using (var reader = CopyFileIdentity.OpenSharedRead(path))
                using (var writeProbe = CreateFile(path, 0x40000000, 7, IntPtr.Zero, 3, 0x00200000, IntPtr.Zero))
                using (var deleteProbe = CreateFile(path, 0x10000, 7, IntPtr.Zero, 3, 0x00200000, IntPtr.Zero))
                {
                    Assert.False(writeProbe.IsInvalid);
                    Assert.False(deleteProbe.IsInvalid);
                }
            }
            finally { File.Delete(path); }
        }

        [WindowsFact]
        public void ProbesRequireBothWriteAndDeleteToBeDenied()
        {
            var path = Path.GetTempFileName();
            try
            {
                var identity = CopyFileIdentity.ReadIdentity(path);
                using (var writer = CreateFile(path, 0x40000000, 5, IntPtr.Zero, 3, 0x00200000, IntPtr.Zero))
                {
                    Assert.False(writer.IsInvalid);
                    using (var deleteProbe = CreateFile(path, 0x10000, 7, IntPtr.Zero, 3, 0x00200000, IntPtr.Zero))
                        Assert.False(deleteProbe.IsInvalid);
                    Assert.Throws<IOException>(() => CopyFileIdentity.RequireExternalWritesDenied(path, identity));
                }
                using (var writer = CreateFile(path, 0x40000000, 3, IntPtr.Zero, 3, 0x00200000, IntPtr.Zero))
                {
                    Assert.False(writer.IsInvalid);
                    using (var writeProbe = CreateFile(path, 0x40000000, 7, IntPtr.Zero, 3, 0x00200000, IntPtr.Zero))
                        Assert.False(writeProbe.IsInvalid);
                    Assert.Throws<IOException>(() => CopyFileIdentity.RequireExternalWritesDenied(path, identity));
                }
            }
            finally { File.Delete(path); }
        }

        [WindowsFact]
        public void AccessDeniedIsNotAcceptedAsSharingViolation()
        {
            var path = Path.GetTempFileName();
            try
            {
                var identity = CopyFileIdentity.ReadIdentity(path);
                File.SetAttributes(path, File.GetAttributes(path) | FileAttributes.ReadOnly);
                using (var probe = CreateFile(path, 0x40000000, 7, IntPtr.Zero, 3, 0x00200000, IntPtr.Zero))
                {
                    var error = Marshal.GetLastWin32Error();
                    Assert.True(probe.IsInvalid);
                    Assert.Equal(5, error);
                }
                Assert.Throws<IOException>(() => CopyFileIdentity.RequireExternalWritesDenied(path, identity));
            }
            finally
            {
                File.SetAttributes(path, FileAttributes.Normal);
                File.Delete(path);
            }
        }

        [WindowsFact]
        public void DirectoryPinsPreventRenameUntilDisposed()
        {
            var root = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N"));
            var folder = Path.Combine(root, "target");
            Directory.CreateDirectory(folder);
            try
            {
                using (CopyFileIdentity.PinDirectoryChain(folder))
                    Assert.ThrowsAny<IOException>(() => Directory.Move(folder, folder + "-moved"));
                Directory.Move(folder, folder + "-moved");
                Directory.Move(folder + "-moved", folder);
            }
            finally { Directory.Delete(root, true); }
        }

        [WindowsFact]
        public void RejectsRelativeAndAlternateStreamPaths()
        {
            Assert.ThrowsAny<Exception>(() => CopyFileIdentity.OpenRead("relative.sldprt"));
            Assert.ThrowsAny<Exception>(() => CopyFileIdentity.ReadIdentity(Path.Combine(Path.GetTempPath(), "part.sldprt:stream")));
        }

        [WindowsFact]
        public void RejectsHardLinkedFiles()
        {
            var folder = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(folder);
            var path = Path.Combine(folder, "part.sldprt");
            var link = Path.Combine(folder, "link.sldprt");
            File.WriteAllText(path, "abc");
            try
            {
                Assert.True(CreateHardLink(link, path, IntPtr.Zero));
                Assert.Throws<CopyPathRejectedException>(() => CopyFileIdentity.OpenRead(path));
                Assert.Throws<CopyPathRejectedException>(() => CopyFileIdentity.ReadIdentity(link));
            }
            finally { Directory.Delete(folder, true); }
        }

        [WindowsFact]
        public void FailedChainReleasesPreviouslyOpenedDirectories()
        {
            var root = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N"));
            var folder = Path.Combine(root, "target");
            Directory.CreateDirectory(folder);
            try
            {
                Assert.Throws<IOException>(() => CopyFileIdentity.PinDirectoryChain(Path.Combine(folder, "missing")));
                Directory.Move(folder, folder + "-moved");
                Directory.Move(folder + "-moved", folder);
            }
            finally { Directory.Delete(root, true); }
        }

        [WindowsFact]
        public void PinsDenyDirectoryWriteHandlesButAllowChildFileOperations()
        {
            var folder = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(folder);
            try
            {
                using (var writer = OpenDirectoryForWrite(folder))
                {
                    Assert.False(writer.IsInvalid);
                    Assert.Throws<IOException>(() => CopyFileIdentity.PinDirectoryChain(folder));
                }
                using (CopyFileIdentity.PinDirectoryChain(folder))
                {
                    using (var writer = OpenDirectoryForWrite(folder))
                        Assert.True(writer.IsInvalid);
                    var child = Path.Combine(folder, "child.sldprt");
                    File.WriteAllText(child, "abc");
                    using (var guard = CopyFileIdentity.OpenRead(child))
                        Assert.Equal(guard.Identity, CopyFileIdentity.ReadIdentity(child));
                    File.Delete(child);
                }
                using (var writer = OpenDirectoryForWrite(folder))
                    Assert.False(writer.IsInvalid);
            }
            finally { Directory.Delete(folder, true); }
        }

        [WindowsFact]
        public void RejectsUnsafeComponentsBeforeOpening()
        {
            foreach (var name in new[] { " leading", "COM0.txt", "lpt0", "CONIN$", "conout$.txt", "bad\ud800", "bad\udc00", "a~b" })
            {
                var path = Path.Combine(Path.GetTempPath(), name);
                Assert.Throws<ArgumentException>(() => CopyFileIdentity.PinDirectoryChain(path));
                Assert.Throws<ArgumentException>(() => CopyFileIdentity.ReadIdentity(path));
            }
        }

        [WindowsFact]
        public void RetentionDeletesTheVerifiedHandleWithAncestorEntryOpen()
        {
            var folder = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N"));
            var nested = Path.Combine(folder, "nested");
            Directory.CreateDirectory(nested);
            var path = Path.Combine(nested, "part.sldprt");
            File.WriteAllText(path, "abc");
            try
            {
                var expected = CopyFileIdentity.ReadIdentity(path);
                using (CopyFileIdentity.PinDirectoryChain(folder))
                using (var directory = CopyFileIdentity.OpenRetentionEntry(nested, true))
                {
                    Assert.False(directory.IsReadOnly);
                    using (var file = CopyFileIdentity.OpenRetentionEntry(path, false))
                    {
                        Assert.Equal(expected, file.Identity);
                        Assert.False(file.IsReadOnly);
                        Assert.ThrowsAny<IOException>(() => File.WriteAllText(path, "changed"));
                        file.Delete();
                    }
                    Assert.False(File.Exists(path));
                    directory.Delete();
                }
                Assert.False(Directory.Exists(nested));
            }
            finally { Directory.Delete(folder, true); }
        }

        [WindowsFact]
        public void RetentionReportsReadonlyAndDoesNotClearIt()
        {
            var path = Path.GetTempFileName();
            File.SetAttributes(path, File.GetAttributes(path) | FileAttributes.ReadOnly);
            try
            {
                using (var entry = CopyFileIdentity.OpenRetentionEntry(path, false))
                {
                    Assert.True(entry.IsReadOnly);
                    Assert.Throws<IOException>(() => entry.Delete());
                }
                Assert.True((File.GetAttributes(path) & FileAttributes.ReadOnly) != 0);
            }
            finally
            {
                File.SetAttributes(path, FileAttributes.Normal);
                File.Delete(path);
            }
        }

        [WindowsFact]
        public void RetentionRejectsWrongTypeAndHardLinks()
        {
            var folder = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(folder);
            var path = Path.Combine(folder, "part.sldprt");
            var link = Path.Combine(folder, "link.sldprt");
            File.WriteAllText(path, "abc");
            try
            {
                Assert.Throws<IOException>(() => CopyFileIdentity.OpenRetentionEntry(folder, false));
                Assert.Throws<CopyPathRejectedException>(() => CopyFileIdentity.OpenRetentionEntry(path, true));
                Assert.True(CreateHardLink(link, path, IntPtr.Zero));
                Assert.Throws<CopyPathRejectedException>(() => CopyFileIdentity.OpenRetentionEntry(path, false));
                Assert.True(File.Exists(path));
            }
            finally { Directory.Delete(folder, true); }
        }

        private static SafeFileHandle OpenDirectoryForWrite(string path) =>
            CreateFile(path, 2, 7, IntPtr.Zero, 3, 0x02200000, IntPtr.Zero);

        [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true, EntryPoint = "CreateFileW")]
        private static extern SafeFileHandle CreateFile(string path, uint access, uint sharing, IntPtr security, uint creation, uint flags, IntPtr template);

        [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true, EntryPoint = "CreateHardLinkW")]
        private static extern bool CreateHardLink(string newName, string existingName, IntPtr security);
    }

    public sealed class WindowsFactAttribute : FactAttribute
    {
        public WindowsFactAttribute()
        {
            if (!OperatingSystem.IsWindows()) Skip = "Requires Windows NTFS handle semantics.";
        }
    }

    public sealed class NonWindowsFactAttribute : FactAttribute
    {
        public NonWindowsFactAttribute()
        {
            if (OperatingSystem.IsWindows()) Skip = "Tests the non-Windows failure path.";
        }
    }

    [CollectionDefinition("WindowsDirectoryPins", DisableParallelization = true)]
    public sealed class WindowsDirectoryPinsCollection
    {
    }
}
