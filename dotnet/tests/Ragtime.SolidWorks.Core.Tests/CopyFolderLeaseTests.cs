using System;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Threading;
using Microsoft.Win32.SafeHandles;
using Xunit;

namespace Ragtime.SolidWorks.Core.Tests
{
    public class CopyFolderLeaseTests
    {
        private const string Folder = @"C:\Work\copies\0123456789abcdef0123456789abcdef";

        [Fact]
        public void LeaseExcludesSameThreadAndOtherThreadsUntilDisposed()
        {
            using (var lease = CopyFolderLease.TryAcquire(Folder))
            {
                Assert.NotNull(lease);
                Assert.Null(CopyFolderLease.TryAcquire(Folder.ToUpperInvariant() + @"\"));
                CopyFolderLease? contender = null;
                var thread = new Thread(() => contender = CopyFolderLease.TryAcquire(Folder));
                thread.Start();
                thread.Join();
                Assert.Null(contender);
            }

            using (var lease = CopyFolderLease.TryAcquire(Folder))
                Assert.NotNull(lease);
        }

        [Theory]
        [InlineData(@"C:\Work\copies\..\other")]
        [InlineData(@"C:\Work\copies\folder. ")]
        [InlineData(@"\\server\share\folder")]
        [InlineData(@"C:\Work\copy~1")]
        public void UnsafeFolderNamesAreRefused(string folder)
        {
            Assert.Null(CopyFolderLease.TryAcquire(folder));
        }

        [Fact]
        public void AbandonedLeaseIsRefusedBeforeASeparateRetry()
        {
            var folder = @"C:\Work\copies\" + Guid.NewGuid().ToString("N");
            CopyFolderLease? abandoned = null;
            SafeWaitHandle? nativeOwner = null;
            var owner = new Thread(() =>
            {
                if (OperatingSystem.IsWindows())
                    nativeOwner = OpenThread(Synchronize, false, GetCurrentThreadId());
                abandoned = CopyFolderLease.TryAcquire(folder);
            }) { IsBackground = true };
            const int exitLimitMs = 10_000;
            var elapsed = Stopwatch.StartNew();
            owner.Start();
            Assert.True(owner.Join(exitLimitMs), "Lease owner did not finish.");
            // CoreCLR can complete Join before Windows abandons the mutex. Wait on the
            // thread itself: a preliminary wait on the mutex would consume abandonment.
            using (nativeOwner)
            {
                if (OperatingSystem.IsWindows())
                {
                    Assert.NotNull(nativeOwner);
                    Assert.False(nativeOwner.IsInvalid);
                    var remaining = (uint)Math.Max(0, exitLimitMs - elapsed.ElapsedMilliseconds);
                    Assert.Equal(WaitObject0, WaitForSingleObject(nativeOwner, remaining));
                }
            }
            Assert.NotNull(abandoned);
            Assert.Null(CopyFolderLease.TryAcquire(folder));
            using (var retry = CopyFolderLease.TryAcquire(folder))
                Assert.NotNull(retry);
            GC.KeepAlive(abandoned);
        }

        private const uint Synchronize = 0x00100000;
        private const uint WaitObject0 = 0;

        [DllImport("kernel32.dll")]
        private static extern uint GetCurrentThreadId();

        [DllImport("kernel32.dll")]
        private static extern SafeWaitHandle OpenThread(uint access, bool inherit, uint threadId);

        [DllImport("kernel32.dll")]
        private static extern uint WaitForSingleObject(SafeWaitHandle handle, uint milliseconds);
    }
}
