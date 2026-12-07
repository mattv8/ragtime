using System;
using System.Threading;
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
            var folder = Folder + "1";
            CopyFolderLease? abandoned = null;
            var owner = new Thread(() => abandoned = CopyFolderLease.TryAcquire(folder));
            owner.Start();
            owner.Join();
            Assert.NotNull(abandoned);
            Assert.Null(CopyFolderLease.TryAcquire(folder));
            using (var retry = CopyFolderLease.TryAcquire(folder))
                Assert.NotNull(retry);
            GC.KeepAlive(abandoned);
        }
    }
}
