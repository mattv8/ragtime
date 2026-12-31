using System;
using System.IO;
using System.Text;
using Ragtime.SolidWorks.Core;
using Xunit;

namespace Ragtime.SolidWorks.Core.Tests
{
    [Collection("WindowsDirectoryPins")]
    public class PendingFileTests : IDisposable
    {
        private readonly string _folder = Path.Combine(Path.GetTempPath(), "ragtime-pending-" + Guid.NewGuid().ToString("N"));

        public PendingFileTests() => Directory.CreateDirectory(_folder);

        public void Dispose()
        {
            if (Directory.Exists(_folder))
            {
                Directory.Delete(_folder, recursive: true);
            }
        }

        private string Target(string name) => Path.Combine(_folder, name);

        /// <summary>A blocked open fails with a sharing violation (IOException) or access denied (UnauthorizedAccessException).</summary>
        private static void AssertBlocked(Action open)
        {
            var error = Assert.ThrowsAny<Exception>(open);
            Assert.True(error is IOException || error is UnauthorizedAccessException, error.GetType().Name);
        }

        [WindowsFact]
        public void CommittedFileSurvivesDisposeWithItsContent()
        {
            var path = Target("receipt.json");
            using (CopyFileIdentity.PinDirectoryChain(_folder))
            {
                using (var pending = CopyFileIdentity.PendingFile.CreateNew(path))
                {
                    var bytes = Encoding.UTF8.GetBytes("{\"version\":1}");
                    pending.Stream.Write(bytes, 0, bytes.Length);
                    pending.Stream.Flush(true);
                    pending.Commit();
                }

                using (var guard = CopyFileIdentity.OpenRead(path))
                using (var reader = new StreamReader(guard.Stream))
                {
                    Assert.Equal("{\"version\":1}", reader.ReadToEnd());
                }
            }
        }

        [WindowsFact]
        public void UncommittedFileIsGoneAfterDispose()
        {
            var path = Target("receipt.json");
            using (CopyFileIdentity.PinDirectoryChain(_folder))
            {
                using (var pending = CopyFileIdentity.PendingFile.CreateNew(path))
                {
                    pending.Stream.WriteByte(1);
                    pending.Stream.Flush(true);
                }

                Assert.False(File.Exists(path));
            }
        }

        [WindowsFact]
        public void SecondOpenerIsRefusedWhilePending()
        {
            var path = Target("receipt.json");
            using (CopyFileIdentity.PinDirectoryChain(_folder))
            using (var pending = CopyFileIdentity.PendingFile.CreateNew(path))
            {
                AssertBlocked(() => File.ReadAllBytes(path));
                AssertBlocked(() => File.Delete(path));
            }
        }

        [WindowsFact]
        public void CreateNewRefusesAnExistingName()
        {
            var path = Target("receipt.json");
            File.WriteAllText(path, "existing");
            using (CopyFileIdentity.PinDirectoryChain(_folder))
            {
                Assert.ThrowsAny<IOException>(() => CopyFileIdentity.PendingFile.CreateNew(path));
            }

            Assert.Equal("existing", File.ReadAllText(path));
        }

        [WindowsFact]
        public void CommitTwiceIsRefused()
        {
            var path = Target("receipt.json");
            using (CopyFileIdentity.PinDirectoryChain(_folder))
            {
                using (var pending = CopyFileIdentity.PendingFile.CreateNew(path))
                {
                    pending.Commit();
                    Assert.Throws<InvalidOperationException>(() => pending.Commit());
                }

                Assert.True(File.Exists(path));
            }
        }
    }
}
