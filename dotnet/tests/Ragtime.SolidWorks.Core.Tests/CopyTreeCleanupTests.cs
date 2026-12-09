using System;
using System.Collections.Generic;
using System.IO;
using Xunit;

namespace Ragtime.SolidWorks.Core.Tests
{
    public class CopyTreeCleanupTests
    {
        private sealed class Entry : CopyTreeCleanup.IEntry
        {
            private readonly string _path;
            private readonly List<string> _events;
            public Entry(string path, List<string> events, bool readOnly = false)
            {
                _path = path;
                _events = events;
                IsReadOnly = readOnly;
            }
            public bool IsReadOnly { get; }
            public string Identity => _path;
            public void Delete() => _events.Add("delete:" + _path);
            public void Dispose() => _events.Add("close:" + _path);
        }

        [Fact]
        public void AChangedFolderIdentityRefusesBeforeEnumeratingOrDeleting()
        {
            var events = new List<string>();
            Assert.Throws<IOException>(() => CopyTreeCleanup.DeleteTree("root",
                (path, directory) => new Entry(path, events),
                path => throw new InvalidOperationException("A different folder must not be enumerated."),
                path => false, expectedRootIdentity: "different"));
            Assert.Equal(new[] { "close:root" }, events);
        }

        [Fact]
        public void ValidatesEntireTreeBeforeDeletingInPostorder()
        {
            var events = new List<string>();
            var children = new Dictionary<string, string[]>
            {
                ["root"] = new[] { "root/a", "root/sub" },
                ["root/sub"] = new[] { "root/sub/b" },
            };
            CopyTreeCleanup.DeleteTree("root", (path, directory) =>
            {
                events.Add("open:" + path);
                return new Entry(path, events);
            }, path => children[path], path => children.ContainsKey(path));
            Assert.Equal(new[] { "open:root", "open:root/a", "open:root/sub", "open:root/sub/b",
                "delete:root/a", "close:root/a", "delete:root/sub/b", "close:root/sub/b",
                "delete:root/sub", "close:root/sub", "delete:root", "close:root" }, events);
        }

        [Fact]
        public void ReadOnlyDescendantRefusesBeforeAnyDeletionAndClosesHandles()
        {
            var events = new List<string>();
            Assert.Throws<IOException>(() => CopyTreeCleanup.DeleteTree("root",
                (path, directory) => new Entry(path, events, path == "root/b"),
                path => new[] { "root/a", "root/b" }, path => false));
            Assert.DoesNotContain(events, e => e.StartsWith("delete:", StringComparison.Ordinal));
            Assert.Contains("close:root/a", events);
            Assert.Contains("close:root/b", events);
            Assert.Contains("close:root", events);
        }

        [Fact]
        public void FailureOpeningDescendantRefusesBeforeAnyDeletion()
        {
            var events = new List<string>();
            Assert.Throws<IOException>(() => CopyTreeCleanup.DeleteTree("root",
                (path, directory) => path == "root/b" ? throw new IOException() : new Entry(path, events),
                path => new[] { "root/a", "root/b" }, path => false));
            Assert.DoesNotContain(events, e => e.StartsWith("delete:", StringComparison.Ordinal));
            Assert.Contains("close:root/a", events);
            Assert.Contains("close:root", events);
        }
    }
}
