using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.CompilerServices;

[assembly: InternalsVisibleTo("Ragtime.SolidWorks.Core.Tests")]

namespace Ragtime.SolidWorks.Core
{
    /// <summary>Deletes a fully verified copy tree through the verified entry handles.</summary>
    public static class CopyTreeCleanup
    {
        private const int MaxEntries = 10000;
        private const int MaxDepth = 64;

        /// <summary>
        /// Deletes a copy tree after verifying every entry. The caller must hold its copy-folder lease throughout this call.
        /// Read-only, aliased, unsupported or inaccessible entries refuse the operation before any deletion.
        /// </summary>
        public static void Delete(string folder, string? expectedRootIdentity = null)
        {
            if (string.IsNullOrEmpty(folder) || !CopyRetention.IsGeneratedFolder(folder))
                throw new IOException("The copy folder must have a generated name.");
            var parent = Path.GetDirectoryName(folder);
            if (string.IsNullOrEmpty(parent)) throw new IOException("The copy folder has no parent.");
            using (CopyFileIdentity.PinDirectoryChain(parent))
                DeleteTree(folder, (path, directory) => new RetentionEntry(CopyFileIdentity.OpenRetentionEntry(path, directory)),
                    Directory.EnumerateFileSystemEntries, IsDirectory, expectedRootIdentity);
        }

        internal interface IEntry : IDisposable
        {
            string Identity { get; }
            bool IsReadOnly { get; }
            void Delete();
        }

        private sealed class RetentionEntry : IEntry
        {
            private readonly CopyFileIdentity.RetentionEntry _entry;
            public RetentionEntry(CopyFileIdentity.RetentionEntry entry) => _entry = entry;
            public string Identity => _entry.Identity;
            public bool IsReadOnly => _entry.IsReadOnly;
            public void Delete() => _entry.Delete();
            public void Dispose() => _entry.Dispose();
        }

        internal static void DeleteTree(string folder, Func<string, bool, IEntry> open,
            Func<string, IEnumerable<string>> children, Func<string, bool> isDirectory, string? expectedRootIdentity = null)
        {
            var opened = new List<IEntry>();
            var postorder = new List<IEntry>();
            var closed = new HashSet<IEntry>();
            var identities = new HashSet<string>(StringComparer.Ordinal);
            try
            {
                Collect(folder, true, 0, OpenEntry, children, isDirectory, opened, postorder, identities);
                foreach (var entry in postorder)
                {
                    entry.Delete();
                    entry.Dispose();
                    closed.Add(entry);
                }
            }
            finally
            {
                for (var i = opened.Count - 1; i >= 0; i--)
                    if (!closed.Contains(opened[i])) opened[i].Dispose();
            }

            IEntry OpenEntry(string path, bool directory)
            {
                var entry = open(path, directory);
                if (expectedRootIdentity == null || opened.Count != 0
                    || string.Equals(expectedRootIdentity, entry.Identity, StringComparison.Ordinal))
                    return entry;

                entry.Dispose();
                throw new IOException("The copy folder is no longer the folder created by this request.");
            }
        }

        private static void Collect(string path, bool directory, int depth, Func<string, bool, IEntry> open,
            Func<string, IEnumerable<string>> children, Func<string, bool> isDirectory,
            List<IEntry> opened, List<IEntry> postorder, HashSet<string> identities)
        {
            if (depth > MaxDepth || opened.Count >= MaxEntries) throw new IOException("The copy tree exceeds cleanup limits.");
            var entry = open(path, directory);
            opened.Add(entry);
            if (entry.IsReadOnly || !identities.Add(entry.Identity))
                throw new IOException("The copy tree contains a read-only or aliased entry.");
            if (directory)
                foreach (var child in children(path))
                    Collect(child, isDirectory(child), depth + 1, open, children, isDirectory, opened, postorder, identities);
            postorder.Add(entry);
        }

        private static bool IsDirectory(string path)
        {
            var attributes = File.GetAttributes(path);
            if ((attributes & FileAttributes.ReparsePoint) != 0) throw new IOException("The copy tree contains a reparse point.");
            return (attributes & FileAttributes.Directory) != 0;
        }
    }
}
