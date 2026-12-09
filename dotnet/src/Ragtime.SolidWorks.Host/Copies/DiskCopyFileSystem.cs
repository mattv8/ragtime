using System;
using System.Collections.Generic;
using System.IO;
using Ragtime.SolidWorks.Core;

namespace Ragtime.SolidWorks.Host
{
    /// <summary>
    /// Enumerates candidate folders and delegates whole-tree cleanup to verified handle-based operations.
    /// Junctions and links are never followed or deleted.
    /// </summary>
    internal sealed class DiskCopyFileSystem : ICopyFileSystem, ICopyFolderRemoval
    {
        /// <summary>Direct child folders of the root that are not links. A missing root has none.</summary>
        public IReadOnlyList<CopyFolder> ListFolders(string root)
        {
            var folders = new List<CopyFolder>();
            if (!Directory.Exists(root))
            {
                return folders;
            }

            RequirePlainFolder(root);
            foreach (var folder in Directory.GetDirectories(root))
            {
                if (!IsLink(folder))
                {
                    folders.Add(new CopyFolder(folder, Directory.GetCreationTimeUtc(folder)));
                }
            }

            return folders;
        }

        /// <summary>Disk cleanup is always whole-candidate and handle based.</summary>
        public void RemoveCopyFolder(string folder) => CopyTreeCleanup.Delete(folder);

        public IReadOnlyList<string> ListFiles(string folder) => throw new NotSupportedException();
        public void DeleteFile(string path) => throw new NotSupportedException();
        public void DeleteFolder(string folder) => throw new NotSupportedException();

        private static void RequirePlainFolder(string folder)
        {
            if (IsLink(folder))
            {
                throw new IOException("A junction or link is not followed by copy retention.");
            }
        }

        private static bool IsLink(string path) => (File.GetAttributes(path) & FileAttributes.ReparsePoint) != 0;
    }
}
