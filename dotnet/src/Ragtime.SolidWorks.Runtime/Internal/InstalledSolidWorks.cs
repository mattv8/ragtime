using System;
using System.Collections.Generic;
using System.Linq;
using Ragtime.SolidWorks.Core;

namespace Ragtime.SolidWorks.Runtime
{
    /// <summary>One installed SolidWorks release.</summary>
    internal sealed class InstalledSolidWorks(int year, string exePath)
    {
        public int Year { get; } = year;
        public string ExePath { get; } = exePath;

        internal static bool IsDesktopExecutable(string path) =>
            CopyReferenceGraph.IsPlainPath(path) && path.IndexOf('%') < 0 &&
            path.EndsWith(@"\SLDWORKS.exe", StringComparison.OrdinalIgnoreCase);

        /// <summary>COM servers may register an 8.3 path. Only an otherwise plain local path is expanded, then checked again.</summary>
        internal static string? LongExecutablePath(string path, Func<string, string?> expand)
        {
            if (!IsDesktopExecutable(path.Replace('~', '_'))) return null;
            var expanded = expand(path);
            return expanded != null && IsDesktopExecutable(expanded) ? expanded : null;
        }

        internal static InstalledSolidWorks SelectDesktop(IEnumerable<InstalledSolidWorks> installs, string? processPath)
        {
            var candidates = installs.Where(i => IsDesktopExecutable(i.ExePath) && SolidWorksVersions.IsSupportedYear(i.Year));
            if (processPath == null)
                return candidates.OrderByDescending(i => i.Year).FirstOrDefault() ?? throw new InteropLoadException("not_registered");
            var matches = candidates.Where(i => string.Equals(i.ExePath, processPath, StringComparison.OrdinalIgnoreCase)).ToArray();
            if (matches.Length == 1) return matches[0];
            // Two releases registered with one executable leave its real version unknown.
            throw new InteropLoadException(matches.Length == 0 ? "process_mismatch" : "registration_unusable");
        }
    }
}
