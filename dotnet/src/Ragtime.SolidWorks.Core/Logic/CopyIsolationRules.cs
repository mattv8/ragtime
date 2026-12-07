using System;
using System.Collections.Generic;

namespace Ragtime.SolidWorks.Core
{
    /// <summary>Pure lexical and mapping checks; callers must independently establish closure and reject filesystem aliases.</summary>
    public static class CopyIsolationRules
    {
        /// <summary>
        /// Checks a complete observed source-to-target map against the planned map, both including the top file.
        /// Readers must establish exact closure independently and the callback must verify each target is local,
        /// regular and has non-alias identity, including its ancestors. This does not query SolidWorks or prove closure.
        /// </summary>
        public static bool ReferencesMatch(string folder, IReadOnlyList<CopiedFile> planned, IReadOnlyList<CopiedFile> observed,
            bool complete, Func<string, bool> isVerifiedLocalTarget)
        {
            if (!complete || observed == null || isVerifiedLocalTarget == null
                || !TryBuildPlan(folder, planned, out var mappings) || observed.Count != mappings.Count)
            {
                return false;
            }

            try
            {
                var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
                foreach (var file in observed)
                {
                    if (file == null || !PlainPath(file.Source) || !PlainPath(file.Path)
                        || !seen.Add(file.Source) || !mappings.TryGetValue(file.Source, out var expected)
                        || !string.Equals(expected, file.Path, StringComparison.OrdinalIgnoreCase) || !isVerifiedLocalTarget(file.Path))
                    {
                        return false;
                    }
                }

                return true;
            }
            catch (Exception)
            {
                return false;
            }
        }

        /// <summary>
        /// Pure pre-save lexical map check, including the top file. Readers must separately verify local drive and
        /// non-alias filesystem identity for source and target chains before any original or target is touched.
        /// </summary>
        public static bool IsValidPlan(string folder, IReadOnlyList<CopiedFile> planned) =>
            TryBuildPlan(folder, planned, out _);

        private static bool TryBuildPlan(string folder, IReadOnlyList<CopiedFile> planned, out Dictionary<string, string> mappings)
        {
            mappings = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            if (!PlainPath(folder) || planned == null || planned.Count == 0 || planned.Count > 500) return false;
            var prefix = folder + "\\";
            var targets = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            foreach (var file in planned)
            {
                if (file == null || !PlainPath(file.Source) || !PlainPath(file.Path)
                    || file.Source.StartsWith(prefix, StringComparison.OrdinalIgnoreCase)
                    || string.Equals(file.Source, folder, StringComparison.OrdinalIgnoreCase)
                    || !file.Path.StartsWith(prefix, StringComparison.OrdinalIgnoreCase)
                    || mappings.ContainsKey(file.Source) || !targets.Add(file.Path))
                {
                    return false;
                }
                mappings.Add(file.Source, file.Path);
            }

            foreach (var target in targets)
            {
                var separator = target.LastIndexOf('\\');
                while (separator > prefix.Length)
                {
                    if (targets.Contains(target.Substring(0, separator))) return false;
                    separator = target.LastIndexOf('\\', separator - 1);
                }
            }

            return true;
        }

        private static bool PlainPath(string? path)
        {
            if (string.IsNullOrEmpty(path) || path!.Length > 259 || path.Length < 4
                || !((path[0] >= 'A' && path[0] <= 'Z') || (path[0] >= 'a' && path[0] <= 'z'))
                || path[1] != ':' || path[2] != '\\')
            {
                return false;
            }

            foreach (var segment in path.Substring(3).Split('\\'))
            {
                if (segment.Length == 0 || segment.Length > 255 || segment.EndsWith(".", StringComparison.Ordinal)
                    || segment.EndsWith(" ", StringComparison.Ordinal) || segment.IndexOfAny(new[] { '/', ':', '*', '?', '"', '<', '>', '|', '~' }) >= 0)
                    return false;
                foreach (var c in segment) if (char.IsControl(c)) return false;
                var stem = segment.Split('.')[0];
                if (stem.EndsWith(" ", StringComparison.Ordinal)) return false;
                if (string.Equals(stem, "CON", StringComparison.OrdinalIgnoreCase)
                    || string.Equals(stem, "PRN", StringComparison.OrdinalIgnoreCase)
                    || string.Equals(stem, "AUX", StringComparison.OrdinalIgnoreCase)
                    || string.Equals(stem, "NUL", StringComparison.OrdinalIgnoreCase)
                    || (stem.Length == 4 && (stem.StartsWith("COM", StringComparison.OrdinalIgnoreCase)
                        || stem.StartsWith("LPT", StringComparison.OrdinalIgnoreCase))
                        && ((stem[3] >= '1' && stem[3] <= '9') || stem[3] == '¹' || stem[3] == '²' || stem[3] == '³')))
                    return false;
            }

            return true;
        }
    }
}
