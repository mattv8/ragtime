using System;
using System.Collections.Generic;

namespace Ragtime.SolidWorks.Core
{
    /// <summary>Strictly parses a single saved document's name/path dependency pairs.</summary>
    public static class SavedCopyDependencyPairs
    {
        public static IReadOnlyList<string> Parse(object? raw, Action<string>? unsafePath = null)
        {
            if (!(raw is Array array) || array.Rank != 1 || array.Length > 20000 || array.Length % 2 != 0)
                throw new ArgumentException("Invalid dependency pairs.", nameof(raw));

            var result = new List<string>(array.Length / 2);
            var lower = array.GetLowerBound(0);
            for (var i = 0; i < array.Length; i += 2)
            {
                if (!(array.GetValue(lower + i) is string name) || string.IsNullOrWhiteSpace(name)
                    || !(array.GetValue(lower + i + 1) is string path))
                    throw new ArgumentException("Invalid dependency pair.", nameof(raw));
                if (unsafePath != null && path.Length >= 4 &&
                    ((path.StartsWith(@"\\", StringComparison.Ordinal) && path[2] != '\\') ||
                    (((path[0] >= 'A' && path[0] <= 'Z') || (path[0] >= 'a' && path[0] <= 'z')) &&
                    path[1] == ':' && path[2] == '\\')) &&
                    (path.EndsWith(".sldasm", StringComparison.OrdinalIgnoreCase) ||
                    path.EndsWith(".sldprt", StringComparison.OrdinalIgnoreCase)) &&
                    !CopyReferenceGraph.IsPlainPath(path))
                    unsafePath(path);
                CopyReferenceGraph.Create(path, new Dictionary<string, IReadOnlyList<string>>
                {
                    [path] = Array.Empty<string>()
                });
                result.Add(path);
            }
            return result.AsReadOnly();
        }
    }
}
