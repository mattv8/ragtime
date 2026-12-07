using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.Linq;

namespace Ragtime.SolidWorks.Core
{
    /// <summary>A complete, bounded file-reference DAG.</summary>
    public sealed class CopyReferenceGraph
    {
        private const int MaxNodes = 500;
        private const int MaxEdges = 10000;
        private static readonly StringComparer Paths = StringComparer.OrdinalIgnoreCase;

        private CopyReferenceGraph(string top, Dictionary<string, IReadOnlyList<string>> references)
        {
            TopPath = top;
            DirectReferences = new ReadOnlyDictionary<string, IReadOnlyList<string>>(references);
        }

        public string TopPath { get; }
        public IReadOnlyDictionary<string, IReadOnlyList<string>> DirectReferences { get; }

        public static CopyReferenceGraph Create(string topPath, IReadOnlyDictionary<string, IReadOnlyList<string>> directReferences)
        {
            if (!IsModelPath(topPath) || directReferences == null || directReferences.Count == 0 || directReferences.Count > MaxNodes)
                throw new ArgumentException("Invalid reference graph.");
            var rows = new Dictionary<string, IReadOnlyList<string>>(Paths);
            var titles = new HashSet<string>(Paths);
            var edges = 0;
            foreach (var row in directReferences)
            {
                if (!IsModelPath(row.Key) || row.Value == null || rows.ContainsKey(row.Key))
                    throw new ArgumentException("Invalid graph node.");
                var nameStart = row.Key.LastIndexOf('\\') + 1;
                var title = row.Key.Substring(nameStart, row.Key.LastIndexOf('.') - nameStart);
                if (!titles.Add(title)) throw new ArgumentException("Duplicate model title.");
                var children = new HashSet<string>(Paths);
                foreach (var child in row.Value)
                {
                    if (++edges > MaxEdges || !IsModelPath(child)) throw new ArgumentException("Invalid graph edge.");
                    children.Add(child);
                }
                rows.Add(row.Key, Array.AsReadOnly(children.ToArray()));
            }
            if (!rows.ContainsKey(topPath)) throw new ArgumentException("Missing top node.");
            foreach (var children in rows.Values)
                foreach (var child in children)
                    if (!rows.ContainsKey(child)) throw new ArgumentException("Missing referenced node.");

            var visiting = new HashSet<string>(Paths);
            var visited = new HashSet<string>(Paths);
            void Visit(string node)
            {
                if (visiting.Contains(node)) throw new ArgumentException("Reference cycle.");
                if (!visited.Add(node)) return;
                visiting.Add(node);
                foreach (var child in rows[node]) Visit(child);
                visiting.Remove(node);
            }
            Visit(topPath);
            if (visited.Count != rows.Count) throw new ArgumentException("Disconnected graph.");
            return new CopyReferenceGraph(topPath, rows);
        }

        public bool Matches(CopyReferenceGraph actual)
        {
            if (actual == null || !Paths.Equals(TopPath, actual.TopPath) || DirectReferences.Count != actual.DirectReferences.Count)
                return false;
            foreach (var row in DirectReferences)
            {
                if (!actual.DirectReferences.TryGetValue(row.Key, out var children)
                    || !new HashSet<string>(row.Value, Paths).SetEquals(children)) return false;
            }
            return true;
        }

        internal static bool IsPlainPath(string path)
        {
            if (string.IsNullOrEmpty(path) || path.Length < 4 || path.Length > 259
                || !((path[0] >= 'A' && path[0] <= 'Z') || (path[0] >= 'a' && path[0] <= 'z'))
                || path[1] != ':' || path[2] != '\\') return false;
            foreach (var segment in path.Substring(3).Split('\\'))
            {
                if (segment.Length == 0 || segment.Length > 255 || segment[0] == ' ' || segment.EndsWith(".", StringComparison.Ordinal)
                    || segment.EndsWith(" ", StringComparison.Ordinal) || segment.IndexOfAny(new[] { '/', ':', '*', '?', '"', '<', '>', '|', '~' }) >= 0)
                    return false;
                for (var i = 0; i < segment.Length; i++)
                {
                    var c = segment[i];
                    if (char.IsControl(c) || char.IsLowSurrogate(c)) return false;
                    if (char.IsHighSurrogate(c) && (++i >= segment.Length || !char.IsLowSurrogate(segment[i]))) return false;
                }
                var stem = segment.Split('.')[0];
                if (stem.EndsWith(" ", StringComparison.Ordinal)
                    || Paths.Equals(stem, "CON") || Paths.Equals(stem, "PRN") || Paths.Equals(stem, "AUX") || Paths.Equals(stem, "NUL")
                    || Paths.Equals(stem, "CONIN$") || Paths.Equals(stem, "CONOUT$")
                    || (stem.Length == 4 && (stem.StartsWith("COM", StringComparison.OrdinalIgnoreCase)
                        || stem.StartsWith("LPT", StringComparison.OrdinalIgnoreCase))
                        && ((stem[3] >= '0' && stem[3] <= '9') || stem[3] == '¹' || stem[3] == '²' || stem[3] == '³'))) return false;
            }
            return true;
        }

        private static bool IsModelPath(string path) => IsPlainPath(path)
            && (path.EndsWith(".sldasm", StringComparison.OrdinalIgnoreCase) || path.EndsWith(".sldprt", StringComparison.OrdinalIgnoreCase));
    }
}
