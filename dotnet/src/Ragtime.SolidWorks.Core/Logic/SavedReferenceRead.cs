using System;
using System.Collections.Generic;
using System.Linq;

namespace Ragtime.SolidWorks.Core
{
    /// <summary>A saved reference graph plus the parts whose saved list SolidWorks did not return.</summary>
    public sealed class SavedReferenceRead
    {
        private static readonly StringComparer Paths = StringComparer.OrdinalIgnoreCase;
        private readonly HashSet<string> _unproven;

        public SavedReferenceRead(CopyReferenceGraph graph, IEnumerable<string> unprovenParts)
        {
            if (graph == null || unprovenParts == null) throw new ArgumentNullException();
            var list = new List<string>();
            var set = new HashSet<string>(Paths);
            foreach (var path in unprovenParts)
            {
                if (!graph.DirectReferences.TryGetValue(path, out var children) || children.Count != 0 || !IsPart(path) || !set.Add(path))
                    throw new ArgumentException("Unproven parts must be distinct leaf parts of the graph.");
                list.Add(path);
            }
            Graph = graph;
            UnprovenParts = list.AsReadOnly();
            _unproven = set;
        }

        public CopyReferenceGraph Graph { get; }
        public IReadOnlyCollection<string> UnprovenParts { get; }

        public static void RequirePartWithoutList(string path)
        {
            if (path == null) throw new ArgumentNullException(nameof(path));
            if (!IsPart(path))
                throw new InvalidOperationException(FileName(path) + ": SolidWorks returned no saved references, and only a part may have none.");
        }

        public static void RequireSameResolution(string path, IReadOnlyList<string>? saved, IReadOnlyList<string>? searched)
        {
            if (path == null) throw new ArgumentNullException(nameof(path));
            var parent = FileName(path);
            if (saved == null && searched == null) return;
            if (saved == null)
                throw new InvalidOperationException(parent + ": SolidWorks returned saved references only with search on; fix the reference in SolidWorks before copying.");
            if (searched == null)
                throw new InvalidOperationException(parent + ": SolidWorks returned saved references only with search off; fix the reference in SolidWorks before copying.");
            var savedSet = new HashSet<string>(saved, Paths);
            var searchedSet = new HashSet<string>(searched, Paths);
            foreach (var child in saved)
            {
                if (searchedSet.Contains(child)) continue;
                var other = searched.FirstOrDefault(candidate => Paths.Equals(FileName(candidate), FileName(child)))
                    ?? "no file of that name";
                throw new InvalidOperationException(parent + ": the saved reference to " + child + " is not the file SolidWorks would load ("
                    + other + "); fix the reference in SolidWorks before copying.");
            }
            foreach (var child in searched)
            {
                if (!savedSet.Contains(child))
                    throw new InvalidOperationException(parent + ": SolidWorks would load " + child
                        + ", which no saved reference names; fix the reference in SolidWorks before copying.");
            }
        }

        public void RequireUnprovenWithin(IEnumerable<string> eligibleParts)
        {
            if (eligibleParts == null) throw new ArgumentNullException(nameof(eligibleParts));
            var eligible = new HashSet<string>(eligibleParts, Paths);
            foreach (var path in UnprovenParts)
                if (!eligible.Contains(path))
                    throw new InvalidOperationException(FileName(path) + ": the part has no saved references and is not a leaf part of the receipt.");
        }

        public void RequireProven(IEnumerable<string> provenParts)
        {
            if (provenParts == null) throw new ArgumentNullException(nameof(provenParts));
            var proven = new HashSet<string>(provenParts, Paths);
            foreach (var path in UnprovenParts)
                if (!proven.Contains(path))
                    throw new InvalidOperationException(FileName(path) + ": the part was not proven by a clean load of the copy.");
        }

        public bool HasSameUnproven(IEnumerable<string> expected)
        {
            if (expected == null) throw new ArgumentNullException(nameof(expected));
            return new HashSet<string>(expected, Paths).SetEquals(_unproven);
        }

        public static IReadOnlyCollection<string> LeafParts(CopyReferenceGraph graph)
        {
            if (graph == null) throw new ArgumentNullException(nameof(graph));
            return graph.DirectReferences
                .Where(row => row.Value.Count == 0 && IsPart(row.Key))
                .Select(row => row.Key)
                .ToList()
                .AsReadOnly();
        }

        private static bool IsPart(string path) => path.EndsWith(".sldprt", StringComparison.OrdinalIgnoreCase);

        private static string FileName(string path) => path.Substring(path.LastIndexOf('\\') + 1);
    }
}
