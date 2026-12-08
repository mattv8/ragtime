using System;
using System.Collections.Generic;
using Ragtime.SolidWorks.Core;
using SolidWorks.Interop.sldworks;
using SolidWorks.Interop.swconst;

namespace Ragtime.SolidWorks.CopySafety
{
    internal static class VerifiedSolidWorksGraph
    {
        private static readonly StringComparer Paths = StringComparer.OrdinalIgnoreCase;
        private const int MaxNodes = 500;
        private const int MaxEdges = 10000;

        internal static CopyReferenceGraph ReadSaved(ISldWorks app, string topPath, Action<string> beforeRead, Action checkDeadline)
        {
            if (app == null || beforeRead == null || checkDeadline == null) throw new ArgumentNullException();
            var rows = new Dictionary<string, IReadOnlyList<string>>(Paths);
            var pending = new Stack<string>();
            pending.Push(topPath);
            var edges = 0;
            while (pending.Count != 0)
            {
                checkDeadline();
                var path = pending.Pop();
                if (rows.ContainsKey(path)) continue;
                if (rows.Count >= MaxNodes) throw new InvalidOperationException("Too many reference nodes.");
                beforeRead(path);
                checkDeadline();
                var raw = app.GetDocumentDependencies2(path, false, false, false);
                IReadOnlyList<string> children;
                if (raw == null)
                {
                    var loaded = app.GetOpenDocumentByName(path) as ModelDoc2;
                    if (!path.EndsWith(".sldprt", StringComparison.OrdinalIgnoreCase) || loaded == null
                        || loaded.Extension == null || loaded.Extension.ListExternalFileReferencesCount() != 0)
                        throw new InvalidOperationException("Unverified empty dependency result.");
                    children = Array.Empty<string>();
                }
                else children = SavedCopyDependencyPairs.Parse(raw);
                edges += children.Count;
                if (edges > MaxEdges) throw new InvalidOperationException("Too many reference edges.");
                rows.Add(path, children);
                foreach (var child in children) if (!rows.ContainsKey(child)) pending.Push(child);
            }
            return CopyReferenceGraph.Create(topPath, rows);
        }

        internal static void RequireSupportedRelease(ISldWorks app)
        {
            if (app == null || !string.Equals(app.RevisionNumber(), "32.5.0", StringComparison.Ordinal))
                throw new InvalidOperationException("Unsupported SolidWorks release.");
        }

        internal static void RequireCold(ISldWorks app)
        {
            if (app == null || app.GetDocumentCount() != 0 || app.GetFirstDocument() != null)
                throw new InvalidOperationException("SolidWorks session is not empty.");
        }

        internal static void RequireLoaded(ISldWorks app, ModelDoc2 top, CopyReferenceGraph expected,
            IReadOnlyDictionary<string, string> identities, bool allowDirtyTop)
        {
            if (app == null || top == null || expected == null || identities == null)
                throw new ArgumentNullException();
            if (identities.Count != expected.DirectReferences.Count || app.GetDocumentCount() != expected.DirectReferences.Count)
                throw new InvalidOperationException("Unexpected document count.");
            var rows = new Dictionary<string, IReadOnlyList<string>>(Paths);
            var first = app.GetFirstDocument();
            var current = first as ModelDoc2;
            if (first != null && current == null) throw new InvalidOperationException("Invalid document enumeration.");
            while (current != null)
            {
                if (rows.Count >= MaxNodes) throw new InvalidOperationException("Too many open documents.");
                var path = current.GetPathName();
                if (string.IsNullOrEmpty(path) || !expected.DirectReferences.ContainsKey(path) || rows.ContainsKey(path)
                    || !identities.TryGetValue(path, out var identity)
                    || !string.Equals(identity, CopyFileIdentity.ReadIdentity(path), StringComparison.Ordinal)
                    || (current.GetSaveFlag() && !(allowDirtyTop && Paths.Equals(path, expected.TopPath)))
                    || current.GetConfigurationCount() != 1 || current.GetDesignTable() != null || current.Extension == null)
                    throw new InvalidOperationException("Unexpected or unsupported open document.");
                var children = new List<string>();
                if (path.EndsWith(".sldasm", StringComparison.OrdinalIgnoreCase))
                {
                    var assembly = current as AssemblyDoc;
                    if (assembly == null) throw new InvalidOperationException("Invalid assembly.");
                    var raw = assembly.GetComponents(true);
                    if (raw == null) throw new InvalidOperationException("Missing component list.");
                    if (raw != null)
                    {
                        if (!(raw is Array components) || components.Rank != 1 || components.Length > MaxEdges)
                            throw new InvalidOperationException("Invalid component list.");
                        foreach (var item in components)
                        {
                            var component = item as Component2;
                            if (component == null || component.IsVirtual || component.IsSpeedPak)
                                throw new InvalidOperationException("Unsupported component.");
                            var state = component.GetSuppression2();
                            if (state != (int)swComponentSuppressionState_e.swComponentFullyResolved
                                && state != (int)swComponentSuppressionState_e.swComponentResolved)
                                throw new InvalidOperationException("Unsupported component state.");
                            var model = component.GetModelDoc2() as ModelDoc2;
                            var child = component.GetPathName();
                            if (model == null || string.IsNullOrEmpty(child) || !Paths.Equals(child, model.GetPathName()))
                                throw new InvalidOperationException("Unresolved component.");
                            children.Add(child);
                        }
                    }
                }
                else if (!(current is PartDoc)) throw new InvalidOperationException("Unsupported document type.");
                if (current.Extension.ListExternalFileReferencesCount() != 0)
                    throw new InvalidOperationException("Unsupported external references.");
                if (current is PartDoc && current.Extension.ToolboxPartType != 0)
                    throw new InvalidOperationException("Toolbox part is unsupported.");
                rows.Add(path, children);
                var next = current.GetNext();
                current = next as ModelDoc2;
                if (next != null && current == null) throw new InvalidOperationException("Invalid document enumeration.");
            }
            if (!Paths.Equals(top.GetPathName(), expected.TopPath) || rows.Count != app.GetDocumentCount()
                || !expected.Matches(CopyReferenceGraph.Create(expected.TopPath, rows)))
                throw new InvalidOperationException("Loaded reference graph differs.");
        }
    }
}
