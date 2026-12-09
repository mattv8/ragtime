using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Ragtime.SolidWorks.Core;
using SolidWorks.Interop.sldworks;
using SolidWorks.Interop.swconst;

namespace Ragtime.SolidWorks.CopySafety
{
    /// <summary>Raised when a saved reference graph has more nodes than a verified copy may hold.</summary>
    internal sealed class ReferenceNodeLimitException : Exception
    {
        public ReferenceNodeLimitException(int count) : base("Too many reference nodes.")
        {
            Count = count;
        }

        public int Count { get; }
    }

    internal static class VerifiedSolidWorksGraph
    {
        private static readonly StringComparer Paths = StringComparer.OrdinalIgnoreCase;
        internal const int MaxNodes = 500;
        private const int MaxEdges = 10000;

        /// <summary>
        /// The one OpenDoc6 warning our own deny-write guards cause. Verified opens tolerate it; every other bit is refused.
        /// </summary>
        internal const int SharingViolationWarning = (int)swFileLoadWarning_e.swFileLoadWarning_SharingViolation;

        internal static SavedReferenceRead ReadSaved(ISldWorks app, string topPath, Action<string> beforeRead, Action checkDeadline,
            Action<string>? unsafePath = null)
        {
            if (app == null || beforeRead == null || checkDeadline == null) throw new ArgumentNullException();
            var rows = new Dictionary<string, IReadOnlyList<string>>(Paths);
            var unproven = new List<string>();
            var pending = new Stack<string>();
            pending.Push(topPath);
            var edges = 0;
            while (pending.Count != 0)
            {
                checkDeadline();
                var path = pending.Pop();
                if (rows.ContainsKey(path)) continue;
                if (rows.Count >= MaxNodes) throw new ReferenceNodeLimitException(rows.Count + 1);
                beforeRead(path);
                checkDeadline();
                var raw = app.GetDocumentDependencies2(path, false, false, false);
                var searchedRaw = app.GetDocumentDependencies2(path, false, true, false);
                checkDeadline();
                IReadOnlyList<string>? saved = raw == null ? null : ParseReferences(path, raw, unsafePath);
                IReadOnlyList<string>? searched = searchedRaw == null ? null : ParseReferences(path, searchedRaw, unsafePath);
                SavedReferenceRead.RequireSameResolution(path, saved, searched);
                IReadOnlyList<string> children;
                if (saved == null)
                {
                    SavedReferenceRead.RequirePartWithoutList(path);
                    unproven.Add(path);
                    children = Array.Empty<string>();
                }
                else children = saved;
                edges += children.Count;
                if (edges > MaxEdges) throw new InvalidOperationException("Too many reference edges.");
                rows.Add(path, children);
                foreach (var child in children) if (!rows.ContainsKey(child)) pending.Push(child);
            }
            return new SavedReferenceRead(CopyReferenceGraph.Create(topPath, rows), unproven);
        }

        internal static SavedReferenceRead RequireSavedGraph(ISldWorks app, CopyReferenceGraph expected, Action<string> beforeRead,
            Action checkDeadline, string mismatchMessage, Action<string>? unsafePath = null)
        {
            if (expected == null || mismatchMessage == null) throw new ArgumentNullException();
            var read = ReadSaved(app, expected.TopPath, beforeRead, checkDeadline, unsafePath);
            if (!expected.Matches(read.Graph)) throw new InvalidOperationException(mismatchMessage);
            return read;
        }

        internal static void RequireSupportedRelease(ISldWorks app)
        {
            if (app == null || !string.Equals(app.RevisionNumber(), "32.5.0", StringComparison.Ordinal))
                throw new InvalidOperationException("Unsupported SolidWorks release.");
        }

        internal static void RequireQualifiedOptions(ISldWorks app)
        {
            if (app == null) throw new ArgumentNullException();
            RequireToggle(app, swUserPreferenceToggle_e.swAutoLoadPartsLightweight, false);
            RequireToggle(app, swUserPreferenceToggle_e.swLargeAsmModeUseLargeDesignReview, false);
            RequireToggle(app, swUserPreferenceToggle_e.swExtRefLoadRefDocsInMemory, true);
            RequireToggle(app, swUserPreferenceToggle_e.swUseFolderSearchRules, true);
            RequireToggle(app, swUserPreferenceToggle_e.swExtRefIncludeSubFolders, false);
            RequireToggle(app, swUserPreferenceToggle_e.swUseFolderAsDefaultSearchLocation, true);
            RequireToggle(app, swUserPreferenceToggle_e.swExtRefExcludeActiveFoldersAndRecentSaveLocations, false);
            RequireInteger(app, swUserPreferenceIntegerValue_e.swLoadExternalReferences, 0);
            RequireInteger(app, swUserPreferenceIntegerValue_e.swResolveLightweight, 0);
            if (!string.IsNullOrEmpty(app.GetSearchFolders((int)swSearchFolderTypes_e.swDocumentType)))
                throw new InvalidOperationException("SolidWorks option GetSearchFolders(swDocumentType) is not empty; verified copies are qualified only with an empty list.");
        }

        private static void RequireToggle(ISldWorks app, swUserPreferenceToggle_e option, bool expected)
        {
            var actual = app.GetUserPreferenceToggle((int)option);
            if (actual != expected)
                throw new InvalidOperationException($"SolidWorks option {option} is {Lower(actual)}; verified copies are qualified only with {Lower(expected)}.");
        }

        private static void RequireInteger(ISldWorks app, swUserPreferenceIntegerValue_e option, int expected)
        {
            var actual = app.GetUserPreferenceIntegerValue((int)option);
            if (actual != expected)
                throw new InvalidOperationException($"SolidWorks option {option} is {actual}; verified copies are qualified only with {expected}.");
        }

        private static string Lower(bool value) => value ? "true" : "false";

        internal static void RequireCold(ISldWorks app)
        {
            if (app == null || app.GetDocumentCount() != 0 || app.GetFirstDocument() != null)
                throw new InvalidOperationException("SolidWorks session is not empty.");
        }

        internal static IReadOnlyCollection<string> RequireLoaded(ISldWorks app, ModelDoc2 top, CopyReferenceGraph expected,
            IReadOnlyDictionary<string, string> identities, bool allowDirtyTop, Func<string, string>? readIdentity = null)
        {
            if (app == null || top == null || expected == null || identities == null)
                throw new ArgumentNullException();
            var copied = expected.DirectReferences.Count;
            if (identities.Count != copied)
                throw new InvalidOperationException("The copy identities differ from the planned files.");
            var rows = new Dictionary<string, IReadOnlyList<string>>(Paths);
            var first = app.GetFirstDocument();
            var current = first as ModelDoc2;
            if (first != null && current == null) throw new InvalidOperationException("Invalid document enumeration.");
            while (current != null)
            {
                if (rows.Count >= MaxNodes) throw new InvalidOperationException("Too many open documents.");
                var path = current.GetPathName();
                if (string.IsNullOrEmpty(path)) throw new InvalidOperationException("An unsaved or unnamed document is loaded.");
                if (!expected.DirectReferences.ContainsKey(path)) throw Refusal(path, "the document is not in the copy.");
                if (rows.ContainsKey(path)) throw Refusal(path, "the document was opened twice.");
                if (!identities.TryGetValue(path, out var identity)) throw Refusal(path, "it has no copy identity.");
                if (!string.Equals(identity, readIdentity != null ? readIdentity(path) : CopyFileIdentity.ReadIdentity(path), StringComparison.Ordinal))
                    throw Refusal(path, "the file changed after copying.");
                if (current.GetConfigurationCount() != 1) throw Refusal(path, "the document has more than one configuration.");
                if (current.Extension == null) throw Refusal(path, "the document could not be read.");
                if (current.Extension.HasDesignTable()) throw Refusal(path, "the document has a design table.");
                if (!Paths.Equals(path, expected.TopPath) && !current.IsOpenedReadOnly())
                    throw Refusal(path, "the document is not read-only while the copy is guarded.");
                var children = new List<string>();
                if (path.EndsWith(".sldasm", StringComparison.OrdinalIgnoreCase))
                {
                    var assembly = current as AssemblyDoc;
                    if (assembly == null) throw Refusal(path, "the assembly could not be read.");
                    var raw = assembly.GetComponents(true);
                    if (raw == null) throw Refusal(path, "the component list could not be read.");
                    if (!(raw is Array components) || components.Rank != 1 || components.Length > MaxEdges)
                        throw Refusal(path, "the component list is invalid.");
                    foreach (var item in components)
                    {
                        var component = item as Component2;
                        if (component == null) throw Refusal(path, "the component list is invalid.");
                        if (component.IsVirtual || component.IsSpeedPak)
                            throw ComponentRefusal(path, component, "is a virtual or SpeedPak component, which is unsupported.");
                        var state = component.GetSuppression2();
                        if (state != (int)swComponentSuppressionState_e.swComponentFullyResolved
                            && state != (int)swComponentSuppressionState_e.swComponentResolved)
                            throw ComponentRefusal(path, component, "is suppressed, lightweight or missing.");
                        var model = component.GetModelDoc2() as ModelDoc2;
                        var child = component.GetPathName();
                        if (model == null || string.IsNullOrEmpty(child) || !Paths.Equals(child, model.GetPathName()))
                            throw ComponentRefusal(path, component, "did not load from the copy.");
                        children.Add(child);
                    }
                }
                else if (!(current is PartDoc)) throw Refusal(path, "the document type is unsupported.");
                if (current.GetSaveFlag() && !(allowDirtyTop && Paths.Equals(path, expected.TopPath)))
                    throw Refusal(path, "the document has unsaved changes.");
                if (current.Extension.ListExternalFileReferencesCount() != 0)
                    throw Refusal(path, "it has external references.");
                if (current is PartDoc && current.Extension.ToolboxPartType != 0)
                    throw Refusal(path, "a Toolbox part is unsupported.");
                rows.Add(path, children);
                var next = current.GetNext();
                current = next as ModelDoc2;
                if (next != null && current == null) throw new InvalidOperationException("Invalid document enumeration.");
            }
            var loaded = app.GetDocumentCount();
            if (loaded != copied)
            {
                var notLoaded = expected.DirectReferences.Keys.Where(planned => !rows.ContainsKey(planned))
                    .Select(planned => Path.GetFileName(planned)).ToList();
                throw new InvalidOperationException(VerifiedLoadRefusals.DocumentCount(loaded, copied, notLoaded));
            }
            if (!Paths.Equals(top.GetPathName(), expected.TopPath))
                throw new InvalidOperationException("The loaded top document is not the copied top.");
            if (rows.Count != loaded)
                throw new InvalidOperationException("The loaded documents differ from the copy's document count.");
            if (!expected.Matches(CopyReferenceGraph.Create(expected.TopPath, rows)))
                throw new InvalidOperationException("The loaded references differ from the copied files.");
            return rows.Keys.Where(path => path.EndsWith(".sldprt", StringComparison.OrdinalIgnoreCase)).ToList();
        }

        private static IReadOnlyList<string> ParseReferences(string path, object raw, Action<string>? unsafePath)
        {
            try
            {
                return SavedCopyDependencyPairs.Parse(raw, unsafePath);
            }
            catch (HostErrorException) { throw; }
            catch (Exception error)
            {
                throw new InvalidOperationException(Path.GetFileName(path) + ": SolidWorks returned an invalid reference list.", error);
            }
        }

        private static InvalidOperationException Refusal(string path, string reason) =>
            new InvalidOperationException(Path.GetFileName(path) + ": " + reason);

        private static InvalidOperationException ComponentRefusal(string parent, Component2 component, string reason)
        {
            var child = component.GetPathName();
            var name = string.IsNullOrEmpty(child) ? "(no path)" : Path.GetFileName(child);
            return Refusal(parent, "component " + name + " " + reason);
        }
    }
}
