using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Newtonsoft.Json.Linq;
using Ragtime.SolidWorks.CopySafety;
using Ragtime.SolidWorks.Core;
using SW = global::SolidWorks.Interop.sldworks;

namespace Ragtime.SolidWorks.Readers
{
    internal sealed partial class SolidWorksSession
    {
        private DocumentCopyOutcome CopyVerified(DocumentCopyRequest request)
        {
            if (string.IsNullOrEmpty(request.Document.Path))
                throw HostError.InvalidArguments("document", "A saved full path is required for a verified copy.");
            var source = request.Document.Path!;
            if (_options.Attached)
                throw HostError.Coded(ErrorCodes.SolidworksError, "Verified copying requires a cold agent-owned instance.");
            VerifiedSolidWorksGraph.RequireSupportedRelease(_application);
            VerifiedSolidWorksGraph.RequireCold(_application);
            Action check = () => CheckCopyDeadline(request);
            var sources = new Dictionary<string, CopyFileIdentity>(StringComparer.OrdinalIgnoreCase);
            try
            {
                Action<string> guardSource = path =>
                {
                    if (!sources.ContainsKey(path))
                        sources.Add(path, CopyFileIdentity.OpenRead(path));
                };
                var graph = VerifiedSolidWorksGraph.ReadSaved(_application, source, guardSource, check);
                var repeated = VerifiedSolidWorksGraph.ReadSaved(_application, source, guardSource, check);
                if (!graph.Matches(repeated)) throw new InvalidOperationException("Source reference graph changed.");
                if (sources.Count > request.MaxFiles)
                    throw HostError.Coded(ErrorCodes.ResultTooLarge, "The copy exceeds the file count limit.",
                        new JObject { ["reason"] = "file_count", ["limit"] = request.MaxFiles, ["count"] = sources.Count });
                var plan = new List<CopiedFile> { new CopiedFile(source, Path.Combine(request.FolderPath, Path.GetFileName(source))) };
                plan.AddRange(graph.DirectReferences.Keys.Where(path => !string.Equals(path, source, StringComparison.OrdinalIgnoreCase))
                    .Select(path => new CopiedFile(path, Path.Combine(request.FolderPath, Path.GetFileName(path)))));
                if (!CopyIsolationRules.IsValidPlan(request.FolderPath, plan))
                    throw new InvalidOperationException("Unsafe or duplicate copy targets.");
                CopyGuards.RequireBudget(sources.Keys, request.FolderPath);
                var folderIdentity = CopyGuards.CreateOwnedFolder(request.FolderPath);
                request.ClaimFolder(folderIdentity);
                using (CopyFileIdentity.PinDirectoryChain(request.FolderPath))
                {
                    RequireCopyFolderIdentity(request.FolderPath, folderIdentity);
                    return WriteVerifiedCopy(request, graph, plan, sources, folderIdentity, check);
                }
            }
            finally
            {
                foreach (var guard in sources.Values) guard.Dispose();
            }
        }

        private DocumentCopyOutcome WriteVerifiedCopy(DocumentCopyRequest request, CopyReferenceGraph graph,
            List<CopiedFile> plan, Dictionary<string, CopyFileIdentity> sources, string folderIdentity, Action check)
        {
            var paths = plan.ToDictionary(file => file.Source, file => file.Path, StringComparer.OrdinalIgnoreCase);
            var copiedIdentities = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            foreach (var file in plan)
            {
                check();
                RequireCopyFolderIdentity(request.FolderPath, folderIdentity);
                using (var output = new FileStream(file.Path, FileMode.CreateNew, FileAccess.Write, FileShare.None))
                    CopyBytes(sources[file.Source].Stream, output, request);
                copiedIdentities.Add(file.Path, CopyFileIdentity.ReadIdentity(file.Path));
            }
            foreach (var row in graph.DirectReferences)
            {
                foreach (var child in row.Value)
                {
                    check();
                    RequireCopyFolderIdentity(request.FolderPath, folderIdentity);
                    RequireCopiedIdentity(paths[row.Key], copiedIdentities);
                    RequireCopiedIdentity(paths[child], copiedIdentities);
                    if (!_application.ReplaceReferencedDocument(paths[row.Key], child, paths[child]))
                        throw new InvalidOperationException("Could not rewrite a copied reference.");
                }
            }
            var rows = new Dictionary<string, IReadOnlyList<string>>(StringComparer.OrdinalIgnoreCase);
            foreach (var row in graph.DirectReferences)
                rows.Add(paths[row.Key], row.Value.Select(child => paths[child]).ToList());
            var expected = CopyReferenceGraph.Create(paths[graph.TopPath], rows);
            var guards = new Dictionary<string, CopyFileIdentity>(StringComparer.OrdinalIgnoreCase);
            try
            {
                Action<string> guardTarget = path =>
                {
                    if (!expected.DirectReferences.ContainsKey(path))
                        throw new InvalidOperationException("Copied reference escaped the planned graph.");
                    RequireCopiedIdentity(path, copiedIdentities);
                    if (!guards.ContainsKey(path)) guards.Add(path, CopyFileIdentity.OpenRead(path));
                };
                RequireSavedGraph(expected, guardTarget, check);
                var identities = guards.ToDictionary(pair => pair.Key, pair => pair.Value.Identity, StringComparer.OrdinalIgnoreCase);
                VerifiedSolidWorksGraph.RequireCold(_application);
                var errors = 0;
                var warnings = 0;
                check();
                RequireCopyFolderIdentity(request.FolderPath, folderIdentity);
                foreach (var path in expected.DirectReferences.Keys) RequireCopiedIdentity(path, copiedIdentities);
                SW.ModelDoc2? top = null;
                try
                {
                    top = _application.OpenDoc6(expected.TopPath, DocumentTypeFromPath(expected.TopPath), OpenOptions,
                        string.Empty, ref errors, ref warnings) as SW.ModelDoc2;
                    if (top == null || !string.Equals(top.GetPathName(), expected.TopPath, StringComparison.OrdinalIgnoreCase)
                        || !top.IsOpenedReadOnly() || errors != 0 || warnings != 0)
                        throw new InvalidOperationException("Could not open the exact copied top read-only.");
                    check();
                    VerifiedSolidWorksGraph.RequireLoaded(_application, top, expected, identities, false);
                }
                finally
                {
                    CloseCopiedTopAndRequireCold(expected.TopPath, top);
                }
                RequireSavedGraph(expected, guardTarget, check);
                check();
                return new DocumentCopyOutcome(expected.TopPath, plan,
                    new[] { "This copy is diagnostic only and is not qualified for verified editing." }, referencesVerified: false);
            }
            finally
            {
                foreach (var guard in guards.Values) guard.Dispose();
            }
        }

        private void CloseCopiedTopAndRequireCold(string path, SW.ModelDoc2? opened)
        {
            Exception? failure = null;
            try
            {
                var documents = OpenDocuments();
                var found = _application.GetOpenDocumentByName(path) as SW.ModelDoc2;
                if (found != null)
                {
                    var identity = ComWalk.Identity(found);
                    var title = found.GetTitle();
                    if (string.IsNullOrEmpty(title)
                        || !string.Equals(found.GetPathName(), path, StringComparison.OrdinalIgnoreCase)
                        || (opened != null && ComWalk.Identity(opened) != identity)
                        || documents.Count(document => ComWalk.Identity(document) == identity) != 1
                        || documents.Count(document => string.Equals(document.GetTitle(), title, StringComparison.OrdinalIgnoreCase)) != 1)
                        throw new InvalidOperationException("The copied top document cannot be uniquely identified.");
                    _application.CloseDoc(title);
                }
                else if (opened != null)
                    throw new InvalidOperationException("The opened copied top document cannot be found by path.");
            }
            catch (Exception error)
            {
                failure = error;
            }

            try
            {
                VerifiedSolidWorksGraph.RequireCold(_application);
            }
            catch (Exception error)
            {
                failure = failure == null ? error : new AggregateException(failure, error);
            }
            if (failure != null)
                throw new VerifiedCopyCleanupException(
                    "Copy cleanup could not confirm an empty SolidWorks instance. The instance is quarantined; inspect remaining documents manually. No unknown documents were closed.", failure);
        }

        private static void RequireCopyFolderIdentity(string folder, string identity)
        {
            if (!string.Equals(identity, CopyFileIdentity.ReadDirectoryIdentity(folder), StringComparison.Ordinal))
                throw new InvalidOperationException("Copy folder identity changed.");
        }

        private static void RequireCopiedIdentity(string path, IReadOnlyDictionary<string, string> identities)
        {
            if (!identities.TryGetValue(path, out var identity)
                || !string.Equals(identity, CopyFileIdentity.ReadIdentity(path), StringComparison.Ordinal))
                throw new InvalidOperationException("Copied file identity changed.");
        }

        private void RequireSavedGraph(CopyReferenceGraph expected, Action<string> guard, Action check)
        {
            if (!expected.Matches(VerifiedSolidWorksGraph.ReadSaved(_application, expected.TopPath, guard, check)))
                throw new InvalidOperationException("Copied reference graph differs from the plan.");
        }

        private static void CheckCopyDeadline(DocumentCopyRequest request)
        {
            if (request.Deadline != null && request.Deadline.Expired)
                throw HostError.Coded(ErrorCodes.OperationTimeout, "The copy deadline expired.");
        }

        private static void CopyBytes(Stream input, Stream output, DocumentCopyRequest request)
        {
            input.Position = 0;
            var buffer = new byte[81920];
            int count;
            while ((count = input.Read(buffer, 0, buffer.Length)) != 0)
            {
                CheckCopyDeadline(request);
                output.Write(buffer, 0, count);
            }
            CheckCopyDeadline(request);
        }
    }
}
