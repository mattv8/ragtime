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
            try
            {
                return CopyVerifiedCore(request);
            }
            catch (ReferenceNodeLimitException error)
            {
                throw HostError.Coded(ErrorCodes.ResultTooLarge, "The copy would hold more than " + VerifiedSolidWorksGraph.MaxNodes + " files.",
                    new JObject { ["reason"] = "file_count", ["limit"] = VerifiedSolidWorksGraph.MaxNodes, ["count"] = error.Count });
            }
            catch (Exception error) when (error is InvalidOperationException || error is ArgumentException)
            {
                throw HostError.Coded(ErrorCodes.SolidworksError, "The copy could not be verified: " + error.Message);
            }
        }

        private DocumentCopyOutcome CopyVerifiedCore(DocumentCopyRequest request)
        {
            if (string.IsNullOrEmpty(request.Document.Path))
                throw HostError.InvalidArguments("document", "A saved full path is required for a verified copy.");
            var source = request.Document.Path!;
            if (_options.Attached)
                throw HostError.Coded(ErrorCodes.SolidworksError, "Verified copying requires a cold agent-owned instance.");
            VerifiedSolidWorksGraph.RequireSupportedRelease(_application);
            VerifiedSolidWorksGraph.RequireQualifiedOptions(_application);
            VerifiedSolidWorksGraph.RequireCold(_application);
            Action check = () => CheckCopyDeadline(request);
            var sources = new Dictionary<string, CopyFileIdentity>(StringComparer.OrdinalIgnoreCase);
            DocumentCopyOutcome? outcome = null;
            try
            {
                try
                {
                    Action<string> guardSource = path =>
                    {
                        if (!sources.ContainsKey(path))
                            sources.Add(path, OpenGuard(path, "source_guard"));
                    };
                    Action<string> unsafeSource = path => throw CopyGuardDiagnostic.Create(path, "source_guard", new ArgumentException());
                    var graph = VerifiedSolidWorksGraph.ReadSaved(_application, source, guardSource, check, unsafeSource);
                    var repeated = VerifiedSolidWorksGraph.ReadSaved(_application, source, guardSource, check, unsafeSource);
                    if (!graph.Graph.Matches(repeated.Graph) || !repeated.HasSameUnproven(graph.UnprovenParts))
                        throw new InvalidOperationException("The source references changed while they were read.");
                    if (sources.Count > request.MaxFiles)
                        throw HostError.Coded(ErrorCodes.ResultTooLarge, "The copy exceeds the file count limit.",
                            new JObject { ["reason"] = "file_count", ["limit"] = request.MaxFiles, ["count"] = sources.Count });
                    var plan = new List<CopiedFile> { new CopiedFile(source, Path.Combine(request.FolderPath, Path.GetFileName(source))) };
                    plan.AddRange(graph.Graph.DirectReferences.Keys.Where(path => !string.Equals(path, source, StringComparison.OrdinalIgnoreCase))
                        .Select(path => new CopiedFile(path, Path.Combine(request.FolderPath, Path.GetFileName(path)))));
                    if (!CopyIsolationRules.IsValidPlan(request.FolderPath, plan))
                        throw new InvalidOperationException("Unsafe or duplicate copy targets.");
                    CopyGuards.RequireBudget(sources.Keys, request.FolderPath);
                    var folderIdentity = CopyGuards.CreateOwnedFolder(request.FolderPath);
                    request.ClaimFolder(folderIdentity);
                    using (CopyFileIdentity.PinDirectoryChain(request.FolderPath))
                    {
                        RequireVerifiedCopyFolderIdentity(request.FolderPath, folderIdentity);
                        outcome = WriteVerifiedCopy(request, graph, plan, sources, folderIdentity, check);
                    }
                }
                finally
                {
                    foreach (var guard in sources.Values) guard.Dispose();
                }
            }
            catch
            {
                // Releasing the source guards or the pin failed after the copy was written: no caller will receive it.
                outcome?.Publication?.Dispose();
                throw;
            }
            return outcome!;
        }

        private DocumentCopyOutcome WriteVerifiedCopy(DocumentCopyRequest request, SavedReferenceRead source,
            List<CopiedFile> plan, Dictionary<string, CopyFileIdentity> sources, string folderIdentity, Action check)
        {
            var paths = plan.ToDictionary(file => file.Source, file => file.Path, StringComparer.OrdinalIgnoreCase);
            var copiedIdentities = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            foreach (var file in plan)
            {
                check();
                RequireVerifiedCopyFolderIdentity(request.FolderPath, folderIdentity);
                using (var output = new FileStream(file.Path, FileMode.CreateNew, FileAccess.Write, FileShare.None))
                    CopyBytes(sources[file.Source].Stream, output, request);
                copiedIdentities.Add(file.Path, ReadCopyIdentity(file.Path, false));
            }
            foreach (var row in source.Graph.DirectReferences.Where(row => row.Value.Count != 0))
            {
                check();
                RequireVerifiedCopyFolderIdentity(request.FolderPath, folderIdentity);
                using (var copy = OpenGuard(paths[row.Key], "copy_guard"))
                    RequireSameContent(row.Key, sources[row.Key], copy);
                foreach (var child in row.Value)
                {
                    check();
                    RequireVerifiedCopyFolderIdentity(request.FolderPath, folderIdentity);
                    RequireCopiedIdentity(paths[row.Key], copiedIdentities);
                    RequireCopiedIdentity(paths[child], copiedIdentities);
                    if (!_application.ReplaceReferencedDocument(paths[row.Key], child, paths[child]))
                        throw new InvalidOperationException("Could not rewrite a copied reference.");
                }
            }
            var rows = new Dictionary<string, IReadOnlyList<string>>(StringComparer.OrdinalIgnoreCase);
            foreach (var row in source.Graph.DirectReferences)
                rows.Add(paths[row.Key], row.Value.Select(child => paths[child]).ToList());
            var expected = CopyReferenceGraph.Create(paths[source.Graph.TopPath], rows);
            var expectedUnproven = source.UnprovenParts.Select(part => paths[part]).ToList();
            var guards = new Dictionary<string, CopyFileIdentity>(StringComparer.OrdinalIgnoreCase);
            var transferred = false;
            try
            {
                Action<string> guardTarget = path =>
                {
                    if (!expected.DirectReferences.ContainsKey(path))
                        throw new InvalidOperationException("Copied reference escaped the planned graph.");
                    RequireCopiedIdentity(path, copiedIdentities);
                    if (!guards.ContainsKey(path)) guards.Add(path, OpenGuard(path, "copy_guard"));
                };
                Action<string> unsafeCopy = path => throw CopyGuardDiagnostic.Create(path, "copy_guard", new ArgumentException());
                var before = VerifiedSolidWorksGraph.RequireSavedGraph(_application, expected, guardTarget, check,
                    "The copied references differ from the plan.", unsafeCopy);
                if (!before.HasSameUnproven(expectedUnproven))
                    throw new InvalidOperationException("The copied parts without saved references differ from the source.");
                foreach (var row in source.Graph.DirectReferences.Where(row => row.Value.Count == 0))
                    RequireSameContent(row.Key, sources[row.Key], guards[paths[row.Key]]);
                var identities = guards.ToDictionary(pair => pair.Key, pair => pair.Value.Identity, StringComparer.OrdinalIgnoreCase);
                VerifiedSolidWorksGraph.RequireCold(_application);
                var errors = 0;
                var warnings = 0;
                check();
                RequireVerifiedCopyFolderIdentity(request.FolderPath, folderIdentity);
                foreach (var path in expected.DirectReferences.Keys) RequireCopiedIdentity(path, copiedIdentities);
                IReadOnlyCollection<string> proven = Array.Empty<string>();
                SW.ModelDoc2? top = null;
                try
                {
                    top = _application.OpenDoc6(expected.TopPath, DocumentTypeFromPath(expected.TopPath), OpenOptions,
                        string.Empty, ref errors, ref warnings) as SW.ModelDoc2;
                    if (top == null || !string.Equals(top.GetPathName(), expected.TopPath, StringComparison.OrdinalIgnoreCase) || errors != 0)
                        throw new InvalidOperationException(VerifiedLoadRefusals.OpenFailure("copied top", errors, warnings,
                            VerifiedSolidWorksGraph.SharingViolationWarning));
                    check();
                    proven = VerifiedSolidWorksGraph.RequireLoaded(_application, top, expected, identities, false,
                        path => ReadCopyIdentity(path, false));
                    before.RequireProven(proven);
                    if (!VerifiedLoadRefusals.IsTolerated(errors, warnings, VerifiedSolidWorksGraph.SharingViolationWarning))
                        throw new InvalidOperationException(VerifiedLoadRefusals.OpenFailure("copied top", errors, warnings,
                            VerifiedSolidWorksGraph.SharingViolationWarning));
                    if (!top.IsOpenedReadOnly())
                        throw new InvalidOperationException("Could not open the exact copied top read-only.");
                }
                finally
                {
                    CloseCopiedTopAndRequireCold(expected.TopPath, top);
                }
                VerifiedSolidWorksGraph.RequireSavedGraph(_application, expected, guardTarget, check,
                    "The copied references changed after the load check.", unsafeCopy).RequireProven(proven);
                check();
                var hashes = guards.ToDictionary(pair => pair.Key, pair => pair.Value.Sha256(), StringComparer.OrdinalIgnoreCase);
                var receipt = VerifiedCopyReceipt.Create(request.FolderPath, expected, identities, hashes);
                RequireVerifiedCopyFolderIdentity(request.FolderPath, folderIdentity);
                foreach (var path in expected.DirectReferences.Keys) RequireCopiedIdentity(path, copiedIdentities);
                check();
                var publication = new ReceiptPublication(request.FolderPath, folderIdentity, receipt, copiedIdentities, guards);
                transferred = true;
                return new DocumentCopyOutcome(expected.TopPath, plan, Array.Empty<string>(), publication);
            }
            finally
            {
                if (!transferred)
                {
                    foreach (var guard in guards.Values) guard.Dispose();
                }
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

        private static void RequireVerifiedCopyFolderIdentity(string folder, string identity)
        {
            if (!string.Equals(identity, ReadCopyIdentity(folder, true), StringComparison.Ordinal))
                throw new InvalidOperationException("Copy folder identity changed.");
        }

        private static void RequireCopiedIdentity(string path, IReadOnlyDictionary<string, string> identities)
        {
            if (!identities.TryGetValue(path, out var identity)
                || !string.Equals(identity, ReadCopyIdentity(path, false), StringComparison.Ordinal))
                throw new InvalidOperationException("Copied file identity changed.");
        }

        private static string ReadCopyIdentity(string path, bool directory)
        {
            try { return directory ? CopyFileIdentity.ReadDirectoryIdentity(path) : CopyFileIdentity.ReadIdentity(path); }
            catch (Exception error) when (IsGuardError(error))
            {
                throw CopyGuardDiagnostic.Create(path, "copy_guard", error);
            }
        }

        private static bool IsGuardError(Exception error) =>
            error is IOException || error is UnauthorizedAccessException || error is ArgumentException ||
            error is NotSupportedException || error is System.Security.SecurityException;

        private static void RequireSameContent(string source, CopyFileIdentity sourceGuard, CopyFileIdentity copyGuard)
        {
            if (!string.Equals(sourceGuard.Sha256(), copyGuard.Sha256(), StringComparison.Ordinal))
                throw new InvalidOperationException(Path.GetFileName(source) + ": the copied file differs from its source.");
        }

        private static CopyFileIdentity OpenGuard(string path, string phase)
        {
            try
            {
                return CopyFileIdentity.OpenRead(path);
            }
            catch (Exception error) when (IsGuardError(error))
            {
                throw CopyGuardDiagnostic.Create(path, phase, error);
            }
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

        /// <summary>
        /// Writes the receipt of a verified copy once Core has accepted the result. It owns the copy's guards and its own
        /// directory pin from the moment it is built; disposing it releases both.
        /// </summary>
        private sealed class ReceiptPublication : IVerifiedCopyPublication
        {
            private readonly string _folder;
            private readonly string _folderIdentity;
            private readonly VerifiedCopyReceipt _receipt;
            private readonly IReadOnlyDictionary<string, string> _copiedIdentities;
            private readonly Dictionary<string, CopyFileIdentity> _guards;
            private readonly IDisposable _pin;
            private CopyFileIdentity.PendingFile? _pending;
            private bool _prepareAttempted;
            private bool _commitAttempted;
            private bool _disposed;

            public ReceiptPublication(string folder, string folderIdentity, VerifiedCopyReceipt receipt,
                IReadOnlyDictionary<string, string> copiedIdentities, Dictionary<string, CopyFileIdentity> guards)
            {
                _pin = CopyFileIdentity.PinDirectoryChain(folder);
                _folder = folder;
                _folderIdentity = folderIdentity;
                _receipt = receipt;
                _copiedIdentities = copiedIdentities;
                _guards = guards;
            }

            /// <summary>
            /// Creates the receipt at its final name, held delete-pending and open to no one else until Commit. A failure closes
            /// the handle, which deletes the file, and rethrows.
            /// </summary>
            public void Prepare()
            {
                if (_disposed || _prepareAttempted) throw new InvalidOperationException("The verified copy is no longer available for preparation.");
                _prepareAttempted = true;
                RequireVerifiedCopyFolderIdentity(_folder, _folderIdentity);
                foreach (var path in _receipt.Graph.DirectReferences.Keys) RequireCopiedIdentity(path, _copiedIdentities);
                var pending = CopyFileIdentity.PendingFile.CreateNew(Path.Combine(_folder, VerifiedCopyReceipt.FileName));
                try
                {
                    _receipt.Write(pending.Stream);
                    pending.Stream.Flush(true);
                    RequireVerifiedCopyFolderIdentity(_folder, _folderIdentity);
                    foreach (var path in _receipt.Graph.DirectReferences.Keys) RequireCopiedIdentity(path, _copiedIdentities);
                }
                catch
                {
                    pending.Dispose();
                    throw;
                }
                _pending = pending;
            }

            /// <summary>
            /// Makes the prepared receipt permanent by cancelling its pending delete. The receipt name is already held, so nothing is replaced.
            /// </summary>
            public void Commit()
            {
                if (_disposed || _pending == null || _commitAttempted) throw new InvalidOperationException("The verified copy is not prepared for commit.");
                _commitAttempted = true;
                _pending.Commit();
            }

            /// <summary>
            /// Removes a prepared but uncommitted receipt and releases the guards and the pin without throwing. A failed release
            /// cannot be acted on, and it must not turn a published copy into a failed call or mask the error that is propagating.
            /// </summary>
            public void Dispose()
            {
                if (_disposed) return;
                _disposed = true;
                _pending?.Dispose();
                foreach (var guard in _guards.Values)
                {
                    try { guard.Dispose(); }
                    catch (Exception) { }
                }
                try { _pin.Dispose(); }
                catch (Exception) { }
            }

        }
    }
}
