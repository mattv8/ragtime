using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using Ragtime.SolidWorks.CopySafety;
using Ragtime.SolidWorks.Core;
using SolidWorks.Interop.sldworks;
using SolidWorks.Interop.swconst;

namespace Ragtime.SolidWorks.Scripting
{
    /// <summary>Owns a verified copy and its exclusive edit lease until it is closed.</summary>
    public sealed class VerifiedCopyEdit : IDisposable
    {
        private static readonly StringComparer Paths = StringComparer.OrdinalIgnoreCase;
        private readonly ISldWorks _app;
        private readonly string _path;
        private readonly string _receiptPath;
        private readonly string _folder;
        private readonly string _folderIdentity;
        private readonly Action _checkDeadline;
        private readonly Action<VerifiedCopyCleanupException>? _cleanupFailure;
        private readonly CopyFolderLease _lease;
        private readonly IDisposable _pins;
        private readonly VerifiedCopyReceipt _receipt;
        private readonly Dictionary<string, CopyFileIdentity> _guards;
        private readonly string _receiptIdentity;
        private IReadOnlyCollection<string> _provenParts = Array.Empty<string>();
        private bool _owned;
        private bool _disposed;
        private bool _saveAttempted;

        private VerifiedCopyEdit(ISldWorks app, string path, string receiptPath, string folder, string folderIdentity, Action checkDeadline,
            CopyFolderLease lease, IDisposable pins, VerifiedCopyReceipt receipt,
            Dictionary<string, CopyFileIdentity> guards, string receiptIdentity, Action<VerifiedCopyCleanupException>? cleanupFailure)
        {
            _app = app;
            _path = path;
            _receiptPath = receiptPath;
            _folder = folder;
            _folderIdentity = folderIdentity;
            _checkDeadline = checkDeadline;
            _cleanupFailure = cleanupFailure;
            _lease = lease;
            _pins = pins;
            _receipt = receipt;
            _guards = guards;
            _receiptIdentity = receiptIdentity;
        }

        public ModelDoc2 Model { get; private set; } = null!;

        internal static VerifiedCopyEdit Open(ISldWorks application, string workFolder, string path, Action checkDeadline,
            Action<VerifiedCopyCleanupException>? cleanupFailure)
        {
            if (application == null || checkDeadline == null) throw new ArgumentNullException();
            if (string.IsNullOrEmpty(workFolder) || string.IsNullOrEmpty(path)) throw new ArgumentException("A copy path is required.");
            var root = Path.GetFullPath(CopyRetention.CopiesRoot(workFolder)).TrimEnd('\\');
            var full = Path.GetFullPath(path);
            if (!Paths.Equals(path, full) || !full.EndsWith(".sldasm", StringComparison.OrdinalIgnoreCase)
                || !full.StartsWith(root + "\\", StringComparison.OrdinalIgnoreCase))
                throw new ArgumentException("Expected an exact assembly path under the copies root.");
            var relative = full.Substring(root.Length + 1);
            var separator = relative.IndexOf('\\');
            if (separator <= 0) throw new ArgumentException("Expected a generated copy folder.");
            var folder = root + "\\" + relative.Substring(0, separator);
            if (!CopyRetention.IsGeneratedFolder(folder)) throw new ArgumentException("Expected a generated copy folder.");
            checkDeadline();
            VerifiedSolidWorksGraph.RequireSupportedRelease(application);
            VerifiedSolidWorksGraph.RequireQualifiedOptions(application);
            VerifiedSolidWorksGraph.RequireCold(application);
            var lease = CopyFolderLease.TryAcquire(folder) ?? throw new InvalidOperationException("Copy folder is busy or unsafe.");
            IDisposable? pins = null;
            var guards = new Dictionary<string, CopyFileIdentity>(Paths);
            VerifiedCopyEdit? edit = null;
            try
            {
                pins = CopyFileIdentity.PinDirectoryChain(folder);
                var folderIdentity = CopyFileIdentity.ReadDirectoryIdentity(folder);
                var receiptPath = Path.Combine(folder, VerifiedCopyReceipt.FileName);
                VerifiedCopyReceipt receipt;
                string receiptIdentity;
                using (var receiptGuard = CopyFileIdentity.OpenRead(receiptPath))
                {
                    receiptIdentity = receiptGuard.Identity;
                    receipt = VerifiedCopyReceipt.Read(receiptGuard.Stream, folder, full);
                }
                foreach (var item in receipt.Graph.DirectReferences)
                {
                    checkDeadline();
                    var guard = CopyFileIdentity.OpenRead(item.Key);
                    guards.Add(item.Key, guard);
                    if (!string.Equals(guard.Identity, receipt.Identities[item.Key], StringComparison.Ordinal)
                        || !string.Equals(guard.Sha256(), receipt.Hashes[item.Key], StringComparison.Ordinal))
                        throw new InvalidOperationException("Copy identity or content differs from its receipt.");
                }
                Action<string> known = candidate =>
                {
                    if (!guards.ContainsKey(candidate)) throw new InvalidOperationException("Unexpected saved reference.");
                };
                var saved = VerifiedSolidWorksGraph.RequireSavedGraph(application, receipt.Graph, known, checkDeadline,
                    "Saved reference graph differs from its receipt.");
                var receiptLeafParts = SavedReferenceRead.LeafParts(receipt.Graph);
                saved.RequireUnprovenWithin(receiptLeafParts);
                edit = new VerifiedCopyEdit(application, full, receiptPath, folder, folderIdentity, checkDeadline, lease, pins, receipt, guards, receiptIdentity, cleanupFailure);
                guards[full].Dispose();
                guards.Remove(full);
                checkDeadline();
                edit.RequireFolder();
                VerifiedSolidWorksGraph.RequireCold(application);
                int errors = 0, warnings = 0;
                var sharingTolerated = receipt.Graph.DirectReferences.Keys.Any(path => !Paths.Equals(path, full) && guards.ContainsKey(path))
                    ? VerifiedSolidWorksGraph.SharingViolationWarning
                    : 0;
                var model = application.OpenDoc6(full, (int)swDocumentTypes_e.swDocASSEMBLY,
                    (int)swOpenDocOptions_e.swOpenDocOptions_Silent, "", ref errors, ref warnings) as ModelDoc2;
                if (model != null && Paths.Equals(model.GetPathName(), full))
                {
                    edit.Model = model;
                    edit._owned = true;
                }
                if (!edit._owned)
                    throw new InvalidOperationException("The verified assembly could not be opened.");
                if (!VerifiedLoadRefusals.IsTolerated(errors, warnings, sharingTolerated))
                    throw new InvalidOperationException(VerifiedLoadRefusals.OpenFailure("verified assembly", errors, warnings, sharingTolerated));
                edit.RequireLoaded(false);
                saved.RequireProven(edit._provenParts);
                if (edit.Model.IsOpenedReadOnly()) throw new InvalidOperationException("The verified assembly is read-only.");
                edit.RequireExclusiveTop();
                using (var top = CopyFileIdentity.OpenSharedRead(full))
                {
                    if (!string.Equals(top.Identity, receipt.Identities[full], StringComparison.Ordinal)
                        || !string.Equals(top.Sha256(), receipt.Hashes[full], StringComparison.Ordinal))
                        throw new InvalidOperationException("Opened assembly identity or content differs from its receipt.");
                }
                edit.RequireExclusiveTop();
                return edit;
            }
            catch (Exception original)
            {
                if (original is VerifiedCopyCleanupException marker) NotifyCleanupFailure(cleanupFailure, marker);
                var cleanupErrors = new List<Exception>();
                if (edit != null)
                {
                    try { edit.Dispose(); } catch (Exception ex) { cleanupErrors.Add(ex); }
                }
                else
                {
                    try { VerifiedSolidWorksGraph.RequireCold(application); }
                    catch (Exception ex) { cleanupErrors.Add(new VerifiedCopyCleanupException("SolidWorks session is not confirmed cold after failed open; the instance must be quarantined.", ex)); }
                    foreach (var guard in guards.Values) { try { guard.Dispose(); } catch (Exception ex) { cleanupErrors.Add(ex); } }
                    try { pins?.Dispose(); } catch (Exception ex) { cleanupErrors.Add(ex); }
                    try { lease.Dispose(); } catch (Exception ex) { cleanupErrors.Add(ex); }
                }
                if (cleanupErrors.Count != 0)
                {
                    cleanupErrors.Insert(0, original);
                    if (cleanupErrors.Any(error => error is VerifiedCopyCleanupException))
                        throw NotifyCleanupFailure(cleanupFailure, new VerifiedCopyCleanupException("Verified copy open failed and session cleanup was uncertain.", new AggregateException(cleanupErrors)));
                    throw new AggregateException("Verified copy open failed and cleanup was incomplete.", cleanupErrors);
                }
                throw;
            }
        }

        public void RebuildAndSave()
        {
            if (_disposed || !_owned || _saveAttempted) throw new InvalidOperationException("The verified copy edit is no longer available.");
            try { RebuildAndSaveCore(); }
            catch (Exception original)
            {
                if (original is VerifiedCopyCleanupException marker) NotifyCleanupFailure(_cleanupFailure, marker);
                try { Dispose(); }
                catch (VerifiedCopyCleanupException cleanup) { throw NotifyCleanupFailure(_cleanupFailure, new VerifiedCopyCleanupException("Verified copy edit failed and session cleanup was uncertain.", new AggregateException(original, cleanup))); }
                catch (Exception cleanup) { throw new AggregateException("Verified copy edit failed and cleanup was incomplete.", original, cleanup); }
                throw;
            }
        }

        private void RebuildAndSaveCore()
        {
            VerifiedSolidWorksGraph.RequireQualifiedOptions(_app);
            _checkDeadline();
            RequireLoaded(true);
            if (Model.IsOpenedReadOnly()) throw new InvalidOperationException("The verified assembly is read-only.");
            RequireFolder();
            // Top level only: a full rebuild marks the read-only, guarded dependencies as changed.
            if (!Model.ForceRebuild3(true)) throw new InvalidOperationException("Assembly rebuild failed.");
            RequireLoaded(true);
            _checkDeadline();
            RequireFolder();
            using (var entry = CopyFileIdentity.OpenRetentionEntry(_receiptPath, false))
            {
                if (entry.IsReadOnly || !string.Equals(entry.Identity, _receiptIdentity, StringComparison.Ordinal))
                    throw new InvalidOperationException("Receipt changed before consumption.");
                entry.Delete();
            }
            _saveAttempted = true;
            _checkDeadline();
            RequireLoaded(true);
            _checkDeadline();
            RequireFolder();
            RequireExclusiveTop();
            VerifiedSolidWorksGraph.RequireQualifiedOptions(_app);
            int errors = 0, warnings = 0;
            bool saved;
            try { saved = Model.Save3((int)swSaveAsOptions_e.swSaveAsOptions_Silent, ref errors, ref warnings); }
            catch (Exception ex)
            {
                throw new InvalidOperationException("Assembly save was attempted and may have changed the file; the receipt has been consumed. Errors " + errors + ", warnings " + warnings + ".", ex);
            }
            if (!saved || errors != 0 || warnings != 0)
                throw new InvalidOperationException("Assembly save outcome is uncertain and may have changed the file; the receipt has been consumed. Save3 returned " + saved + ", errors " + errors + ", warnings " + warnings + ".");
            try
            {
                CloseOwned();
                VerifiedSolidWorksGraph.RequireCold(_app);
                RequireFolder();
                using (CopyFileIdentity.OpenRead(_path))
                {
                    VerifiedSolidWorksGraph.RequireQualifiedOptions(_app);
                    VerifySavedGraph();
                    foreach (var guard in _guards)
                    {
                        _checkDeadline();
                        if (!string.Equals(guard.Value.Sha256(), _receipt.Hashes[guard.Key], StringComparison.Ordinal))
                            throw new InvalidOperationException("A dependency changed during editing.");
                    }
                }
            }
            catch (Exception ex) { throw new InvalidOperationException("Assembly save succeeded, but post-save verification failed.", ex); }
        }

        private void VerifySavedGraph()
        {
            Action<string> known = candidate =>
            {
                if (!_receipt.Graph.DirectReferences.ContainsKey(candidate))
                    throw new InvalidOperationException("Unexpected saved reference.");
            };
            VerifiedSolidWorksGraph.RequireSavedGraph(_app, _receipt.Graph, known, _checkDeadline, "Saved reference graph differs after save.")
                .RequireProven(_provenParts);
        }

        private void RequireLoaded(bool allowDirtyTop)
        {
            _provenParts = VerifiedSolidWorksGraph.RequireLoaded(_app, Model, _receipt.Graph, _receipt.Identities, allowDirtyTop);
            var active = _app.ActiveDoc as ModelDoc2;
            var opened = _app.GetOpenDocumentByName(_path) as ModelDoc2;
            if (active == null || opened == null || !SameObject(active, Model) || !SameObject(opened, Model)
                || !Paths.Equals(active.GetPathName(), _path) || !Paths.Equals(Model.GetPathName(), _path))
                throw new InvalidOperationException("The verified assembly is not active.");
        }

        private void RequireFolder()
        {
            if (!string.Equals(_folderIdentity, CopyFileIdentity.ReadDirectoryIdentity(_folder), StringComparison.Ordinal))
                throw new InvalidOperationException("Copy folder identity changed.");
        }

        private void RequireExclusiveTop()
        {
            try { CopyFileIdentity.RequireExternalWritesDenied(_path, _receipt.Identities[_path]); }
            catch (Exception ex)
            {
                throw new InvalidOperationException("Cannot prove the opened assembly excludes external writes and deletion.", ex);
            }
        }

        private static bool SameObject(object left, object right)
        {
            var first = Marshal.GetIUnknownForObject(left);
            try
            {
                var second = Marshal.GetIUnknownForObject(right);
                try { return first == second; }
                finally { Marshal.Release(second); }
            }
            finally { Marshal.Release(first); }
        }

        private void CloseOwned()
        {
            if (!_owned) return;
            if (!Paths.Equals(Model.GetPathName(), _path))
                throw new InvalidOperationException("The owned assembly path changed.");
            var opened = _app.GetOpenDocumentByName(_path) as ModelDoc2;
            if (opened == null || !SameObject(opened, Model))
                throw new InvalidOperationException("The owned assembly is no longer open.");
            var title = Model.GetTitle();
            var first = _app.GetFirstDocument();
            var current = first as ModelDoc2;
            if (first != null && current == null) throw new InvalidOperationException("Invalid document enumeration.");
            var count = 0;
            while (current != null)
            {
                if (++count > 500) throw new InvalidOperationException("Too many open documents.");
                if (string.Equals(current.GetTitle(), title, StringComparison.OrdinalIgnoreCase) && !SameObject(current, Model))
                    throw new InvalidOperationException("Another document has the owned assembly title.");
                var next = current.GetNext();
                if (next != null && !(next is ModelDoc2)) throw new InvalidOperationException("Invalid document enumeration.");
                current = next as ModelDoc2;
            }
            _app.CloseDoc(title);
            _owned = false;
        }

        public void Dispose()
        {
            if (_disposed) return;
            var errors = new List<Exception>();
            try { CloseOwned(); } catch (Exception ex) { errors.Add(new VerifiedCopyCleanupException("Verified copy close could not be confirmed.", ex)); }
            try { VerifiedSolidWorksGraph.RequireCold(_app); }
            catch (Exception ex) { errors.Add(new VerifiedCopyCleanupException("SolidWorks session is not confirmed cold after cleanup; the instance must be quarantined.", ex)); }
            foreach (var guard in _guards.Values) { try { guard.Dispose(); } catch (Exception ex) { errors.Add(ex); } }
            try { _pins.Dispose(); } catch (Exception ex) { errors.Add(ex); }
            try { _lease.Dispose(); } catch (Exception ex) { errors.Add(ex); }
            _disposed = true;
            if (errors.Any(error => error is VerifiedCopyCleanupException))
                throw NotifyCleanupFailure(_cleanupFailure, new VerifiedCopyCleanupException("Verified copy cleanup was uncertain; the instance must be quarantined.", new AggregateException(errors)));
            if (errors.Count != 0) throw new AggregateException("Verified copy cleanup failed.", errors);
        }

        private static VerifiedCopyCleanupException NotifyCleanupFailure(Action<VerifiedCopyCleanupException>? callback, VerifiedCopyCleanupException error)
        {
            callback?.Invoke(error);
            return error;
        }
    }
}
