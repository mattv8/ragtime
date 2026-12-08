using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Newtonsoft.Json.Linq;

namespace Ragtime.SolidWorks.Core
{
    /// <summary>
    /// document.copy. Core generates the copy folder under the work folder's copies tree, asks the session to copy into it,
    /// then checks what came back. A failed copy removes its folder, so no partial copy is left without a caller.
    /// Runs on the instance's STA thread; the session never sees a user-supplied folder.
    /// </summary>
    internal static class DocumentCopy
    {
        /// <summary>Operation name.</summary>
        public const string Operation = "document.copy";

        /// <summary>Largest number of files one copy may contain.</summary>
        public const int MaxFiles = 500;

        /// <summary>Most entries of the <c>files</c> list; the rest are counted and reported by <c>files_truncated</c>.</summary>
        public const int MaxListedFiles = 50;

        /// <summary>Refuses a copy when there is no work folder. Called before any SolidWorks instance is used.</summary>
        public static void RequireWorkFolder(string? workFolder)
        {
            if (string.IsNullOrWhiteSpace(workFolder))
            {
                throw HostError.Coded(
                    ErrorCodes.InternalError,
                    "The agent work folder is not available, so no copy can be made. Restart the SolidWorks agent.");
            }
        }

        /// <summary>Copies the document and returns the result object (folder, path, files, count, warnings).</summary>
        public static JToken Execute(
            ISolidWorksSession session,
            DocumentRef document,
            JObject arguments,
            RequestContext context,
            string? workFolder,
            Deadline deadline)
        {
            RequireWorkFolder(workFolder);
            var folder = Path.Combine(CopyRetention.CopiesRoot(workFolder!), Guid.NewGuid().ToString("N"));
            var includeReferences = ArgumentReader.OptionalBoolean(arguments, "include_references", true);
            var windows = System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(System.Runtime.InteropServices.OSPlatform.Windows);
            using (var lease = windows ? CopyFolderLease.TryAcquire(folder) : null)
            {
                if (windows && lease == null)
                    throw Failed("Could not acquire the copy folder lease.");
                if (Directory.Exists(folder) || File.Exists(folder))
                    throw Failed("The generated copy folder already exists.");
                var request = new DocumentCopyRequest(document, folder, includeReferences, MaxFiles, deadline);
                try
                {
                    var outcome = session.CopyDocument(request);
                    using (outcome.Publication)
                    {
                        var result = Pager.RequireFits(WireJson.ToToken(ToResult(outcome, folder, includeReferences)), context.MaxResultBytes);
                        if (outcome.Publication != null)
                        {
                            var publication = outcome.Publication;
                            ReceiptStep(publication.Prepare);
                            if (!deadline.TryCommit(folder))
                            {
                                throw HostError.Coded(ErrorCodes.OperationTimeout, "The copy deadline expired.");
                            }

                            ReceiptStep(publication.Commit);
                        }

                        return result;
                    }
                }
                catch (VerifiedCopyCleanupException)
                {
                    throw;
                }
                catch (Exception)
                {
                    if (windows)
                    {
                        if (request.CreatedFolderIdentity != null)
                            RemoveOwnedFolder(folder, request.CreatedFolderIdentity);
                    }
                    else
                    {
                        RemoveFolder(folder);
                    }
                    throw;
                }
            }
        }

        /// <summary>Runs one receipt step. An unexpected failure is a SolidWorks error for the receipt, not an internal fault.</summary>
        private static void ReceiptStep(Action step)
        {
            try
            {
                step();
            }
            catch (HostErrorException)
            {
                throw;
            }
            catch (VerifiedCopyCleanupException)
            {
                throw;
            }
            catch (Exception error)
            {
                throw HostError.Coded(ErrorCodes.SolidworksError, "The verified copy receipt could not be written: " + error.Message);
            }
        }

        private static DocumentCopyResult ToResult(DocumentCopyOutcome outcome, string folder, bool includeReferences)
        {
            if (outcome.Files.Count > MaxFiles)
            {
                throw TooManyFiles(outcome.Files.Count);
            }

            if (outcome.Files.Count == 0
                || !string.Equals(outcome.Files[0].Path, outcome.TopPath, StringComparison.OrdinalIgnoreCase))
            {
                throw Failed("SolidWorks did not list the copied document first.");
            }

            var files = new List<CopyFileItem>();
            foreach (var file in outcome.Files)
            {
                if (!ModelFiles.IsInside(file.Path, folder))
                {
                    throw Failed("A copied file was not written to the copy folder.");
                }

                if (files.Count < MaxListedFiles)
                {
                    files.Add(new CopyFileItem { Source = file.Source, Path = file.Path });
                }
            }

            if (!File.Exists(outcome.TopPath))
            {
                throw Failed("SolidWorks did not write the copied document.");
            }

            return new DocumentCopyResult
            {
                Folder = folder,
                Path = outcome.TopPath,
                Files = files,
                Count = outcome.Files.Count,
                FilesTruncated = outcome.Files.Count > MaxListedFiles,
                ReferencesVerified = includeReferences && outcome.ReferencesVerified,
                Warnings = outcome.Warnings.ToList(),
            };
        }

        private static HostErrorException TooManyFiles(int count) =>
            HostError.Coded(
                ErrorCodes.ResultTooLarge,
                $"The copy would need {count} files; the limit is {MaxFiles}. Copy a smaller model, or copy with include_references false.",
                new JObject
                {
                    ["reason"] = WireJson.Value("file_count"),
                    ["limit"] = WireJson.Value(MaxFiles),
                    ["count"] = WireJson.Value(count),
                });

        private static HostErrorException Failed(string message) => HostError.Coded(ErrorCodes.SolidworksError, message);

        private static void RemoveOwnedFolder(string folder, string identity)
        {
            try { CopyTreeCleanup.Delete(folder, identity); }
            catch (Exception) { /* Leave an unverifiable tree for the retention sweep; preserve the operation error. */ }
        }

        /// <summary>Best effort: removes the copy folder Core generated for this request. Never masks the original error.</summary>
        private static void RemoveFolder(string folder)
        {
            try
            {
                if (Directory.Exists(folder))
                {
                    Directory.Delete(folder, recursive: true);
                }
            }
            catch (IOException)
            {
                // The files stay until the copy retention sweep removes the folder.
            }
            catch (UnauthorizedAccessException)
            {
                // As above.
            }
        }
    }
}
