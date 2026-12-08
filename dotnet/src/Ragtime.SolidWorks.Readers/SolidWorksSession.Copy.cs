using System;
using System.Collections.Generic;
using System.IO;
using Ragtime.SolidWorks.Core;

namespace Ragtime.SolidWorks.Readers
{
    internal sealed partial class SolidWorksSession
    {
        public DocumentCopyOutcome CopyDocument(DocumentCopyRequest request) => RunAs(ErrorCodes.SolidworksError, "copying the document", () =>
        {
            if (request.IncludeReferences)
                return CopyVerified(request);

            var model = RequireOpenDocument(request.Document);
            var source = model.GetPathName();
            if (string.IsNullOrEmpty(source))
                throw HostError.Coded(ErrorCodes.SolidworksError, "The document has not been saved, so there is no file to copy. Save it first.");
            var warnings = new List<string>();
            if (model.GetSaveFlag())
                warnings.Add("The document has unsaved changes; the copy holds its last saved version.");
            using (var input = CopyFileIdentity.OpenRead(source))
            {
                CopyGuards.RequireBudget(new[] { source }, request.FolderPath);
                var target = Path.Combine(request.FolderPath, Path.GetFileName(source));
                CopyDestination.RequireInside(request.FolderPath, new[] { target });
                var folderIdentity = CopyGuards.CreateOwnedFolder(request.FolderPath);
                request.ClaimFolder(folderIdentity);
                using (CopyFileIdentity.PinDirectoryChain(request.FolderPath))
                {
                    RequireCopyFolderIdentity(request.FolderPath, folderIdentity);
                    using (var output = new FileStream(target, FileMode.CreateNew, FileAccess.Write, FileShare.None))
                        CopyBytes(input.Stream, output, request);
                }
                return new DocumentCopyOutcome(target, new[] { new CopiedFile(source, target) }, warnings);
            }
        });
    }
}
