using System;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text.RegularExpressions;
using System.Threading;
using Newtonsoft.Json.Linq;

namespace Ragtime.SolidWorks.Core
{
    /// <summary>One read in a cold, agent-owned instance. The source is pinned by the caller.</summary>
    public static class DesktopPart
    {
        public const int MaxArtifactBytes = 32 * 1024 * 1024;
        public static RequestContext Context => new RequestContext(null, ProtocolInfo.InstanceModes.Background,
            1, 60, false, 100, ProtocolInfo.MaxResultBytes);

        public static JObject Inspect(DesktopRequest request, ISolidWorksSession session, Deadline deadline,
            string work, IDesktopPartChecks checks, CancellationToken cancellation = default, DesktopPartOwnership? ownership = null)
        {
            if (request.Document == null || request.Identity == null || request.Operation == "status")
                throw HostError.Coded(ErrorCodes.InvalidArguments, "A selected part is required.");
            if (session.IsAttached || session.ListOpenDocuments().Count != 0)
                throw HostError.Coded("solidworks_busy", "A new instance is required.");
            cancellation.ThrowIfCancellationRequested();
            checks.ReadClosed(request.Document).RequireStandalone();
            cancellation.ThrowIfCancellationRequested();
            if (deadline.Expired) throw HostError.Coded(ErrorCodes.OperationTimeout, "Verification exceeded the request deadline.");
            if (session.ListOpenDocuments().Count != 0) throw HostError.Coded("solidworks_busy", "The instance is no longer empty.");
            ownership?.BeginOpen();
            var part = checks.OpenSelected(session, request.Document, deadline);
            if (!part.ReadOnly || part.Modified || part.WasAlreadyOpen || part.Type != ProtocolInfo.DocumentTypes.Part
                || !string.Equals(part.Path, request.Document, StringComparison.OrdinalIgnoreCase)
                || part.MissingReferences.Count != 0 || session.ListOpenDocuments().Count != 1
                || FileLoadWarnings.NamesOf(part.LoadWarningBits).Any(warning => warning != "read_only" && warning != "sharing_violation"))
                throw HostError.Coded(ErrorCodes.SolidworksError, "The selected part could not be verified.");
            var entry = new DocumentEntry("doc-1", "desktop", part.Title, part.Path, part.Type, part.ActiveConfiguration, true, false, true);
            var isCurrent = checks.VerifyLoaded(entry.ToRef());
            if (!isCurrent()) throw HostError.Coded("solidworks_busy", "Document ownership could not be confirmed.");
            ownership?.Confirm(isCurrent);
            cancellation.ThrowIfCancellationRequested();
            var result = Read(request, session, entry, work);
            result["identity"] = request.Identity;
            return result;
        }

        public static string TransferPath(DesktopRequest request, JObject result, string work)
        {
            var preview = request.Operation == ModelFiles.PreviewOperation;
            var format = preview ? "png" : (string?)request.Arguments["format"];
            var path = (string?)result["path"];
            if (path == null || format == null || format != (string?)result["format"]
                || !string.Equals(Path.GetDirectoryName(path), work, StringComparison.OrdinalIgnoreCase)
                || !Regex.IsMatch(Path.GetFileName(path), @"\A" + (preview ? "preview" : "export") + @"-[a-f0-9]{32}\." + format + @"\z"))
                throw HostError.Coded(ErrorCodes.ExportFailed, "Unexpected export location.");
            return path;
        }

        public static byte[] ReadArtifact(JObject result, Stream stream)
        {
            var size = stream.Length;
            if (size <= 0 || size > MaxArtifactBytes || size != (long?)result["size_bytes"])
                throw HostError.Coded(ErrorCodes.ResultTooLarge, "Invalid export length.");
            var data = new byte[(int)size];
            for (var offset = 0; offset < data.Length;)
            {
                var count = stream.Read(data, offset, data.Length - offset);
                if (count == 0) throw HostError.Coded(ErrorCodes.ExportFailed, "Incomplete export.");
                offset += count;
            }
            using var sha = SHA256.Create();
            var hash = BitConverter.ToString(sha.ComputeHash(data)).Replace("-", "").ToLowerInvariant();
            if (hash != (string?)result["sha256"]) throw HostError.Coded(ErrorCodes.ExportFailed, "Export changed.");
            return data;
        }

        private static JObject Read(DesktopRequest request, ISolidWorksSession session, DocumentEntry entry, string work)
        {
            if (request.Operation == "documents.list")
            {
                var item = (JObject)WireJson.ToToken(entry.ToItem());
                item.Remove("path");
                return new JObject { ["items"] = new JArray(item) };
            }
            if (request.Operation == "model.summary")
            {
                var summary = session.GetModelSummary(entry.ToRef());
                summary.DocumentId = entry.DocumentId;
                var result = (JObject)WireJson.ToToken(summary);
                result.Remove("path");
                return result;
            }

            if (!ModelFiles.Handles(request.Operation)) throw HostError.Coded("operation_not_allowed", "Unsupported operation.");
            var args = (JObject)request.Arguments.DeepClone();
            args["include_preview"] = false;
            var settings = ModelFiles.Parse(request.Operation, args, entry, work);
            var file = ModelFiles.Execute(settings, session, entry, Context)["files"]![0]!;
            if ((long)file["size_bytes"]! is <= 0 or > MaxArtifactBytes)
                throw HostError.Coded(ErrorCodes.ResultTooLarge, "Export too large.");
            return new JObject
            {
                ["path"] = file["path"],
                ["size_bytes"] = file["size_bytes"],
                ["format"] = file["format"],
                ["sha256"] = file["sha256"],
            };
        }
    }
}
