using System;
using System.Collections.Generic;
using System.Linq;
using Newtonsoft.Json.Linq;

namespace Ragtime.SolidWorks.Core
{
    public readonly struct DesktopFileKey(int documentId, int folderId)
    {
        public int DocumentId { get; } = documentId;
        public int FolderId { get; } = folderId;
    }

    public interface IDesktopSearchHit
    {
        int DocumentId { get; }
        int FolderId { get; }
        string Name { get; }
        string Path { get; }
        string? Revision { get; }
    }

    public sealed class DesktopFile(DesktopFileKey key, string name, string path, int version, string? revision, string? state) : IDesktopSearchHit
    {
        public int DocumentId { get; } = key.DocumentId;
        public int FolderId { get; } = key.FolderId;
        public string Name { get; } = name;
        public string Path { get; } = path;
        public int Version { get; } = version;
        public string? Revision { get; } = revision;
        public string? State { get; } = state;
    }

    /// <summary>STA-only, live PDM view. Read returns null if file or effective read rights are unavailable.</summary>
    public interface IDesktopVault
    {
        string Vault { get; }
        string CheckIdentity();
        IEnumerable<IDesktopSearchHit> Search(string query, int limit);
        IEnumerable<DesktopFileKey> References(DesktopFileKey parent, int version);
        DesktopFile? Read(DesktopFileKey key);
    }

    public static class DesktopVaultReader
    {
        public static JObject Execute(DesktopRequest request, IDesktopVault vault)
        {
            RequireIdentity(request, vault);
            var args = request.Arguments;
            var limit = request.Operation == "pdm.search" ? (int?)args["limit"] ?? 10 : 25;
            var checkedFiles = new Dictionary<DesktopFileKey, DesktopFile>();
            var items = new JArray();
            IEnumerable<(DesktopFileKey Key, IDesktopSearchHit? Hit)> candidates;
            if (request.Operation == "pdm.search")
            {
                candidates = vault.Search((string)args["query"]!, limit)
                    .Select(hit => (new DesktopFileKey(hit.DocumentId, hit.FolderId), (IDesktopSearchHit?)hit));
            }
            else
            {
                if (request.Operation != "pdm.lookup" && request.Operation != "pdm.references") throw Denied();
                var parent = new DesktopFileKey((int)args["document_id"]!, (int)args["folder_id"]!);
                var file = vault.Read(parent) ?? throw Denied();
                checkedFiles.Add(parent, file);
                if (request.Operation == "pdm.lookup")
                {
                    items.Add(WireJson.ToToken(file));
                    candidates = Array.Empty<(DesktopFileKey, IDesktopSearchHit?)>();
                }
                else candidates = vault.References(parent, file.Version).Select(key => (key, (IDesktopSearchHit?)null));
            }

            // A capped search cannot prove completeness. Do not report invisible/deleted candidate counts.
            var incomplete = request.Operation == "pdm.search";
            var inspected = 0;
            foreach (var (key, hit) in candidates)
            {
                if (++inspected > limit) { incomplete = true; break; }
                if (checkedFiles.ContainsKey(key)) continue;
                var file = vault.Read(key);
                if (file == null || file.DocumentId != key.DocumentId || file.FolderId != key.FolderId
                    || (hit != null && (hit.Name != file.Name || hit.Path != file.Path || hit.Revision != file.Revision)))
                {
                    incomplete = true;
                    continue;
                }
                checkedFiles.Add(key, file);
                items.Add(WireJson.ToToken(file));
            }

            foreach (var entry in checkedFiles)
            {
                var current = vault.Read(entry.Key);
                if (current == null || !JToken.DeepEquals(WireJson.ToToken(entry.Value), WireJson.ToToken(current))) throw Denied();
            }
            RequireIdentity(request, vault);
            return new JObject
            {
                ["vault"] = vault.Vault,
                ["identity"] = request.Identity,
                ["items"] = items,
                ["incomplete"] = incomplete,
            };
        }

        private static void RequireIdentity(DesktopRequest request, IDesktopVault vault)
        {
            if (request.Vault != vault.Vault || request.Identity == null || vault.CheckIdentity() != request.Identity)
                throw HostError.Coded("pdm_identity_changed", "Select the vault again.");
        }

        private static HostErrorException Denied() => HostError.Coded("pdm_access_denied", "File unavailable.");
    }
}
