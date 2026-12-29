using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;
using EPDM.Interop.epdm;
using Ragtime.SolidWorks.Core;

namespace Ragtime.SolidWorks.Pdm
{
    public sealed class DesktopPdmSearchResult(string vault, string user, IReadOnlyList<DesktopPdmSearchItem> items)
    {
        public string Vault { get; } = vault;
        public string User { get; } = user;
        public IReadOnlyList<DesktopPdmSearchItem> Items { get; } = items;
    }

    public sealed class DesktopPdmSearchItem(int documentId, int folderId, string name, string path, string? revision) : IDesktopSearchHit
    {
        public int DocumentId { get; } = documentId;
        public int FolderId { get; } = folderId;
        public string Name { get; } = name;
        public string Path { get; } = path;
        public string? Revision { get; } = revision;
    }

    public static class DesktopPdmSearch
    {
        private const StringComparison IgnoreCase = StringComparison.OrdinalIgnoreCase;

        /// <summary>Runs on the caller's PDM thread with its already authenticated interactive view. Never logs in.</summary>
        public static DesktopPdmSearchResult Search(IEdmVault5 vault, string vaultName, string expectedUser, string query, int limit)
        {
            if (string.IsNullOrWhiteSpace(vaultName)) throw new ArgumentException("Vault required.", nameof(vaultName));
            if (string.IsNullOrWhiteSpace(expectedUser)) throw new ArgumentException("User required.", nameof(expectedUser));
            if (string.IsNullOrWhiteSpace(query) || query.Length > 255 || query.Any(char.IsControl)
                || query.IndexOfAny("\"<>|:*?\\/;[]%".ToCharArray()) >= 0)
                throw new ArgumentException("Expected a literal filename fragment.", nameof(query));
            if (limit < 1 || limit > 25) throw new ArgumentOutOfRangeException(nameof(limit));
            if (vault == null) throw new ArgumentNullException(nameof(vault));

            try
            {
                var session = RequireSession(vault, vaultName, expectedUser);
                var items = new List<DesktopPdmSearchItem>(limit);
                // Ask for an exact name first: a broad search can fill the entire page with other parts.
                var exact = CreateSearch(vault);
                exact.FileName = query;
                Collect(vault, session.Root, exact, items, query, limit);
                if (items.Count < limit)
                {
                    var names = CreateSearch(vault);
                    names.FileName = "*" + query + "*";
                    Collect(vault, session.Root, names, items, query, limit);
                }
                // In data-card predicates an underscore is a wildcard, not a literal part-number character.
                if (items.Count < limit && query.IndexOf('_') < 0)
                {
                    var descriptions = CreateDescriptionSearch(vault, query);
                    if (descriptions != null) Collect(vault, session.Root, descriptions, items, null, limit);
                }

                if (RequireSession(vault, vaultName, expectedUser) != session) throw SessionUnavailable();
                return new DesktopPdmSearchResult(session.Vault, session.User, items);
            }
            catch (COMException)
            {
                // Client exceptions can include paths that have not passed the access check.
                throw SessionUnavailable();
            }
        }

        private static IEdmSearch5 CreateSearch(IEdmVault5 vault)
        {
            var search = vault.CreateSearch();
            search.FindFiles = true;
            search.FindFolders = false;
            search.Recursive = true;
            ((IEdmSearch6)search).SetToken(EdmSearchToken.Edmstok_AllVersions, false);
            return search;
        }

        private static IEdmSearch5? CreateDescriptionSearch(IEdmVault5 vault, string query)
        {
            // A vault need not define this data-card variable. Never run a search with no criterion.
            object name = "Description";
            IEdmVariable5? variable;
            try { variable = ((IEdmVariableMgr5)vault).GetVariable(ref name); }
            catch (COMException) { return null; }
            if (variable == null || variable.ID <= 0) return null;
            var search = CreateSearch(vault);
            object id = variable.ID;
            object value = query;
            ((IEdmSearch8)search).AddVariable2(ref id, ref value, (int)EdmVarOp.EdmVarOp_StringContains);
            return search;
        }

        private static void Collect(IEdmVault5 vault, string root, IEdmSearch5 search,
            List<DesktopPdmSearchItem> items, string? nameQuery, int limit)
        {
            for (var i = 0; i < limit && items.Count < limit; i++)
            {
                var hit = i == 0 ? search.GetFirstResult() : search.GetNextResult();
                if (hit == null) break;
                var item = Resolve(vault, root, hit, nameQuery);
                if (item != null && !items.Any(row => row.DocumentId == item.DocumentId && row.FolderId == item.FolderId))
                    items.Add(item);
            }
        }

        internal static (string Vault, string User, int UserId, string Root, string VaultId, string ViewId)
            RequireSession(IEdmVault5 vault, string vaultName, string expectedUser)
        {
            if (!vault.IsLoggedIn || !string.Equals(vault.Name, vaultName, IgnoreCase)) throw SessionUnavailable();
            var client = (IEdmVault11)vault;
            var id = client.GetLoggedInWindowsUserID(vaultName);
            var user = ((IEdmUserMgr5)vault).GetLoggedInUser();
            if (id <= 0 || user == null) throw SessionUnavailable();
            user.Refresh();
            var name = user.Name;
            if (user.ID != id || !user.IsLoggedIn || !string.Equals(name, expectedUser, IgnoreCase)
                || user.HasSysRight(EdmSysRightFlags.EdmSysRight_RefuseLogin)) throw SessionUnavailable();

            var root = vault.RootFolderPath?.TrimEnd('\\');
            if (string.IsNullOrWhiteSpace(root)) throw SessionUnavailable();
            client.GetVaultViews(out var views, true);
            var view = views?.SingleOrDefault(v => v.mbLoggedIn != 0
                && string.Equals(v.mbsVaultName, vaultName, IgnoreCase)
                && string.Equals(v.mbsPath?.TrimEnd('\\'), root, IgnoreCase)) ?? default;
            if (string.IsNullOrWhiteSpace(view.mbsVaultID) || string.IsNullOrWhiteSpace(view.mbsViewID))
                throw SessionUnavailable();
            return (view.mbsVaultName, name, id, root!, view.mbsVaultID, view.mbsViewID);
        }

        private static DesktopPdmSearchItem? Resolve(IEdmVault5 vault, string root, IEdmSearchResult5 hit, string? query)
        {
            var path = hit.Path;
            var documentId = hit.ID;
            var folderId = hit.ParentFolderID;
            if (documentId <= 0 || folderId <= 0 || string.IsNullOrEmpty(path)
                || !path.StartsWith(root + @"\", IgnoreCase)) return null;
            var file = vault.GetFileFromPath(path, out var folder);
            if (file == null || folder == null || file.ID != documentId || folder.ID != folderId
                || !folder.HasRightsEx((int)EdmRightFlags.EdmRight_Read, documentId)) return null;

            var name = file.Name;
            var relative = ReferencePaths.VaultPath(root, folder.LocalPath, name);
            if (relative == null || !string.Equals(root + relative, path, IgnoreCase)
                || (query != null && name.IndexOf(query, IgnoreCase) < 0)) return null;
            return new DesktopPdmSearchItem(documentId, folderId, name, relative, file.CurrentRevision);
        }

        private static InvalidOperationException SessionUnavailable() =>
            new InvalidOperationException("Interactive PDM session unavailable or changed.");
    }
}
