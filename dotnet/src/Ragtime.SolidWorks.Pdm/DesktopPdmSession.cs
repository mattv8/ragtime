using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Runtime.InteropServices;
using EPDM.Interop.epdm;
using Newtonsoft.Json.Linq;
using Ragtime.SolidWorks.Core;

namespace Ragtime.SolidWorks.Pdm
{
    /// <summary>Lifetime is one private STA connection. No session is shared with the server or another vault.</summary>
    public sealed class DesktopPdmSession : IDesktopVault, IDisposable
    {
        private readonly IEdmVault5 _client;
        private readonly string _account;
        private readonly string _user;

        private DesktopPdmSession(IEdmVault5 client, string account, string vault, string user)
        {
            _client = client;
            _account = account;
            _user = user;
            Vault = vault;
        }

        public string Vault { get; }

        public static JObject Status(string account)
        {
            var client = Create();
            try
            {
                var views = new JArray();
                foreach (var view in SignedIn(client))
                {
                    var id = ((IEdmVault11)client).GetLoggedInWindowsUserID(view.mbsVaultName);
                    if (id <= 0) continue;
                    views.Add(new JObject
                    {
                        ["vault"] = view.mbsVaultName,
                        ["user"] = "PDM user #" + id.ToString(CultureInfo.InvariantCulture),
                        ["identity"] = Scope(account, view, id),
                    });
                }
                return new JObject { ["vaults"] = views };
            }
            finally { Marshal.ReleaseComObject(client); }
        }

        public static DesktopPdmSession Connect(string account, DesktopRequest request)
        {
            if (!request.Connect || request.Vault == null) throw SignedOut();
            var client = Create();
            try
            {
                var view = SignedIn(client).SingleOrDefault(v => v.mbsVaultName == request.Vault);
                if (view.mbLoggedIn == 0) throw SignedOut();
                var id = ((IEdmVault11)client).GetLoggedInWindowsUserID(view.mbsVaultName);
                if (id <= 0) throw SignedOut();
                if (Scope(account, view, id) != request.Identity) throw Changed();

                // Explicit Connect only. A sign-out during attach can cause the native client to ask again.
                client.LoginAuto(view.mbsVaultName, 0);
                if (!client.IsLoggedIn) throw SignedOut();
                var user = ((IEdmUserMgr5)client).GetLoggedInUser();
                if (user == null || user.ID != id || string.IsNullOrWhiteSpace(user.Name)) throw Changed();
                var session = new DesktopPdmSession(client, account, view.mbsVaultName, user.Name);
                if (session.CheckIdentity() != request.Identity) throw Changed();
                return session;
            }
            catch
            {
                Marshal.ReleaseComObject(client);
                throw;
            }
        }

        public JObject ConnectedView() => new JObject { ["vault"] = Vault, ["user"] = _user, ["identity"] = CheckIdentity() };

        public string CheckIdentity()
        {
            if (!_client.IsLoggedIn || ((IEdmVault11)_client).GetLoggedInWindowsUserID(Vault) <= 0) throw SignedOut();
            try
            {
                var session = DesktopPdmSearch.RequireSession(_client, Vault, _user);
                return DesktopConnection.Fingerprint(_account, session.Vault, session.VaultId, session.ViewId,
                    session.Root, session.UserId.ToString(CultureInfo.InvariantCulture));
            }
            catch (InvalidOperationException) { throw Changed(); }
        }

        public IEnumerable<IDesktopSearchHit> Search(string query, int limit) =>
            DesktopPdmSearch.Search(_client, Vault, _user, query, limit).Items;

        public DesktopFile? Read(DesktopFileKey key)
        {
            var file = Resolve(key, out var path);
            if (file == null || file.CurrentVersion <= 0) return null;
            return new DesktopFile(key, file.Name, path!, file.CurrentVersion, file.CurrentRevision, file.CurrentState?.Name);
        }

        public IEnumerable<DesktopFileKey> References(DesktopFileKey parent, int version)
        {
            var file = Resolve(parent, out _);
            if (file == null || file.CurrentVersion != version) throw HostError.Coded("pdm_access_denied", "File unavailable.");
            var root = file.GetReferenceTree(parent.FolderId, version);
            if (root == null || root.FileID != parent.DocumentId || root.FolderID != parent.FolderId)
                throw HostError.Coded(ErrorCodes.PdmError, "Reference root unavailable.");
            string project = string.Empty;
            var position = root.GetFirstChildPosition(ref project, true, false, version);
            while (!position.IsNull)
            {
                var child = root.GetNextChild(position);
                yield return new DesktopFileKey(child.FileID, child.FolderID);
            }
        }

        private IEdmFile5? Resolve(DesktopFileKey key, out string? path)
        {
            path = null;
            if (key.DocumentId <= 0 || key.FolderId <= 0) return null;
            var folder = _client.GetObject(EdmObjectType.EdmObject_Folder, key.FolderId) as IEdmFolder5;
            if (folder == null) return null;
            folder.Refresh();
            if (folder.ID != key.FolderId || !folder.HasRightsEx((int)EdmRightFlags.EdmRight_Read, key.DocumentId)) return null;
            var file = _client.GetObject(EdmObjectType.EdmObject_File, key.DocumentId) as IEdmFile5;
            if (file == null) return null;
            file.Refresh();
            if (file.ID != key.DocumentId || folder.GetFile(file.Name)?.ID != key.DocumentId) return null;
            path = ReferencePaths.VaultPath(_client.RootFolderPath.TrimEnd('\\'), folder.LocalPath, file.Name);
            return path == null ? null : file;
        }

        /// <summary>Vault cache files cannot acquire rights through the standalone part picker.</summary>
        public static void RequireOutsideVault(string path)
        {
            if (!PdmClientRegistry.IsInstalled()) return;
            var client = Create();
            try
            {
                foreach (var view in PdmClientProbe.ReadViews(client))
                {
                    if (string.IsNullOrWhiteSpace(view.Root) || path.StartsWith(view.Root + "\\", StringComparison.OrdinalIgnoreCase))
                        throw HostError.Coded("selection_changed", "Choose a local standalone part.");
                }
            }
            finally { Marshal.ReleaseComObject(client); }
        }

        public void Dispose() => Marshal.ReleaseComObject(_client);

        private static IEdmVault5 Create()
        {
            try { return PdmClientProbe.CreateVault(); }
            catch (PdmGatewayException) { throw HostError.Coded("client_missing", "PDM client unavailable."); }
        }

        private static IEnumerable<EdmViewInfo> SignedIn(IEdmVault5 client)
        {
            ((IEdmVault11)client).GetVaultViews(out var views, true);
            return (views ?? Array.Empty<EdmViewInfo>()).Where(v => v.mbLoggedIn != 0);
        }

        private static string Scope(string account, EdmViewInfo view, int id) =>
            DesktopConnection.Fingerprint(account, view.mbsVaultName, view.mbsVaultID, view.mbsViewID,
                view.mbsPath.TrimEnd('\\'), id.ToString(CultureInfo.InvariantCulture));

        private static HostErrorException SignedOut() => HostError.Coded("pdm_signed_out", "Sign in to PDM.");
        private static HostErrorException Changed() => HostError.Coded("pdm_identity_changed", "Select the vault again.");
    }
}
