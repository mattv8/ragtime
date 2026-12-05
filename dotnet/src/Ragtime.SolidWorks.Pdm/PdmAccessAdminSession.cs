using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Runtime.InteropServices;
using EPDM.Interop.epdm;
using Ragtime.SolidWorks.Core;

namespace Ragtime.SolidWorks.Pdm
{
    /// <summary>An administrator session confined to its creating STA thread.</summary>
    public sealed class PdmAccessAdminSession : IDisposable
    {
        private readonly IEdmVault5 _vault;
        private readonly IEdmUserMgr9 _users;
        private bool _folderRowsComplete = true;

        private PdmAccessAdminSession(IEdmVault5 vault, IEdmUserMgr9 users)
        {
            _vault = vault;
            _users = users;
        }

        public static PdmAccessAdminSession Open(string vaultName, string user, ref string password)
        {
            IEdmVault5 vault = new EdmVault5();
            try
            {
                try { ((IEdmVault13)vault).LoginEx(user, password, vaultName, 0); }
                catch (COMException error)
                {
                    string? name = null;
                    try { name = ((IEdmVault13)vault).GetErrorName(error.ErrorCode); } catch (Exception) { }
                    throw new PdmGatewayException(PdmFailureKind.AdminLoginFailed, "PDM refused the administrator login.", hresult: error.ErrorCode, pdmError: name);
                }
                finally { password = string.Empty; }

                var users = (IEdmUserMgr9)(object)((IEdmVault13)vault).CreateUtility(EdmUtility.EdmUtil_UserMgr);
                try
                {
                    var admin = users.GetLoggedInUser();
                    try
                    {
                        if (!((IEdmUser7)admin).HasSysRightEx(EdmSysPerm.EdmSysPerm_EditUserMgr))
                            throw new PdmGatewayException(PdmFailureKind.AdminNotAuthorized, "This PDM account cannot manage users and permissions.");
                    }
                    finally { Release(admin); }
                    return new PdmAccessAdminSession(vault, users);
                }
                catch { Release(users); throw; }
            }
            catch { Release(vault); throw; }
        }

        public PdmAccessSnapshot ReadSnapshot(PdmAccessGoal goal) => ReadSnapshot(goal, true);

        private PdmAccessSnapshot ReadSnapshot(PdmAccessGoal goal, bool checkOtherRights)
        {
            try { return ReadSnapshotCore(goal, checkOtherRights); }
            catch (COMException error) { throw PdmErrors.Api("read PDM permissions", error); }
        }

        private PdmAccessSnapshot ReadSnapshotCore(PdmAccessGoal goal, bool checkOtherRights)
        {
            _folderRowsComplete = true;
            object userName = goal.ConnectedUser;
            var user = _users.GetUser(ref userName);
            if (user == null)
                throw new PdmGatewayException(PdmFailureKind.UserNotFound, $"The connected vault user {goal.ConnectedUser} was not found in the vault's user list.");
            var snapshot = new PdmAccessSnapshot();
            try { snapshot.UserId = user.ID; snapshot.UserName = user.Name; }
            finally { Release(user); }

            object groupName = goal.GroupName;
            var group = _users.GetUserGroup(ref groupName);
            try
            {
                if (group != null)
                {
                    snapshot.GroupId = group.ID;
                    var pos = group.GetFirstUserPosition();
                    try
                    {
                        while (!pos.IsNull)
                        {
                            var member = group.GetNextUser(pos);
                            try
                            {
                                if (member.ID != snapshot.UserId)
                                    throw new PdmGatewayException(PdmFailureKind.GroupConflict, $"A PDM group named {goal.GroupName} already exists and has other members.");
                                snapshot.IsMember = true;
                            }
                            finally { Release(member); }
                        }
                    }
                    finally { Release(pos); }
                    if (checkOtherRights)
                    {
                        try
                        {
                            foreach (EdmSysPerm permission in Enum.GetValues(typeof(EdmSysPerm)))
                                if (permission != EdmSysPerm.EdmSysPerm_None && ((IEdmUserGroup6)group).HasSysRightEx(permission))
                                    throw OtherRights();
                        }
                        catch (COMException) { MarkIncomplete(snapshot); }
                    }
                }

                var folders = new Dictionary<int, PdmAccessFolderRow>();
                var root = _vault.RootFolder;
                try { AddFolder(folders, root, "\\", PdmAccessFolderRole.Root, snapshot, checkOtherRights); }
                finally { Release(root); }
                foreach (var path in goal.ApprovedFolders)
                {
                    IEdmFolder5? folder;
                    try { folder = _vault.GetFolderFromPath(_vault.RootFolderPath.TrimEnd('\\') + path); }
                    catch (COMException error) when (PdmErrors.IsNotFound(error)) { folder = null; }
                    if (folder == null) { snapshot.Notes.Add($"Approved folder {path} no longer exists; it was skipped."); continue; }
                    try { AddFolder(folders, folder, path, PdmAccessFolderRole.Approved, snapshot, checkOtherRights); }
                    finally { Release(folder); }
                }
                if (snapshot.GroupId.HasValue)
                {
                    try
                    {
                        _users.GetFolderPermissions(snapshot.GroupId.Value, EdmObjectType.EdmObject_UserGroup, 0, (int)EdmGetPermFlag.EdmGetPerm_OnlyExplicitlySet, out var rows);
                        foreach (var row in rows ?? new EdmFolderPermission[0])
                        {
                            if (checkOtherRights && (row.mlEdmRightFlag & ~PdmAccessRights.Managed) != 0) throw OtherRights();
                            if (folders.ContainsKey(row.mlFolderID)) continue;
                            var folder = (IEdmFolder5)_vault.GetObject(EdmObjectType.EdmObject_Folder, row.mlFolderID);
                            try
                            {
                                var path = folder.LocalPath.Substring(_vault.RootFolderPath.TrimEnd('\\').Length);
                                folders[row.mlFolderID] = new PdmAccessFolderRow { FolderId = row.mlFolderID, VaultPath = path, Role = PdmAccessFolderRole.Other, GroupFlags = row.mlEdmRightFlag };
                            }
                            finally { Release(folder); }
                        }
                    }
                    catch (COMException) { MarkIncomplete(snapshot); snapshot.Notes.Add("Older write grants could not be listed."); }
                }
                snapshot.Folders.AddRange(folders.Values);
                try { ReadStates(snapshot, checkOtherRights); }
                catch (COMException) when (snapshot.GroupId.HasValue && checkOtherRights) { MarkIncomplete(snapshot); }
                return snapshot;
            }
            finally { Release(group); }
        }

        private void AddFolder(Dictionary<int, PdmAccessFolderRow> folders, IEdmFolder5 folder, string path, PdmAccessFolderRole role, PdmAccessSnapshot snapshot, bool checkOtherRights)
        {
            if (folders.ContainsKey(folder.ID)) return;
            var flags = 0;
            if (snapshot.GroupId.HasValue)
            {
                try
                {
                    _users.GetFolderPermissions(snapshot.GroupId.Value, EdmObjectType.EdmObject_UserGroup, folder.ID, (int)EdmGetPermFlag.EdmGetPerm_OnlyExplicitlySet, out var rows);
                    if (checkOtherRights && (rows ?? new EdmFolderPermission[0]).Any(row => (row.mlEdmRightFlag & ~PdmAccessRights.Managed) != 0)) throw OtherRights();
                    flags = (rows ?? new EdmFolderPermission[0]).Where(row => row.mlFolderID == folder.ID).Select(row => row.mlEdmRightFlag).FirstOrDefault();
                }
                catch (COMException) { MarkIncomplete(snapshot); }
            }
            folders.Add(folder.ID, new PdmAccessFolderRow { FolderId = folder.ID, VaultPath = path, Role = role, GroupFlags = flags });
        }

        private void ReadStates(PdmAccessSnapshot snapshot, bool checkOtherRights)
        {
            var manager = (IEdmWorkflowMgr6)(object)((IEdmVault13)_vault).CreateUtility(EdmUtility.EdmUtil_WorkflowMgr);
            try
            {
                var workflows = manager.GetFirstWorkflowPosition();
                try
                {
                    while (!workflows.IsNull)
                    {
                        var workflow = manager.GetNextWorkflow(workflows);
                        try
                        {
                            var initial = workflow.InitialState;
                            int initialId;
                            try { initialId = initial.ID; } finally { Release(initial); }
                            var states = workflow.GetFirstStatePosition();
                            try
                            {
                                while (!states.IsNull)
                                {
                                    var state = workflow.GetNextState(states);
                                    try
                                    {
                                        var flags = 0;
                                        if (snapshot.GroupId.HasValue)
                                        {
                                            try
                                            {
                                                _users.GetStatePermissions(snapshot.GroupId.Value, EdmObjectType.EdmObject_UserGroup, state.ID, out var rows);
                                                if (checkOtherRights && (rows ?? new EdmStatePermission[0]).Any(row => (row.mlEdmRightFlag & ~PdmAccessRights.Managed) != 0)) throw OtherRights();
                                                flags = (rows ?? new EdmStatePermission[0]).Where(row => row.mlStateID == state.ID).Select(row => row.mlEdmRightFlag).FirstOrDefault();
                                            }
                                            catch (COMException) { MarkIncomplete(snapshot); }
                                        }
                                        snapshot.States.Add(new PdmAccessStateRow { StateId = state.ID, Workflow = workflow.Name, State = state.Name, IsInitial = state.ID == initialId, GroupFlags = flags });
                                    }
                                    finally { Release(state); }
                                }
                            }
                            finally { Release(states); }
                            if (snapshot.GroupId.HasValue && checkOtherRights)
                                CheckTransitions(workflow, snapshot);
                        }
                        finally { Release(workflow); }
                    }
                }
                finally { Release(workflows); }
            }
            finally { Release(manager); }
        }

        private void CheckTransitions(IEdmWorkflow6 workflow, PdmAccessSnapshot snapshot)
        {
            try
            {
                var positions = workflow.GetFirstTransitionPosition();
                try
                {
                    while (!positions.IsNull)
                    {
                        var transition = workflow.GetNextTransition(positions);
                        try
                        {
                            _users.GetTransitionPermissions(snapshot.GroupId!.Value, EdmObjectType.EdmObject_UserGroup, transition.ID, out var rows);
                            if ((rows ?? new EdmTransitionPermission[0]).Any(row => row.mlEdmRightFlag != 0)) throw OtherRights();
                        }
                        finally { Release(transition); }
                    }
                }
                finally { Release(positions); }
            }
            catch (COMException) { MarkIncomplete(snapshot); }
        }

        private void MarkIncomplete(PdmAccessSnapshot snapshot)
        {
            _folderRowsComplete = false;
            snapshot.Complete = false;
            const string note = "The group's existing permissions could not be fully listed.";
            if (!snapshot.Notes.Contains(note)) snapshot.Notes.Add(note);
        }

        private static PdmGatewayException OtherRights() =>
            new PdmGatewayException(PdmFailureKind.GroupHasOtherRights, "The PDM group has permissions Ragtime does not manage.");

        public void Apply(PdmAccessPlan plan, PdmAccessSnapshot snapshot, PdmAccessGoal goal)
        {
            if (!_folderRowsComplete)
                throw new PdmGatewayException(PdmFailureKind.AccessApplyFailed, "Older write grants could not be listed.", stage: "snapshot", memberAdded: false);
            var createdNew = false;
            var groupId = snapshot.GroupId ?? CreateGroup(goal, out createdNew);
            if (!snapshot.GroupId.HasValue)
            {
                PdmAccessSnapshot created;
                try { created = ReadSnapshot(goal, !createdNew); }
                catch (PdmGatewayException error) when (error.Kind == PdmFailureKind.GroupHasOtherRights) { throw; }
                catch (PdmGatewayException error)
                {
                    throw new PdmGatewayException(PdmFailureKind.AccessApplyFailed, "PDM could not verify the new group.", hresult: error.HResultCode, pdmError: error.PdmError, stage: "snapshot", memberAdded: false);
                }
                catch (Exception)
                {
                    throw new PdmGatewayException(PdmFailureKind.AccessApplyFailed, "PDM could not verify the new group.", stage: "snapshot", memberAdded: false);
                }
                if (created.GroupId != groupId || !_folderRowsComplete)
                    throw new PdmGatewayException(PdmFailureKind.AccessApplyFailed, "PDM could not verify the new group.", stage: "snapshot", memberAdded: false);
                created.GroupId = null;
                if (!string.Equals(PdmAccessPlanner.Plan(goal, created).Hash, plan.Hash, StringComparison.Ordinal))
                    throw new PdmGatewayException(PdmFailureKind.PlanChanged, "The vault changed since the preview.");
            }
            var stage = "folder_permissions";
            var memberAdded = false;
            try
            {
                var folders = plan.Changes.Where(c => c.Kind == "folder").Select(c => new EdmFolderPermission { mlFolderID = c.TargetId, mlOwnerID = groupId, meOwnerType = EdmObjectType.EdmObject_UserGroup, mlEdmRightFlag = c.NewFlags }).ToArray();
                if (folders.Length != 0) _users.SetFolderPermissions(folders);
                stage = "state_permissions";
                var states = plan.Changes.Where(c => c.Kind == "state").Select(c => new EdmStatePermission { mlStateID = c.TargetId, mlOwnerID = groupId, meOwnerType = EdmObjectType.EdmObject_UserGroup, mlEdmRightFlag = c.NewFlags }).ToArray();
                if (states.Length != 0) _users.SetStatePermissions(states);
                stage = "add_member";
                if (plan.Changes.Any(c => c.Kind == "add_member"))
                {
                    object id = groupId;
                    var group = _users.GetUserGroup(ref id);
                    try { ((IEdmUserGroup6)group).AddMembers(new[] { snapshot.UserId }); memberAdded = true; }
                    finally { Release(group); }
                }
            }
            catch (COMException error) { throw new PdmGatewayException(PdmFailureKind.AccessApplyFailed, "PDM could not apply permissions.", hresult: error.ErrorCode, pdmError: ErrorName(error.ErrorCode), stage: stage, memberAdded: memberAdded); }
        }

        private int CreateGroup(PdmAccessGoal goal, out bool createdNew)
        {
            createdNew = false;
            var groups = new[] { new EdmGroupData2 { mbsName = goal.GroupName, mbsDescription = $"Created by Ragtime for {goal.ConnectedUser}: read access to the vault and changes in approved folders.", mlFlags = (int)EdmGroupDataFlags.Edmgdf_GetInterface, moMembers = new int[0], moSysPerms = new EdmSysPerm[0] } };
            int? hresult = null;
            try
            {
                var args = new object[] { groups };
                _users.GetType().InvokeMember("AddGroups2", BindingFlags.InvokeMethod, null, _users, args, new[] { new ParameterModifier(1) { [0] = true } }, null, null);
                var result = (EdmGroupData2[])args[0];
                try
                {
                    if (result.Length == 1 && result[0].mhStatus == 0 && result[0].mlGroupID != 0) { createdNew = true; return result[0].mlGroupID; }
                    if (result.Length == 1 && result[0].mhStatus != 0) hresult = result[0].mhStatus;
                }
                finally { foreach (var item in result) Release(item.mpoGroup); }
            }
            catch (Exception error)
            {
                while (error is TargetInvocationException && error.InnerException != null) error = error.InnerException;
                hresult = error.HResult;
            }
            try
            {
                object name = goal.GroupName;
                var group = _users.GetUserGroup(ref name);
                if (group != null) { try { return group.ID; } finally { Release(group); } }
            }
            catch (Exception) { }
            throw new PdmGatewayException(PdmFailureKind.AccessApplyFailed, "PDM could not create the group.", hresult: hresult, pdmError: hresult.HasValue ? ErrorName(hresult.Value) : null, stage: "create_group", memberAdded: false);
        }

        private string? ErrorName(int hresult)
        {
            try { return ((IEdmVault13)_vault).GetErrorName(hresult); }
            catch (Exception) { return null; }
        }

        public void Dispose() { Release(_users); Release(_vault); }

        private static void Release(object? value)
        {
            if (value != null && Marshal.IsComObject(value)) Marshal.ReleaseComObject(value);
        }
    }
}
