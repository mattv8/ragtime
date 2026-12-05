using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Security.Cryptography;
using System.Text;

namespace Ragtime.SolidWorks.Core
{
    public static class PdmAccessPlanner
    {
        public static PdmAccessPlan Plan(PdmAccessGoal goal, PdmAccessSnapshot snapshot)
        {
            var plan = new PdmAccessPlan { GroupExists = snapshot.GroupId.HasValue, Notes = snapshot.Notes.ToList() };
            if (!plan.GroupExists)
                plan.Changes.Add(new PdmAccessChange { Kind = "create_group", Target = goal.GroupName });

            const int folderWrite = PdmAccessRights.CheckOut | PdmAccessRights.Add | PdmAccessRights.AddFolder;
            const int stateWrite = PdmAccessRights.CheckOut | PdmAccessRights.Add;
            var folderValues = new List<(PdmAccessFolderRow Row, int Next)>();
            var stateValues = new List<(PdmAccessStateRow Row, int Next)>();
            foreach (var row in snapshot.Folders.OrderBy(r => r.Role == PdmAccessFolderRole.Root ? 0 : 1)
                         .ThenBy(r => r.VaultPath, StringComparer.OrdinalIgnoreCase))
            {
                int add = row.Role == PdmAccessFolderRole.Root || (row.Role == PdmAccessFolderRole.Approved && goal.Write)
                    ? PdmAccessRights.Read | PdmAccessRights.ShowWorkingVersions : 0;
                int remove = row.Role == PdmAccessFolderRole.Approved && goal.Write ? 0 : folderWrite;
                if (row.Role == PdmAccessFolderRole.Approved && goal.Write) add |= folderWrite;
                int next = (row.GroupFlags | add) & ~remove;
                folderValues.Add((row, next));
                AddRow(plan, "folder", row.VaultPath, row.FolderId, row.GroupFlags, next);
            }
            foreach (var row in snapshot.States.OrderBy(r => r.Workflow, StringComparer.OrdinalIgnoreCase)
                         .ThenBy(r => r.State, StringComparer.OrdinalIgnoreCase))
            {
                int add = PdmAccessRights.Read | (row.IsInitial && goal.Write ? stateWrite : 0);
                int remove = row.IsInitial && goal.Write ? 0 : stateWrite;
                int next = (row.GroupFlags | add) & ~remove;
                stateValues.Add((row, next));
                AddRow(plan, "state", row.Workflow + " / " + row.State, row.StateId, row.GroupFlags, next);
            }
            if (snapshot.IsMember) plan.Unchanged++;
            else plan.Changes.Add(new PdmAccessChange { Kind = "add_member", Target = snapshot.UserName, TargetId = snapshot.UserId });
            plan.WriteActivation = stateValues.Any(v => (v.Next & stateWrite) != 0)
                && (!snapshot.IsMember || stateValues.Any(v => (v.Next & ~v.Row.GroupFlags & stateWrite) != 0));

            var canonical = new StringBuilder();
            canonical.Append("v1\nvault:").Append(goal.Vault).Append("\nuser:").Append(snapshot.UserId.ToString(CultureInfo.InvariantCulture)).Append('\n');
            canonical.Append("group:").Append(snapshot.GroupId.HasValue
                ? snapshot.GroupId.Value.ToString(CultureInfo.InvariantCulture) : "new:" + goal.GroupName).Append('\n');
            canonical.Append("member:").Append(snapshot.IsMember ? '1' : '0').Append('\n');
            canonical.Append("write:").Append(goal.Write ? '1' : '0').Append('\n');
            canonical.Append("approved:").Append(string.Join("|", goal.ApprovedFolders.Select(p => p.ToLowerInvariant())
                .OrderBy(p => p, StringComparer.Ordinal))).Append('\n');
            foreach (var item in folderValues.OrderBy(v => v.Row.FolderId))
                AppendRow(canonical, "folder", item.Row.FolderId, item.Row.GroupFlags, item.Next);
            foreach (var item in stateValues.OrderBy(v => v.Row.StateId))
                AppendRow(canonical, "state", item.Row.StateId, item.Row.GroupFlags, item.Next);
            using (var sha = SHA256.Create())
                plan.Hash = BitConverter.ToString(sha.ComputeHash(Encoding.UTF8.GetBytes(canonical.ToString())))
                    .Replace("-", "").ToLowerInvariant();
            return plan;
        }

        private static void AppendRow(StringBuilder text, string kind, int id, int current, int next)
        {
            text.Append(kind).Append(':').Append(id.ToString(CultureInfo.InvariantCulture)).Append(':')
                .Append(current.ToString(CultureInfo.InvariantCulture)).Append(':')
                .Append(next.ToString(CultureInfo.InvariantCulture)).Append('\n');
        }

        private static void AddRow(PdmAccessPlan plan, string kind, string target, int id, int current, int next)
        {
            if (next == current)
            {
                plan.Unchanged++;
                return;
            }
            plan.Changes.Add(new PdmAccessChange
            {
                Kind = kind, Target = target, TargetId = id, CurrentFlags = current, NewFlags = next,
                Add = PdmAccessRights.Names(next & ~current).ToList(),
                Remove = PdmAccessRights.Names(current & ~next).ToList(),
            });
        }
    }
}
