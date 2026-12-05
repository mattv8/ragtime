using System.Collections.Generic;
using System.Linq;

namespace Ragtime.SolidWorks.Core
{
    /// <summary>What the group should be able to do: the connected user, the group and the approved folders.</summary>
    public sealed class PdmAccessGoal
    {
        public string Vault { get; set; } = string.Empty;

        public string ConnectedUser { get; set; } = string.Empty;

        public string GroupName { get; set; } = string.Empty;

        /// <summary>Approved vault folder paths, e.g. <c>\Studio</c>.</summary>
        public IReadOnlyList<string> ApprovedFolders { get; set; } = new string[0];

        /// <summary>True when changes are enabled for the link and at least one folder is approved.</summary>
        public bool Write { get; set; }
    }

    public enum PdmAccessFolderRole
    {
        /// <summary>The vault root folder.</summary>
        Root,

        /// <summary>An approved folder that exists.</summary>
        Approved,

        /// <summary>Any other folder where the group has an explicit row.</summary>
        Other,
    }

    /// <summary>One folder row of the group's permissions as read by the administrator.</summary>
    public sealed class PdmAccessFolderRow
    {
        public int FolderId { get; set; }

        public string VaultPath { get; set; } = string.Empty;

        /// <summary>Managed and unmanaged bits the group has on this folder.</summary>
        public int GroupFlags { get; set; }

        public PdmAccessFolderRole Role { get; set; }
    }

    /// <summary>One workflow state row of the group's permissions as read by the administrator.</summary>
    public sealed class PdmAccessStateRow
    {
        public int StateId { get; set; }

        public string Workflow { get; set; } = string.Empty;

        public string State { get; set; } = string.Empty;

        public bool IsInitial { get; set; }

        public int GroupFlags { get; set; }
    }

    /// <summary>Everything the planner needs, read by the child process as the administrator.</summary>
    public sealed class PdmAccessSnapshot
    {
        public int UserId { get; set; }

        public string UserName { get; set; } = string.Empty;

        /// <summary>Null when the group does not exist yet.</summary>
        public int? GroupId { get; set; }

        public bool IsMember { get; set; }

        public bool Complete { get; set; } = true;

        public List<PdmAccessFolderRow> Folders { get; set; } = new List<PdmAccessFolderRow>();

        public List<PdmAccessStateRow> States { get; set; } = new List<PdmAccessStateRow>();

        public List<string> Notes { get; set; } = new List<string>();
    }

    /// <summary>One planned change. Kind is create_group, folder, state or add_member.</summary>
    public sealed class PdmAccessChange
    {
        public string Kind { get; set; } = string.Empty;

        public string Target { get; set; } = string.Empty;

        /// <summary>Folder or state id; zero for create_group and add_member.</summary>
        public int TargetId { get; set; }

        public int CurrentFlags { get; set; }

        public int NewFlags { get; set; }

        /// <summary>Right names added, in <see cref="PdmAccessRights.Names"/> order.</summary>
        public List<string> Add { get; set; } = new List<string>();

        /// <summary>Right names removed, in <see cref="PdmAccessRights.Names"/> order.</summary>
        public List<string> Remove { get; set; } = new List<string>();
    }

    public sealed class PdmAccessPlan
    {
        public List<PdmAccessChange> Changes { get; set; } = new List<PdmAccessChange>();

        /// <summary>Rows already correct (folders, states and membership).</summary>
        public int Unchanged { get; set; }

        /// <summary>Lowercase hex SHA-256 of the canonical plan text.</summary>
        public string Hash { get; set; } = string.Empty;

        public bool GroupExists { get; set; }

        public bool WriteActivation { get; set; }

        public List<string> Notes { get; set; } = new List<string>();
    }

    /// <summary>The child's answer to one request. Serialized as the result line of the access wire.</summary>
    public sealed class PdmAccessResult
    {
        public PdmAccessPlan Plan { get; set; } = new PdmAccessPlan();

        public bool Applied { get; set; }

        /// <summary>True when a fresh snapshot after apply plans no changes; null when not checked.</summary>
        public bool? Verified { get; set; }
    }

    /// <summary>Managed PDM right bits and their wire names (contract section 1).</summary>
    public static class PdmAccessRights
    {
        public const int Read = 0x1;
        public const int CheckOut = 0x2;
        public const int Add = 0x8;
        public const int ShowWorkingVersions = 0x20000;
        public const int AddFolder = 0x1000000;
        public const int Managed = Read | CheckOut | Add | ShowWorkingVersions | AddFolder;

        private static readonly (int Flag, string Name)[] Table =
        {
            (Read, "read_file_contents"),
            (CheckOut, "check_out_file"),
            (Add, "add_or_rename_file"),
            (ShowWorkingVersions, "show_working_versions"),
            (AddFolder, "add_or_rename_folder"),
        };

        /// <summary>Wire names of the managed bits set in flags, in table order. Unmanaged bits are ignored.</summary>
        public static IReadOnlyList<string> Names(int flags) =>
            Table.Where(entry => (flags & entry.Flag) != 0).Select(entry => entry.Name).ToList();
    }
}
