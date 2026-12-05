using System.Linq;
using Xunit;

namespace Ragtime.SolidWorks.Core.Tests
{
    public class PdmAccessPlannerTests
    {
        [Theory]
        [InlineData(true, false, false, true)]
        [InlineData(true, true, true, false)]
        [InlineData(true, false, true, true)]
        [InlineData(false, false, true, false)]
        public void WriteActivationReflectsNewOrNewlyGrantedStateRights(bool write, bool member, bool existingWrite, bool expected)
        {
            var snapshot = new PdmAccessSnapshot { GroupId = member || existingWrite ? 1 : (int?)null, IsMember = member };
            snapshot.States.Add(new PdmAccessStateRow
            {
                StateId = 1, IsInitial = true,
                GroupFlags = PdmAccessRights.Read | (existingWrite ? PdmAccessRights.Add | PdmAccessRights.CheckOut : 0),
            });
            Assert.Equal(expected, PdmAccessPlanner.Plan(new PdmAccessGoal { Write = write }, snapshot).WriteActivation);
        }

        [Fact]
        public void ExistingMemberActivatesWriteWhenOneStateGainsAWriteBit()
        {
            var snapshot = new PdmAccessSnapshot { GroupId = 1, IsMember = true };
            snapshot.States.Add(new PdmAccessStateRow { StateId = 1, IsInitial = true, GroupFlags = PdmAccessRights.Add });
            Assert.True(PdmAccessPlanner.Plan(new PdmAccessGoal { Write = true }, snapshot).WriteActivation);
        }

        [Fact]
        public void NewGroupOrdersChangesAndPreservesUnmanagedRights()
        {
            var goal = new PdmAccessGoal { GroupName = "group", Write = true };
            var snapshot = new PdmAccessSnapshot { UserId = 7, UserName = "user" };
            snapshot.Folders.Add(new PdmAccessFolderRow { FolderId = 2, VaultPath = "\\Z", Role = PdmAccessFolderRole.Approved, GroupFlags = 4 });
            snapshot.Folders.Add(new PdmAccessFolderRow { FolderId = 1, VaultPath = "\\", Role = PdmAccessFolderRole.Root });
            snapshot.States.Add(new PdmAccessStateRow { StateId = 3, Workflow = "W", State = "New", IsInitial = true });

            var plan = PdmAccessPlanner.Plan(goal, snapshot);

            Assert.Equal(new[] { "create_group", "folder", "folder", "state", "add_member" }, plan.Changes.Select(c => c.Kind));
            Assert.Equal("\\", plan.Changes[1].Target);
            Assert.Equal(4 | PdmAccessRights.Managed, plan.Changes[2].NewFlags);
            Assert.Equal(7, plan.Changes.Last().TargetId);
            Assert.Equal(plan.Hash, PdmAccessPlanner.Plan(goal, snapshot).Hash);
            snapshot.UserId++;
            Assert.NotEqual(plan.Hash, PdmAccessPlanner.Plan(goal, snapshot).Hash);
        }

        [Fact]
        public void WriteOffRemovesStaleWriteAndCountsUnchanged()
        {
            var snapshot = new PdmAccessSnapshot { GroupId = 5, IsMember = true };
            snapshot.Folders.Add(new PdmAccessFolderRow { FolderId = 1, VaultPath = "\\",
                Role = PdmAccessFolderRole.Root, GroupFlags = PdmAccessRights.Read | PdmAccessRights.ShowWorkingVersions });
            snapshot.Folders.Add(new PdmAccessFolderRow { FolderId = 2, VaultPath = "\\old",
                Role = PdmAccessFolderRole.Other, GroupFlags = PdmAccessRights.Read | PdmAccessRights.Add | 4 });
            snapshot.States.Add(new PdmAccessStateRow { StateId = 3, Workflow = "W", State = "New",
                IsInitial = true, GroupFlags = PdmAccessRights.Read | PdmAccessRights.CheckOut });

            var plan = PdmAccessPlanner.Plan(new PdmAccessGoal(), snapshot);

            Assert.Equal(2, plan.Unchanged);
            Assert.Equal(2, plan.Changes.Count);
            Assert.Equal(PdmAccessRights.Read | 4, plan.Changes[0].NewFlags);
            Assert.Equal(PdmAccessRights.Read, plan.Changes[1].NewFlags);
        }

        [Fact]
        public void NonInitialStatesLoseWriteEvenWhenWriteEnabled()
        {
            var snapshot = new PdmAccessSnapshot { GroupId = 3, IsMember = true };
            snapshot.States.Add(new PdmAccessStateRow { StateId = 4, Workflow = "W", State = "Released",
                GroupFlags = PdmAccessRights.Read | PdmAccessRights.Add | PdmAccessRights.CheckOut | 4 });
            var plan = PdmAccessPlanner.Plan(new PdmAccessGoal { Write = true }, snapshot);
            Assert.Equal(PdmAccessRights.Read | 4, Assert.Single(plan.Changes).NewFlags);
        }

        [Fact]
        public void HashBindsUnchangedRowsAndGoalInputs()
        {
            var goal = new PdmAccessGoal { Vault = "V", ApprovedFolders = new[] { @"\B", @"\A" } };
            var snapshot = new PdmAccessSnapshot { GroupId = 2, UserId = 1, IsMember = true };
            snapshot.States.Add(new PdmAccessStateRow { StateId = 3, GroupFlags = PdmAccessRights.Read });
            var original = PdmAccessPlanner.Plan(goal, snapshot).Hash;
            Assert.Equal("68a35b99fef71ffe47fafb3404b8e0a93e7f593aafb95deb9170150daf200ff9", original);
            goal.ApprovedFolders = new[] { @"\a", @"\b" };
            Assert.Equal(original, PdmAccessPlanner.Plan(goal, snapshot).Hash);
            snapshot.States[0].GroupFlags |= 4;
            Assert.NotEqual(original, PdmAccessPlanner.Plan(goal, snapshot).Hash);
            snapshot.States[0].GroupFlags &= ~4;
            goal.Write = true;
            Assert.NotEqual(original, PdmAccessPlanner.Plan(goal, snapshot).Hash);
        }

        [Fact]
        public void ExistingGroupOrdersFoldersAndStatesAndAddsOnlyMissingRights()
        {
            var snapshot = new PdmAccessSnapshot { GroupId = 9, UserId = 3, UserName = "user" };
            snapshot.Folders.Add(new PdmAccessFolderRow { FolderId = 3, VaultPath = @"\z", Role = PdmAccessFolderRole.Approved, GroupFlags = PdmAccessRights.Read });
            snapshot.Folders.Add(new PdmAccessFolderRow { FolderId = 2, VaultPath = @"\A", Role = PdmAccessFolderRole.Approved, GroupFlags = PdmAccessRights.Read });
            snapshot.Folders.Add(new PdmAccessFolderRow { FolderId = 1, VaultPath = @"\", Role = PdmAccessFolderRole.Root });
            snapshot.States.Add(new PdmAccessStateRow { StateId = 5, Workflow = "z", State = "A" });
            snapshot.States.Add(new PdmAccessStateRow { StateId = 4, Workflow = "A", State = "b" });
            var plan = PdmAccessPlanner.Plan(new PdmAccessGoal { Write = true }, snapshot);

            Assert.Equal(new[] { @"\", @"\A", @"\z", "A / b", "z / A", "user" }, plan.Changes.Select(c => c.Target));
            Assert.DoesNotContain("read_file_contents", plan.Changes[1].Add);
            Assert.Equal(PdmAccessRights.Managed, plan.Changes[1].NewFlags);
        }
    }
}
