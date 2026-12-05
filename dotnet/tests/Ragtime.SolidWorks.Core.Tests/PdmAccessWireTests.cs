using System;
using System.Collections.Generic;
using Xunit;

namespace Ragtime.SolidWorks.Core.Tests
{
    public class PdmAccessWireTests
    {
        private const string Password = "Secret-Pass-9f2";

        private static PdmAccessRequest Request(PdmAccessMode mode = PdmAccessMode.Apply) => new PdmAccessRequest
        {
            Mode = mode,
            Vault = "HAM-PDM",
            AdminUser = "Admin",
            AdminPassword = Password,
            PlanHash = mode == PdmAccessMode.Apply ? new string('a', 64) : null,
            Goal = new PdmAccessGoal
            {
                Vault = "HAM-PDM",
                ConnectedUser = "ragtime",
                GroupName = "Ragtime access (ragtime)",
                ApprovedFolders = new[] { "\\Studio", "\\Viro" },
                Write = true,
            },
        };

        private static PdmAccessResult Result() => new PdmAccessResult
        {
            Applied = true,
            Verified = true,
            Plan = new PdmAccessPlan
            {
                Unchanged = 12,
                Hash = new string('b', 64),
                GroupExists = false,
                WriteActivation = true,
                Notes = new List<string> { "Approved folder \\20_Old no longer exists; it was skipped." },
                Changes = new List<PdmAccessChange>
                {
                    new PdmAccessChange
                    {
                        Kind = "create_group",
                        Target = "Ragtime access (ragtime)",
                    },
                    new PdmAccessChange
                    {
                        Kind = "folder",
                        Target = "\\",
                        TargetId = 1,
                        CurrentFlags = 0,
                        NewFlags = PdmAccessRights.Read | PdmAccessRights.ShowWorkingVersions,
                        Add = new List<string> { "read_file_contents", "show_working_versions" },
                    },
                    new PdmAccessChange
                    {
                        Kind = "add_member",
                        Target = "ragtime",
                        TargetId = 7,
                    },
                },
            },
        };

        [Fact]
        public void RequestRoundTripsEveryField()
        {
            var line = PdmAccessWire.WriteRequest(Request());
            var back = PdmAccessWire.ReadRequest(line);

            Assert.Equal(PdmAccessMode.Apply, back.Mode);
            Assert.Equal("HAM-PDM", back.Vault);
            Assert.Equal("Admin", back.AdminUser);
            Assert.Equal(Password, back.AdminPassword);
            Assert.Equal(new string('a', 64), back.PlanHash);
            Assert.Equal("ragtime", back.Goal.ConnectedUser);
            Assert.Equal("HAM-PDM", back.Goal.Vault);
            Assert.Equal("Ragtime access (ragtime)", back.Goal.GroupName);
            Assert.Equal(new[] { "\\Studio", "\\Viro" }, back.Goal.ApprovedFolders);
            Assert.True(back.Goal.Write);
        }

        [Fact]
        public void SnapshotCompletenessRoundTrips()
        {
            var snapshot = new PdmAccessSnapshot { Complete = false };
            var json = Newtonsoft.Json.JsonConvert.SerializeObject(snapshot);
            Assert.False(Newtonsoft.Json.JsonConvert.DeserializeObject<PdmAccessSnapshot>(json)!.Complete);
            Assert.True(new PdmAccessSnapshot().Complete);
        }

        [Fact]
        public void DateShapedPasswordRoundTripsUnchanged()
        {
            var request = Request();
            request.AdminPassword = "2026-12-04T12:34:56Z";
            Assert.Equal(request.AdminPassword, PdmAccessWire.ReadRequest(PdmAccessWire.WriteRequest(request)).AdminPassword);
        }

        [Fact]
        public void RequestUsesSnakeCaseWordsOnOneLine()
        {
            var line = PdmAccessWire.WriteRequest(Request(PdmAccessMode.Preview));

            Assert.DoesNotContain("\n", line);
            Assert.Contains("\"mode\":\"preview\"", line);
            Assert.Contains("\"admin_password\":", line);
            Assert.Contains("\"approved_folders\":", line);
            Assert.Contains("\"plan_hash\":null", line);
        }

        [Fact]
        public void RequestToStringHidesThePassword()
        {
            Assert.DoesNotContain(Password, Request().ToString());
        }

        [Fact]
        public void ResultRoundTripsIncludingNullVerified()
        {
            var back = PdmAccessWire.ReadResult(PdmAccessWire.WriteResult(Result()));

            Assert.True(back.Applied);
            Assert.Equal(true, back.Verified);
            Assert.Equal(12, back.Plan.Unchanged);
            Assert.Equal(new string('b', 64), back.Plan.Hash);
            Assert.False(back.Plan.GroupExists);
            Assert.True(back.Plan.WriteActivation);
            Assert.Equal(3, back.Plan.Changes.Count);
            Assert.Equal("folder", back.Plan.Changes[1].Kind);
            Assert.Equal(PdmAccessRights.Read | PdmAccessRights.ShowWorkingVersions, back.Plan.Changes[1].NewFlags);
            Assert.Equal(new[] { "read_file_contents", "show_working_versions" }, back.Plan.Changes[1].Add);
            Assert.Equal(7, back.Plan.Changes[2].TargetId);
            Assert.Single(back.Plan.Notes);

            var unverified = Result();
            unverified.Verified = null;
            Assert.Null(PdmAccessWire.ReadResult(PdmAccessWire.WriteResult(unverified)).Verified);
        }

        [Theory]
        [InlineData(PdmFailureKind.AdminLoginFailed)]
        [InlineData(PdmFailureKind.AdminNotAuthorized)]
        [InlineData(PdmFailureKind.PlanChanged)]
        [InlineData(PdmFailureKind.UserNotFound)]
        [InlineData(PdmFailureKind.AccessApplyFailed)]
        [InlineData(PdmFailureKind.GroupHasOtherRights)]
        [InlineData(PdmFailureKind.Api)]
        public void ErrorRoundTripsEveryField(PdmFailureKind kind)
        {
            var error = new PdmGatewayException(kind, "The step failed.", hresult: unchecked((int)0x80040203),
                pdmError: "E_EDM_PERMISSION_DENIED", stage: "folder_permissions", memberAdded: false);

            var back = PdmAccessWire.ReadError(PdmAccessWire.WriteError(error));

            Assert.Equal(kind, back.Kind);
            Assert.Equal("The step failed.", back.Message);
            Assert.Equal(unchecked((int)0x80040203), back.HResultCode);
            Assert.Equal("E_EDM_PERMISSION_DENIED", back.PdmError);
            Assert.Equal("folder_permissions", back.Stage);
            Assert.Equal(false, back.MemberAdded);
        }

        [Fact]
        public void ErrorWithoutOptionalFieldsRoundTrips()
        {
            var line = PdmAccessWire.WriteError(new PdmGatewayException(PdmFailureKind.AdminNotAuthorized, "No rights."));

            var back = PdmAccessWire.ReadError(line);

            Assert.Equal(PdmFailureKind.AdminNotAuthorized, back.Kind);
            Assert.Null(back.HResultCode);
            Assert.Null(back.PdmError);
            Assert.Null(back.Stage);
            Assert.Null(back.MemberAdded);
        }

        [Fact]
        public void ErrorLineUsesSnakeCaseKindName()
        {
            var line = PdmAccessWire.WriteError(new PdmGatewayException(PdmFailureKind.AdminLoginFailed, "Refused."));

            Assert.DoesNotContain("\n", line);
            Assert.Contains("\"kind\":\"admin_login_failed\"", line);
        }

        [Fact]
        public void ResultAndErrorLinesNeverContainThePassword()
        {
            var request = Request();
            var lines = new[]
            {
                PdmAccessWire.WriteResult(Result()),
                PdmAccessWire.WriteError(new PdmGatewayException(PdmFailureKind.AdminLoginFailed,
                    "PDM refused the administrator login.", hresult: 5, pdmError: "E_ACCESSDENIED")),
                PdmAccessWire.WriteError(new PdmGatewayException(PdmFailureKind.AccessApplyFailed,
                    "Applying failed.", stage: "add_member", memberAdded: true)),
            };

            foreach (var line in lines)
            {
                Assert.DoesNotContain(request.AdminPassword, line);
            }
        }

        [Fact]
        public void NamesReturnsManagedBitsInTableOrder()
        {
            var all = PdmAccessRights.Names(PdmAccessRights.Managed);

            Assert.Equal(
                new[] { "read_file_contents", "check_out_file", "add_or_rename_file", "show_working_versions", "add_or_rename_folder" },
                all);
        }

        [Fact]
        public void ManagedIsTheOrOfTheFiveRights()
        {
            Assert.Equal(0x102000B, PdmAccessRights.Managed);
        }

        [Fact]
        public void NamesIgnoresUnmanagedBitsAndEmptyFlags()
        {
            Assert.Empty(PdmAccessRights.Names(0));
            Assert.Empty(PdmAccessRights.Names(0x4));
            Assert.Equal(
                new[] { "add_or_rename_file", "add_or_rename_folder" },
                PdmAccessRights.Names(PdmAccessRights.Add | PdmAccessRights.AddFolder | 0x4));
        }

        [Theory]
        [InlineData("")]
        [InlineData("not json")]
        [InlineData("null")]
        [InlineData("[1,2]")]
        public void MalformedLinesThrowFormatException(string line)
        {
            Assert.Throws<FormatException>(() => PdmAccessWire.ReadResult(line));
            Assert.Throws<FormatException>(() => PdmAccessWire.ReadError(line));
            Assert.Throws<FormatException>(() => PdmAccessWire.ReadRequest(line));
        }

        [Fact]
        public void UnknownModeIsRejected()
        {
            Assert.Throws<FormatException>(() =>
                PdmAccessWire.ReadRequest("{\"mode\":\"delete\",\"vault\":\"v\",\"admin_user\":\"a\",\"admin_password\":\"p\",\"goal\":{}}"));
        }

        [Fact]
        public void ErrorLineWithoutErrorBodyIsRejected()
        {
            Assert.Throws<FormatException>(() => PdmAccessWire.ReadError(PdmAccessWire.WriteResult(Result())));
            Assert.Throws<FormatException>(() => PdmAccessWire.ReadError("{\"error\":{\"message\":\"x\"}}"));
        }
    }
}
