using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Newtonsoft.Json.Linq;
using Xunit;

namespace Ragtime.SolidWorks.Core.Tests
{
    public class PdmAccessOperationTests
    {
        private sealed class BlockingScript : IScriptRunner
        {
            public readonly ManualResetEventSlim Started = new ManualResetEventSlim();
            public readonly ManualResetEventSlim Release = new ManualResetEventSlim();
            public ScriptRunOutcome Run(ScriptRunRequest request, CancellationToken token)
            {
                Started.Set();
                Release.Wait(token);
                return new ScriptRunOutcome { Status = ScriptRunStatus.Completed };
            }
        }

        private static JObject Arguments() => new JObject { ["admin_user"] = "Admin", ["admin_password"] = "private-secret-value" };

        [Theory]
        [InlineData(1)]
        [InlineData(2)]
        public async Task ReadableProbesWithShortDeadlines(int seconds)
        {
            var h = new Harness();
            h.Pdm.Vault.SeedFile(@"\first");
            var context = TestData.LinkedContext();
            context["deadline_seconds"] = seconds;
            var response = await h.CallAsync("pdm.files.readable",
                new JObject { ["paths"] = new JArray(@"\first") }, context);
            Assert.True((bool)response["ok"]!, response.ToString());
            Assert.Equal("readable", (string?)response["result"]!["items"]![0]!["status"]);
        }

        [Fact]
        public async Task ReadableReservesTwentyPercentForShortDeadline()
        {
            var h = new Harness();
            h.Pdm.Vault.SeedFile(@"\first");
            h.Pdm.Vault.OnCall = (method, count) =>
            {
                if (method == "GetFile" && count == 1) h.Clock.Advance(TimeSpan.FromMilliseconds(801));
            };
            var context = TestData.LinkedContext();
            context["deadline_seconds"] = 1;
            var response = await h.CallAsync("pdm.files.readable",
                new JObject { ["paths"] = new JArray(@"\first", @"\second") }, context);
            Assert.True((bool)response["ok"]!, response.ToString());
            Assert.Equal("readable", (string?)response["result"]!["items"]![0]!["status"]);
            Assert.Equal("unchecked", (string?)response["result"]!["items"]![1]!["status"]);
        }

        [Fact]
        public async Task DateShapedStringsRemainStrings()
        {
            const string date = "2026-12-04T12:34:56Z";
            var admin = new FakePdmAccessAdmin();
            var h = new Harness(accessAdmin: admin);
            var args = Arguments();
            args["admin_password"] = date;
            var response = await h.CallAsync("pdm.access.preview", args, TestData.LinkedContext());
            Assert.True((bool)response["ok"]!, response.ToString());
            Assert.Equal(date, admin.Request!.AdminPassword);
            var request = RequestParser.Parse(TestData.Request("pdm.file.info", new JObject { ["path"] = date }, TestData.LinkedContext()));
            Assert.Equal(JTokenType.String, request.Arguments["path"]!.Type);
            Assert.Equal(date, (string?)request.Arguments["path"]);
        }

        [Fact]
        public async Task PreviewReturnsPlanAndNeverLogsPassword()
        {
            var logs = new List<string>();
            var admin = new FakePdmAccessAdmin { Result = new PdmAccessResult
            {
                Plan = new PdmAccessPlan { Hash = new string('a', 64), Unchanged = 3, WriteActivation = true },
            } };
            var h = new Harness(accessAdmin: admin, hostLog: logs.Add);
            var response = await h.CallAsync("pdm.access.preview", Arguments(), TestData.LinkedContext());
            Assert.True((bool)response["ok"]!, response.ToString());
            Assert.Equal(3, (int)response["result"]!["unchanged"]!);
            Assert.True((bool)response["result"]!["write_activation"]!);
            Assert.Equal(FakePdmVault.VaultName, admin.Request!.Goal.Vault);
            Assert.True(admin.Request.Goal.Write);
            Assert.Single(logs);
            Assert.DoesNotContain("private-secret-value", logs[0]);
            Assert.Contains("outcome ok", logs[0]);
        }

        [Theory]
        [InlineData(false, true)]
        [InlineData(true, false)]
        public async Task PreviewDoesNotRequireWriteAndOnlyEnablesItWithApprovedFolders(bool allowWrite, bool approved)
        {
            var admin = new FakePdmAccessAdmin();
            var h = new Harness(accessAdmin: admin);
            var response = await h.CallAsync("pdm.access.preview", Arguments(),
                TestData.LinkedContext(allowWrite: allowWrite, approved: approved ? new[] { @"\13_Ragtime" } : Array.Empty<string>()));
            Assert.True((bool)response["ok"]!, response.ToString());
            Assert.False(admin.Request!.Goal.Write);
        }

        [Fact]
        public async Task ApplyReleasesSessionAndTimeoutHasUnknownOutcome()
        {
            var admin = new FakePdmAccessAdmin { Result = new PdmAccessResult { Applied = true, Plan = new PdmAccessPlan { WriteActivation = true } } };
            var h = new Harness(accessAdmin: admin);
            var args = Arguments();
            args["plan_hash"] = new string('a', 64);
            var response = await h.CallAsync("pdm.access.apply", args, TestData.LinkedContext());
            Assert.True((bool)response["ok"]!, response.ToString());
            Assert.True((bool)response["result"]!["write_activation"]!);
            Assert.Equal(FakePdmVault.VaultName, h.Pdm.ReleasedVault);
            admin.Failure = new PdmGatewayException(PdmFailureKind.Timeout, "timeout");
            response = await h.CallAsync("pdm.access.apply", args, TestData.LinkedContext());
            Assert.Equal("pdm_access_outcome_unknown", (string?)response["error"]!["code"]);
        }

        [Theory]
        [InlineData(PdmFailureKind.AdminLoginFailed, "pdm_admin_login_failed")]
        [InlineData(PdmFailureKind.AdminNotAuthorized, "pdm_admin_not_authorized")]
        [InlineData(PdmFailureKind.PlanChanged, "pdm_conflict")]
        [InlineData(PdmFailureKind.UserNotFound, "pdm_error")]
        [InlineData(PdmFailureKind.GroupConflict, "pdm_conflict")]
        [InlineData(PdmFailureKind.GroupHasOtherRights, "pdm_conflict")]
        [InlineData(PdmFailureKind.AccessApplyFailed, "pdm_error")]
        [InlineData(PdmFailureKind.Timeout, "operation_timeout")]
        public async Task MapsAdminErrors(PdmFailureKind kind, string code)
        {
            var h = new Harness(accessAdmin: new FakePdmAccessAdmin { Failure = new PdmGatewayException(kind, "failure") });
            var response = await h.CallAsync("pdm.access.preview", Arguments(), TestData.LinkedContext());
            Assert.Equal(code, (string?)response["error"]!["code"]);
        }

        [Fact]
        public async Task ForeignPermissionsHaveSpecificConflictMessage()
        {
            var h = new Harness(accessAdmin: new FakePdmAccessAdmin
            {
                Failure = new PdmGatewayException(PdmFailureKind.GroupHasOtherRights, "failure"),
            });
            var response = await h.CallAsync("pdm.access.preview", Arguments(), TestData.LinkedContext());
            Assert.Equal("pdm_conflict", (string?)response["error"]!["code"]);
            Assert.Equal("group_has_other_permissions", (string?)response["error"]!["details"]!["reason"]);
            Assert.Equal("A PDM group named Ragtime access (mvisnovsky) already exists and has permissions Ragtime doesn't manage. Remove those permissions or rename the group in PDM Administration.",
                (string?)response["error"]!["message"]);
        }

        [Fact]
        public async Task ApplyFailureIncludesSafeDetails()
        {
            var error = new PdmGatewayException(PdmFailureKind.AccessApplyFailed, "ignored", hresult: 5,
                pdmError: "E_FAIL", stage: "state_permissions", memberAdded: false);
            var h = new Harness(accessAdmin: new FakePdmAccessAdmin { Failure = error });
            var args = Arguments();
            args["plan_hash"] = new string('a', 64);
            var response = await h.CallAsync("pdm.access.apply", args, TestData.LinkedContext());
            var details = response["error"]!["details"]!;
            Assert.Equal("0x00000005", (string?)details["hresult"]);
            Assert.Equal("E_FAIL", (string?)details["pdm_error"]);
            Assert.Equal("state_permissions", (string?)details["stage"]);
            Assert.False((bool)details["member_added"]!);
        }

        [Fact]
        public async Task InvalidPasswordIsNeverEchoed()
        {
            var h = new Harness();
            var secret = new string('q', 300);
            var args = Arguments();
            args["admin_password"] = secret;
            var response = await h.CallAsync("pdm.access.preview", args, TestData.LinkedContext());
            Assert.Equal("invalid_arguments", (string?)response["error"]!["code"]);
            Assert.DoesNotContain(secret.Substring(0, 20), response.ToString());
            args["admin_password"] = new JArray("private-secret-value");
            response = await h.CallAsync("pdm.access.preview", args, TestData.LinkedContext());
            Assert.DoesNotContain("private-secret-value", response.ToString());
        }

        [Fact]
        public async Task AccessRequiresLinkAndAdminAndRejectsLongGroup()
        {
            var h = new Harness();
            var response = await h.CallAsync("pdm.access.preview", Arguments(), TestData.Context());
            Assert.Equal("pdm_not_linked", (string?)response["error"]!["code"]);
            response = await h.CallAsync("pdm.access.preview", Arguments(), TestData.LinkedContext());
            Assert.Equal("client_missing", (string?)response["error"]!["details"]!["reason"]);
            h.Pdm.Vault.User = new string('x', 60);
            response = await h.CallAsync("pdm.access.preview", Arguments(), TestData.LinkedContext());
            Assert.Equal("group_name_too_long", (string?)response["error"]!["details"]!["reason"]);
        }

        [Fact]
        public async Task OversizedPlanIsRejected()
        {
            var admin = new FakePdmAccessAdmin { Result = new PdmAccessResult
            {
                Plan = new PdmAccessPlan { Changes = Enumerable.Range(0, 1001).Select(_ => new PdmAccessChange()).ToList() },
            } };
            var h = new Harness(accessAdmin: admin);
            var response = await h.CallAsync("pdm.access.preview", Arguments(), TestData.LinkedContext());
            Assert.Equal("result_too_large", (string?)response["error"]!["code"]);
        }

        [Theory]
        [InlineData(1001, 32768)]
        [InlineData(20, 1024)]
        [InlineData(1, 1)]
        public async Task ApplyReturnsSuccessWithOmittedOversizedChanges(int count, int budget)
        {
            var admin = new FakePdmAccessAdmin { Result = new PdmAccessResult
            {
                Applied = true,
                Plan = new PdmAccessPlan { Changes = Enumerable.Range(0, count)
                    .Select(_ => new PdmAccessChange { Kind = "folder", Target = new string('x', 100) }).ToList() },
            } };
            var h = new Harness(accessAdmin: admin);
            var args = Arguments();
            args["plan_hash"] = new string('a', 64);
            var context = TestData.LinkedContext();
            context["max_result_bytes"] = budget;
            var response = await h.CallAsync("pdm.access.apply", args, context);
            Assert.True((bool)response["ok"]!, response.ToString());
            Assert.True((bool)response["result"]!["applied"]!);
            Assert.Empty((JArray)response["result"]!["changes"]!);
            Assert.Contains("The change list was too long to show.", (JArray)response["result"]!["notes"]!);
        }

        [Fact]
        public async Task PreviewStillRejectsResultOverBudget()
        {
            var admin = new FakePdmAccessAdmin { Result = new PdmAccessResult
            {
                Plan = new PdmAccessPlan { Changes = Enumerable.Range(0, 20)
                    .Select(_ => new PdmAccessChange { Kind = "folder", Target = new string('x', 100) }).ToList() },
            } };
            var h = new Harness(accessAdmin: admin);
            var context = TestData.LinkedContext();
            context["max_result_bytes"] = 1024;
            var response = await h.CallAsync("pdm.access.preview", Arguments(), context);
            Assert.Equal("result_too_large", (string?)response["error"]!["code"]);
        }

        [Fact]
        public async Task ReadableStopsBeforeSafetyMarginAndKeepsEarlierResults()
        {
            var h = new Harness();
            h.Pdm.Vault.SeedFile(@"\first");
            h.Pdm.Vault.OnCall = (method, count) =>
            {
                if (method == "GetFile" && count == 1) h.Clock.Advance(TimeSpan.FromSeconds(89));
            };
            var args = new JObject { ["paths"] = new JArray(@"\first", @"\second") };
            var response = await h.CallAsync("pdm.files.readable", args, TestData.LinkedContext());
            Assert.True((bool)response["ok"]!, response.ToString());
            Assert.Equal("readable", (string?)response["result"]!["items"]![0]!["status"]);
            Assert.Equal("unchecked", (string?)response["result"]!["items"]![1]!["status"]);
        }

        [Fact]
        public async Task ReadableDeduplicatesAndReportsMissing()
        {
            var h = new Harness();
            h.Pdm.Vault.SeedFile(@"\present");
            var args = new JObject { ["paths"] = new JArray(@"\missing", @"\MISSING", @"\present") };
            var response = await h.CallAsync("pdm.files.readable", args, TestData.LinkedContext());
            var items = (JArray)response["result"]!["items"]!;
            Assert.Equal(2, items.Count);
            Assert.Equal("not_found", (string?)items[0]!["status"]);
            Assert.Equal("readable", (string?)items[1]!["status"]);
            Assert.Null(items[0]!["workflow_state"]);
        }

        [Fact]
        public async Task ReadableReportsDeniedErrorAndDeadline()
        {
            var h = new Harness();
            h.Pdm.Vault.FileFailures[@"\denied"] = new PdmGatewayException(PdmFailureKind.Api, "denied", hresult: unchecked((int)0x80040203));
            h.Pdm.Vault.FileFailures[@"\error"] = new PdmGatewayException(PdmFailureKind.Api, "error");
            h.Pdm.Vault.OnCall = (method, count) =>
            {
                if (method == "GetFile" && count == 2) h.Clock.Advance(TimeSpan.FromHours(1));
            };
            var args = new JObject { ["paths"] = new JArray(@"\denied", @"\error", @"\late") };
            var response = await h.CallAsync("pdm.files.readable", args, TestData.LinkedContext());
            Assert.True((bool)response["ok"]!, response.ToString());
            var items = (JArray)response["result"]!["items"]!;
            Assert.Equal("denied", (string?)items[0]!["status"]);
            Assert.Equal("error", (string?)items[1]!["status"]);
            Assert.Equal("unchecked", (string?)items[2]!["status"]);
        }

        [Fact]
        public async Task AccessExcludesScriptsAndOtherAccess()
        {
            var entered = new TaskCompletionSource<bool>();
            var release = new TaskCompletionSource<bool>();
            var admin = new FakePdmAccessAdmin { Wait = () => { entered.SetResult(true); return release.Task; } };
            var h = new Harness(accessAdmin: admin);
            var pending = h.CallAsync("pdm.access.preview", Arguments(), TestData.LinkedContext());
            await entered.Task;
            try
            {
                var second = await h.CallAsync("pdm.access.preview", Arguments(), TestData.LinkedContext());
                Assert.Equal("pdm_access_running", (string?)second["error"]!["details"]!["reasons"]![0]);
                var script = await h.CallAsync("script.run", new JObject(), TestData.Context());
                Assert.Equal("pdm_access_running", (string?)script["error"]!["details"]!["reasons"]![0]);
            }
            finally { release.SetResult(true); }
            await pending;
        }

        [Fact]
        public async Task RunningScriptExcludesAccess()
        {
            var runner = new BlockingScript();
            var h = new Harness(scriptRunner: runner, accessAdmin: new FakePdmAccessAdmin());
            h.Manager.AddBackground("i1");
            var context = TestData.Context();
            context["allow_scripts"] = true;
            var script = Task.Run(() => h.CallAsync("script.run",
                new JObject { ["source"] = "code", ["purpose"] = "test" }, context));
            Assert.True(runner.Started.Wait(TimeSpan.FromSeconds(10)));
            try
            {
                var response = await h.CallAsync("pdm.access.preview", Arguments(), TestData.LinkedContext());
                Assert.Equal("script_running", (string?)response["error"]!["details"]!["reasons"]![0]);
            }
            finally { runner.Release.Set(); }
            await script;
        }
    }
}
