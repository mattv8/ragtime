using System;
using System.Collections.Generic;
using System.IO;
using System.Threading;
using Newtonsoft.Json.Linq;
using Xunit;

namespace Ragtime.SolidWorks.Core.Tests
{
    public sealed class DesktopSessionGuardTests
    {
        private const string Part = @"C:\Parts\Sample.sldprt";

        [Fact]
        public void NestedOrUnverifiedJobCannotLaunchCad()
        {
            foreach (var outside in new bool?[] { false, null })
            {
                var app = new Application { OutsideJob = outside };
                Assert.Throws<HostErrorException>(() => Run(app, () => 1));
                Assert.Empty(app.Events);
            }
        }

        [Fact]
        public void UnaffiliatedApplicationReceivesNoCommands()
        {
            var app = new Application { OwnsProcess = false };
            Assert.Throws<HostErrorException>(() => Run(app, () => throw new Exception("Unexpected inspection")));
            Assert.Equal(new[] { "start" }, app.Events);
        }

        [Fact]
        public void OnlyHiddenVerifiedCleanPartMayExit()
        {
            var app = new Application { Session = new FakeSession() };
            Assert.Equal(42, Run(app, () => 42));
            Assert.Single(app.Session.Refs);
            Assert.Empty(app.Session.Open);
            Assert.Equal(1, app.CloseCalls);
            Assert.Equal(new[] { "start", "exit" }, app.Events);
        }

        [Theory]
        [InlineData("occupied")]
        [InlineData("during-preflight")]
        [InlineData("already-open")]
        [InlineData("already-open-warning")]
        public void RefusedOpenNeverClosesAnotherActorsCleanSamePathPart(string scenario)
        {
            var session = new FakeSession();
            var app = new Application { Session = session };
            var checks = new PartChecks();
            void Occupy() => session.Open.Add(new SessionDocumentInfo("Sample", Part, "part", "Default", true, false));
            if (scenario == "occupied") Occupy();
            if (scenario == "during-preflight") checks.OnPreflight = Occupy;
            if (scenario == "already-open") checks.BeforeOpen = Occupy;
            if (scenario == "already-open-warning") session.LoadWarningBits = 0x80;

            Assert.Throws<HostErrorException>(() =>
                DesktopCadLifetime.Run(app, Part, CancellationToken.None, ownership => Inspect(session, checks, ownership: ownership)));
            Assert.Single(session.Open);
            Assert.Equal(0, app.CloseCalls);
            Assert.Equal(new[] { "start", "preserve" }, app.Events);
            Assert.Empty(session.Refs);
            if (scenario == "already-open") Assert.True(checks.WasAlreadyOpen);
            if (scenario is "occupied" or "during-preflight") Assert.DoesNotContain(nameof(session.OpenReadOnlySilent), session.Calls);
        }

        [Fact]
        public void FailedOpenWithNoReceiptCannotIssueAnyCloseOrExit()
        {
            var app = new Application { Session = new FakeSession() };
            var checks = new PartChecks { BeforeOpen = () => throw new IOException() };
            Assert.Throws<IOException>(() => DesktopCadLifetime.Run(app, Part, CancellationToken.None,
                ownership => Inspect(app.Session, checks, ownership: ownership)));
            Assert.Equal(0, app.CloseCalls);
            Assert.Equal(new[] { "start", "preserve" }, app.Events);
        }

        [Fact]
        public void SamePathReplacementAfterSuccessfulInspectionIsNotOwned()
        {
            var app = new Application { Session = new FakeSession() };
            Assert.Throws<HostErrorException>(() => Run(app, () =>
            {
                app.Session.Open.Clear();
                app.Session.Open.Add(new SessionDocumentInfo("Sample", Part, "part", "Default", true, false));
                return 42;
            }));
            Assert.Single(app.Session.Open);
            Assert.Equal(0, app.CloseCalls);
            Assert.Equal(new[] { "start", "preserve" }, app.Events);
        }

        [Theory]
        [InlineData(true, true)]
        [InlineData(false, true)]
        [InlineData(true, false)]
        public void DirtyOrNewlyVisibleApplicationIsPreservedOnReturn(bool visible, bool dirty)
        {
            var app = new Application();
            Assert.Throws<HostErrorException>(() => Run(app, () =>
            {
                app.Interactive = visible;
                app.Dirty = dirty;
                return 42;
            }));
            Assert.Equal(new[] { "start", "preserve" }, app.Events);
        }

        [Fact]
        public void CancellationAfterInteractionPreservesUnsavedWork()
        {
            using var cancel = new CancellationTokenSource();
            var app = new Application();
            Assert.Throws<OperationCanceledException>(() => Run(app, () =>
            {
                app.Interactive = app.Dirty = true;
                cancel.Cancel();
                return 42;
            }, cancel.Token));
            Assert.Equal(new[] { "start", "preserve" }, app.Events);
        }

        [Theory]
        [InlineData("empty")]
        [InlineData("visible")]
        [InlineData("occupied")]
        [InlineData("unknown")]
        [InlineData("foreign")]
        public void CancellationBeforeRegistrationOnlyRecoversTheProvenEmptyProcess(string mode)
        {
            using var cancel = new CancellationTokenSource();
            var app = new Application { OwnsProcess = false, Session = new FakeSession() };
            app.OnLaunch = () =>
            {
                cancel.Cancel();
                cancel.Token.ThrowIfCancellationRequested();
            };
            var attempts = 0;
            var clock = new FakeClock();
            app.OnRegistration = () => DesktopCadLifetime.RecoverRegistration(() =>
            {
                if (++attempts < 3) return false;
                app.OwnsProcess = mode != "foreign";
                app.Interactive = mode == "visible";
                app.Unreadable = mode == "unknown";
                if (mode == "occupied") app.Session.Open.Add(new SessionDocumentInfo("Other", Part, "part", "Default", true, false));
                return app.OwnsProcess;
            }, clock, delay => clock.Advance(TimeSpan.FromMilliseconds(delay)));
            Assert.Throws<OperationCanceledException>(() => Run(app, () => throw new Exception("Unexpected work"), cancel.Token));
            Assert.Contains("recover", app.Events);
            Assert.True(attempts >= 3);
            Assert.InRange(clock.Now, 400L, 5000L);
            Assert.Equal(0, app.CloseCalls);
            if (mode == "empty") Assert.Contains("exit", app.Events);
            else Assert.DoesNotContain("exit", app.Events);
            if (mode == "foreign") Assert.DoesNotContain("preserve", app.Events);
            if (mode is "occupied" or "visible" or "unknown") Assert.Contains("preserve", app.Events);
        }

        [Fact]
        public void AnAbsentRotEntryExhaustsOnlyTheIndependentRecoveryBudget()
        {
            var clock = new FakeClock();
            var attempts = 0;
            Assert.False(DesktopCadLifetime.RecoverRegistration(() =>
            {
                attempts++;
                return false;
            }, clock, delay => clock.Advance(TimeSpan.FromMilliseconds(delay))));
            Assert.InRange(clock.Now, 1L, 5000L);
            Assert.InRange(attempts, 2, 25);
        }

        [Fact]
        public void ParentLossOrComFailureNeverClosesAnUnverifiedApplication()
        {
            var app = new Application();
            Assert.Throws<EndOfStreamException>(() => Run(app, () =>
            {
                app.Unreadable = true;
                throw new EndOfStreamException();
            }));
            Assert.Equal(new[] { "start", "preserve" }, app.Events);
        }

        [Fact]
        public void DirtyOnFinalRecheckCancelsExit()
        {
            var app = new Application { DirtyOnFinalCheck = true };
            Assert.Throws<HostErrorException>(() => Run(app, () => 42));
            Assert.Equal(new[] { "start", "preserve" }, app.Events);
        }

        [Fact]
        public void IfCadRetainsAnUnsavedDocumentAtCloseItDoesNotReceiveExit()
        {
            var app = new Application { DirtyOnClose = true };
            Assert.Throws<HostErrorException>(() => Run(app, () => 42));
            Assert.Equal(new[] { "start", "preserve" }, app.Events);
        }

        private static int Run(Application app, Func<int> work, CancellationToken token = default)
        {
            var session = app.Session ?? new FakeSession();
            return DesktopCadLifetime.Run(app, Part, token, ownership =>
            {
                Inspect(session, new PartChecks(), token, ownership);
                return work();
            });
        }

        private sealed class Application : IDesktopCadApplication
        {
            public FakeSession? Session { get; set; }
            public Action? OnLaunch { get; set; }
            public Func<bool>? OnRegistration { get; set; }
            public bool? OutsideJob { get; set; } = true;
            public bool OwnsProcess { get; set; } = true;
            public bool Interactive { get; set; }
            public bool Dirty { get; set; }
            public bool Unreadable { get; set; }
            public bool DirtyOnFinalCheck { get; set; }
            public bool DirtyOnClose { get; set; }
            public int CloseCalls { get; private set; }
            public List<string> Events { get; } = new List<string>();
            private int _checks;
            private bool _closed;

            public void Start(CancellationToken token)
            {
                Events.Add("start");
                OnLaunch?.Invoke();
            }
            public bool RecoverStartup()
            {
                Events.Add("recover");
                return OnRegistration?.Invoke() ?? false;
            }
            public void Preserve() => Events.Add("preserve");
            public void RequestExit() => Events.Add("exit");
            public void CloseCleanDocuments(DesktopPartOwnership ownership)
            {
                CloseCalls++;
                if (DirtyOnClose) Dirty = true;
                _closed = !Dirty;
                if (_closed) Session?.Open.Clear();
            }
            public IReadOnlyList<SessionDocumentInfo> Documents()
            {
                if (Unreadable) throw new IOException();
                if (Session != null) return Session.ListOpenDocuments();
                if (_closed) return Array.Empty<SessionDocumentInfo>();
                if (DirtyOnFinalCheck && ++_checks > 1) Dirty = true;
                return new[] { new SessionDocumentInfo("Sample", Part, "part", "Default", true, Dirty) };
            }
        }

        [Theory]
        [InlineData("unknown")]
        [InlineData("malformed")]
        [InlineData("vault")]
        [InlineData("table")]
        [InlineData("invalid-file")]
        [InlineData("configuration")]
        [InlineData("load-references")]
        [InlineData("update-table")]
        public void UnverifiedPartsAreRefusedBeforeAnyDocumentOpen(string issue)
        {
            var session = new FakeSession();
            var checks = new PartChecks();
            switch (issue)
            {
                case "unknown": checks.Proof.ReferenceCount = null; break;
                case "malformed": checks.Proof.References = "unexpected"; break;
                case "vault": checks.Proof.References = new[] { "base", @"C:\Vault\base.sldprt" }; break;
                case "table": checks.Proof.References = new[] { "table", @"C:\Data\table.xlsx" }; break;
                case "invalid-file": checks.Proof.VersionHistory = null; break;
                case "configuration": checks.Proof.ConfigurationCount = 0; break;
                case "load-references": checks.Proof.ExternalLoadingDisabled = false; break;
                case "update-table": checks.Proof.AutomaticTableUpdatesDisabled = false; break;
            }
            Assert.Throws<HostErrorException>(() => Inspect(session, checks));
            Assert.DoesNotContain(nameof(session.OpenReadOnlySilent), session.Calls);
        }

        [Fact]
        public void VerifiedClosedPartWithZeroDependenciesDoesNotRequireAnAllocatedEmptyArray()
        {
            var session = new FakeSession();
            var checks = new PartChecks();
            Assert.Null(checks.Proof.References);
            Assert.Equal(3, (int)Inspect(session, checks)["feature_count"]!);
            Assert.Single(session.Open);
        }

        [Fact]
        public void ParentLostDuringPreflightDoesNotOpenTheDocument()
        {
            using var stop = new CancellationTokenSource();
            var session = new FakeSession();
            var checks = new PartChecks { OnPreflight = stop.Cancel };
            Assert.Throws<OperationCanceledException>(() => Inspect(session, checks, stop.Token));
            Assert.Empty(session.Open);
        }

        private static JObject Inspect(FakeSession session, PartChecks checks, CancellationToken cancellation = default,
            DesktopPartOwnership? ownership = null)
        {
            var request = DesktopRequest.Parse(WireJson.Compact(new JObject
            {
                ["protocol"] = 1,
                ["id"] = Guid.NewGuid().ToString(),
                ["operation"] = "model.summary",
                ["arguments"] = new JObject(),
                ["context"] = new JObject { ["desktop"] = 1, ["account"] = "fixture", ["document"] = Part, ["identity"] = new string('a', 64) },
            }), "fixture");
            return DesktopPart.Inspect(request, session, new Deadline(30, new SystemMonotonicClock()), Path.GetTempPath(), checks, cancellation, ownership);
        }
    }

    internal sealed class PartChecks : IDesktopPartChecks
    {
        private Func<bool>? _isCurrent;
        public Action? OnPreflight { get; set; }
        public Action? BeforeOpen { get; set; }
        public bool WasAlreadyOpen { get; private set; }
        public DesktopPartEvidence Proof { get; } = new DesktopPartEvidence
        {
            ExternalLoadingDisabled = true,
            AutomaticTableUpdatesDisabled = true,
            ReferenceCount = 0,
            ConfigurationCount = 1,
            Configurations = new[] { "Default" },
            ActiveConfiguration = "Default",
            VersionHistory = new[] { "17000[1]" },
        };

        public DesktopPartEvidence ReadClosed(string path)
        {
            OnPreflight?.Invoke();
            return Proof;
        }
        public SessionDocumentInfo OpenSelected(ISolidWorksSession session, string path, Deadline deadline)
        {
            BeforeOpen?.Invoke();
            var part = session.OpenReadOnlySilent(path, null, deadline);
            WasAlreadyOpen = part.WasAlreadyOpen;
            _isCurrent = () =>
            {
                var documents = session.ListOpenDocuments();
                return documents.Count == 1 && ReferenceEquals(documents[0], part);
            };
            return part;
        }

        public Func<bool> VerifyLoaded(DocumentRef part) => _isCurrent ?? throw new InvalidOperationException();
    }
}
