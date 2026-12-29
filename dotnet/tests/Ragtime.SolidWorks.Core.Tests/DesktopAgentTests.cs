using System;
using System.Collections.Generic;
using System.IO;
using Newtonsoft.Json.Linq;
using Xunit;

namespace Ragtime.SolidWorks.Core.Tests
{
    public sealed class DesktopAgentTests
    {
        private const string Account = "S-1-5-21-1";
        private const string Part = @"C:\Parts\Sample.sldprt";
        private static readonly string Identity = new string('a', 64);

        private static JObject Frame(string operation, JObject? arguments = null)
        {
            var context = new JObject { ["account"] = Account, ["desktop"] = 1 };
            if (operation.StartsWith("model.") || operation == "documents.list")
            {
                context["document"] = Part;
                context["identity"] = Identity;
            }
            if (operation.StartsWith("pdm.") && operation != "pdm.status")
            {
                context["vault"] = "Alpha";
                context["identity"] = Identity;
            }
            return new JObject
            {
                ["protocol"] = 1,
                ["id"] = Guid.NewGuid().ToString(),
                ["operation"] = operation,
                ["arguments"] = arguments ?? new JObject(),
                ["context"] = context,
            };
        }

        private static DesktopRequest Parse(JObject frame) => DesktopRequest.Parse(WireJson.Compact(frame), Account);

        [Fact]
        public void AgentHelloAdvertisesOnlyTheDesktopCapabilities()
        {
            var hello = DesktopRequest.Hello(Account, "1.2.3");
            Assert.Equal(Account, (string?)hello["account"]);
            Assert.Equal(1, (int)hello["desktop"]!);
            var names = hello["capabilities"]!.ToObject<string[]>()!;
            Assert.Contains("pdm.references", names);
            Assert.Contains("model.export", names);
            Assert.DoesNotContain("script.run", names);
            Assert.DoesNotContain("document.open", names);
        }

        [Fact]
        public void EveryAdvertisedOperationIsAdmittedByOneCatalogAndVaultReadsRequireConnection()
        {
            foreach (var name in DesktopRequest.Capabilities.ToObject<string[]>()!)
            {
                Assert.True(DesktopRequestPolicy.Allows(name), name);
                var args = name switch
                {
                    "model.export" => new JObject { ["format"] = "step" },
                    "pdm.search" => new JObject { ["query"] = "part" },
                    "pdm.lookup" or "pdm.references" => new JObject { ["document_id"] = 7, ["folder_id"] = 2 },
                    _ => new JObject(),
                };
                var frame = Frame(name, args);
                var request = Parse(frame);
                if (name is "pdm.search" or "pdm.lookup" or "pdm.references")
                {
                    Assert.Throws<HostErrorException>(() => new DesktopConnection().Admit(request));
                    frame["context"] = Frame("status")["context"];
                    Assert.Throws<HostErrorException>(() => Parse(frame));
                }
                else new DesktopConnection().Admit(request);
            }
        }

        [Fact]
        public void VaultQueriesUseUtf16CodeUnits()
        {
            var pair = char.ConvertFromUtf32(0x10400);
            var prefix = string.Concat(System.Linq.Enumerable.Repeat(pair, 127));
            Parse(Frame("pdm.search", new JObject { ["query"] = prefix + "x" }));
            Assert.Throws<HostErrorException>(() => Parse(Frame("pdm.search", new JObject { ["query"] = prefix + pair })));
        }

        [Theory]
        [InlineData("pdm.file.checkout", "{}")]
        [InlineData("script.run", "{}")]
        [InlineData("document.open", "{}")]
        [InlineData("pdm.search", "{\"query\":\"*\"}")]
        [InlineData("pdm.search", "{\"query\":\"x\",\"limit\":26}")]
        [InlineData("pdm.lookup", "{\"document_id\":7,\"folder_id\":false}")]
        [InlineData("pdm.references", "{\"document_id\":7}")]
        [InlineData("model.preview", "{\"document\":\"doc-2\"}")]
        [InlineData("model.export", "{\"format\":\"native\"}")]
        [InlineData("model.export", "{\"format\":\"step\",\"path\":\"output\"}")]
        [InlineData("status", "{\"connect\":true}")]
        public void DesktopAdmissionIsClosed(string operation, string arguments)
        {
            Assert.Throws<HostErrorException>(() => Parse(Frame(operation, JObject.Parse(arguments))));
        }

        [Fact]
        public void NoConfusedDeputyBetweenProbeConnectAndRead()
        {
            var frame = Frame("pdm.search", new JObject { ["query"] = "hinge" });
            var context = (JObject)frame["context"]!;
            Assert.False(Parse(frame).Connect);
            context["connect"] = true;
            Assert.Throws<HostErrorException>(() => Parse(frame));
            frame["operation"] = "pdm.status";
            frame["arguments"] = new JObject();
            Assert.True(Parse(frame).Connect);
            context["allow_write"] = true;
            Assert.Throws<HostErrorException>(() => Parse(frame));
            context.Remove("allow_write");
            context["account"] = "S-1-5-21-2";
            Assert.Throws<HostErrorException>(() => Parse(frame));
            context["account"] = Account;
            context.Remove("identity");
            Assert.Throws<HostErrorException>(() => Parse(frame));
        }

        [Fact]
        public void RejectsWrongVersionOrDuplicateFields()
        {
            var frame = Frame("status");
            var duplicate = WireJson.Compact(frame).Replace("\"protocol\":1", "\"protocol\":2,\"protocol\":1");
            Assert.Throws<HostErrorException>(() => DesktopRequest.Parse(duplicate, Account));
            frame["protocol"] = 2;
            Assert.Throws<HostErrorException>(() => Parse(frame));
        }

        [Fact]
        public void DesktopWireRejectsReadsBeforeConnectAndNeverReconnects()
        {
            var connection = new DesktopConnection();
            var read = Frame("pdm.search", new JObject { ["query"] = "hinge" });
            Assert.Throws<HostErrorException>(() => connection.Admit(Parse(read)));
            var connect = Frame("pdm.status");
            connect["context"] = read["context"]!.DeepClone();
            connect["context"]!["connect"] = true;
            connection.Admit(Parse(connect));
            connection.Admit(Parse(read));
            Assert.Throws<HostErrorException>(() => connection.Admit(Parse(connect)));
            Assert.Throws<HostErrorException>(() => connection.Admit(Parse(Frame("model.summary"))));
            read["context"]!["vault"] = "Beta";
            Assert.Throws<HostErrorException>(() => connection.Admit(Parse(read)));
        }

        [Fact]
        public void DesktopViewFingerprintCannotCrossUsersVaultsOrViews()
        {
            var scope = DesktopConnection.Fingerprint(Account, "Alpha", "vault-id", "view-id", "root", "7");
            Assert.NotEqual(scope, DesktopConnection.Fingerprint("other", "Alpha", "vault-id", "view-id", "root", "7"));
            Assert.NotEqual(scope, DesktopConnection.Fingerprint(Account, "Beta", "vault-id", "view-id", "root", "7"));
            Assert.NotEqual(scope, DesktopConnection.Fingerprint(Account, "Alpha", "vault-id", "view-2", "root", "7"));
            Assert.NotEqual(scope, DesktopConnection.Fingerprint(Account, "Alpha", "vault-id", "view-id", "root", "8"));
            Assert.Throws<HostErrorException>(() => DesktopConnection.Fingerprint(Account, "Alpha", "", "view-id", "root", "7"));
        }

        [Fact]
        public void MissingOrUnusableApiGivesOneRepairActionWithoutLeakingLoaderDetails()
        {
            var request = Parse(Frame("status"));
            var absent = HostError.Coded(ErrorCodes.VersionNotInstalled, "private path");
            var first = DesktopConnection.Failure(request, "1.0.0", absent, 1);
            var broken = HostError.Coded("solidworks_not_installed", "private DLL name");
            var second = DesktopConnection.Failure(request, "1.0.0", broken, 1);
            Assert.Equal("solidworks_not_installed", (string?)first["error"]!["code"]);
            Assert.True(JToken.DeepEquals(first["error"], second["error"]));
            Assert.Contains("repair", (string)first["error"]!["message"]!, StringComparison.OrdinalIgnoreCase);
            Assert.DoesNotContain("private", first.ToString());
        }

        [Fact]
        public void ResponseScrubsUnexpectedErrorsAndPrivatePaths()
        {
            var request = Parse(Frame("status"));
            var reply = DesktopConnection.Failure(request, "1.0.0", new IOException("secret folder"), 1);
            Assert.Equal(request.Id, (string?)reply["id"]);
            Assert.Equal("solidworks_error", (string?)reply["error"]!["code"]);
            Assert.DoesNotContain("secret folder", reply.ToString());
            var denied = HostError.Coded("pdm_access_denied", "private folder");
            reply = DesktopConnection.Failure(Parse(Frame("pdm.status")), "1.0.0", denied, 1);
            Assert.Equal("pdm_access_denied", (string?)reply["error"]!["code"]);
            Assert.DoesNotContain("private folder", reply.ToString());
        }

        [Fact]
        public void SummaryReadsOnlyANewReadOnlyPartWithoutReturningPaths()
        {
            var session = new FakeSession();
            var result = Inspect(session, Frame("model.summary"));
            Assert.Equal(3, (int)result["feature_count"]!);
            Assert.Equal(1, (int)result["solid_body_count"]!);
            Assert.Null(result["path"]);
            Assert.Equal(Identity, (string?)result["identity"]);
            Assert.Equal(Part, Assert.Single(session.Refs).Path);
        }

        [Fact]
        public void RefusesAttachedOccupiedOrIncompleteSession()
        {
            var attached = new FakeSession { IsAttached = true };
            Assert.Throws<HostErrorException>(() => Inspect(attached, Frame("model.summary")));
            Assert.Empty(attached.Calls);
            var occupied = new FakeSession();
            occupied.Open.Add(new SessionDocumentInfo("Other", @"C:\Other.sldprt", "part", "Default", false, true));
            Assert.Throws<HostErrorException>(() => Inspect(occupied, Frame("model.summary")));
            Assert.Empty(occupied.Closed);
            var incomplete = new FakeSession { MissingReferences = { "absent.sldprt" } };
            Assert.Throws<HostErrorException>(() => Inspect(incomplete, Frame("model.summary")));
            Assert.Empty(incomplete.Refs);
            var unresolvedBase = new FakeSession { LoadWarningBits = 0x40 };
            Assert.Throws<HostErrorException>(() => Inspect(unresolvedBase, Frame("model.summary")));
            Assert.Empty(unresolvedBase.Refs);
            var guarded = new FakeSession { LoadWarningBits = 0x4 };
            Assert.Equal(3, (int)Inspect(guarded, Frame("model.summary"))["feature_count"]!);
        }

        private static JObject Inspect(FakeSession session, JObject frame) =>
            DesktopPart.Inspect(Parse(frame), session, new Deadline(30, new SystemMonotonicClock()), Path.GetTempPath(), new PartChecks());

        [Fact]
        public void ExportUsesGeneratedNameInPrivateWorkDirectoryAndHasNoCompanionFiles()
        {
            var path = Directory.CreateTempSubdirectory();
            try
            {
                var request = Parse(Frame("model.export", new JObject { ["format"] = "step" }));
                var result = DesktopPart.Inspect(request, new FakeSession(), new Deadline(30, new SystemMonotonicClock()), path.FullName, new PartChecks());
                var file = Assert.Single(path.GetFiles());
                Assert.Equal("export:step", File.ReadAllText(file.FullName));
                Assert.Equal(file.FullName, (string?)result["path"]);
                Assert.Equal(file.Length, (long)result["size_bytes"]!);
                Assert.Equal("step", (string?)result["format"]);
            }
            finally { path.Delete(true); }
        }

        [Fact]
        public void TransferRequiresTheExactPrivateGeneratedFileAndDigest()
        {
            using var content = new MemoryStream(new byte[] { 97, 98, 99 });
            var metadata = new JObject
            {
                ["path"] = Path.Combine("work", "export-" + new string('a', 32) + ".step"),
                ["size_bytes"] = 3,
                ["format"] = "step",
                ["sha256"] = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            };
            var request = Parse(Frame("model.export", new JObject { ["format"] = "step" }));
            var expected = (string)metadata["path"]!;
            Assert.Equal(expected, DesktopPart.TransferPath(request, metadata, "work"));
            metadata["path"] = Path.Combine("work", "..", expected);
            Assert.Throws<HostErrorException>(() => DesktopPart.TransferPath(request, metadata, "work"));
            metadata["path"] = Path.Combine("work", "export-" + new string('a', 32) + ".exe");
            Assert.Throws<HostErrorException>(() => DesktopPart.TransferPath(request, metadata, "work"));
            Assert.Equal(new byte[] { 97, 98, 99 }, DesktopPart.ReadArtifact(metadata, content));
            content.Position = 0;
            metadata["sha256"] = new string('0', 64);
            Assert.Throws<HostErrorException>(() => DesktopPart.ReadArtifact(metadata, content));
            metadata["size_bytes"] = 64 * 1024 * 1024;
            Assert.Throws<HostErrorException>(() => DesktopPart.ReadArtifact(metadata, content));
        }

        [Fact]
        public void LiveResultsNeverCrossVaultAndAccountBoundaries()
        {
            var vault = new VaultFixture();
            var request = Parse(Frame("pdm.search", new JObject { ["query"] = "part" }));
            var result = DesktopVaultReader.Execute(request, vault);
            Assert.Equal("Alpha", (string?)result["vault"]);
            Assert.Equal(7, (int)result["items"]![0]!["document_id"]!);
            Assert.True((bool)result["incomplete"]!);
            Assert.DoesNotContain("Restricted", result.ToString());
            vault.Identity = new string('b', 64);
            Assert.Throws<HostErrorException>(() => DesktopVaultReader.Execute(request, vault));
            vault.Identity = Identity;
            vault.Vault = "Beta";
            Assert.Throws<HostErrorException>(() => DesktopVaultReader.Execute(request, vault));
        }

        [Fact]
        public void RenameBetweenEnumerationAndFirstRefreshCannotReturnAnUnrelatedHit()
        {
            var request = Parse(Frame("pdm.search", new JObject { ["query"] = "part" }));
            var vault = new VaultFixture { Renamed = true };
            var result = DesktopVaultReader.Execute(request, vault);
            Assert.Empty((JArray)result["items"]!);
            Assert.True((bool)result["incomplete"]!);
            Assert.DoesNotContain("unrelated", result.ToString());
        }

        [Theory]
        [InlineData("pdm.search")]
        [InlineData("pdm.lookup")]
        [InlineData("pdm.references")]
        public void RechecksIdentityAndFileRightsBeforePublication(string operation)
        {
            var args = operation == "pdm.search" ? new JObject { ["query"] = "part" } :
                new JObject { ["document_id"] = 7, ["folder_id"] = 2 };
            var request = Parse(Frame(operation, args));
            var vault = new VaultFixture { RevokeAfterRead = true };
            Assert.Throws<HostErrorException>(() => DesktopVaultReader.Execute(request, vault));
            vault = new VaultFixture { SignOutAfterRead = true };
            Assert.Throws<HostErrorException>(() => DesktopVaultReader.Execute(request, vault));
        }

        [Fact]
        public void ReferencesRequireIndependentLiveRightsOnEachChild()
        {
            var request = Parse(Frame("pdm.references", new JObject { ["document_id"] = 7, ["folder_id"] = 2 }));
            var result = DesktopVaultReader.Execute(request, new VaultFixture());
            var item = Assert.Single((JArray)result["items"]!);
            Assert.Equal(8, (int)item["document_id"]!);
            Assert.Equal(3, (int)item["folder_id"]!);
            Assert.True((bool)result["incomplete"]!);
        }

        [Fact]
        public void ATruncatedReferenceListNeverClaimsToBeCompleteEvenWithDuplicateChildren()
        {
            var request = Parse(Frame("pdm.references", new JObject { ["document_id"] = 7, ["folder_id"] = 2 }));
            var result = DesktopVaultReader.Execute(request, new VaultFixture { DuplicateReferences = true });
            Assert.Single((JArray)result["items"]!);
            Assert.True((bool)result["incomplete"]!);
        }

        private sealed class VaultFixture : IDesktopVault
        {
            public string Vault { get; set; } = "Alpha";
            public string Identity { get; set; } = DesktopAgentTests.Identity;
            public bool RevokeAfterRead { get; set; }
            public bool SignOutAfterRead { get; set; }
            public bool DuplicateReferences { get; set; }
            public bool Renamed { get; set; }
            private bool _revoked;

            public string CheckIdentity() => Identity;

            public IEnumerable<IDesktopSearchHit> Search(string query, int limit) =>
                new[]
                {
                    new DesktopFile(new DesktopFileKey(7, 2), "part.sldprt", @"\Models\part.sldprt", 1, "A", "Released"),
                    new DesktopFile(new DesktopFileKey(9, 3), "Restricted.sldprt", @"\Models\Restricted.sldprt", 1, "A", "Released"),
                };

            public IEnumerable<DesktopFileKey> References(DesktopFileKey parent, int version) =>
                DuplicateReferences ? System.Linq.Enumerable.Repeat(new DesktopFileKey(8, 3), 30)
                    : new[] { new DesktopFileKey(8, 3), new DesktopFileKey(9, 3) };

            public DesktopFile? Read(DesktopFileKey key)
            {
                if (_revoked || key.DocumentId == 9) return null;
                if (Renamed) return new DesktopFile(key, "unrelated.sldprt", @"\Models\unrelated.sldprt", 1, "A", "Released");
                if (RevokeAfterRead) _revoked = true;
                if (SignOutAfterRead) Identity = "";
                return new DesktopFile(key, "part.sldprt", @"\Models\part.sldprt", 1, "A", "Released");
            }
        }
    }
}
