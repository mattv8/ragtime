using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using Newtonsoft.Json.Linq;
using Xunit;

namespace Ragtime.SolidWorks.Core.Tests
{
    /// <summary>document.copy through the processor: folder, file list, limits, cleanup and routing (contract §5.5).</summary>
    [Collection("WindowsDirectoryPins")]
    public class DocumentCopyTests : IDisposable
    {
        private const string AssemblyPath = @"C:\Models\Asm.sldasm";

        private readonly string _work = Path.Combine(Path.GetTempPath(), "ragtime-sw-copy-" + Guid.NewGuid().ToString("N"));

        public DocumentCopyTests() => Directory.CreateDirectory(_work);

        public void Dispose()
        {
            if (Directory.Exists(_work))
            {
                Directory.Delete(_work, recursive: true);
            }
        }

        private string CopiesRoot => Path.Combine(_work, "copies");

        /// <summary>A harness with the assembly open as doc-1 in background instance i1.</summary>
        private async Task<Harness> OpenedHarness(string? workFolder = null, System.Action<FakeSession>? seed = null)
        {
            var h = new Harness(workFolder: workFolder ?? _work);
            h.Manager.AddBackground("i1");
            seed?.Invoke(h.Manager.SessionFor("i1"));
            Assert.True((bool)(await h.CallAsync("document.open", Harness.Args(("path", Harness.S(AssemblyPath)))))["ok"]!);
            return h;
        }

        private static JObject Copy(Harness h, JObject? arguments = null) =>
            h.CallAsync("document.copy", arguments ?? Harness.Args(("document", Harness.S("doc-1")))).GetAwaiter().GetResult();

        [WindowsFact]
        public async Task UnavailableClosedSourceDriveIsReportedBeforeInstanceStartup()
        {
            var present = DriveInfo.GetDrives().Select(drive => char.ToUpperInvariant(drive.Name[0])).ToHashSet();
            var absent = Enumerable.Range('D', 'Z' - 'D' + 1).Select(value => (char)value).FirstOrDefault(letter => !present.Contains(letter));
            if (absent == default) return;
            var path = absent + @":\Models\part.sldprt";
            var h = new Harness(workFolder: _work);
            var result = await h.CallAsync("document.copy", Harness.Args(("document", Harness.S(path))));
            Assert.Equal("solidworks_error", (string?)result["error"]!["code"]);
            Assert.Equal("drive_unavailable", (string?)result["error"]!["details"]!["reason"]);
            Assert.Equal("source_guard", (string?)result["error"]!["details"]!["phase"]);
            Assert.Empty(h.Manager.Deadlines);
        }

        [Fact]
        public async Task FullCopyOfClosedPathUsesBackgroundSessionWithoutOpeningDocument()
        {
            var path = AssemblyPath;
            var h = new Harness(workFolder: _work);
            h.Manager.AddBackground("i1");

            var result = await h.CallAsync("document.copy", Harness.Args(("document", Harness.S(path))));

            Assert.True((bool)result["ok"]!);
            var session = h.Manager.SessionFor("i1");
            Assert.Equal(path, session.CopyRequests.Single().Document.Path);
            Assert.Same(h.Manager.Deadlines.Last(), session.CopyRequests.Single().Deadline);
            Assert.DoesNotContain("OpenReadOnlySilent", session.Calls);
        }

        [Theory]
        [InlineData(@"\\server\share\model.sldasm")]
        [InlineData(@"C:\Models\model.slddrw")]
        [InlineData("relative.sldprt")]
        public async Task InvalidClosedPathsAreRejectedBeforeInstanceCall(string path)
        {
            var h = new Harness(workFolder: _work);
            var result = await h.CallAsync("document.copy", Harness.Args(("document", Harness.S(path))));
            Assert.Equal("invalid_arguments", (string?)result["error"]!["code"]);
            Assert.Empty(h.Manager.Deadlines);
        }

        [Fact]
        public async Task ClosedPathInAttachModeDoesNotAttach()
        {
            var h = new Harness(workFolder: _work);
            var result = await h.CallAsync("document.copy", Harness.Args(("document", Harness.S(AssemblyPath))),
                TestData.Context(mode: "attach"));
            Assert.Equal("document_not_open", (string?)result["error"]!["code"]);
            Assert.Empty(h.Manager.Deadlines);
        }

        [Fact]
        public async Task CopyReturnsTheFolderTopPathAndEveryFileInsideTheCopiesTree()
        {
            var h = await OpenedHarness();

            var response = await h.CallAsync("document.copy", Harness.Args(("document", Harness.S("doc-1"))));

            Assert.True((bool)response["ok"]!, response.ToString());
            var result = response["result"]!;
            var folder = (string?)result["folder"]!;
            Assert.StartsWith(CopiesRoot + Path.DirectorySeparatorChar, folder);
            Assert.True(Directory.Exists(folder));
            Assert.StartsWith(folder + Path.DirectorySeparatorChar, (string?)result["path"]!);
            Assert.Equal(3, (int)result["count"]!);
            var files = (JArray)result["files"]!;
            Assert.Equal(3, files.Count);
            Assert.Equal(AssemblyPath, (string?)files[0]["source"]);
            Assert.Equal((string?)result["path"], (string?)files[0]["path"]);
            Assert.All(files, file => Assert.True(File.Exists((string?)file["path"])));
            Assert.Empty((JArray)result["warnings"]!);
            Assert.False((bool)result["references_verified"]!);
        }

        [Fact]
        public async Task IncludeReferencesFalseCopiesOnlyTheTopDocument()
        {
            var h = await OpenedHarness();

            var result = Copy(h, Harness.Args(("document", Harness.S("doc-1")), ("include_references", Harness.B(false))))["result"]!;

            Assert.Equal(1, (int)result["count"]!);
            Assert.False((bool)result["references_verified"]!);
            Assert.False(h.Manager.SessionFor("i1").CopyRequests.Single().IncludeReferences);
        }

        [Theory]
        [InlineData(true, true)]
        [InlineData(false, false)]
        public async Task VerifiedOutcomeRequiresIncludeReferences(bool includeReferences, bool expected)
        {
            var h = await OpenedHarness(seed: session => session.CopyReferencesVerified = true);
            var result = Copy(h, Harness.Args(("document", Harness.S("doc-1")), ("include_references", Harness.B(includeReferences))))["result"]!;
            Assert.Equal(expected, (bool)result["references_verified"]!);
        }

        [Fact]
        public async Task TheSessionReceivesAGeneratedFolderAndTheFiveHundredLimit()
        {
            var h = await OpenedHarness();

            Copy(h);

            var request = h.Manager.SessionFor("i1").CopyRequests.Single();
            Assert.StartsWith(CopiesRoot + Path.DirectorySeparatorChar, request.FolderPath);
            Assert.Equal(500, request.MaxFiles);
            Assert.True(request.IncludeReferences);
            Assert.Equal(AssemblyPath, request.Document.Path);
            Assert.Same(h.Manager.Deadlines.Last(), request.Deadline);
        }

        [Theory]
        [InlineData(499)]
        [InlineData(500)]
        public async Task LargeCopiesWithinTheLimitSucceedAndListFiftyFiles(int files)
        {
            var h = await OpenedHarness(seed: session => session.CopyFileCount = files);

            var response = await h.CallAsync("document.copy", Harness.Args(("document", Harness.S("doc-1"))));

            Assert.True((bool)response["ok"]!, response.ToString());
            var result = response["result"]!;
            Assert.Equal(files, (int)result["count"]!);
            Assert.Equal(50, ((JArray)result["files"]!).Count);
            Assert.True((bool)result["files_truncated"]!);
            Assert.Equal(AssemblyPath, (string?)((JArray)result["files"]!)[0]["source"]);
        }

        [Theory]
        [InlineData(3, false, 3)]
        [InlineData(50, false, 50)]
        [InlineData(51, true, 50)]
        public async Task FilesTruncatedIsFalseUntilMoreThanFiftyFilesExist(int files, bool truncated, int listed)
        {
            var h = await OpenedHarness(seed: session => session.CopyFileCount = files);

            var result = Copy(h)["result"]!;

            Assert.Equal(files, (int)result["count"]!);
            Assert.Equal(truncated, (bool)result["files_truncated"]!);
            Assert.Equal(listed, ((JArray)result["files"]!).Count);
        }

        [Fact]
        public async Task MoreThanFiveHundredFilesIsRefusedWithTheFileCountDetails()
        {
            var h = await OpenedHarness(seed: session => session.CopyFileCount = 501);

            var response = await h.CallAsync("document.copy", Harness.Args(("document", Harness.S("doc-1"))));

            Assert.False((bool)response["ok"]!);
            Assert.Equal("result_too_large", (string?)response["error"]!["code"]);
            var details = response["error"]!["details"]!;
            Assert.Equal("file_count", (string?)details["reason"]);
            Assert.Equal(500, (int)details["limit"]!);
            Assert.Equal(501, (int)details["count"]!);
        }

        [Fact]
        public async Task CoreRefusesAFileListLongerThanTheLimitAndRemovesTheCopy()
        {
            var h = await OpenedHarness(seed: session =>
            {
                session.CopyFileCount = 501;
                session.IgnoreCopyFileLimit = true;
            });

            var response = await h.CallAsync("document.copy", Harness.Args(("document", Harness.S("doc-1"))));

            Assert.Equal("result_too_large", (string?)response["error"]!["code"]);
            Assert.Equal("file_count", (string?)response["error"]!["details"]!["reason"]);
            Assert.False(Directory.Exists(CopiesRoot) && Directory.EnumerateDirectories(CopiesRoot).Any());
        }

        [Fact]
        public async Task SessionFailureRemovesTheCopyFolder()
        {
            var h = await OpenedHarness(seed: session => session.FailCopy = true);

            var response = await h.CallAsync("document.copy", Harness.Args(("document", Harness.S("doc-1"))));

            Assert.Equal("solidworks_error", (string?)response["error"]!["code"]);
            Assert.False(Directory.Exists(CopiesRoot) && Directory.EnumerateDirectories(CopiesRoot).Any());
        }

        [Fact]
        public async Task WarningsFromTheSessionArePassedThrough()
        {
            var h = await OpenedHarness(seed: session => session.CopyWarnings.Add("Missing source: C:\\Parts\\Gone.sldprt"));

            var result = Copy(h)["result"]!;

            Assert.Equal(new[] { "Missing source: C:\\Parts\\Gone.sldprt" }, ((JArray)result["warnings"]!).Select(warning => (string?)warning));
        }

        [Fact]
        public async Task TopOnlyCopyNeedsAnOpenDocument()
        {
            var h = await OpenedHarness();

            var response = await h.CallAsync("document.copy", Harness.Args(("document", Harness.S(@"C:\Models\Other.sldasm")), ("include_references", Harness.B(false))));

            Assert.Equal("document_not_open", (string?)response["error"]!["code"]);
            Assert.Empty(h.Manager.SessionFor("i1").CopyRequests);
        }

        [Fact]
        public async Task CopyWithoutAWorkFolderIsRefusedBeforeAnyInstanceCall()
        {
            var h = new Harness(workFolder: null);
            h.Manager.AddBackground("i1");
            Assert.True((bool)(await h.CallAsync("document.open", Harness.Args(("path", Harness.S(AssemblyPath)))))["ok"]!);

            var response = await h.CallAsync("document.copy", Harness.Args(("document", Harness.S("doc-1"))));

            Assert.Equal("internal_error", (string?)response["error"]!["code"]);
            Assert.Empty(h.Manager.SessionFor("i1").CopyRequests);
        }

        [Fact]
        public async Task VerifiedPublicationIsPreparedThenCommittedOnlyAfterTheResultIsAccepted()
        {
            var h = await OpenedHarness(seed: session => session.CopyReferencesVerified = true);

            var response = Copy(h);

            Assert.True((bool)response["ok"]!, response.ToString());
            Assert.True((bool)response["result"]!["references_verified"]!);
            var publication = h.Manager.SessionFor("i1").LastPublication!;
            Assert.Equal(new[] { "Prepare", "Commit", "Dispose" }, publication.Events);
            Assert.True(publication.Committed);
        }

        [Fact]
        public async Task ResultThatDoesNotFitIsNotPreparedAndTheCopyIsRemoved()
        {
            var h = await OpenedHarness(seed: session =>
            {
                session.CopyReferencesVerified = true;
                session.CopyFileCount = 50;
            });

            var response = await h.CallAsync("document.copy", Harness.Args(("document", Harness.S("doc-1"))),
                TestData.Context(maxBytes: 1000));

            Assert.Equal("result_too_large", (string?)response["error"]!["code"]);
            AssertNotPreparedAndRemoved(h);
        }

        [Fact]
        public async Task ResultThatSessionCannotListTopFirstIsNotPreparedAndTheCopyIsRemoved()
        {
            var h = await OpenedHarness(seed: session =>
            {
                session.CopyReferencesVerified = true;
                session.ListTopLast = true;
            });

            var response = Copy(h);

            Assert.Equal("solidworks_error", (string?)response["error"]!["code"]);
            AssertNotPreparedAndRemoved(h);
        }

        [Fact]
        public async Task ExpiredDeadlinePreparesButDoesNotCommitAndRemovesTheCopy()
        {
            var h = new Harness(workFolder: _work);
            h.Manager.AddBackground("i1");
            var session = h.Manager.SessionFor("i1");
            session.CopyReferencesVerified = true;
            session.OnCopy = () => h.Clock.Advance(TimeSpan.FromSeconds(91));
            Assert.True((bool)(await h.CallAsync("document.open", Harness.Args(("path", Harness.S(AssemblyPath)))))["ok"]!);

            var response = await h.CallAsync("document.copy", Harness.Args(("document", Harness.S("doc-1"))));

            Assert.Equal("operation_timeout", (string?)response["error"]!["code"]);
            AssertPreparedButNotCommittedAndRemoved(h);
        }

        [Fact]
        public async Task AbandonedDeadlinePreparesButDoesNotCommitAndRemovesTheCopy()
        {
            var h = new Harness(workFolder: _work);
            h.Manager.AddBackground("i1");
            var session = h.Manager.SessionFor("i1");
            session.CopyReferencesVerified = true;
            session.OnCopy = () => h.Manager.Deadlines.Last().TryAbandon();
            Assert.True((bool)(await h.CallAsync("document.open", Harness.Args(("path", Harness.S(AssemblyPath)))))["ok"]!);

            var response = await h.CallAsync("document.copy", Harness.Args(("document", Harness.S("doc-1"))));

            Assert.Equal("operation_timeout", (string?)response["error"]!["code"]);
            AssertPreparedButNotCommittedAndRemoved(h);
        }

        [Fact]
        public async Task FailingPrepareFailsTheCallAndRemovesTheCopy()
        {
            var h = await OpenedHarness(seed: session =>
            {
                session.CopyReferencesVerified = true;
                session.PrepareFailure = HostError.Coded(ErrorCodes.SolidworksError, "Receipt prepare failed.");
            });

            var response = Copy(h);

            Assert.Equal("solidworks_error", (string?)response["error"]!["code"]);
            var publication = h.Manager.SessionFor("i1").LastPublication!;
            Assert.Equal(1, publication.PrepareCalls);
            Assert.Equal(0, publication.CommitCalls);
            Assert.True(publication.Disposed);
            Assert.False(Directory.Exists(CopiesRoot) && Directory.EnumerateDirectories(CopiesRoot).Any());
        }

        [Fact]
        public async Task FailingCommitFailsTheCallAndRemovesTheCopy()
        {
            var h = await OpenedHarness(seed: session =>
            {
                session.CopyReferencesVerified = true;
                session.CommitFailure = HostError.Coded(ErrorCodes.SolidworksError, "Receipt rename failed.");
            });

            var response = Copy(h);

            Assert.Equal("solidworks_error", (string?)response["error"]!["code"]);
            var publication = h.Manager.SessionFor("i1").LastPublication!;
            Assert.Equal(1, publication.PrepareCalls);
            Assert.Equal(1, publication.CommitCalls);
            Assert.False(publication.Committed);
            Assert.True(publication.Disposed);
            Assert.False(Directory.Exists(CopiesRoot) && Directory.EnumerateDirectories(CopiesRoot).Any());
        }

        [Fact]
        public async Task AnUnexpectedPrepareFailureIsReportedAsAReceiptWriteError()
        {
            var h = await OpenedHarness(seed: session =>
            {
                session.CopyReferencesVerified = true;
                session.PrepareFailure = new InvalidOperationException("disk full");
            });

            var response = Copy(h);

            Assert.Equal("solidworks_error", (string?)response["error"]!["code"]);
            Assert.Equal("The verified copy receipt could not be written: disk full", (string?)response["error"]!["message"]);
            var publication = h.Manager.SessionFor("i1").LastPublication!;
            Assert.Equal(1, publication.PrepareCalls);
            Assert.Equal(0, publication.CommitCalls);
            Assert.True(publication.Disposed);
            Assert.False(Directory.Exists(CopiesRoot) && Directory.EnumerateDirectories(CopiesRoot).Any());
        }

        [Fact]
        public async Task AnUnexpectedCommitFailureIsReportedAsAReceiptWriteError()
        {
            var h = await OpenedHarness(seed: session =>
            {
                session.CopyReferencesVerified = true;
                session.CommitFailure = new IOException("commit refused");
            });

            var response = Copy(h);

            Assert.Equal("solidworks_error", (string?)response["error"]!["code"]);
            Assert.Equal("The verified copy receipt could not be written: commit refused", (string?)response["error"]!["message"]);
            var publication = h.Manager.SessionFor("i1").LastPublication!;
            Assert.Equal(1, publication.PrepareCalls);
            Assert.Equal(1, publication.CommitCalls);
            Assert.False(publication.Committed);
            Assert.True(publication.Disposed);
            Assert.False(Directory.Exists(CopiesRoot) && Directory.EnumerateDirectories(CopiesRoot).Any());
        }

        [Fact]
        public async Task TopOnlyCopyHasNoPublication()
        {
            var h = await OpenedHarness(seed: session => session.CopyReferencesVerified = true);

            var result = Copy(h, Harness.Args(("document", Harness.S("doc-1")), ("include_references", Harness.B(false))))["result"]!;

            Assert.False((bool)result["references_verified"]!);
            Assert.Null(h.Manager.SessionFor("i1").LastPublication);
        }

        private void AssertNotPreparedAndRemoved(Harness h)
        {
            var publication = h.Manager.SessionFor("i1").LastPublication!;
            Assert.Equal(0, publication.PrepareCalls);
            Assert.Equal(0, publication.CommitCalls);
            Assert.True(publication.Disposed);
            Assert.False(Directory.Exists(CopiesRoot) && Directory.EnumerateDirectories(CopiesRoot).Any());
        }

        private void AssertPreparedButNotCommittedAndRemoved(Harness h)
        {
            var publication = h.Manager.SessionFor("i1").LastPublication!;
            Assert.Equal(1, publication.PrepareCalls);
            Assert.Equal(0, publication.CommitCalls);
            Assert.False(publication.Committed);
            Assert.True(publication.Disposed);
            Assert.False(Directory.Exists(CopiesRoot) && Directory.EnumerateDirectories(CopiesRoot).Any());
        }

        [Fact]
        public async Task CopyRejectsUnknownArguments()
        {
            var h = await OpenedHarness();

            var response = await h.CallAsync("document.copy", Harness.Args(("document", Harness.S("doc-1")), ("folder", Harness.S(@"C:\x"))));

            Assert.Equal("invalid_arguments", (string?)response["error"]!["code"]);
            Assert.Equal("folder", (string?)response["error"]!["details"]!["field"]);
        }
    }
}
