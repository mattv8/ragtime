using System;
using System.ComponentModel;
using System.IO;
using Ragtime.SolidWorks.Core;
using Xunit;

namespace Ragtime.SolidWorks.Core.Tests
{
    public class CopyGuardDiagnosticTests
    {
        [Theory]
        [InlineData(0, "Unavailable")]
        [InlineData(1, "Unavailable")]
        [InlineData(3, null)]
        [InlineData(4, "NotFixed")]
        public void DriveTypesAreDistinguished(uint type, string? reason) =>
            Assert.Equal(reason, CopyGuardDiagnostic.DriveReason(type)?.ToString());

        [Theory]
        [InlineData(2, "missing_file")]
        [InlineData(3, "missing_file")]
        [InlineData(5, "access_denied")]
        [InlineData(32, "sharing_conflict")]
        [InlineData(33, "sharing_conflict")]
        [InlineData(123, "unsafe_path")]
        [InlineData(999, "read_failed")]
        public void NativeErrorsHaveStableReasons(int code, string reason) =>
            Assert.Equal(reason, CopyGuardDiagnostic.Create(@"Z:\folder\part.sldprt", "source_guard",
                new IOException("secret", new Win32Exception(code))).Details["reason"]!.ToString());

        [Fact]
        public void UnsafePathsNeverExposeInputOrException()
        {
            var error = CopyGuardDiagnostic.Create(@"C:\secret~1\part.sldprt", "copy_guard", new ArgumentException("secret"));
            Assert.Equal("unsafe_path", error.Details["reason"]!.ToString());
            Assert.Equal("copy_guard", error.Details["phase"]!.ToString());
            Assert.Equal("part.sldprt", error.Details["file"]!.ToString());
            Assert.Null(error.Details["path"]);
            Assert.DoesNotContain("secret", error.Message);
        }

        [Fact]
        public void MissingDriveNamesDriveAndFileWithoutExceptionText()
        {
            var error = CopyGuardDiagnostic.Create(@"Z:\folder\part.sldprt", "source_guard",
                new CopyDriveException(CopyDriveFailure.Unavailable));
            Assert.Equal("solidworks_error", error.Code);
            Assert.Equal(@"Z:\folder\part.sldprt", error.Details["path"]!.ToString());
            Assert.Equal("drive_unavailable", error.Details["reason"]!.ToString());
            Assert.Contains("Z:", error.Message);
            Assert.Contains("part.sldprt", error.Message);
        }

        [Fact]
        public void UnsafeInputFallsBackToBoundedFileName()
        {
            var error = CopyGuardDiagnostic.Create(@"\\server\share\secret:password", "source_guard",
                new UnauthorizedAccessException("password"));
            Assert.Equal("access_denied", error.Details["reason"]!.ToString());
            Assert.Equal("file", error.Details["file"]!.ToString());
            Assert.Null(error.Details["path"]);
            Assert.DoesNotContain("password", error.Message);
        }

        [Fact]
        public void DriveHintSurvivesUnsafePathAndUnicodeSafePathIsDisclosed()
        {
            var error = CopyGuardDiagnostic.Create(@"Z:\secret~1\part.sldprt", "source_guard",
                new CopyDriveException(CopyDriveFailure.Unavailable));
            Assert.Contains("Z:", error.Message);
            Assert.Null(error.Details["path"]);
            var unicode = CopyGuardDiagnostic.Create(@"C:\données\pièce.sldprt", "source_guard", new IOException());
            Assert.Equal(@"C:\données\pièce.sldprt", unicode.Details["path"]!.ToString());
            var device = CopyGuardDiagnostic.Create(@"C:\CON.txt\part.sldprt", "source_guard", new IOException());
            Assert.Null(device.Details["path"]);
        }

        [Theory]
        [InlineData("\u202e")]
        [InlineData("\u200d")]
        [InlineData("\u2028")]
        [InlineData("\u2029")]
        public void DiagnosticTextExcludesFormattingAndLineSeparators(string character)
        {
            var path = @"C:\folder\" + character + "part.sldprt";
            Assert.True(CopyReferenceGraph.IsPlainPath(path));
            var error = CopyGuardDiagnostic.Create(path, "source_guard", new IOException());
            Assert.Equal("file", error.Details["file"]!.ToString());
            Assert.Null(error.Details["path"]);
            Assert.DoesNotContain(character, error.Message, StringComparison.Ordinal);
            var folderError = CopyGuardDiagnostic.Create(@"C:\bad" + character + @"\part.sldprt", "source_guard", new IOException());
            Assert.Equal("part.sldprt", folderError.Details["file"]!.ToString());
            Assert.Null(folderError.Details["path"]);
        }

        [Fact]
        public void DriveCauseIsClassifiedInsideAnIOException()
        {
            var cause = new CopyDriveException(CopyDriveFailure.Unavailable);
            var error = CopyGuardDiagnostic.Create(@"Z:\part.sldprt", "source_guard",
                new IOException("A fixed local drive is required.", cause));
            Assert.Equal("drive_unavailable", error.Details["reason"]!.ToString());
        }

        [Fact]
        public void UncDiagnosticShowsOnlyTheBasename()
        {
            var error = CopyGuardDiagnostic.Create(@"\\server\share\part.sldprt", "source_guard", new ArgumentException());
            Assert.Equal("unsafe_path", error.Details["reason"]!.ToString());
            Assert.Equal("part.sldprt", error.Details["file"]!.ToString());
            Assert.Null(error.Details["path"]);
            Assert.DoesNotContain("server", error.Message);
        }
    }
}
