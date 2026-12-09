using System.Collections.Generic;
using Ragtime.SolidWorks.Core;
using Xunit;

namespace Ragtime.SolidWorks.Core.Tests
{
    public class VerifiedLoadRefusalsTests
    {
        private const int Sharing = 0x4;
        private const int NeedsRegen = 0x20;

        [Theory]
        [InlineData(0, 0, true)]
        [InlineData(0, Sharing, true)]
        [InlineData(0, Sharing | NeedsRegen, false)]
        [InlineData(0, 0x2, false)]
        [InlineData(2, Sharing, false)]
        public void OnlyTheSharingWarningIsTolerated(int errors, int warnings, bool expected)
        {
            Assert.Equal(expected, VerifiedLoadRefusals.IsTolerated(errors, warnings, Sharing));
        }

        [Fact]
        public void OpenFailureNamesTheUntoleratedWarningsOnly()
        {
            Assert.Equal("Could not open the copied top cleanly: errors 0, warnings needs_regen.",
                VerifiedLoadRefusals.OpenFailure("copied top", 0, Sharing | NeedsRegen, Sharing));
        }

        [Fact]
        public void OpenFailureSaysNoneWhenOnlyToleratedWarningsRemain()
        {
            Assert.Equal("Could not open the verified assembly cleanly: errors 2, warnings none.",
                VerifiedLoadRefusals.OpenFailure("verified assembly", 2, Sharing, Sharing));
        }

        [Fact]
        public void DocumentCountNamesTheNotLoadedFile()
        {
            Assert.Equal("SolidWorks loaded 1 documents; the copy has 2 files; not loaded: Decoy.SLDPRT.",
                VerifiedLoadRefusals.DocumentCount(1, 2, new[] { "Decoy.SLDPRT" }));
        }

        [Fact]
        public void DocumentCountWithoutMissingFilesHasNoList()
        {
            Assert.Equal("SolidWorks loaded 2 documents; the copy has 2 files.",
                VerifiedLoadRefusals.DocumentCount(2, 2, new string[0]));
        }

        [Fact]
        public void DocumentCountListsFiveFilesAndCountsTheRest()
        {
            var missing = new List<string> { "a.SLDPRT", "b.SLDPRT", "c.SLDPRT", "d.SLDPRT", "e.SLDPRT", "f.SLDPRT", "g.SLDPRT" };
            Assert.Equal("SolidWorks loaded 0 documents; the copy has 7 files; not loaded: a.SLDPRT, b.SLDPRT, c.SLDPRT, d.SLDPRT, e.SLDPRT, and 2 more.",
                VerifiedLoadRefusals.DocumentCount(0, 7, missing));
        }
    }
}
