using System;
using Xunit;

namespace Ragtime.SolidWorks.Core.Tests
{
    public class CopyIsolationRulesTests
    {
        private const string Folder = @"C:\work\copies\abc";
        private static readonly CopiedFile[] Map =
        {
            new CopiedFile(@"C:\source\part.sldprt", Folder + @"\part.sldprt"),
        };

        [Fact]
        public void CompleteExactExistingMappingCanBeVerified()
        {
            Assert.True(CopyIsolationRules.ReferencesMatch(Folder, Map, Map, true, _ => true));
        }

        [Fact]
        public void UnknownMissingOrWrongSameNameCannotBeVerified()
        {
            Assert.False(CopyIsolationRules.ReferencesMatch(Folder, Map, Map, false, _ => true));
            Assert.False(CopyIsolationRules.ReferencesMatch(Folder, Map, Map, true, _ => false));
            var wrong = new[] { new CopiedFile(Map[0].Source, Folder + @"\other\part.sldprt") };
            Assert.False(CopyIsolationRules.ReferencesMatch(Folder, Map, wrong, true, _ => true));
            Assert.False(CopyIsolationRules.ReferencesMatch(Folder, Map, Array.Empty<CopiedFile>(), true, _ => true));
        }

        [Fact]
        public void DuplicateOrUnsafeTargetsCannotBeVerified()
        {
            var duplicate = new[] { Map[0], new CopiedFile(@"C:\source\other.sldprt", Folder + @"\PART.sldprt") };
            Assert.False(CopyIsolationRules.ReferencesMatch(Folder, duplicate, duplicate, true, _ => true));
            foreach (var target in new[] { Folder + @"\..\outside.sldprt", Folder + @"\bad.\file.sldprt", Folder + @"\CON.sldprt", Folder + @"\" + new string('a', 260) })
            {
                var unsafeMap = new[] { new CopiedFile(Map[0].Source, target) };
                Assert.False(CopyIsolationRules.ReferencesMatch(Folder, unsafeMap, unsafeMap, true, _ => true));
            }
        }

        [Theory]
        [InlineData("COM¹")]
        [InlineData("lpt².sldprt")]
        [InlineData("COM³.txt")]
        [InlineData("CON .sldprt")]
        [InlineData("PART~1.sldprt")]
        public void DeviceAndPotentialAliasNamesCannotBeVerified(string name)
        {
            var badSource = new[] { new CopiedFile(@"C:\source\" + name, Map[0].Path) };
            var badTarget = new[] { new CopiedFile(Map[0].Source, Folder + @"\" + name) };
            Assert.False(CopyIsolationRules.ReferencesMatch(Folder, badSource, badSource, true, _ => true));
            Assert.False(CopyIsolationRules.ReferencesMatch(Folder, badTarget, badTarget, true, _ => true));
        }

        [Fact]
        public void MappingPairsAreComparedExactlyIgnoringCase()
        {
            var planned = new[]
            {
                Map[0],
                new CopiedFile(@"C:\source\other.sldprt", Folder + @"\other.sldprt"),
            };
            var same = new[]
            {
                new CopiedFile(@"c:\SOURCE\OTHER.sldprt", Folder.ToUpperInvariant() + @"\OTHER.SLDPRT"),
                new CopiedFile(@"c:\SOURCE\PART.sldprt", Folder.ToUpperInvariant() + @"\PART.SLDPRT"),
            };
            var swapped = new[]
            {
                new CopiedFile(planned[0].Source, planned[1].Path),
                new CopiedFile(planned[1].Source, planned[0].Path),
            };
            Assert.True(CopyIsolationRules.ReferencesMatch(Folder, planned, same, true, _ => true));
            Assert.False(CopyIsolationRules.ReferencesMatch(Folder, planned, swapped, true, _ => true));
        }

        [Fact]
        public void PreSavePlanRejectsInvalidOrDuplicateMappings()
        {
            Assert.True(CopyIsolationRules.IsValidPlan(Folder, Map));
            Assert.False(CopyIsolationRules.IsValidPlan(Folder, Array.Empty<CopiedFile>()));
            Assert.False(CopyIsolationRules.IsValidPlan(Folder, new[] { Map[0], new CopiedFile(Map[0].Source.ToUpperInvariant(), Folder + @"\other") }));
            Assert.False(CopyIsolationRules.IsValidPlan(Folder, new[] { Map[0], new CopiedFile(@"C:\source\other", Map[0].Path.ToUpperInvariant()) }));
            Assert.False(CopyIsolationRules.IsValidPlan(Folder, new[] { new CopiedFile(Map[0].Source, Folder + @"\..\outside") }));
            Assert.False(CopyIsolationRules.IsValidPlan(Folder, new[] { new CopiedFile(@"C:\source\COM¹.sldprt", Map[0].Path) }));
            Assert.False(CopyIsolationRules.IsValidPlan(Folder, new[] { new CopiedFile(Map[0].Path, Map[0].Path) }));
        }

        [Theory]
        [InlineData(false)]
        [InlineData(true)]
        public void PreSavePlanRejectsTargetAncestorButAllowsSibling(bool reverse)
        {
            var parent = new CopiedFile(@"C:\source\a", Folder + @"\A.sldasm");
            var child = new CopiedFile(@"C:\source\b", Folder + @"\a.SLDASM\B.sldprt");
            var sibling = new CopiedFile(@"C:\source\b", Folder + @"\a.SLDASM-backup\B.sldprt");
            var invalid = reverse ? new[] { child, parent } : new[] { parent, child };
            var valid = reverse ? new[] { sibling, parent } : new[] { parent, sibling };

            Assert.False(CopyIsolationRules.IsValidPlan(Folder, invalid));
            Assert.False(CopyIsolationRules.ReferencesMatch(Folder, invalid, invalid, true, _ => true));
            Assert.True(CopyIsolationRules.IsValidPlan(Folder, valid));
        }
    }
}
