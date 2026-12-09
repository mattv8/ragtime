using System;
using System.Collections.Generic;
using System.Linq;
using Ragtime.SolidWorks.Core;
using Xunit;

namespace Ragtime.SolidWorks.Core.Tests
{
    public class SavedReferenceReadTests
    {
        private const string Folder = @"C:\work\copies\0123456789abcdef0123456789abcdef\";
        private const string Top = Folder + "top.sldasm";
        private const string Part = Folder + "part.sldprt";
        private const string Sub = Folder + "sub.sldasm";
        private const string Leaf = Folder + "leaf.sldprt";
        private const string OtherLeaf = Folder + @"other\leaf.sldprt";

        private static CopyReferenceGraph Graph() => CopyReferenceGraph.Create(Top, new Dictionary<string, IReadOnlyList<string>>
        {
            [Top] = new[] { Part, Sub },
            [Part] = new[] { Leaf },
            [Sub] = new[] { Leaf },
            [Leaf] = Array.Empty<string>()
        });

        [Fact]
        public void LeafPartsExcludeAssembliesAndPartsWithChildren()
        {
            Assert.Equal(new[] { Leaf }, SavedReferenceRead.LeafParts(Graph()));
        }

        [Fact]
        public void UnprovenPartsMustBeLeafPartsOfTheGraph()
        {
            Assert.Throws<ArgumentException>(() => new SavedReferenceRead(Graph(), new[] { Sub }));
            Assert.Throws<ArgumentException>(() => new SavedReferenceRead(Graph(), new[] { Top }));
            Assert.Throws<ArgumentException>(() => new SavedReferenceRead(Graph(), new[] { Part }));
            Assert.Throws<ArgumentException>(() => new SavedReferenceRead(Graph(), new[] { Folder + "outside.sldprt" }));
            Assert.Throws<ArgumentException>(() => new SavedReferenceRead(Graph(), new[] { Leaf, Leaf.ToUpperInvariant() }));
        }

        [Fact]
        public void NullArgumentsAreRejected()
        {
            Assert.Throws<ArgumentNullException>(() => new SavedReferenceRead(null!, Array.Empty<string>()));
            Assert.Throws<ArgumentNullException>(() => new SavedReferenceRead(Graph(), null!));
        }

        [Fact]
        public void ValidUnprovenLeafIsKept()
        {
            var read = new SavedReferenceRead(Graph(), new[] { Leaf });
            Assert.Equal(Top, read.Graph.TopPath);
            Assert.Equal(new[] { Leaf }, read.UnprovenParts);
        }

        [Fact]
        public void PartWithoutListIsAcceptedOnlyForParts()
        {
            SavedReferenceRead.RequirePartWithoutList(Leaf.ToUpperInvariant());
            var error = Assert.Throws<InvalidOperationException>(() => SavedReferenceRead.RequirePartWithoutList(Sub));
            Assert.Equal("sub.sldasm: SolidWorks returned no saved references, and only a part may have none.", error.Message);
        }

        [Fact]
        public void RequireProvenIsCaseInsensitiveAndNamesTheMissingFile()
        {
            var read = new SavedReferenceRead(Graph(), new[] { Leaf });
            read.RequireProven(new[] { Leaf.ToUpperInvariant(), Part });
            var error = Assert.Throws<InvalidOperationException>(() => read.RequireProven(new[] { Part }));
            Assert.Equal("leaf.sldprt: the part was not proven by a clean load of the copy.", error.Message);
        }

        [Fact]
        public void HasSameUnprovenComparesPathsCaseInsensitively()
        {
            var read = new SavedReferenceRead(Graph(), new[] { Leaf });
            Assert.True(read.HasSameUnproven(new[] { Leaf.ToUpperInvariant() }));
            Assert.False(read.HasSameUnproven(Array.Empty<string>()));
            Assert.False(read.HasSameUnproven(new[] { Part }));
        }

        [Fact]
        public void UnprovenPartsMustBeEligibleLeafPartsOfTheReceipt()
        {
            var read = new SavedReferenceRead(Graph(), new[] { Leaf });
            read.RequireUnprovenWithin(new[] { Leaf.ToUpperInvariant() });
            var error = Assert.Throws<InvalidOperationException>(() => read.RequireUnprovenWithin(new[] { Part }));
            Assert.Equal("leaf.sldprt: the part has no saved references and is not a leaf part of the receipt.", error.Message);
        }

        [Fact]
        public void SameResolutionPassesForEqualSetsInAnotherOrderAndCase()
        {
            SavedReferenceRead.RequireSameResolution(Sub, new[] { Leaf }, new[] { Leaf.ToUpperInvariant() });
            SavedReferenceRead.RequireSameResolution(Top, new[] { Part, Sub }, new[] { Sub.ToUpperInvariant(), Part });
        }

        [Fact]
        public void SameResolutionPassesWhenBothListsAreNull()
        {
            SavedReferenceRead.RequireSameResolution(Part, null, null);
        }

        [Fact]
        public void SameResolutionRejectsADifferentFileWithTheSameName()
        {
            var error = Assert.Throws<InvalidOperationException>(() =>
                SavedReferenceRead.RequireSameResolution(Sub, new[] { Leaf }, new[] { OtherLeaf }));
            Assert.Equal($"sub.sldasm: the saved reference to {Leaf} is not the file SolidWorks would load ({OtherLeaf}); fix the reference in SolidWorks before copying.",
                error.Message);
        }

        [Fact]
        public void SameResolutionRejectsAReferenceSolidWorksWouldLoadButTheSavedListOmits()
        {
            var error = Assert.Throws<InvalidOperationException>(() =>
                SavedReferenceRead.RequireSameResolution(Sub, new[] { Leaf }, new[] { Leaf, OtherLeaf }));
            Assert.Equal($"sub.sldasm: SolidWorks would load {OtherLeaf}, which no saved reference names; fix the reference in SolidWorks before copying.",
                error.Message);
        }

        [Fact]
        public void SameResolutionRejectsOneSidedNullNamingTheParent()
        {
            var withSearch = Assert.Throws<InvalidOperationException>(() => SavedReferenceRead.RequireSameResolution(Part, null, new[] { Leaf }));
            Assert.Equal("part.sldprt: SolidWorks returned saved references only with search on; fix the reference in SolidWorks before copying.",
                withSearch.Message);
            var withoutSearch = Assert.Throws<InvalidOperationException>(() => SavedReferenceRead.RequireSameResolution(Part, new[] { Leaf }, null));
            Assert.Equal("part.sldprt: SolidWorks returned saved references only with search off; fix the reference in SolidWorks before copying.",
                withoutSearch.Message);
        }
    }
}
