using System;
using System.Collections.Generic;
using System.Linq;
using Ragtime.SolidWorks.Core;
using Xunit;

namespace Ragtime.SolidWorks.Core.Tests
{
    public class CopyReferenceGraphTests
    {
        private const string Top = @"C:\work\copies\0123456789abcdef0123456789abcdef\top.sldasm";
        private const string Part = @"C:\work\copies\0123456789abcdef0123456789abcdef\part.sldprt";

        [Fact]
        public void DuplicateOccurrencesAreNormalizedAndEdgesCompared()
        {
            var graph = CopyReferenceGraph.Create(Top, new Dictionary<string, IReadOnlyList<string>>
            {
                [Top] = new[] { Part, Part }, [Part] = Array.Empty<string>()
            });
            var other = CopyReferenceGraph.Create(Top.ToUpperInvariant(), new Dictionary<string, IReadOnlyList<string>>
            {
                [Part] = Array.Empty<string>(), [Top] = new[] { Part }
            });
            Assert.Single(graph.DirectReferences[Top]);
            Assert.True(graph.Matches(other));
        }

        [Fact]
        public void MissingNodesAndCyclesAreRejected()
        {
            Assert.ThrowsAny<Exception>(() => CopyReferenceGraph.Create(Top, new Dictionary<string, IReadOnlyList<string>>
            {
                [Top] = new[] { Part }
            }));
            Assert.ThrowsAny<Exception>(() => CopyReferenceGraph.Create(Top, new Dictionary<string, IReadOnlyList<string>>
            {
                [Top] = new[] { Part }, [Part] = new[] { Top }
            }));
        }

        [Theory]
        [InlineData(@"C:\work\..\top.sldasm")]
        [InlineData(@"C:\work\\top.sldasm")]
        [InlineData(@"\\server\share\top.sldasm")]
        [InlineData(@"C:\work\TOP~1.sldasm")]
        [InlineData(@"C:\work\top.slddrw")]
        [InlineData(@"C:\ work\top.sldasm")]
        [InlineData(@"C:\work\ top.sldasm")]
        [InlineData(@"C:\work\COM0.sldasm")]
        [InlineData(@"C:\work\lpt0.sldasm")]
        [InlineData(@"C:\work\conin$.sldasm")]
        [InlineData(@"C:\work\conout$.sldasm")]
        public void UnsafePathsAreRejected(string path)
        {
            Assert.ThrowsAny<Exception>(() => CopyReferenceGraph.Create(path, new Dictionary<string, IReadOnlyList<string>>
            {
                [path] = Array.Empty<string>()
            }));
        }

        [Fact]
        public void FlattenedSetDoesNotHideMisattachedEdges()
        {
            const string sub = @"C:\work\copies\0123456789abcdef0123456789abcdef\sub.sldasm";
            var a = CopyReferenceGraph.Create(Top, new Dictionary<string, IReadOnlyList<string>>
            {
                [Top] = new[] { sub, Part }, [sub] = Array.Empty<string>(), [Part] = Array.Empty<string>()
            });
            var b = CopyReferenceGraph.Create(Top, new Dictionary<string, IReadOnlyList<string>>
            {
                [Top] = new[] { sub }, [sub] = new[] { Part }, [Part] = Array.Empty<string>()
            });
            Assert.False(a.Matches(b));
        }

        [Fact]
        public void RawOccurrenceCountIsBoundedBeforeDeduplication()
        {
            Assert.ThrowsAny<Exception>(() => CopyReferenceGraph.Create(Top, new Dictionary<string, IReadOnlyList<string>>
            {
                [Top] = Enumerable.Repeat(Part, 10001).ToArray(), [Part] = Array.Empty<string>()
            }));
        }

        [Fact]
        public void ValidSurrogatePairsAreAccepted()
        {
            var path = "C:\\work\\\uD83D\uDE00.sldasm";
            Assert.Equal(path, CopyReferenceGraph.Create(path, new Dictionary<string, IReadOnlyList<string>>
            {
                [path] = Array.Empty<string>()
            }).TopPath);
        }

        [Fact]
        public void UnpairedSurrogatesAreRejected()
        {
            foreach (var invalid in new[] { '\uD800', '\uDC00' })
            {
                var path = "C:\\work\\bad" + invalid + ".sldasm";
                Assert.ThrowsAny<Exception>(() => CopyReferenceGraph.Create(path, new Dictionary<string, IReadOnlyList<string>>
                {
                    [path] = Array.Empty<string>()
                }));
            }
        }

        [Fact]
        public void DistinctPathsWithSameTitleAreRejectedAcrossDirectoriesAndExtensions()
        {
            var other = @"C:\other\TOP.sldprt";
            Assert.ThrowsAny<Exception>(() => CopyReferenceGraph.Create(Top, new Dictionary<string, IReadOnlyList<string>>
            {
                [Top] = new[] { other }, [other] = Array.Empty<string>()
            }));
        }

        [Fact]
        public void DisconnectedNodesAreRejected()
        {
            Assert.ThrowsAny<Exception>(() => CopyReferenceGraph.Create(Top, new Dictionary<string, IReadOnlyList<string>>
            {
                [Top] = Array.Empty<string>(), [Part] = Array.Empty<string>()
            }));
        }
    }
}
