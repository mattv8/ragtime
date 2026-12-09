using System;
using Xunit;

namespace Ragtime.SolidWorks.Core.Tests
{
    public sealed class SavedCopyDependencyPairsTests
    {
        [Fact]
        public void UnsafeModelPathInvokesDiagnosticButMalformedPairsDoNot()
        {
            string? rejected = null;
            Assert.Throws<ArgumentException>(() => SavedCopyDependencyPairs.Parse(
                new[] { "part", @"C:\bad~1\part.sldprt" }, path => rejected = path));
            Assert.Equal(@"C:\bad~1\part.sldprt", rejected);
            rejected = null;
            Assert.Throws<ArgumentException>(() => SavedCopyDependencyPairs.Parse(new[] { "part" }, path => rejected = path));
            Assert.Null(rejected);
            Assert.Throws<ArgumentException>(() => SavedCopyDependencyPairs.Parse(new[] { "part", "relative.sldprt" }, path => rejected = path));
            Assert.Null(rejected);
        }

        [Fact]
        public void UncModelPathInvokesDiagnosticAndRemainsRejectedWithoutCallback()
        {
            var path = @"\\server\share\part.sldprt";
            string? rejected = null;
            Assert.Throws<ArgumentException>(() => SavedCopyDependencyPairs.Parse(new[] { "part", path }, value => rejected = value));
            Assert.Equal(path, rejected);
            Assert.Throws<ArgumentException>(() => SavedCopyDependencyPairs.Parse(new[] { "part", path }));
        }

        [Fact]
        public void EmptyArrayMeansNoReferencesButNullIsUnknown()
        {
            Assert.Empty(SavedCopyDependencyPairs.Parse(Array.Empty<object>()));
            Assert.Throws<ArgumentException>(() => SavedCopyDependencyPairs.Parse(null));
        }

        [Fact]
        public void ReturnsPathsInPairOrder()
        {
            Assert.Equal(new[] { @"C:\Models\a.sldprt", @"C:\Models\b.sldasm" },
                SavedCopyDependencyPairs.Parse(new object[] { "a", @"C:\Models\a.sldprt", "b", @"C:\Models\b.sldasm" }));
        }

        [Fact]
        public void RejectsMalformedPairsAndUnsafePaths()
        {
            object[] invalid = {
                new object[] { "a" },
                new object[] { "a", @"C:\Models\a.sldprt", "extra" },
                new object[] { null!, @"C:\Models\a.sldprt" },
                new object[] { 1, @"C:\Models\a.sldprt" },
                new object[] { "", @"C:\Models\a.sldprt" },
                new object[] { "a", 1 },
                new object[] { "a", "" },
                new object[] { "a", "a.sldprt" },
                new object[] { "a", @"C:\Models\a.slddrw" },
                new object[] { "a", @"C:\Models\..\a.sldprt" },
                new object[20002],
                "not an array",
                new object[1, 2]
            };
            foreach (var value in invalid)
                Assert.Throws<ArgumentException>(() => SavedCopyDependencyPairs.Parse(value));
        }
    }
}
