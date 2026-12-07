using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using Ragtime.SolidWorks.Core;
using Xunit;

namespace Ragtime.SolidWorks.Core.Tests
{
    public class VerifiedCopyReceiptTests
    {
        private const string Folder = @"C:\work\copies\0123456789abcdef0123456789abcdef";
        private const string Top = Folder + @"\top.sldasm";

        [Fact]
        public void NonSeekableReceiptAtByteLimitIsAcceptedAndOneByteOverIsRejected()
        {
            const int limit = 4 * 1024 * 1024;
            var graph = CopyReferenceGraph.Create(Top, new Dictionary<string, IReadOnlyList<string>> { [Top] = Array.Empty<string>() });
            var receipt = VerifiedCopyReceipt.Create(Folder, graph,
                new Dictionary<string, string> { [Top] = new string('A', 24) },
                new Dictionary<string, string> { [Top] = new string('a', 64) });
            using var output = new MemoryStream();
            receipt.Write(output);
            var bytes = new byte[limit + 1];
            Array.Fill(bytes, (byte)' ');
            Array.Copy(output.ToArray(), bytes, (int)output.Length);

            using var atLimit = new NonSeekableStream(bytes, limit);
            Assert.True(graph.Matches(VerifiedCopyReceipt.Read(atLimit, Folder, Top).Graph));
            Assert.Equal(limit, atLimit.BytesRead);
            Assert.True(atLimit.ReachedEnd);

            using var overLimit = new NonSeekableStream(bytes, limit + 1);
            var error = Assert.Throws<InvalidDataException>(() => VerifiedCopyReceipt.Read(overLimit, Folder, Top));
            Assert.Equal("Receipt too large.", error.Message);
            Assert.Equal(limit + 1, overLimit.BytesRead);
        }

        private sealed class NonSeekableStream : Stream
        {
            private readonly MemoryStream _inner;
            public NonSeekableStream(byte[] bytes, int length) => _inner = new MemoryStream(bytes, 0, length, false);
            public int BytesRead { get; private set; }
            public bool ReachedEnd { get; private set; }
            public override bool CanRead => true;
            public override bool CanSeek => false;
            public override bool CanWrite => false;
            public override long Length => throw new NotSupportedException();
            public override long Position { get => throw new NotSupportedException(); set => throw new NotSupportedException(); }
            public override int Read(byte[] buffer, int offset, int count)
            {
                var read = _inner.Read(buffer, offset, count);
                BytesRead += read;
                if (read == 0 && count > 0) ReachedEnd = true;
                return read;
            }
            public override void Flush() => throw new NotSupportedException();
            public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
            public override void SetLength(long value) => throw new NotSupportedException();
            public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();
            protected override void Dispose(bool disposing)
            {
                if (disposing) _inner.Dispose();
                base.Dispose(disposing);
            }
        }

        [Fact]
        public void ReceiptRoundTripsAndBindsToFolderAndTop()
        {
            var graph = CopyReferenceGraph.Create(Top, new Dictionary<string, IReadOnlyList<string>> { [Top] = Array.Empty<string>() });
            var receipt = VerifiedCopyReceipt.Create(Folder, graph,
                new Dictionary<string, string> { [Top] = new string('A', 24) },
                new Dictionary<string, string> { [Top] = new string('a', 64) });
            using var stream = new MemoryStream();
            receipt.Write(stream);
            stream.Position = 0;
            var parsed = VerifiedCopyReceipt.Read(stream, Folder, Top);
            Assert.True(graph.Matches(parsed.Graph));
            Assert.Equal(new string('A', 24), parsed.Identities[Top]);
            Assert.Equal(new string('a', 64), parsed.Hashes[Top]);
            stream.Position = 0;
            const string otherFolder = @"C:\work\copies\1123456789abcdef0123456789abcdef";
            Assert.ThrowsAny<Exception>(() => VerifiedCopyReceipt.Read(stream, otherFolder, otherFolder + @"\top.sldasm"));
            stream.Position = 0;
            Assert.ThrowsAny<Exception>(() => VerifiedCopyReceipt.Read(stream, Folder, Folder + @"\other.sldasm"));
        }

        [Theory]
        [InlineData("{\"version\":1,\"version\":1}")]
        [InlineData("{'version':1}")]
        [InlineData("{\"version\":1,}")]
        [InlineData("{\"version\":1} {}")]
        [InlineData("{\"version\":0}")]
        [InlineData("{}")]
        public void MalformedOrOldReceiptsAreRejected(string json)
        {
            using var stream = new MemoryStream(Encoding.UTF8.GetBytes(json));
            Assert.ThrowsAny<Exception>(() => VerifiedCopyReceipt.Read(stream, Folder, Top));
        }

        [Fact]
        public void MissingOrMalformedProofIsRejected()
        {
            var graph = CopyReferenceGraph.Create(Top, new Dictionary<string, IReadOnlyList<string>> { [Top] = Array.Empty<string>() });
            Assert.ThrowsAny<Exception>(() => VerifiedCopyReceipt.Create(Folder, graph,
                new Dictionary<string, string>(), new Dictionary<string, string> { [Top] = new string('a', 64) }));
            Assert.ThrowsAny<Exception>(() => VerifiedCopyReceipt.Create(Folder, graph,
                new Dictionary<string, string> { [Top] = new string('a', 24) }, new Dictionary<string, string> { [Top] = new string('a', 64) }));
        }

        [Fact]
        public void UnknownFieldsAndDuplicateNamesInAnOtherwiseValidReceiptAreRejected()
        {
            var graph = CopyReferenceGraph.Create(Top, new Dictionary<string, IReadOnlyList<string>> { [Top] = Array.Empty<string>() });
            var receipt = VerifiedCopyReceipt.Create(Folder, graph,
                new Dictionary<string, string> { [Top] = new string('A', 24) },
                new Dictionary<string, string> { [Top] = new string('a', 64) });
            using var output = new MemoryStream();
            receipt.Write(output);
            var json = Encoding.UTF8.GetString(output.ToArray());
            Assert.DoesNotContain(Folder, json, StringComparison.OrdinalIgnoreCase);
            foreach (var changed in new[] { json.Insert(1, "\"extra\":1,"), json.Insert(1, "\"version\":1,") })
            {
                using var input = new MemoryStream(Encoding.UTF8.GetBytes(changed));
                Assert.ThrowsAny<Exception>(() => VerifiedCopyReceipt.Read(input, Folder, Top));
            }
        }

        [Theory]
        [InlineData("\\ud800")]
        [InlineData("\\udc00")]
        [InlineData("\\ud800x")]
        public void UnpairedSurrogateEscapesAreRejectedBeforeNormalization(string invalid)
        {
            var replacement = "\uFFFD";
            var path = Folder + "\\" + replacement + ".sldasm";
            var graph = CopyReferenceGraph.Create(path, new Dictionary<string, IReadOnlyList<string>> { [path] = Array.Empty<string>() });
            var receipt = VerifiedCopyReceipt.Create(Folder, graph,
                new Dictionary<string, string> { [path] = new string('A', 24) },
                new Dictionary<string, string> { [path] = new string('a', 64) });
            using var output = new MemoryStream();
            receipt.Write(output);
            var json = Encoding.UTF8.GetString(output.ToArray()).Replace(replacement, invalid);
            using var input = new MemoryStream(Encoding.UTF8.GetBytes(json));
            Assert.ThrowsAny<Exception>(() => VerifiedCopyReceipt.Read(input, Folder, path));
        }

        [Fact]
        public void MaximumGraphFitsThePreparseTokenBudget()
        {
            var paths = Enumerable.Range(0, 500).Select(i => Folder + "\\model" + i + ".sldasm").ToArray();
            var rows = new Dictionary<string, IReadOnlyList<string>>();
            var remaining = 10000;
            for (var i = 0; i < paths.Length; i++)
            {
                var take = i == 0 ? 499 : Math.Min(remaining, paths.Length - i - 1);
                rows.Add(paths[i], paths.Skip(i + 1).Take(take).ToArray());
                remaining -= take;
            }
            Assert.Equal(0, remaining);
            var graph = CopyReferenceGraph.Create(paths[0], rows);
            var ids = paths.ToDictionary(path => path, path => new string('A', 24));
            var hashes = paths.ToDictionary(path => path, path => new string('a', 64));
            var receipt = VerifiedCopyReceipt.Create(Folder, graph, ids, hashes);
            using var stream = new MemoryStream();
            receipt.Write(stream);
            stream.Position = 0;
            Assert.True(graph.Matches(VerifiedCopyReceipt.Read(stream, Folder, paths[0]).Graph));
        }

        [Fact]
        public void TooManySmallJsonTokensAreRejected()
        {
            var json = "[" + string.Join(",", Enumerable.Repeat("1", 15000)) + "]";
            using var stream = new MemoryStream(Encoding.UTF8.GetBytes(json));
            var error = Assert.Throws<InvalidDataException>(() => VerifiedCopyReceipt.Read(stream, Folder, Top));
            Assert.Equal("Too many JSON tokens.", error.Message);
        }

        [Fact]
        public void ValidSurrogatePairsInEscapesRoundTrip()
        {
            var path = Folder + "\\\uD83D\uDE00.sldasm";
            var graph = CopyReferenceGraph.Create(path, new Dictionary<string, IReadOnlyList<string>> { [path] = Array.Empty<string>() });
            var receipt = VerifiedCopyReceipt.Create(Folder, graph,
                new Dictionary<string, string> { [path] = new string('A', 24) },
                new Dictionary<string, string> { [path] = new string('a', 64) });
            using var output = new MemoryStream();
            receipt.Write(output);
            var json = Encoding.UTF8.GetString(output.ToArray()).Replace("\uD83D\uDE00", "\\ud83d\\ude00");
            using var input = new MemoryStream(Encoding.UTF8.GetBytes(json));
            Assert.True(graph.Matches(VerifiedCopyReceipt.Read(input, Folder, path).Graph));
        }
    }
}
