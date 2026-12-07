using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

namespace Ragtime.SolidWorks.Core
{
    /// <summary>Host-generated proof bound to one generated copy folder.</summary>
    public sealed class VerifiedCopyReceipt
    {
        public const string FileName = ".ragtime-verified-copy.json";
        private const int MaxBytes = 4 * 1024 * 1024;
        private readonly string _folder;
        private static readonly StringComparer Paths = StringComparer.OrdinalIgnoreCase;

        private VerifiedCopyReceipt(string folder, CopyReferenceGraph graph, Dictionary<string, string> identities, Dictionary<string, string> hashes)
        {
            _folder = folder;
            Graph = graph;
            Identities = new ReadOnlyDictionary<string, string>(identities);
            Hashes = new ReadOnlyDictionary<string, string>(hashes);
        }

        public CopyReferenceGraph Graph { get; }
        public IReadOnlyDictionary<string, string> Identities { get; }
        public IReadOnlyDictionary<string, string> Hashes { get; }

        public static VerifiedCopyReceipt Create(string folder, CopyReferenceGraph graph, IReadOnlyDictionary<string, string> identities,
            IReadOnlyDictionary<string, string> hashes)
        {
            ValidateFolder(folder);
            if (graph == null || identities == null || hashes == null) throw new ArgumentException("Incomplete proof.");
            var ids = CopyProof(graph, identities, 24, true);
            var sums = CopyProof(graph, hashes, 64, false);
            foreach (var path in graph.DirectReferences.Keys)
                if (!path.StartsWith(folder + "\\", StringComparison.OrdinalIgnoreCase)) throw new ArgumentException("Graph outside folder.");
            return new VerifiedCopyReceipt(folder, graph, ids, sums);
        }

        public void Write(Stream stream)
        {
            if (stream == null) throw new ArgumentNullException(nameof(stream));
            var nodes = new JArray();
            foreach (var row in Graph.DirectReferences)
                nodes.Add(new JObject { ["path"] = Relative(row.Key), ["children"] = new JArray(row.Value.Select(Relative)),
                    ["identity"] = Identities[row.Key], ["sha256"] = Hashes[row.Key] });
            var json = new JObject { ["version"] = 1, ["folder"] = FolderDigest(_folder), ["top"] = Relative(Graph.TopPath), ["nodes"] = nodes };
            var bytes = new UTF8Encoding(false, true).GetBytes(json.ToString(Formatting.None));
            if (bytes.Length > MaxBytes) throw new InvalidDataException("Receipt too large.");
            stream.Write(bytes, 0, bytes.Length);
        }

        public static VerifiedCopyReceipt Read(Stream stream, string folder, string topPath)
        {
            ValidateFolder(folder);
            if (stream == null) throw new ArgumentNullException(nameof(stream));
            using (var buffer = new MemoryStream())
            {
                var chunk = new byte[8192];
                int count;
                while ((count = stream.Read(chunk, 0, Math.Min(chunk.Length, MaxBytes + 1 - (int)buffer.Length))) > 0)
                {
                    buffer.Write(chunk, 0, count);
                    if (buffer.Length > MaxBytes) throw new InvalidDataException("Receipt too large.");
                }
                var text = new UTF8Encoding(false, true).GetString(buffer.ToArray());
                StrictJson.Validate(text);
                using (var reader = new JsonTextReader(new StringReader(text)) { DateParseHandling = DateParseHandling.None, MaxDepth = 16 })
                {
                    var root = JObject.Load(reader, new JsonLoadSettings { DuplicatePropertyNameHandling = DuplicatePropertyNameHandling.Error });
                    Fields(root, "version", "folder", "top", "nodes");
                    if (root["version"]?.Type != JTokenType.Integer || (long)root["version"]! != 1
                        || String(root["folder"]) != FolderDigest(folder)) throw new InvalidDataException("Unsupported or misplaced receipt.");
                    var top = Expand(folder, String(root["top"]));
                    if (!Paths.Equals(top, topPath)) throw new InvalidDataException("Wrong top file.");
                    if (!(root["nodes"] is JArray nodes) || nodes.Count == 0 || nodes.Count > 500) throw new InvalidDataException("Invalid nodes.");
                    var rows = new Dictionary<string, IReadOnlyList<string>>(Paths);
                    var identities = new Dictionary<string, string>(Paths);
                    var hashes = new Dictionary<string, string>(Paths);
                    foreach (var token in nodes)
                    {
                        if (!(token is JObject node)) throw new InvalidDataException("Invalid node.");
                        Fields(node, "path", "children", "identity", "sha256");
                        var path = Expand(folder, String(node["path"]));
                        if (!(node["children"] is JArray children) || children.Count > 10000) throw new InvalidDataException("Invalid children.");
                        var references = children.Select(child => Expand(folder, String(child))).ToArray();
                        if (new HashSet<string>(references, Paths).Count != references.Length) throw new InvalidDataException("Duplicate edge.");
                        rows.Add(path, references);
                        identities.Add(path, String(node["identity"]));
                        hashes.Add(path, String(node["sha256"]));
                    }
                    return Create(folder, CopyReferenceGraph.Create(top, rows), identities, hashes);
                }
            }
        }

        private string Relative(string path) => path.Substring(_folder.Length + 1);

        private static string Expand(string folder, string relative)
        {
            var path = folder + "\\" + relative;
            if (!CopyReferenceGraph.IsPlainPath(path)) throw new InvalidDataException("Invalid relative path.");
            return path;
        }

        private static void ValidateFolder(string folder)
        {
            if (!CopyReferenceGraph.IsPlainPath(folder)) throw new ArgumentException("Invalid folder.");
            var split = folder.LastIndexOf('\\');
            var name = folder.Substring(split + 1);
            var parent = folder.Substring(0, split);
            if (name.Length != 32 || !name.All(c => (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'))
                || !parent.EndsWith("\\copies", StringComparison.OrdinalIgnoreCase)) throw new ArgumentException("Invalid generated folder.");
        }

        private static Dictionary<string, string> CopyProof(CopyReferenceGraph graph, IReadOnlyDictionary<string, string> input, int length, bool upper)
        {
            if (input.Count != graph.DirectReferences.Count) throw new ArgumentException("Incomplete proof.");
            var result = new Dictionary<string, string>(Paths);
            foreach (var pair in input)
            {
                if (!graph.DirectReferences.ContainsKey(pair.Key) || pair.Value == null || pair.Value.Length != length
                    || !pair.Value.All(c => (c >= '0' && c <= '9') || (upper ? c >= 'A' && c <= 'F' : c >= 'a' && c <= 'f')))
                    throw new ArgumentException("Invalid proof.");
                result.Add(pair.Key, pair.Value);
            }
            return result;
        }

        private static string FolderDigest(string folder)
        {
            using (var sha = SHA256.Create())
                return string.Concat(sha.ComputeHash(Encoding.UTF8.GetBytes(folder.ToUpperInvariant())).Select(b => b.ToString("x2")));
        }

        private static string String(JToken? token) => token?.Type == JTokenType.String
            ? (string)token! : throw new InvalidDataException("Expected string.");

        private static void Fields(JObject obj, params string[] fields)
        {
            if (obj.Count != fields.Length || obj.Properties().Any(p => !fields.Contains(p.Name, StringComparer.Ordinal)))
                throw new InvalidDataException("Unexpected receipt fields.");
        }

        // Newtonsoft accepts JavaScript extensions; first enforce the JSON grammar.
        private sealed class StrictJson
        {
            // Root and properties, 500 nodes with four fields, and 10,000 edges.
            private const int MaxTokens = 1 + 8 + 500 * 9 + 10000;
            private const int MaxStringLength = 259;
            private readonly string _text;
            private int _pos;
            private int _tokens;
            private StrictJson(string text) { _text = text; }
            public static void Validate(string text)
            {
                var parser = new StrictJson(text);
                parser.Value(0);
                parser.Space();
                if (parser._pos != text.Length) throw new InvalidDataException("Trailing JSON.");
            }
            private void Space() { while (_pos < _text.Length && (_text[_pos] == ' ' || _text[_pos] == '\n' || _text[_pos] == '\r' || _text[_pos] == '\t')) _pos++; }
            private bool Take(char c) { Space(); if (_pos < _text.Length && _text[_pos] == c) { _pos++; return true; } return false; }
            private void Require(char c) { if (!Take(c)) throw new InvalidDataException("Invalid JSON."); }
            private void Value(int depth)
            {
                CountToken();
                if (depth > 16) throw new InvalidDataException("JSON too deep.");
                Space();
                if (_pos >= _text.Length) throw new InvalidDataException("Invalid JSON.");
                if (_text[_pos] == '"') { Quoted(); return; }
                if (Take('{'))
                {
                    if (Take('}')) return;
                    do { CountToken(); Quoted(); Require(':'); Value(depth + 1); if (Take('}')) return; Require(','); } while (true);
                }
                if (Take('['))
                {
                    if (Take(']')) return;
                    do { Value(depth + 1); if (Take(']')) return; Require(','); } while (true);
                }
                // The only non-string scalar in this schema is version 1.
                if (_pos < _text.Length && _text[_pos] == '1') { _pos++; return; }
                throw new InvalidDataException("Invalid JSON scalar.");
            }
            private void Quoted()
            {
                Require('"');
                var length = 0;
                var highSurrogate = false;
                while (_pos < _text.Length)
                {
                    var c = _text[_pos++];
                    if (c == '"')
                    {
                        if (highSurrogate) throw new InvalidDataException("Unpaired surrogate.");
                        return;
                    }
                    if (c < 32) throw new InvalidDataException("Invalid string.");
                    if (c == '\\')
                    {
                        if (_pos >= _text.Length) break;
                        c = _text[_pos++];
                        if (c == 'u')
                        {
                            if (_pos + 4 > _text.Length) break;
                            var value = 0;
                            for (var i = 0; i < 4; i++)
                            {
                                var digit = _text[_pos++];
                                var hex = digit >= '0' && digit <= '9' ? digit - '0'
                                    : digit >= 'a' && digit <= 'f' ? digit - 'a' + 10
                                    : digit >= 'A' && digit <= 'F' ? digit - 'A' + 10 : -1;
                                if (hex < 0) throw new InvalidDataException("Invalid escape.");
                                value = value * 16 + hex;
                            }
                            c = (char)value;
                        }
                        else if ("\"\\/bfnrt".IndexOf(c) < 0) throw new InvalidDataException("Invalid escape.");
                    }
                    if (++length > MaxStringLength) throw new InvalidDataException("JSON string too long.");
                    if (highSurrogate && !char.IsLowSurrogate(c)) throw new InvalidDataException("Unpaired surrogate.");
                    if (!highSurrogate && char.IsLowSurrogate(c)) throw new InvalidDataException("Unpaired surrogate.");
                    highSurrogate = char.IsHighSurrogate(c);
                }
                throw new InvalidDataException("Invalid string.");
            }
            private void CountToken()
            {
                if (++_tokens > MaxTokens) throw new InvalidDataException("Too many JSON tokens.");
            }
        }
    }
}
