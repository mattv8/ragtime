using System;
using System.IO;
using System.Linq;
using System.Text.RegularExpressions;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

namespace Ragtime.SolidWorks.Core
{
    /// <summary>Only the inherited desktop pipe accepts this context. Never route it through the server processor.</summary>
    public sealed class DesktopRequest
    {
        private const int DesktopVersion = 1;
        public const int MaxRequestBytes = 8192;

        private DesktopRequest(string id, string operation, JObject args, JObject context)
        {
            Id = id;
            Operation = operation;
            Arguments = args;
            Vault = Text(context, "vault");
            Document = Text(context, "document");
            Identity = Text(context, "identity");
            Connect = context["connect"]?.Type == JTokenType.Boolean && (bool)context["connect"]!;
            ValidateContext(context);
            ValidateArguments();
        }

        public string Id { get; }
        public string Operation { get; }
        public JObject Arguments { get; }
        public string? Document { get; }
        public string? Vault { get; }
        public string? Identity { get; }
        public bool Connect { get; }
        public static JArray Capabilities => new JArray(DesktopRequestPolicy.Names);

        public static JObject Hello(string account, string version) => new JObject
        {
            ["protocol"] = ProtocolInfo.Version,
            ["desktop"] = DesktopVersion,
            ["host_version"] = version,
            ["account"] = account,
            ["capabilities"] = Capabilities,
        };

        public static DesktopRequest Parse(string line, string account)
        {
            if (WireJson.ByteCount(line) > MaxRequestBytes) throw Invalid();
            using var reader = new JsonTextReader(new StringReader(line)) { MaxDepth = 6, DateParseHandling = DateParseHandling.None };
            try
            {
                var frame = JObject.Load(reader, new JsonLoadSettings { DuplicatePropertyNameHandling = DuplicatePropertyNameHandling.Error });
                if (reader.Read() || frame.Count != 5 || frame["context"] is not JObject context || frame["arguments"] is not JObject args
                    || !WireJson.TryGetInteger(frame["protocol"], out var protocol) || protocol != ProtocolInfo.Version
                    || !WireJson.TryGetInteger(context["desktop"], out var desktop) || desktop != DesktopVersion
                    || string.IsNullOrWhiteSpace(account) || Text(context, "account") != account
                    || !Guid.TryParseExact(Text(frame, "id"), "D", out _)) throw Invalid();
                var operation = Text(frame, "operation");
                if (operation == null || !DesktopRequestPolicy.Allows(operation))
                    throw HostError.Coded("operation_not_allowed", "Unavailable desktop operation.");
                return new DesktopRequest(Text(frame, "id")!, operation, args, context);
            }
            catch (JsonException) { throw Invalid(); }
        }

        private void ValidateContext(JObject context)
        {
            var signed = Identity != null && Regex.IsMatch(Identity, @"\A[a-f0-9]{64}\z");
            if (Vault != null)
            {
                if (!signed || !(Connect ? Operation == "pdm.status" : DesktopRequestPolicy.RequiresVault(Operation))
                    || context.Count != (Connect ? 5 : 4)) throw Invalid();
                return;
            }
            if (Document != null)
            {
                if (!Document.EndsWith(".sldprt", StringComparison.OrdinalIgnoreCase) || !CopyReferenceGraph.IsPlainPath(Document)
                    || !(Operation == "status" || DesktopRequestPolicy.RequiresPart(Operation))
                    || (!signed && Operation != "status") || context.Count != (signed ? 4 : 3)) throw Invalid();
                return;
            }
            if (context.Count != 2 || DesktopRequestPolicy.RequiresVault(Operation) || DesktopRequestPolicy.RequiresPart(Operation)) throw Invalid();
        }

        private void ValidateArguments()
        {
            switch (Operation)
            {
                case "pdm.search":
                    var query = Text(Arguments, "query");
                    if (query == null || query.Length > 255 || query.Any(char.IsControl)
                        || query.IndexOfAny("\"<>|:*?\\/;[]%".ToCharArray()) >= 0
                        || (Arguments.Count != 1 && !(Arguments.Count == 2 && Positive("limit", 25)))) throw Invalid();
                    return;
                case "pdm.lookup":
                case "pdm.references":
                    if (Arguments.Count != 2 || !Positive("document_id") || !Positive("folder_id")) throw Invalid();
                    return;
                case "model.preview":
                    if (Arguments.Count == 0) return;
                    if (Arguments.Count != 1 || Text(Arguments, "view") is not ("front" or "right" or "top" or "isometric")) throw Invalid();
                    return;
                case "model.export":
                    if (Arguments.Count != 1 || Text(Arguments, "format") is not ("step" or "stl" or "3mf" or "glb")) throw Invalid();
                    return;
                default:
                    if (Arguments.Count != 0) throw Invalid();
                    return;
            }
        }

        private bool Positive(string name, int limit = int.MaxValue) =>
            WireJson.TryGetInteger(Arguments[name], out var value) && value > 0 && value <= limit;

        private static string? Text(JObject obj, string name)
        {
            if (obj[name] == null) return null;
            if (obj[name]!.Type != JTokenType.String || string.IsNullOrWhiteSpace((string?)obj[name])) throw Invalid();
            return (string?)obj[name];
        }

        private static HostErrorException Invalid() => HostError.Coded(ErrorCodes.InvalidArguments, "Invalid desktop request.");
    }
}
