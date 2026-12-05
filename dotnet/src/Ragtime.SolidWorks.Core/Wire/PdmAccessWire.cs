using System;
using Newtonsoft.Json;
using Newtonsoft.Json.Converters;
using Newtonsoft.Json.Serialization;

namespace Ragtime.SolidWorks.Core
{
    /// <summary>
    /// One-line JSON between the host and the PDM administration child process. The host writes one request line to
    /// the child's stdin; the child writes exactly one result line or one error line. Names are snake_case and enum
    /// values are snake_case words. Only the request line carries the administrator password.
    /// </summary>
    public static class PdmAccessWire
    {
        private static readonly JsonSerializerSettings Settings = new JsonSerializerSettings
        {
            NullValueHandling = NullValueHandling.Include,
            ContractResolver = new DefaultContractResolver { NamingStrategy = new SnakeCaseNamingStrategy() },
            Converters = { new StringEnumConverter(new SnakeCaseNamingStrategy(), false) },
        };

        /// <summary>Serializes a request as one line. This is the only line that carries the password.</summary>
        public static string WriteRequest(PdmAccessRequest request) => JsonConvert.SerializeObject(request, Settings);

        /// <summary>Reads a request line. Throws <see cref="FormatException"/> when the line is not a valid request.</summary>
        public static PdmAccessRequest ReadRequest(string line) =>
            Read<PdmAccessRequest>(line, "request");

        /// <summary>Serializes a result as one line.</summary>
        public static string WriteResult(PdmAccessResult result) => JsonConvert.SerializeObject(result, Settings);

        /// <summary>Reads a result line. Throws <see cref="FormatException"/> when the line is not a valid result.</summary>
        public static PdmAccessResult ReadResult(string line) =>
            Read<PdmAccessResult>(line, "result");

        /// <summary>Serializes a gateway failure as one error line. The exception message is the only text carried.</summary>
        public static string WriteError(PdmGatewayException error)
        {
            var line = new ErrorLine
            {
                Error = new ErrorBody
                {
                    Kind = error.Kind,
                    Message = error.Message,
                    HResult = error.HResultCode,
                    PdmError = error.PdmError,
                    Stage = error.Stage,
                    MemberAdded = error.MemberAdded,
                },
            };
            return JsonConvert.SerializeObject(line, Settings);
        }

        /// <summary>Reads an error line back into the exception the host rethrows. Throws <see cref="FormatException"/> when malformed.</summary>
        public static PdmGatewayException ReadError(string line)
        {
            var parsed = Read<ErrorLine>(line, "error");
            var body = parsed.Error;
            if (body == null || body.Kind == null || body.Message == null)
            {
                throw new FormatException("PDM access error line is missing its kind or message.");
            }

            return new PdmGatewayException(
                body.Kind.Value,
                body.Message,
                hresult: body.HResult,
                pdmError: body.PdmError,
                stage: body.Stage,
                memberAdded: body.MemberAdded);
        }

        private static T Read<T>(string line, string what) where T : class
        {
            if (string.IsNullOrWhiteSpace(line))
            {
                throw new FormatException("PDM access " + what + " line is empty.");
            }

            try
            {
                var value = JsonConvert.DeserializeObject<T>(line, Settings);
                return value ?? throw new FormatException("PDM access " + what + " line is null.");
            }
            catch (JsonException error)
            {
                throw new FormatException("PDM access " + what + " line is not valid JSON for this protocol.", error);
            }
        }

        private sealed class ErrorLine
        {
            public ErrorBody? Error { get; set; }
        }

        private sealed class ErrorBody
        {
            public PdmFailureKind? Kind { get; set; }

            public string? Message { get; set; }

            public int? HResult { get; set; }

            public string? PdmError { get; set; }

            public string? Stage { get; set; }

            public bool? MemberAdded { get; set; }
        }
    }
}
