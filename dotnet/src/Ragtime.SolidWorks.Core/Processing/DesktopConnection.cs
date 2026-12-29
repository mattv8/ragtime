using System;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using Newtonsoft.Json.Linq;

namespace Ragtime.SolidWorks.Core
{
    /// <summary>A pipe is either one command, or one explicit connection followed by reads on the same view.</summary>
    public sealed class DesktopConnection
    {
        private DesktopRequest? _first;

        public void Admit(DesktopRequest request)
        {
            if (_first == null)
            {
                if (request.Vault != null && !request.Connect) throw HostError.Coded("pdm_signed_out", "Connect first.");
                _first = request;
                return;
            }
            if (!_first.Connect || request.Connect || request.Vault != _first.Vault || request.Identity != _first.Identity)
                throw HostError.Coded("pdm_identity_changed", "Select the vault again.");
        }

        public static string Fingerprint(params string[] parts)
        {
            if (parts.Any(string.IsNullOrWhiteSpace)) throw HostError.Coded("selection_changed", "Incomplete identity.");
            using var sha = SHA256.Create();
            var hash = sha.ComputeHash(Encoding.UTF8.GetBytes(WireJson.Compact(new JArray(parts))));
            return BitConverter.ToString(hash).Replace("-", "").ToLowerInvariant();
        }

        public static JObject Failure(DesktopRequest request, string version, Exception error, long elapsed)
        {
            var fallback = request.Operation.StartsWith("pdm.", StringComparison.Ordinal) ? ErrorCodes.PdmError : ErrorCodes.SolidworksError;
            var code = (error as HostErrorException)?.Code switch
            {
                ErrorCodes.InstanceTimeout => ErrorCodes.OperationTimeout,
                ErrorCodes.VersionNotInstalled => "solidworks_not_installed",
                ErrorCodes.SolidworksStartFailed or ErrorCodes.InternalError => fallback,
                string known => known,
                _ => fallback,
            };
            var message = code == "solidworks_not_installed"
                ? "Install or repair SOLIDWORKS and its API redistributables to inspect parts."
                : "Desktop operation failed.";
            return ClientEnvelopes.Failure(request.Id, request.Operation, version, code, message, elapsed);
        }
    }
}
