using System;
using System.IO;
using Ragtime.SolidWorks.Core;

namespace Ragtime.SolidWorks.Runtime
{
    /// <summary>
    /// Why the installed SOLIDWORKS API could not be used, as a fixed code for the local log. Codes are literals only:
    /// never put a path, a file's content or another exception's message in one.
    /// </summary>
    internal sealed class InteropLoadException(string code) : Exception(code)
    {
        internal string Code { get; } = code;

        /// <summary>Reports the code locally. The caller gets one repair message without the cause.</summary>
        internal static T Guard<T>(Func<T> load, Action<string> report)
        {
            try
            {
                return load();
            }
            catch (Exception error)
            {
                report((error as InteropLoadException)?.Code ?? "unexpected");
                throw Unavailable();
            }
        }

        internal static HostErrorException Unavailable() =>
            HostError.Coded(ErrorCodes.VersionNotInstalled, "Install or repair SOLIDWORKS and its API redistributables.");

        /// <summary>Null only for a verified signature. Errors of the check itself do not blame the installed file.</summary>
        internal static string? SignatureFailure(int result, bool verified) => unchecked((uint)result) switch
        {
            0 => verified ? null : "bad_signature",
            0x8013141A or 0x8013141B => "bad_signature", // CORSEC_E_INVALID_STRONGNAME, CORSEC_E_MISSING_STRONGNAME
            0x8013141D => "unreadable_file", // CORSEC_E_INVALID_IMAGE_FORMAT
            _ => "signature_check_unavailable",
        };

        internal static T OpenFile<T>(string path, Func<string, T> open)
        {
            if (!File.Exists(path)) throw new InteropLoadException("file_missing");
            return Step("file_refused", () => open(path));
        }

        /// <summary>Gives any uncoded failure of one step the code of that step.</summary>
        internal static T Step<T>(string code, Func<T> step)
        {
            try
            {
                return step();
            }
            catch (Exception error) when (error is not InteropLoadException)
            {
                throw new InteropLoadException(code);
            }
        }
    }
}
