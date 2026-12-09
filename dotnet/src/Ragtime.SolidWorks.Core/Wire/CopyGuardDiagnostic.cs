using System;
using System.ComponentModel;
using System.Globalization;
using System.IO;
using System.Linq;
using Newtonsoft.Json.Linq;

namespace Ragtime.SolidWorks.Core
{
    /// <summary>Bounded, non-exception diagnostics for a failed verified-copy guard.</summary>
    public static class CopyGuardDiagnostic
    {
        internal static CopyDriveFailure? DriveReason(uint type) =>
            type == 0 || type == 1 ? CopyDriveFailure.Unavailable : type == 3 ? (CopyDriveFailure?)null : CopyDriveFailure.NotFixed;

        public static HostErrorException Create(string path, string phase, Exception error)
        {
            var reason = Reason(error);
            var file = FileName(path);
            var details = new JObject { ["reason"] = reason, ["phase"] = phase, ["file"] = file };
            if (SafeLocalPath(path)) details["path"] = path;
            var hint = reason == "drive_unavailable" && HasDrivePrefix(path)
                ? "Drive " + path.Substring(0, 2) + " is unavailable."
                : Hint(reason);
            return HostError.Coded(ErrorCodes.SolidworksError,
                "The copy guard could not read " + file + ". " + hint, details);
        }

        private static string Hint(string reason)
        {
            switch (reason)
            {
                case "drive_unavailable": return "The drive is unavailable.";
                case "drive_not_fixed": return "The drive is not a fixed local drive.";
                case "missing_file": return "The file or its parent folder is missing.";
                case "access_denied": return "Access was denied.";
                case "sharing_conflict": return "The file is in use by another process.";
                case "unsafe_path": return "The path or file is not safe for verified copying.";
                default: return "The file could not be opened for reading.";
            }
        }

        private static string Reason(Exception error)
        {
            if ((error as CopyDriveException ?? error.InnerException as CopyDriveException) is CopyDriveException drive)
                return drive.Failure == CopyDriveFailure.Unavailable ? "drive_unavailable" : "drive_not_fixed";
            if (error is CopyPathRejectedException || error is ArgumentException || error is NotSupportedException ||
                error is PathTooLongException) return "unsafe_path";
            if (error is FileNotFoundException || error is DirectoryNotFoundException) return "missing_file";
            if (error is UnauthorizedAccessException || error is System.Security.SecurityException) return "access_denied";
            if (error.InnerException is Win32Exception native)
            {
                switch (native.NativeErrorCode)
                {
                    case 2: case 3: return "missing_file";
                    case 5: return "access_denied";
                    case 32: case 33: return "sharing_conflict";
                    case 123: case 161: case 206: return "unsafe_path";
                }
            }
            return "read_failed";
        }

        private static string FileName(string path)
        {
            var name = (path ?? "").Replace('/', '\\').Split('\\').LastOrDefault() ?? "";
            return name.Length > 0 && name.Length <= 120 && CopyReferenceGraph.IsPlainPath(@"C:\" + name) &&
                SafeDiagnosticText(name) ? name : "file";
        }

        private static bool SafeLocalPath(string path)
        {
            return CopyReferenceGraph.IsPlainPath(path) && SafeDiagnosticText(path);
        }

        private static bool SafeDiagnosticText(string text)
        {
            for (var i = 0; i < text.Length; i++)
            {
                var category = CharUnicodeInfo.GetUnicodeCategory(text, i);
                if (category == UnicodeCategory.Format || category == UnicodeCategory.LineSeparator ||
                    category == UnicodeCategory.ParagraphSeparator) return false;
                if (char.IsHighSurrogate(text[i])) i++;
            }
            return true;
        }

        private static bool HasDrivePrefix(string path) =>
            path != null && path.Length >= 3 && path[1] == ':' && path[2] == '\\' &&
            ((path[0] >= 'A' && path[0] <= 'Z') || (path[0] >= 'a' && path[0] <= 'z'));
    }

    internal enum CopyDriveFailure { Unavailable, NotFixed }

    /// <summary>Internal cause identifying a drive guard refusal.</summary>
    internal sealed class CopyDriveException : Exception
    {
        public CopyDriveException(CopyDriveFailure failure) : base("A fixed local drive is required.") { Failure = failure; }
        public CopyDriveFailure Failure { get; }
    }
}
