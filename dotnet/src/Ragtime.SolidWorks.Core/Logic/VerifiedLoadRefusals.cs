using System.Collections.Generic;
using System.Linq;

namespace Ragtime.SolidWorks.Core
{
    /// <summary>Decides and words the refusals of a verified copy's open and load checks.</summary>
    public static class VerifiedLoadRefusals
    {
        private const int MaxNamedFiles = 5;

        /// <summary>True when an open reported no error and no warning other than the tolerated bits.</summary>
        public static bool IsTolerated(int errors, int warnings, int toleratedWarnings) =>
            errors == 0 && (warnings & ~toleratedWarnings) == 0;

        /// <summary>The refusal for an open that reported errors or untolerated warnings, with the warnings named.</summary>
        public static string OpenFailure(string subject, int errors, int warnings, int toleratedWarnings) =>
            "Could not open the " + subject + " cleanly: errors " + errors + ", warnings " + NameList(warnings & ~toleratedWarnings) + ".";

        /// <summary>The document-count refusal; lists up to five planned files that were not loaded.</summary>
        public static string DocumentCount(int loaded, int copied, IReadOnlyList<string> notLoaded)
        {
            var text = "SolidWorks loaded " + loaded + " documents; the copy has " + copied + " files";
            if (notLoaded.Count == 0)
            {
                return text + ".";
            }

            var shown = string.Join(", ", notLoaded.Take(MaxNamedFiles));
            var more = notLoaded.Count > MaxNamedFiles ? ", and " + (notLoaded.Count - MaxNamedFiles) + " more" : string.Empty;
            return text + "; not loaded: " + shown + more + ".";
        }

        private static string NameList(int bits)
        {
            var names = FileLoadWarnings.NamesOf(bits);
            return names.Count == 0 ? "none" : string.Join(", ", names);
        }
    }
}
