using System;
using System.Linq;

namespace Ragtime.SolidWorks.Core
{
    public interface IDesktopPartChecks
    {
        DesktopPartEvidence ReadClosed(string path);
        SessionDocumentInfo OpenSelected(ISolidWorksSession session, string path, Deadline deadline);
        Func<bool> VerifyLoaded(DocumentRef part);
    }

    /// <summary>Closed-file facts only, collected while the selected file and its ancestors are pinned.</summary>
    public sealed class DesktopPartEvidence
    {
        public bool ExternalLoadingDisabled { get; set; }
        public bool AutomaticTableUpdatesDisabled { get; set; }
        public int? ReferenceCount { get; set; }
        public object? References { get; set; }
        public int ConfigurationCount { get; set; }
        public object? Configurations { get; set; }
        public string? ActiveConfiguration { get; set; }
        public object? VersionHistory { get; set; }

        public void RequireStandalone()
        {
            if (!ExternalLoadingDisabled || !AutomaticTableUpdatesDisabled)
                throw HostError.Coded("cad_reference_options", "External reference settings are not safe for a standalone part.");

            // The API can return a null SAFEARRAY for an empty list *or* an unreadable document.
            // Require an independent zero count and positive saved file/version/configuration reads.
            if (ReferenceCount != 0 || (References != null && !(References is Array references && references.Rank == 1 && references.Length == 0))
                || !ValidNames(VersionHistory) || !ValidNames(Configurations) || ((Array)Configurations!).Length != ConfigurationCount
                || !((Array)Configurations!).Cast<string>().Contains(ActiveConfiguration, StringComparer.Ordinal))
                throw HostError.Coded(ErrorCodes.SolidworksError, "The saved part could not be verified as standalone.");
        }

        private static bool ValidNames(object? value) => value is Array values && values.Rank == 1 && values.Length > 0
            && values.Cast<object>().All(item => item is string name && !string.IsNullOrWhiteSpace(name));
    }
}
