using System;
using System.Threading;
using Newtonsoft.Json.Linq;
using Ragtime.SolidWorks.Core;
using SW = global::SolidWorks.Interop.sldworks;
using SWC = global::SolidWorks.Interop.swconst;

namespace Ragtime.SolidWorks.Readers
{
    public static class DesktopPartReader
    {
        public static JObject Inspect(DesktopRequest request, ISolidWorksSession session, Deadline deadline, string work,
            CancellationToken cancellation, DesktopPartOwnership ownership)
        {
            if (session is not SolidWorksSession owned || owned.IsAttached || request.Document == null)
                throw HostError.Coded("solidworks_busy", "An owned instance is required.");
            return DesktopPart.Inspect(request, owned, deadline, work, owned, cancellation, ownership);
        }
    }

    internal sealed partial class SolidWorksSession : IDesktopPartChecks
    {
        private SW.ModelDoc2? _desktopOpened;

        DesktopPartEvidence IDesktopPartChecks.ReadClosed(string path)
        {
            // No search, traversal, link repair, or changes to the user's global SOLIDWORKS preferences.
            return new DesktopPartEvidence
            {
                VersionHistory = _application.VersionHistory(path),
                ConfigurationCount = _application.GetConfigurationCount(path),
                Configurations = _application.GetConfigurationNames(path),
                ActiveConfiguration = _application.GetActiveConfigurationName(path),
                References = _application.GetDocumentDependencies2(path, false, false, false),
                ReferenceCount = _application.IGetDocumentDependenciesCount2(path, false, false, false),
                ExternalLoadingDisabled = _application.GetUserPreferenceIntegerValue(
                    (int)SWC.swUserPreferenceIntegerValue_e.swLoadExternalReferences) == (int)SWC.swLoadExternalReferences_e.swLoadExternalReferences_None,
                AutomaticTableUpdatesDisabled = _application.GetUserPreferenceIntegerValue(
                    (int)SWC.swUserPreferenceIntegerValue_e.swExternalReferencesUpdateOutOfDateLinkedDesignTable)
                    == (int)SWC.swExternalReferencesUpdateOutOfDateLinkedDesignTable_e.swUpdateDesignTable_Prompt,
            };
        }

        SessionDocumentInfo IDesktopPartChecks.OpenSelected(ISolidWorksSession session, string path, Deadline deadline)
        {
            if (!ReferenceEquals(this, session) || _desktopOpened != null)
                throw HostError.Coded("solidworks_busy", "A fresh session is required.");
            return OpenReadOnlySilent(path, null, deadline, model => _desktopOpened = model);
        }

        Func<bool> IDesktopPartChecks.VerifyLoaded(DocumentRef reference)
        {
            // Retain the exact OpenDoc6 object. A later same-path reopen is not this operation's document.
            var model = _desktopOpened ?? throw HostError.Coded("solidworks_busy", "The part was already open.");
            if (!string.Equals(model.GetPathName(), reference.Path, StringComparison.OrdinalIgnoreCase)
                || model.Extension.HasDesignTable() || model.Extension.ListExternalFileReferencesCount() != 0)
                throw HostError.Coded(ErrorCodes.SolidworksError, "The loaded part is not standalone.");
            return () => _application.GetDocumentCount() == 1
                && _application.GetFirstDocument() is SW.ModelDoc2 current
                && ComWalk.Identity(model) == ComWalk.Identity(current)
                && string.Equals(current.GetPathName(), reference.Path, StringComparison.OrdinalIgnoreCase)
                && current.IsOpenedReadOnly() && !current.GetSaveFlag();
        }
    }
}
