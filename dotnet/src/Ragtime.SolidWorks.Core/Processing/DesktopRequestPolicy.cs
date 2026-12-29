using System;
using System.Collections.Generic;

namespace Ragtime.SolidWorks.Core
{
    /// <summary>
    /// The operations the desktop application may request. Default deny: an operation not listed here, including
    /// a null or empty name, is refused. Matching is ordinal and case-sensitive.
    /// </summary>
    public static class DesktopRequestPolicy
    {
        private enum Selection { None, Part, Vault }

        private static readonly Dictionary<string, Selection> Operations = new Dictionary<string, Selection>(StringComparer.Ordinal)
        {
            ["describe"] = Selection.None,
            ["status"] = Selection.None,
            ["documents.list"] = Selection.Part,
            ["model.summary"] = Selection.Part,
            ["model.preview"] = Selection.Part,
            ["model.export"] = Selection.Part,
            ["pdm.status"] = Selection.None,
            ["pdm.search"] = Selection.Vault,
            ["pdm.lookup"] = Selection.Vault,
            ["pdm.references"] = Selection.Vault,
        };

        internal static IEnumerable<string> Names => Operations.Keys;
        internal static bool RequiresVault(string operation) => Operations[operation] == Selection.Vault;
        internal static bool RequiresPart(string operation) => Operations[operation] == Selection.Part;

        /// <summary>True only for a read-only or export operation the desktop application may run.</summary>
        public static bool Allows(string? operation) =>
            operation != null && Operations.ContainsKey(operation);
    }
}
