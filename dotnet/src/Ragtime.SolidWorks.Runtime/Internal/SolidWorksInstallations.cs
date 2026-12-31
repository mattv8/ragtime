using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text;
using Microsoft.Win32;
using Ragtime.SolidWorks.Core;

namespace Ragtime.SolidWorks.Runtime
{
    /// <summary>
    /// Finds installed SolidWorks releases from the 64-bit registry: ProgIDs SldWorks.Application.&lt;major&gt;,
    /// then the CLSID's LocalServer32 executable. Reads only; starts nothing.
    /// </summary>
    internal static class SolidWorksInstallations
    {
        private const string ProgIdPrefix = "SldWorks.Application.";

        // HKCR merges per-user overrides. For executable code use only its machine registrations,
        // with neither registry/environment expansion nor a search for an unqualified executable.
        internal static InstalledSolidWorks Desktop(string? processPath)
        {
            using var machine = RegistryKey.OpenBaseKey(RegistryHive.LocalMachine, RegistryView.Registry64);
            using var classes = machine.OpenSubKey(@"SOFTWARE\Classes") ?? throw new InteropLoadException("not_registered");
            var installs = new List<InstalledSolidWorks>();
            var registered = false;
            for (var year = ProtocolInfo.MinSolidworksYear; year <= ProtocolInfo.MaxSolidworksYear; year++)
            {
                var progId = ProgIdPrefix + SolidWorksVersions.MajorFromYear(year).ToString(CultureInfo.InvariantCulture);
                var path = ExecutableForProgId(classes, progId, machineOnly: true);
                if (path != null) installs.Add(new InstalledSolidWorks(year, path));
                else using (var key = classes.OpenSubKey(progId)) registered |= key != null;
            }
            // Registered, but without a usable local SLDWORKS.exe path.
            if (installs.Count == 0 && registered) throw new InteropLoadException("registration_unusable");
            if (processPath != null)
                processPath = InstalledSolidWorks.LongExecutablePath(processPath, LongPath) ?? throw new InteropLoadException("process_mismatch");
            return InstalledSolidWorks.SelectDesktop(installs, processPath);
        }

        private static string? LongPath(string path)
        {
            var buffer = new StringBuilder(32768);
            var length = GetLongPathName(path, buffer, (uint)buffer.Capacity);
            return length > 0 && length < buffer.Capacity ? buffer.ToString() : null;
        }

        [DllImport("kernel32.dll", CharSet = CharSet.Unicode, EntryPoint = "GetLongPathNameW")]
        private static extern uint GetLongPathName(string path, StringBuilder buffer, uint length);

        /// <summary>Installed releases in the supported year range, newest first.</summary>
        public static IReadOnlyList<InstalledSolidWorks> Discover()
        {
            var found = new Dictionary<int, InstalledSolidWorks>();
            using (var classesRoot = RegistryKey.OpenBaseKey(RegistryHive.ClassesRoot, RegistryView.Registry64))
            {
                foreach (var name in classesRoot.GetSubKeyNames())
                {
                    if (!name.StartsWith(ProgIdPrefix, StringComparison.OrdinalIgnoreCase))
                    {
                        continue;
                    }

                    var majorText = name.Substring(ProgIdPrefix.Length);
                    if (!int.TryParse(majorText, NumberStyles.None, CultureInfo.InvariantCulture, out var major))
                    {
                        continue;
                    }

                    var year = SolidWorksVersions.YearFromMajor(major);
                    if (!SolidWorksVersions.IsSupportedYear(year) || found.ContainsKey(year))
                    {
                        continue;
                    }

                    var exePath = ExecutableForProgId(classesRoot, name);
                    if (exePath != null)
                    {
                        found[year] = new InstalledSolidWorks(year, exePath);
                    }
                }
            }

            return found.Values.OrderByDescending(install => install.Year).ToList();
        }

        /// <summary>Extracts the executable path from a LocalServer32 command line (quotes and arguments removed).</summary>
        public static string? ExecutablePath(string? commandLine)
        {
            if (string.IsNullOrWhiteSpace(commandLine))
            {
                return null;
            }

            var text = commandLine!.Trim();
            if (text.StartsWith("\"", StringComparison.Ordinal))
            {
                var closing = text.IndexOf('"', 1);
                return closing > 1 ? text.Substring(1, closing - 1) : null;
            }

            var exeEnd = text.IndexOf(".exe", StringComparison.OrdinalIgnoreCase);
            return exeEnd >= 0 ? text.Substring(0, exeEnd + 4) : text;
        }

        private static string? ExecutableForProgId(RegistryKey classesRoot, string progId, bool machineOnly = false)
        {
            var options = machineOnly ? RegistryValueOptions.DoNotExpandEnvironmentNames : RegistryValueOptions.None;
            string? clsid;
            using (var clsidKey = classesRoot.OpenSubKey(progId + "\\CLSID"))
            {
                clsid = clsidKey?.GetValue(null, null, options) as string;
            }

            if (string.IsNullOrWhiteSpace(clsid) || (machineOnly && !Guid.TryParseExact(clsid, "B", out _)))
            {
                return null;
            }

            string? commandLine;
            using (var serverKey = classesRoot.OpenSubKey("CLSID\\" + clsid + "\\LocalServer32"))
            {
                commandLine = serverKey?.GetValue(null, null, options) as string;
            }

            var path = ExecutablePath(commandLine);
            if (machineOnly && path != null) path = InstalledSolidWorks.LongExecutablePath(path, LongPath);
            return path != null && File.Exists(path) ? path : null;
        }
    }
}
