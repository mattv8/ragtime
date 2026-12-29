using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using Ragtime.SolidWorks.Core;

namespace Ragtime.SolidWorks.Runtime
{
    /// <summary>Maps only the exact build and installed identities to one set for this single-use process.</summary>
    internal sealed class InteropBindings : IDisposable
    {
        private readonly Dictionary<string, Assembly> _bindings = new Dictionary<string, Assembly>(StringComparer.OrdinalIgnoreCase);

        private InteropBindings(string[] paths) => CompilerReferences = paths;

        internal IReadOnlyList<string> CompilerReferences { get; }

        // Xarial.XCad.SolidWorks.Interops 0.4.0, lib/net40. Each assembly has its own signing key.
        internal static AssemblyName[] BuildReferences() => new[]
        {
            Reference("sldworks", "7c4797c3e4eeac03"),
            Reference("swconst", "19f43e188e4269d8"),
            Reference("swpublished", "89a97bdc5284e6d8"),
        };

        private static AssemblyName Reference(string suffix, string token) =>
            new AssemblyName($"SolidWorks.Interop.{suffix}, Version=30.0.0.5041, Culture=neutral, PublicKeyToken={token}");

        // Caller holds verified file and directory pins throughout the binding lifetime.
        internal static InteropBindings Bind(string redist, int year, IReadOnlyList<AssemblyName> references)
        {
            var paths = references.Select(r => Path.Combine(redist, r.Name + ".dll")).ToArray();
            var installed = paths.Select(path => InteropLoadException.OpenFile(path, file =>
                InteropLoadException.Step("unreadable_file", () => AssemblyName.GetAssemblyName(file)))).ToArray();
            for (var i = 0; i < paths.Length; i++)
            {
                var actual = installed[i];
                var expected = references[i];
                if (actual.Name != expected.Name || !string.IsNullOrEmpty(actual.CultureName))
                    throw new InteropLoadException("wrong_name");
                if (actual.GetPublicKeyToken() is not { Length: 8 } token || !token.SequenceEqual(expected.GetPublicKeyToken()!))
                    throw new InteropLoadException("wrong_token");
                if (actual.Version!.Major != SolidWorksVersions.MajorFromYear(year))
                    throw new InteropLoadException("wrong_version");
            }
            var bindings = new InteropBindings(paths);
            for (var i = 0; i < paths.Length; i++)
            {
                // A byte load does not add the installation folder to the CLR search path.
                var path = paths[i];
                var assembly = InteropLoadException.Step("load_failed", () => Assembly.Load(File.ReadAllBytes(path)));
                if (assembly.FullName != installed[i].FullName)
                    throw new InteropLoadException(InGlobalCache(assembly) ? "cached_copy" : "load_failed");
                bindings._bindings[installed[i].FullName] = assembly;
            }

            AppDomain.CurrentDomain.AssemblyResolve += bindings.OnResolve;
            try
            {
                // AssemblyResolve runs last, so a GAC copy wins. Accept it only with the installed identity,
                // and point the build reference at the same assembly so that types are not split.
                for (var i = 0; i < paths.Length; i++)
                {
                    var name = installed[i].FullName;
                    var loaded = LoadByName(name);
                    if (!ReferenceEquals(loaded, bindings._bindings[name]) && !(InGlobalCache(loaded) && loaded.FullName == name))
                        throw Conflict(loaded);
                    bindings._bindings[name] = loaded;
                    bindings._bindings[references[i].FullName] = loaded;
                    var build = LoadByName(references[i].FullName);
                    if (!ReferenceEquals(build, loaded)) throw Conflict(build);
                }
                return bindings;
            }
            catch
            {
                bindings.Dispose();
                throw;
            }
        }

        private Assembly? OnResolve(object? sender, ResolveEventArgs args) => Resolve(args.Name);

        private static Assembly LoadByName(string name) => InteropLoadException.Step("load_failed", () => Assembly.Load(name));

        private static InteropLoadException Conflict(Assembly found) =>
            new InteropLoadException(InGlobalCache(found) ? "cached_copy" : "already_loaded");

#pragma warning disable SYSLIB0005 // Always false on modern .NET, where only the portable tests run.
        private static bool InGlobalCache(Assembly assembly) => assembly.GlobalAssemblyCache;
#pragma warning restore SYSLIB0005

        internal Assembly? Resolve(string name) => _bindings.TryGetValue(name, out var assembly) ? assembly : null;

        public void Dispose() => AppDomain.CurrentDomain.AssemblyResolve -= OnResolve;
    }
}
