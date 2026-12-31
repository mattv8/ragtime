using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Reflection.Metadata;
using System.Reflection.Metadata.Ecma335;
using System.Reflection.PortableExecutable;
using Ragtime.SolidWorks.Runtime;
using Xunit;

namespace Ragtime.SolidWorks.Core.Tests
{
    public sealed class InteropBindingTests : IDisposable
    {
        private readonly string _folder = Directory.CreateTempSubdirectory().FullName;
        private static readonly Version Build = new Version(30, 0, 0, 5041);
        private static readonly Version Installed = new Version(32, 5, 0, 17);

        [Fact]
        public void DesktopStartsLatestButScriptMustMatchTheActualProcess()
        {
            var older = new InstalledSolidWorks(2022, @"C:\CAD 2022\SLDWORKS.exe");
            var newer = new InstalledSolidWorks(2025, @"D:\CAD 2025\SLDWORKS.exe");
            var installs = new[] { older, newer };
            Assert.Same(newer, InstalledSolidWorks.SelectDesktop(installs, null));
            Assert.Same(older, InstalledSolidWorks.SelectDesktop(installs, @"c:\CAD 2022\sldworks.exe"));
            AssertCode("process_mismatch", () => InstalledSolidWorks.SelectDesktop(installs, @"C:\Other\SLDWORKS.exe"));
            var duplicate = new InstalledSolidWorks(2024, newer.ExePath);
            AssertCode("registration_unusable", () => InstalledSolidWorks.SelectDesktop(new[] { newer, duplicate }, newer.ExePath));
            AssertCode("not_registered", () => InstalledSolidWorks.SelectDesktop(Array.Empty<InstalledSolidWorks>(), null));
        }

        [Theory]
        [InlineData("SLDWORKS.exe")]
        [InlineData(@"C:SLDWORKS.exe")]
        [InlineData(@"\Temp\SLDWORKS.exe")]
        [InlineData(@"\\server\CAD\SLDWORKS.exe")]
        [InlineData(@"C:\CAD\..\SLDWORKS.exe")]
        [InlineData(@"C:\%TEMP%\SLDWORKS.exe")]
        [InlineData(@"C:\CAD\Other.exe")]
        public void MachineRegistrationCannotSupplyAnAmbientPath(string path)
        {
            Assert.False(InstalledSolidWorks.IsDesktopExecutable(path));
        }

        private static void AssertCode(string expected, Action load) =>
            Assert.Equal(expected, Assert.Throws<InteropLoadException>(load).Code);

        [Fact]
        public void FailureReportsOnlyAFixedCodeAndKeepsTheUserMessage()
        {
            var codes = new List<string>();
            var known = Assert.Throws<HostErrorException>(() => InteropLoadException.Guard<int>(
                () => throw new InteropLoadException("wrong_token"), codes.Add));
            var unknown = Assert.Throws<HostErrorException>(() => InteropLoadException.Guard<int>(
                () => throw new IOException(@"C:\Users\someone\secret.sldprt"), codes.Add));
            Assert.Equal(new[] { "wrong_token", "unexpected" }, codes);
            Assert.Equal(ErrorCodes.VersionNotInstalled, known.Code);
            Assert.Equal(known.Message, unknown.Message);
            Assert.DoesNotContain("wrong_token", known.Message);
            Assert.Empty(known.Details);
            Assert.Null(unknown.InnerException);
        }

        [Theory]
        [InlineData(0, true, null)]
        [InlineData(0, false, "bad_signature")]
        [InlineData(1, true, "signature_check_unavailable")]
        [InlineData(unchecked((int)0x8013141A), false, "bad_signature")]
        [InlineData(unchecked((int)0x8013141B), false, "bad_signature")]
        [InlineData(unchecked((int)0x8013141D), false, "unreadable_file")]
        [InlineData(unchecked((int)0x8007000E), false, "signature_check_unavailable")]
        [InlineData(unchecked((int)0x8013141A), true, "bad_signature")]
        public void OnlyAVerifiedSignaturePassesAndABrokenCheckDoesNotBlameTheFile(int result, bool verified, string? code)
        {
            Assert.Equal(code, InteropLoadException.SignatureFailure(result, verified));
        }

        [Fact]
        public void SuccessfulLoadReportsNothing()
        {
            Assert.Equal(7, InteropLoadException.Guard(() => 7, code => throw new InvalidOperationException(code)));
        }

        [Fact]
        public void AbsentFileAndRefusedFileHaveDifferentCodes()
        {
            var path = Path.Combine(_folder, "present.dll");
            AssertCode("file_missing", () => InteropLoadException.OpenFile<int>(path, _ => throw new IOException(path)));
            File.WriteAllText(path, "x");
            AssertCode("file_refused", () => InteropLoadException.OpenFile<int>(path, _ => throw new IOException(path)));
            Assert.Equal(path, InteropLoadException.OpenFile(path, opened => opened));
        }

        // Tiny metadata-only PEs with a test identity, not vendor files or valid signatures.
        // The Windows signing check sits outside this portable identity/binding layer.
        private static AssemblyName Reference(string name, Version version)
        {
            var result = new AssemblyName { Name = name, Version = version, CultureName = "" };
            result.SetPublicKey(typeof(object).Assembly.GetName().GetPublicKey());
            return result;
        }

        private void Write(string file, AssemblyName identity)
        {
            var metadata = new MetadataBuilder();
            metadata.AddModule(0, metadata.GetOrAddString(file), metadata.GetOrAddGuid(Guid.NewGuid()), default, default);
            var key = identity.GetPublicKey();
            metadata.AddAssembly(metadata.GetOrAddString(identity.Name!), identity.Version!,
                metadata.GetOrAddString(identity.CultureName ?? ""), key == null ? default : metadata.GetOrAddBlob(key),
                key == null ? 0 : AssemblyFlags.PublicKey, AssemblyHashAlgorithm.Sha1);
            metadata.AddTypeDefinition(TypeAttributes.NotPublic, default, metadata.GetOrAddString("<Module>"),
                default, MetadataTokens.FieldDefinitionHandle(1), MetadataTokens.MethodDefinitionHandle(1));
            var builder = new ManagedPEBuilder(PEHeaderBuilder.CreateLibraryHeader(), new MetadataRootBuilder(metadata),
                new BlobBuilder(), strongNameSignatureSize: 0);
            var bytes = new BlobBuilder();
            builder.Serialize(bytes);
            using var stream = File.Create(Path.Combine(_folder, file));
            bytes.WriteContentTo(stream);
        }

        [Theory]
        [InlineData(30, 0, 0, 5041)]
        [InlineData(30, 0, 0, 5200)]
        [InlineData(32, 5, 0, 17)]
        public void BuildAndScriptReferencesBindToOneInstalledSet(int major, int minor, int build, int revision)
        {
            var version = new Version(major, minor, build, revision);
            var prefix = "Fixture" + Guid.NewGuid().ToString("N");
            var references = new[] { "sldworks", "swconst", "swpublished" }
                .Select(suffix => Reference(prefix + "." + suffix, Build)).ToArray();
            foreach (var reference in references)
                Write(reference.Name + ".dll", Reference(reference.Name!, version));

            using var bindings = InteropBindings.Bind(_folder, 1992 + major, references);
            Assert.Equal(references.Select(r => Path.Combine(_folder, r.Name + ".dll")), bindings.CompilerReferences);
            foreach (var reference in references)
            {
                var loaded = Assembly.Load(reference);
                Assert.Equal(version, loaded.GetName().Version);
                Assert.Same(loaded, Assembly.Load(Reference(reference.Name!, version)));
                Assert.Null(bindings.Resolve(Reference(reference.Name!, new Version(33, 0, 0, 0)).FullName));
                Assert.Null(bindings.Resolve(new AssemblyName { Name = reference.Name, Version = Build }.FullName));
            }
            Assert.Null(bindings.Resolve(Reference(prefix + ".other", Build).FullName));
        }

        [Theory]
        [InlineData(@"C:\PROGRA~1\SOLIDW~1\SLDWORKS.exe", @"C:\Program Files\SOLIDWORKS\SLDWORKS.exe", @"C:\Program Files\SOLIDWORKS\SLDWORKS.exe")]
        [InlineData(@"C:\Program Files\SOLIDWORKS\SLDWORKS.exe", @"C:\Program Files\SOLIDWORKS\SLDWORKS.exe", @"C:\Program Files\SOLIDWORKS\SLDWORKS.exe")]
        [InlineData(@"C:\PROGRA~1\SLDWORKS.exe", null, null)]
        [InlineData(@"C:\PROGRA~1\SLDWORKS.exe", @"C:\Program Files\Other.exe", null)]
        [InlineData(@"C:\PROGRA~1\SLDWORKS.exe", @"\\server\share\SLDWORKS.exe", null)]
        public void ShortRegisteredPathIsExpandedThenChecked(string registered, string? expanded, string? expected)
        {
            Assert.Equal(expected, InstalledSolidWorks.LongExecutablePath(registered, _ => expanded));
        }

        [Theory]
        [InlineData(@"PROGRA~1\SLDWORKS.exe")]
        [InlineData(@"\\server\CAD~1\SLDWORKS.exe")]
        [InlineData(@"C:\PROGRA~1\..\SLDWORKS.exe")]
        [InlineData(@"C:\%TEMP%\SLDWORKS.exe")]
        public void AmbientPathIsRefusedBeforeTheFileSystemIsAsked(string registered)
        {
            Assert.Null(InstalledSolidWorks.LongExecutablePath(registered, _ => throw new InvalidOperationException("expanded")));
        }

        [Fact]
        public void AnEarlierBindingOutsideTheGlobalCacheIsRefused()
        {
            var reference = Reference("Bound" + Guid.NewGuid().ToString("N"), Build);
            Write(reference.Name + ".dll", Reference(reference.Name!, Installed));
            using var existing = InteropBindings.Bind(_folder, 2024, new[] { reference });
            AssertCode("already_loaded", () => InteropBindings.Bind(_folder, 2024, new[] { reference }));
        }

        [Theory]
        [InlineData("missing", "file_missing")]
        [InlineData("wrong-name", "wrong_name")]
        [InlineData("wrong-token", "wrong_token")]
        [InlineData("unsigned", "wrong_token")]
        [InlineData("wrong-culture", "wrong_name")]
        [InlineData("wrong-release", "wrong_version")]
        [InlineData("malformed", "unreadable_file")]
        public void IncompleteOrUntrustedSetNeverPartiallyLoads(string fault, string code)
        {
            var first = Reference("First" + Guid.NewGuid().ToString("N"), Build);
            Write(first.Name + ".dll", Reference(first.Name!, Installed));
            var second = Reference("Second", Installed);
            var expected = Reference("Second", Build);
            switch (fault)
            {
                case "wrong-name": second.Name = "Unrelated"; break;
                case "wrong-token": second.SetPublicKey(typeof(Xunit.FactAttribute).Assembly.GetName().GetPublicKey()); break;
                case "unsigned": second.SetPublicKey(null); break;
                case "wrong-culture": second.CultureName = "fr-FR"; break;
                case "wrong-release": second.Version = new Version(31, 1, 0, 0); break;
            }
            if (fault == "malformed") File.WriteAllText(Path.Combine(_folder, "Second.dll"), "invalid");
            else if (fault != "missing") Write("Second.dll", second);
            AssertCode(code, () => InteropBindings.Bind(_folder, 2024, new[] { first, expected }));
            Assert.DoesNotContain(AppDomain.CurrentDomain.GetAssemblies(), a => a.GetName().Name == first.Name);
        }

        [Theory]
        [InlineData("sldworks")]
        [InlineData("swconst")]
        [InlineData("swpublished")]
        public void MatchingFilenameAndVersionDoNotAuthorizeAnotherPublisher(string suffix)
        {
            var name = "SolidWorks.Interop." + suffix;
            var expected = InteropBindings.BuildReferences().Single(a => a.Name == name);
            Write(name + ".dll", Reference(name, Installed));
            AssertCode("wrong_token", () => InteropBindings.Bind(_folder, 2024, new[] { expected }));
        }

        public void Dispose() => Directory.Delete(_folder, true);
    }
}
