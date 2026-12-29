using System;
using System.Runtime.InteropServices;

namespace Ragtime.SolidWorks.Runtime
{
    /// <summary>
    /// Verifies a strong-name signature with the CLR already running in this process. The flat mscoree.dll export of the
    /// same name is a legacy activation API that can ask Windows for .NET Framework 3.5.
    /// </summary>
    internal static class StrongNameSignature
    {
        private static readonly Guid ClassId = new Guid("B79B0ACD-F5CD-409B-B5A5-A16244610B92");

        /// <summary>Throws unless the signature was really verified; registry skip-verification entries do not count.</summary>
        internal static void Require(string path)
        {
            // Separate codes: a CLR that cannot run the check is a fault here, not in the installed file.
            var strongName = InteropLoadException.Step("signature_check_unavailable", () =>
                (IClrStrongName)RuntimeEnvironment.GetRuntimeInterfaceAsObject(ClassId, typeof(IClrStrongName).GUID));
            var result = strongName.StrongNameSignatureVerificationEx(path, 1, out var verified);
            var failure = InteropLoadException.SignatureFailure(result, verified != 0);
            if (failure != null) throw new InteropLoadException(failure);
        }

        // ICLRStrongName in metahost.idl. The placeholders only keep the last method in its slot; never call them.
        [ComImport]
        [Guid("9FD93CCF-3280-4391-B3A9-96E1CDE77C8D")]
        [InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
        private interface IClrStrongName
        {
            void GetHashFromAssemblyFile();
            void GetHashFromAssemblyFileW();
            void GetHashFromBlob();
            void GetHashFromFile();
            void GetHashFromFileW();
            void GetHashFromHandle();
            void StrongNameCompareAssemblies();
            void StrongNameFreeBuffer();
            void StrongNameGetBlob();
            void StrongNameGetBlobFromImage();
            void StrongNameGetPublicKey();
            void StrongNameHashSize();
            void StrongNameKeyDelete();
            void StrongNameKeyGen();
            void StrongNameKeyGenEx();
            void StrongNameKeyInstall();
            void StrongNameSignatureGeneration();
            void StrongNameSignatureGenerationEx();
            void StrongNameSignatureSize();
            void StrongNameSignatureVerification();

            [PreserveSig]
            int StrongNameSignatureVerificationEx([MarshalAs(UnmanagedType.LPWStr)] string path, byte force, out byte verified);
        }
    }
}
