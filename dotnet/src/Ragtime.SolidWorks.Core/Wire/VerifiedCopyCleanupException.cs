using System;

namespace Ragtime.SolidWorks.Core
{
    /// <summary>Signals that a verified-copy operation could not establish safe session cleanup.</summary>
    public sealed class VerifiedCopyCleanupException : Exception
    {
        public VerifiedCopyCleanupException(string message, Exception? inner = null) : base(message, inner) { }
    }
}
