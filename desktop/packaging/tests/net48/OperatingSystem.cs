namespace Ragtime.SolidWorks.Core.Tests
{
    /// <summary>.NET Framework has no OperatingSystem.IsWindows, and runs only on Windows.</summary>
    internal static class OperatingSystem
    {
        public static bool IsWindows() => true;
    }
}
