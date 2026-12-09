using System;
using System.Collections.Generic;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using System.Threading;

namespace Ragtime.SolidWorks.Core
{
    /// <summary>A non-reentrant, cross-process lease for a plain local copy folder path.</summary>
    public sealed class CopyFolderLease : IDisposable
    {
        [ThreadStatic]
        private static HashSet<string>? _held;
        private readonly Mutex _mutex;
        private readonly string _name;
        private readonly int _threadId;
        private bool _disposed;

        private CopyFolderLease(Mutex mutex, string name)
        {
            _mutex = mutex;
            _name = name;
            _threadId = Thread.CurrentThread.ManagedThreadId;
        }

        /// <summary>Returns null on contention, unsafe paths, abandoned ownership, or mutex errors. Dispose on the acquiring thread.</summary>
        public static CopyFolderLease? TryAcquire(string folder)
        {
            Mutex? mutex = null;
            var acquired = false;
            try
            {
                var key = LexicalFolderKey(folder);
                if (key == null) return null;
                string name;
                using (var sha = SHA256.Create())
                    name = "Global\\RagtimeSolidWorksCopy-" + BitConverter.ToString(sha.ComputeHash(Encoding.UTF8.GetBytes(key))).Replace("-", "");
                if (_held != null && _held.Contains(name)) return null;
                mutex = new Mutex(false, name);
                try
                {
                    if (!mutex.WaitOne(0))
                    {
                        mutex.Dispose();
                        return null;
                    }
                    acquired = true;
                }
                catch (AbandonedMutexException)
                {
                    // Ownership was transferred but the previous operation may be incomplete.
                    mutex.ReleaseMutex();
                    mutex.Dispose();
                    return null;
                }

                if (_held == null) _held = new HashSet<string>();
                _held.Add(name);
                return new CopyFolderLease(mutex, name);
            }
            catch (Exception)
            {
                if (acquired) mutex?.ReleaseMutex();
                mutex?.Dispose();
                return null;
            }
        }

        /// <summary>Releases ownership; must be called on the acquiring thread.</summary>
        public void Dispose()
        {
            if (_disposed) return;
            if (Thread.CurrentThread.ManagedThreadId != _threadId)
                throw new InvalidOperationException("The copy folder lease must be released on its acquiring thread.");
            try { _mutex.ReleaseMutex(); }
            finally
            {
                _held!.Remove(_name);
                _mutex.Dispose();
                _disposed = true;
            }
        }

        private static string? LexicalFolderKey(string? folder)
        {
            if (string.IsNullOrEmpty(folder)) return null;
            var path = folder!.TrimEnd('\\');
            if (path.Length < 4 || path.Length > 259
                || !((path[0] >= 'A' && path[0] <= 'Z') || (path[0] >= 'a' && path[0] <= 'z'))
                || path[1] != ':' || path[2] != '\\') return null;
            foreach (var segment in path.Substring(3).Split('\\'))
            {
                if (segment.Length == 0 || segment.Length > 255 || segment.EndsWith(".", StringComparison.Ordinal)
                    || segment.EndsWith(" ", StringComparison.Ordinal)
                    || segment.IndexOfAny(new[] { '/', ':', '*', '?', '"', '<', '>', '|', '~' }) >= 0
                    || segment.Any(char.IsControl)) return null;
                var stem = segment.Split('.')[0].ToUpperInvariant();
                if (stem.EndsWith(" ", StringComparison.Ordinal) || stem == "CON" || stem == "PRN" || stem == "AUX" || stem == "NUL"
                    || (stem.Length == 4 && (stem.StartsWith("COM", StringComparison.Ordinal) || stem.StartsWith("LPT", StringComparison.Ordinal))
                        && ("123456789¹²³".IndexOf(stem[3]) >= 0))) return null;
            }
            return path.ToUpperInvariant();
        }
    }
}
