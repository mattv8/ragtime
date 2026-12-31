using System;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Security.Principal;
using System.Threading;
using Newtonsoft.Json.Linq;
using Ragtime.SolidWorks.Core;
using Ragtime.SolidWorks.Pdm;

namespace Ragtime.SolidWorks.Host
{
    /// <summary>Private inherited streams only. No named listener, task registration or script worker. Only a fixed reason code for a failed SOLIDWORKS API load goes to host.log.</summary>
    internal sealed class DesktopCommand
    {
        private readonly DesktopConnection _connection = new DesktopConnection();
        private readonly string _version = HostEnvironment.ReadHostVersion();
        private readonly string _account = CurrentAccount();
        private readonly CancellationTokenSource _disconnected = new CancellationTokenSource();
        private readonly ManualResetEventSlim _finished = new ManualResetEventSlim();
        private DesktopPdmSession? _vault;

        public static int Run()
        {
            var result = ExitCodes.Failure;
            var thread = new Thread(() =>
            {
                try { result = new DesktopCommand().Serve(); }
                catch (Exception) { result = ExitCodes.Failure; }
            });
            thread.SetApartmentState(ApartmentState.STA);
            thread.Start();
            thread.Join();
            return result;
        }

        private int Serve()
        {
            using var self = Process.GetCurrentProcess();
            if (self.SessionId == 0 || !Environment.UserInteractive || !PrivatePipe(-10) || !PrivatePipe(-11))
                return ExitCodes.Failure;

            var lines = new BlockingCollection<string>(1);
            new Thread(() => ReadInput(lines)) { IsBackground = true }.Start();
            using var output = Console.OpenStandardOutput();
            Write(output, DesktopRequest.Hello(_account, _version), null);
            try
            {
                foreach (var line in lines.GetConsumingEnumerable())
                {
                    if (_disconnected.IsCancellationRequested) return ExitCodes.Failure;
                    var request = DesktopRequest.Parse(line, _account);
                    var watch = Stopwatch.StartNew();
                    byte[]? bytes = null;
                    JObject response;
                    try
                    {
                        if (CurrentAccount() != _account) return ExitCodes.Failure;
                        _connection.Admit(request);
                        var result = Execute(request, out bytes);
                        Pager.RequireFits(result, ProtocolInfo.MaxResultBytes);
                        response = ResponseEnvelope.Success(request.Id, request.Operation, result,
                            HostInfo.ForHost(_version), watch.ElapsedMilliseconds);
                    }
                    catch (Exception error)
                    {
                        response = DesktopConnection.Failure(request, _version, error, watch.ElapsedMilliseconds);
                        bytes = null;
                    }
                    if (_disconnected.IsCancellationRequested) return ExitCodes.Failure;
                    Write(output, response, bytes);
                    if (_vault == null || (!(bool)response["ok"]!
                        && (string?)response["error"]!["code"] is not ("pdm_access_denied" or ErrorCodes.ResultTooLarge)))
                        break;
                }
                return ExitCodes.Success;
            }
            finally
            {
                _vault?.Dispose();
                _finished.Set();
            }
        }

        private JObject Execute(DesktopRequest request, out byte[]? bytes)
        {
            bytes = null;
            if (request.Operation == "describe") return new JObject { ["operations"] = DesktopRequest.Capabilities };
            if (request.Connect)
            {
                _vault = DesktopPdmSession.Connect(_account, request);
                return _vault.ConnectedView();
            }
            if (request.Operation == "pdm.status") return DesktopPdmSession.Status(_account);
            if (_vault != null) return DesktopVaultReader.Execute(request, _vault);
            return DesktopCad.Execute(request, _account, _disconnected.Token, out bytes);
        }

        private void ReadInput(BlockingCollection<string> lines)
        {
            try
            {
                using var input = Console.OpenStandardInput();
                while (true)
                {
                    var frame = LineReader.ReadAsync(input, DesktopRequest.MaxRequestBytes).GetAwaiter().GetResult();
                    if (frame.Kind != LineReadKind.Line || !frame.Terminated || !Utf8Text.TryDecode(frame.Bytes, out var line)
                        || !lines.TryAdd(line)) break;
                }
            }
            catch (IOException) { }
            // Give the STA its save-aware cleanup path even if Python disappeared during the operation.
            _disconnected.Cancel();
            lines.CompleteAdding();
            if (!_finished.Wait(TimeSpan.FromSeconds(12))) Environment.Exit(ExitCodes.Failure);
        }

        private static void Write(Stream stream, JObject frame, byte[]? content)
        {
            var line = Utf8Text.Encode(ResponseEnvelope.ToLine(frame) + "\n");
            stream.Write(line, 0, line.Length);
            if (content != null) stream.Write(content, 0, content.Length);
            stream.Flush();
        }

        private static string CurrentAccount()
        {
            using var identity = WindowsIdentity.GetCurrent();
            return identity.User.Value;
        }

        private static bool PrivatePipe(int id)
        {
            var handle = GetStdHandle(id);
            const uint pipe = 3;
            const uint inherit = 1;
            return GetFileType(handle) == pipe && SetHandleInformation(handle, inherit, 0);
        }

        [DllImport("kernel32.dll")]
        private static extern IntPtr GetStdHandle(int id);

        [DllImport("kernel32.dll")]
        private static extern uint GetFileType(IntPtr handle);

        [DllImport("kernel32.dll")]
        private static extern bool SetHandleInformation(IntPtr handle, uint mask, uint flags);
    }
}
