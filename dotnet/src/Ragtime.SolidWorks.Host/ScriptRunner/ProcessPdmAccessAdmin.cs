using System;
using System.Diagnostics;
using System.IO;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using Newtonsoft.Json.Linq;
using Ragtime.SolidWorks.Core;

namespace Ragtime.SolidWorks.Host
{
    internal sealed class ProcessPdmAccessAdmin : IPdmAccessAdmin
    {
        private readonly string _exePath;
        private readonly SemaphoreSlim _gate = new SemaphoreSlim(1, 1);

        public ProcessPdmAccessAdmin(string exePath) { _exePath = exePath; }

        public async Task<PdmAccessResult> RunAsync(PdmAccessRequest request, Deadline deadline, CancellationToken cancellationToken)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (!_gate.Wait(0)) throw new PdmGatewayException(PdmFailureKind.Busy, "A PDM permission change is already running.");
            try
            {
                using (var job = JobObject.CreateKillOnClose())
                using (var process = new Process { StartInfo = new ProcessStartInfo(_exePath, CommandNames.PdmAccess) { UseShellExecute = false, CreateNoWindow = true, RedirectStandardInput = true, RedirectStandardOutput = true, RedirectStandardError = true } })
                {
                    process.Start();
                    try { JobObject.Assign(job, process.Handle); }
                    catch { try { process.Kill(); } catch (Exception) { } throw; }
                    var output = LineReader.ReadAsync(process.StandardOutput.BaseStream, 1024 * 1024);
                    var stderr = DrainAsync(process.StandardError);
                    var exchange = ExchangeAsync(process, request, output, stderr);
                    var timeout = Task.Delay(deadline.Remaining, cancellationToken);
                    if (await Task.WhenAny(exchange, timeout).ConfigureAwait(false) != exchange)
                    {
                        job.Dispose();
                        cancellationToken.ThrowIfCancellationRequested();
                        throw new PdmGatewayException(PdmFailureKind.Timeout, "The PDM request did not finish before its deadline.");
                    }
                    return await exchange.ConfigureAwait(false);
                }
            }
            finally { _gate.Release(); }
        }

        private static async Task<PdmAccessResult> ExchangeAsync(Process process, PdmAccessRequest request, Task<LineReadResult> output, Task stderr)
        {
            byte[] bytes;
            try { bytes = Encoding.UTF8.GetBytes(PdmAccessWire.WriteRequest(request) + "\n"); }
            finally { request.AdminPassword = string.Empty; }
            try
            {
                await process.StandardInput.BaseStream.WriteAsync(bytes, 0, bytes.Length).ConfigureAwait(false);
                await process.StandardInput.BaseStream.FlushAsync().ConfigureAwait(false);
                process.StandardInput.Close();
            }
            finally { Array.Clear(bytes, 0, bytes.Length); }
            var line = await output.ConfigureAwait(false);
            if (line.Kind != LineReadKind.Line || !line.Terminated)
            {
                try { process.Kill(); } catch (Exception) { }
                throw Unexpected();
            }
            await stderr.ConfigureAwait(false);
            process.WaitForExit();
            var text = Encoding.UTF8.GetString(line.Bytes);
            PdmGatewayException? failure = null;
            try { failure = PdmAccessWire.ReadError(text); }
            catch (FormatException) { }
            if (failure != null) throw failure;
            if (process.ExitCode != 0) throw Unexpected();
            try
            {
                var json = JObject.Parse(text);
                if (json["plan"] is not JObject plan || plan["changes"] is not JArray || plan["hash"]?.Type != JTokenType.String || json["applied"]?.Type != JTokenType.Boolean || json["verified"] == null)
                    throw Unexpected();
                return PdmAccessWire.ReadResult(text);
            }
            catch (FormatException) { throw Unexpected(); }
            catch (Newtonsoft.Json.JsonException) { throw Unexpected(); }
        }

        private static async Task DrainAsync(TextReader reader)
        {
            var buffer = new char[4096];
            while (await reader.ReadAsync(buffer, 0, buffer.Length).ConfigureAwait(false) != 0) { }
        }

        private static PdmGatewayException Unexpected() => new PdmGatewayException(PdmFailureKind.Api, "The PDM permission helper gave an unexpected answer.");
    }
}
