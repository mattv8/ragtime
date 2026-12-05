using System;
using System.Text;
using System.Threading;
using Ragtime.SolidWorks.Core;
using Ragtime.SolidWorks.Pdm;

namespace Ragtime.SolidWorks.Host
{
    internal static class PdmAccessCommand
    {
        public static int Run()
        {
            try
            {
                var line = LineReader.ReadAsync(Console.OpenStandardInput(), 64 * 1024).GetAwaiter().GetResult();
                PdmAccessRequest request;
                try
                {
                    if (line.Kind != LineReadKind.Line || !line.Terminated) throw new FormatException();
                    request = PdmAccessWire.ReadRequest(Encoding.UTF8.GetString(line.Bytes));
                }
                finally { Array.Clear(line.Bytes, 0, line.Bytes.Length); }
                PdmAccessResult? result = null;
                Exception? failure = null;
                // PDM objects must be created, used and released on one STA.
                var thread = new Thread(() =>
                {
                    try
                    {
                        var password = request.AdminPassword;
                        request.AdminPassword = string.Empty;
                        try
                        {
                            using (var session = PdmAccessAdminSession.Open(request.Vault, request.AdminUser, ref password))
                            {
                                PdmAccessSnapshot snapshot;
                                try { snapshot = session.ReadSnapshot(request.Goal); }
                                catch (PdmGatewayException error) when (request.Mode == PdmAccessMode.Apply && error.Kind == PdmFailureKind.Api)
                                {
                                    throw new PdmGatewayException(PdmFailureKind.AccessApplyFailed, "PDM could not read permissions.", hresult: error.HResultCode, pdmError: error.PdmError, stage: "snapshot", memberAdded: false);
                                }
                                var plan = PdmAccessPlanner.Plan(request.Goal, snapshot);
                                result = new PdmAccessResult { Plan = plan, Applied = false, Verified = null };
                                if (request.Mode == PdmAccessMode.Apply)
                                {
                                    if (!string.Equals(request.PlanHash, plan.Hash, StringComparison.Ordinal))
                                        throw new PdmGatewayException(PdmFailureKind.PlanChanged, "The vault changed since the preview.");
                                    if (plan.Changes.Count > 1000)
                                        throw new PdmGatewayException(PdmFailureKind.AccessApplyFailed, "Too many changes to apply at once; nothing was changed.", stage: "snapshot", memberAdded: false);
                                    session.Apply(plan, snapshot, request.Goal);
                                    result.Applied = true;
                                    try
                                    {
                                        var verification = session.ReadSnapshot(request.Goal);
                                        result.Verified = verification.Complete && PdmAccessPlanner.Plan(request.Goal, verification).Changes.Count == 0;
                                    }
                                    catch (Exception) { result.Verified = false; }
                                }
                            }
                        }
                        finally { password = string.Empty; }
                    }
                    catch (Exception error) { failure = error; }
                });
                thread.SetApartmentState(ApartmentState.STA);
                thread.Start();
                thread.Join();
                if (failure != null) throw failure;
                WriteLine(PdmAccessWire.WriteResult(result!));
                return ExitCodes.Success;
            }
            catch (PdmGatewayException error)
            {
                WriteLine(PdmAccessWire.WriteError(error));
                return ExitCodes.Failure;
            }
            catch (Exception error)
            {
                Console.Error.WriteLine("pdm-access: " + error.GetType().Name);
                WriteLine(PdmAccessWire.WriteError(new PdmGatewayException(PdmFailureKind.Api, "The PDM permission helper encountered an unexpected error.")));
                return ExitCodes.Failure;
            }
        }

        private static void WriteLine(string text)
        {
            var bytes = Encoding.UTF8.GetBytes(text + "\n");
            using (var output = Console.OpenStandardOutput())
                output.Write(bytes, 0, bytes.Length);
        }
    }
}
