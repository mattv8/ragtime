using System.Threading;
using System.Threading.Tasks;

namespace Ragtime.SolidWorks.Core
{
    /// <summary>Whether an access request only previews the plan or also applies it.</summary>
    public enum PdmAccessMode
    {
        /// <summary>Reads the group and changes nothing.</summary>
        Preview,

        /// <summary>Applies the plan; the request must carry the hash of the previewed plan.</summary>
        Apply,
    }

    /// <summary>
    /// One call to the PDM administration child process. <see cref="AdminPassword"/> is sent only in this request
    /// and is never part of any result, error or log line.
    /// </summary>
    public sealed class PdmAccessRequest
    {
        public PdmAccessMode Mode { get; set; }

        /// <summary>Vault name the administrator logs in to.</summary>
        public string Vault { get; set; } = string.Empty;

        public string AdminUser { get; set; } = string.Empty;

        public string AdminPassword { get; set; } = string.Empty;

        public PdmAccessGoal Goal { get; set; } = new PdmAccessGoal();

        /// <summary>Hash of the previewed plan; required for <see cref="PdmAccessMode.Apply"/> only.</summary>
        public string? PlanHash { get; set; }

        /// <summary>Lists every field except the password.</summary>
        public override string ToString() =>
            "PdmAccessRequest { Mode = " + Mode + ", Vault = " + Vault + ", AdminUser = " + AdminUser +
            ", AdminPassword = <redacted> }";
    }

    /// <summary>Runs the PDM access work in the administration child process.</summary>
    public interface IPdmAccessAdmin
    {
        /// <summary>Throws <see cref="PdmGatewayException"/> for every expected failure.</summary>
        Task<PdmAccessResult> RunAsync(PdmAccessRequest request, Deadline deadline, CancellationToken cancellationToken);
    }
}
