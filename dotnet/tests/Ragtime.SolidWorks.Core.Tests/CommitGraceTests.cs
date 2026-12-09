using Ragtime.SolidWorks.Core;
using Xunit;

namespace Ragtime.SolidWorks.Core.Tests
{
    public class CommitGraceTests
    {
        [Fact]
        public void CommitGraceLeavesTimeForTheReplyBeforeTheClientCap()
        {
            Assert.Equal(3, ProtocolInfo.CommitGraceSeconds);
            Assert.True(ProtocolInfo.CommitGraceSeconds <= ProtocolInfo.CallGraceSeconds - 2);
        }
    }
}
