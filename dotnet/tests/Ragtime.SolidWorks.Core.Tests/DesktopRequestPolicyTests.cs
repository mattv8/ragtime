using Xunit;

namespace Ragtime.SolidWorks.Core.Tests
{
    public class DesktopRequestPolicyTests
    {
        [Theory]
        [InlineData("describe")]
        [InlineData("status")]
        [InlineData("documents.list")]
        [InlineData("model.summary")]
        [InlineData("model.preview")]
        [InlineData("model.export")]
        [InlineData("pdm.status")]
        public void AllowsReadOnlyDesktopOperations(string operation)
        {
            Assert.True(DesktopRequestPolicy.Allows(operation));
        }

        [Theory]
        [InlineData(null)]
        [InlineData("")]
        [InlineData("   ")]
        [InlineData("unknown.operation")]
        [InlineData("Describe")]
        [InlineData("STATUS")]
        [InlineData("model.summary ")]
        [InlineData(" pdm.status")]
        [InlineData("model.summary/")]
        [InlineData("script.run")]
        [InlineData("host.shutdown")]
        [InlineData("document.open")]
        [InlineData("document.close")]
        [InlineData("document.copy")]
        [InlineData("mates.list")]
        [InlineData("components.list")]
        [InlineData("configurations.list")]
        [InlineData("pdm.folder.list")]
        [InlineData("pdm.file.info")]
        [InlineData("pdm.variables.get")]
        [InlineData("pdm.folder.rights")]
        [InlineData("pdm.files.readable")]
        [InlineData("pdm.folder.children")]
        [InlineData("pdm.file.get_latest")]
        [InlineData("pdm.access.preview")]
        [InlineData("pdm.access.apply")]
        [InlineData("pdm.folder.create")]
        [InlineData("pdm.file.add")]
        [InlineData("pdm.file.checkout")]
        [InlineData("pdm.file.undo_checkout")]
        [InlineData("pdm.file.checkin")]
        [InlineData("pdm.variables.set")]
        public void DeniesEverythingElse(string? operation)
        {
            Assert.False(DesktopRequestPolicy.Allows(operation));
        }
    }
}
