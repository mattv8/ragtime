using System;
using Ragtime.SolidWorks.Core;
using Xunit;

namespace Ragtime.SolidWorks.Core.Tests
{
    public class DeadlineCommitTests
    {
        [Fact]
        public void CommitBeforeExpiryWinsAndBlocksAbandon()
        {
            var deadline = new Deadline(10, new FakeClock());

            Assert.True(deadline.TryCommit("folder-a"));
            Assert.False(deadline.TryAbandon());
            Assert.False(deadline.TryCommit("folder-b"));
        }

        [Fact]
        public void AbandonBeforeCommitWinsAndBlocksCommit()
        {
            var deadline = new Deadline(10, new FakeClock());

            Assert.True(deadline.TryAbandon());
            Assert.False(deadline.TryCommit("folder-a"));
            Assert.Null(deadline.CommittedLabel);
        }

        [Fact]
        public void CommitAfterExpiryFailsAndLeavesAbandonPossible()
        {
            var clock = new FakeClock();
            var deadline = new Deadline(10, clock);
            clock.Advance(TimeSpan.FromSeconds(10));

            Assert.False(deadline.TryCommit("folder-a"));
            Assert.Null(deadline.CommittedLabel);
            Assert.True(deadline.TryAbandon());
        }

        [Fact]
        public void RepeatedAbandonIsAllowedUntilCommit()
        {
            var deadline = new Deadline(10, new FakeClock());

            Assert.True(deadline.TryAbandon());
            Assert.True(deadline.TryAbandon());
        }

        [Fact]
        public void CommittedLabelIsTheWinningCommitsLabel()
        {
            var deadline = new Deadline(10, new FakeClock());
            Assert.Null(deadline.CommittedLabel);

            Assert.True(deadline.TryCommit("first"));
            Assert.False(deadline.TryCommit("second"));

            Assert.Equal("first", deadline.CommittedLabel);
        }

        [Fact]
        public void CommitRequiresALabel()
        {
            var deadline = new Deadline(10, new FakeClock());

            Assert.Throws<ArgumentNullException>(() => deadline.TryCommit(null!));
        }
    }
}
