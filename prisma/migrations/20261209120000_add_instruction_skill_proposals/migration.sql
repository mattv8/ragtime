-- The instruction_skills owner CHECK and partial unique index live only in SQL.
-- Deploy with prisma migrate deploy; do not accept migrate dev diffs that drop them.
CREATE TABLE IF NOT EXISTS "instruction_skill_proposals" (
    "id" TEXT NOT NULL,
    "tool_config_id" TEXT NOT NULL,
    "kind" TEXT NOT NULL,
    "target_skill_id" TEXT,
    "target_content_hash" TEXT,
    "name" TEXT NOT NULL,
    "description" TEXT NOT NULL,
    "content" TEXT NOT NULL,
    "reason" TEXT NOT NULL,
    "content_hash" TEXT NOT NULL,
    "status" TEXT NOT NULL DEFAULT 'pending',
    "source" TEXT NOT NULL,
    "source_route" TEXT,
    "proposed_by_id" TEXT,
    "proposed_by_name" TEXT NOT NULL,
    "reviewed_by_id" TEXT,
    "reviewed_by_name" TEXT,
    "reviewed_at" TIMESTAMP(3),
    "published_skill_id" TEXT,
    "created_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updated_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT "instruction_skill_proposals_pkey" PRIMARY KEY ("id"),
    CONSTRAINT "instruction_skill_proposals_kind_check" CHECK ("kind" IN ('new', 'revision')),
    CONSTRAINT "instruction_skill_proposals_status_check" CHECK ("status" IN ('pending', 'published', 'rejected')),
    CONSTRAINT "instruction_skill_proposals_source_check" CHECK ("source" IN ('mcp', 'chat')),
    CONSTRAINT "instruction_skill_proposals_tool_config_id_fkey" FOREIGN KEY ("tool_config_id") REFERENCES "tool_configs"("id") ON DELETE CASCADE ON UPDATE CASCADE,
    CONSTRAINT "instruction_skill_proposals_target_skill_id_fkey" FOREIGN KEY ("target_skill_id") REFERENCES "instruction_skills"("id") ON DELETE SET NULL ON UPDATE CASCADE,
    CONSTRAINT "instruction_skill_proposals_published_skill_id_fkey" FOREIGN KEY ("published_skill_id") REFERENCES "instruction_skills"("id") ON DELETE SET NULL ON UPDATE CASCADE,
    CONSTRAINT "instruction_skill_proposals_proposed_by_id_fkey" FOREIGN KEY ("proposed_by_id") REFERENCES "users"("id") ON DELETE SET NULL ON UPDATE CASCADE,
    CONSTRAINT "instruction_skill_proposals_reviewed_by_id_fkey" FOREIGN KEY ("reviewed_by_id") REFERENCES "users"("id") ON DELETE SET NULL ON UPDATE CASCADE
);

CREATE INDEX IF NOT EXISTS "instruction_skill_proposals_tool_config_id_status_idx" ON "instruction_skill_proposals"("tool_config_id", "status");
CREATE INDEX IF NOT EXISTS "instruction_skill_proposals_proposed_by_id_created_at_idx" ON "instruction_skill_proposals"("proposed_by_id", "created_at");
