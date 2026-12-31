"""Desktop row types and scalar inputs used by the shared application."""

from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic.alias_generators import to_snake


@dataclass(frozen=True, repr=False)
class Json:
    data: Any


class AuthProvider(StrEnum):
    ldap = "ldap"
    local = "local"
    local_managed = "local_managed"


class UserRole(StrEnum):
    user = "user"
    admin = "admin"


class TotpPolicy(StrEnum):
    optional = "optional"
    required_all = "required_all"
    required_admins_groups = "required_admins_groups"


class WorkspaceRole(StrEnum):
    owner = "owner"
    editor = "editor"
    viewer = "viewer"


class ChatTaskStatus(StrEnum):
    pending = "pending"
    running = "running"
    completed = "completed"
    failed = "failed"
    cancelled = "cancelled"
    interrupted = "interrupted"


class UsageAttemptStatus(StrEnum):
    started = "started"
    completed = "completed"
    failed = "failed"
    cancelled = "cancelled"
    interrupted = "interrupted"


class IndexStatus(StrEnum):
    pending = "pending"
    processing = "processing"
    completed = "completed"
    failed = "failed"


class IndexJobPhase(StrEnum):
    preparing = "preparing"
    cloning = "cloning"
    scanning = "scanning"
    loading = "loading"
    chunking = "chunking"
    embedding = "embedding"
    finalizing = "finalizing"
    completed = "completed"
    failed = "failed"
    cancelled = "cancelled"


class FilesystemIndexStatus(StrEnum):
    pending = "pending"
    indexing = "indexing"
    completed = "completed"
    failed = "failed"
    cancelled = "cancelled"


class McpAuthMethod(StrEnum):
    password = "password"
    oauth2 = "oauth2"
    client_credentials = "client_credentials"


class ToolType(StrEnum):
    postgres = "postgres"
    mysql = "mysql"
    mssql = "mssql"
    influxdb = "influxdb"
    odoo_shell = "odoo_shell"
    ssh_shell = "ssh_shell"
    windows_shell = "windows_shell"
    filesystem_indexer = "filesystem_indexer"
    solidworks_pdm = "solidworks_pdm"
    http_api = "http_api"
    solidworks = "solidworks"


class ToolAccessLevel(StrEnum):
    deny = "deny"
    read = "read"
    read_write = "read_write"


class VectorStoreType(StrEnum):
    pgvector = "pgvector"
    faiss = "faiss"


class Record(BaseModel):
    model_config = ConfigDict(alias_generator=to_snake, hide_input_in_errors=True, populate_by_name=True)
    id: str

    @model_validator(mode="after")
    def normalize_timestamps(self) -> Self:
        # The shared schema uses UTC timestamp(3) without a time zone.
        for name, value in vars(self).items():
            if isinstance(value, datetime) and value.tzinfo is None:
                setattr(self, name, value.replace(tzinfo=UTC))
        return self


class User(Record):
    username: str
    authProvider: AuthProvider
    ldapDn: str | None
    ldapIdentityKey: str | None
    sourceProvider: AuthProvider | None
    sourceId: str | None
    passwordHash: str | None = Field(repr=False)
    cachedGroups: Any
    sourceSyncedAt: datetime | None
    sourceExpiresAt: datetime | None
    email: str | None
    displayName: str | None
    role: UserRole
    roleManuallySet: bool
    themePack: str | None
    chatEnabled: bool | None
    userspaceGenerationEnabled: bool | None
    defaultChatModel: str | None
    mfaPreferredMethod: str | None
    lastLoginAt: datetime | None
    securityGeneration: int
    createdAt: datetime
    updatedAt: datetime


class IndexJob(Record):
    name: str
    status: IndexStatus
    sourceType: str
    sourcePath: str | None
    gitUrl: str | None
    gitBranch: str
    gitToken: str | None = Field(repr=False)
    totalFiles: int
    processedFiles: int
    totalChunks: int
    processedChunks: int
    phase: IndexJobPhase
    errorMessage: str | None
    warnings: Any
    createdAt: datetime
    startedAt: datetime | None
    completedAt: datetime | None
    configId: str


class IndexMetadata(Record):
    name: str
    displayName: str | None
    description: str
    path: str
    documentCount: int
    chunkCount: int
    sizeBytes: int
    enabled: bool
    searchWeight: float
    vectorStoreType: VectorStoreType
    embeddingDimension: int | None
    steadyMemoryBytes: int | None
    peakMemoryBytes: int | None
    loadTimeSeconds: float | None
    sourceType: str
    source: str | None
    gitBranch: str | None
    gitToken: str | None = Field(repr=False)
    webhookId: str | None
    webhookSecret: str | None = Field(repr=False)
    webhookPaused: bool
    webhookCreatedAt: datetime | None
    ocrMode: str
    ocrProvider: str | None
    ocrVisionModel: str | None
    configSnapshot: Any
    createdAt: datetime
    lastModified: datetime


class InstructionSkill(Record):
    toolConfigId: str | None
    mcpRouteId: str | None
    defaultRoute: bool
    name: str
    description: str
    content: str
    mode: str
    enabled: bool
    sortOrder: int
    createdAt: datetime
    updatedAt: datetime


class AppSettings(Record):
    serverName: str
    defaultThemePack: str
    authenticatedWebglBackgroundEnabled: bool
    openapiModelPrefixEnabled: bool
    availableModelsCacheEnabled: bool
    showToolCardFooterActions: bool
    toolSkillsEnabled: bool
    chatEnabled: bool
    userspaceGenerationEnabled: bool
    userspaceBuildModel: str | None
    openrouterCreditMonitorEnabled: bool
    openrouterLowCreditThresholdUsd: float
    openrouterManagementApiKey: str | None = Field(repr=False)
    embeddingProvider: str
    embeddingModel: str
    embeddingDimensions: int | None
    ollamaProtocol: str
    ollamaHost: str
    ollamaPort: int
    ollamaBaseUrl: str
    llamaCppProtocol: str
    llamaCppHost: str
    llamaCppPort: int
    llamaCppBaseUrl: str
    lmstudioProtocol: str
    lmstudioHost: str
    lmstudioPort: int
    lmstudioBaseUrl: str
    lmstudioApiKey: str | None = Field(repr=False)
    omlxProtocol: str
    omlxHost: str
    omlxPort: int
    omlxBaseUrl: str
    omlxApiKey: str | None = Field(repr=False)
    llmProvider: str
    llmModel: str
    llmMaxTokens: int
    chatCompactionThresholdPercent: int
    chatAutoCompactionThresholdPercent: int
    imagePayloadMaxWidth: int
    imagePayloadMaxHeight: int
    imagePayloadMaxPixels: int
    imagePayloadMaxBytes: int
    llmOllamaProtocol: str
    llmOllamaHost: str
    llmOllamaPort: int
    llmOllamaBaseUrl: str
    llmLlamaCppProtocol: str
    llmLlamaCppHost: str
    llmLlamaCppPort: int
    llmLlamaCppBaseUrl: str
    llmLmstudioProtocol: str
    llmLmstudioHost: str
    llmLmstudioPort: int
    llmLmstudioBaseUrl: str
    llmOmlxProtocol: str
    llmOmlxHost: str
    llmOmlxPort: int
    llmOmlxBaseUrl: str
    openaiCompatibleBaseUrl: str
    openaiCompatibleApiKey: str = Field(repr=False)
    openaiCompatibleProviderName: str
    openaiCompatibleCatalogProvider: str
    openaiCompatibleModelLimits: Any
    openaiApiKey: str = Field(repr=False)
    anthropicApiKey: str = Field(repr=False)
    openrouterApiKey: str = Field(repr=False)
    typesafeApiKey: str = Field(repr=False)
    githubModelsApiToken: str = Field(repr=False)
    githubCopilotAccessToken: str = Field(repr=False)
    githubCopilotRefreshToken: str = Field(repr=False)
    githubCopilotOauthRefreshToken: str = Field(repr=False)
    githubCopilotTokenExpiresAt: datetime | None
    githubCopilotEnterpriseUrl: str | None
    githubCopilotBaseUrl: str
    openaiCodexAccessToken: str = Field(repr=False)
    openaiCodexRefreshToken: str = Field(repr=False)
    openaiCodexTokenExpiresAt: datetime | None
    openaiCodexAccountId: str
    openaiCodexBaseUrl: str
    includeCopilotThirdPartyModels: bool
    allowedChatModels: list[str]
    defaultChatModel: str | None
    allowedOpenapiModels: list[str]
    openapiSyncChatModels: bool
    enabledTools: list[str]
    odooContainer: str
    postgresContainer: str
    postgresHost: str
    postgresPort: int
    postgresUser: str
    postgresPassword: str = Field(repr=False)
    postgresDb: str
    maxQueryResults: int
    queryTimeout: int
    maxIterations: int
    httpProxySafeTimeoutSeconds: int
    maxToolOutputChars: int
    scratchpadWindowSize: int
    searchResultsK: int
    aggregateSearch: bool
    searchUseMmr: bool
    searchMmrLambda: float
    contextTokenBudget: int
    chatAttachmentTokenBudget: int
    chunkingUseTokens: bool
    faissSearchConcurrencyMode: str
    ivfflatLists: int
    sequentialIndexLoading: bool
    chunkingMaxWorkers: int
    chunkingMaxBatchSize: int
    indexingMemoryBudgetMb: int
    enableWriteOps: bool
    exportPasswordMinLength: int
    exportPasswordRequireUppercase: bool
    exportPasswordRequireLowercase: bool
    exportPasswordRequireNumber: bool
    exportPasswordRequireSpecial: bool
    toolOutputMode: str
    mcpEnabled: bool
    mcpDefaultRouteAuth: bool
    mcpDefaultRouteAuthMethod: McpAuthMethod
    mcpDefaultRoutePassword: str | None = Field(repr=False)
    mcpDefaultRouteClientId: str | None
    mcpDefaultRouteAllowedGroup: str | None
    embeddingDimension: int | None
    embeddingConfigHash: str | None
    defaultOcrMode: str
    defaultOcrProvider: str | None
    defaultOcrVisionModel: str | None
    ocrConcurrencyLimit: int
    ollamaEmbeddingTimeoutSeconds: int
    snapshotRetentionDays: int
    snapshotStaleBranchThreshold: int
    userspacePreviewSandboxFlags: list[str]
    userspaceDuplicateCopyFilesDefault: bool
    userspaceDuplicateCopyMetadataDefault: bool
    userspaceDuplicateCopyChatsDefault: bool
    userspaceDuplicateCopyMountsDefault: bool
    userspaceMountSyncIntervalSeconds: int
    userspaceMountSyncStartMinute: int | None
    userspaceMountSyncTimezone: str | None
    userspaceSqliteImportMaxBytes: int
    userspacePrimitiveUploadMaxBytes: int
    userspacePrimitiveArchiveMaxEntries: int
    userspaceCodeIndexEnabled: bool
    userspaceCodeIndexDebounceSeconds: int
    userspaceCodeIndexReconcileIntervalSeconds: int
    userspaceCodeIndexMaxAttempts: int
    userspaceCodeIndexMaxConcurrency: int
    userspaceExecTimeoutDefaultSeconds: int
    userspaceExecTimeoutMaxSeconds: int
    archiveMaxTotalSizeBytes: int
    archiveMaxFileCount: int
    updatedAt: datetime


class ConversationMember(Record):
    conversationId: str
    userId: str
    role: WorkspaceRole
    createdAt: datetime
    updatedAt: datetime


class ConversationMessageSnapshotLink(Record):
    conversationId: str
    workspaceId: str
    messageId: str
    snapshotId: str
    restoreMessageCount: int
    createdAt: datetime
    updatedAt: datetime


class Conversation(Record):
    title: str
    model: str
    userId: str | None
    workspaceId: str | None
    messages: Any
    totalTokens: int
    toolOutputMode: str
    toolSelectionMode: str
    disabledBuiltinToolIds: Any
    loadedToolSkillIds: Any
    subagentsEnabled: bool
    parentConversationId: str | None
    subagentRole: str | None
    subagentIndex: int | None
    activeTaskId: str | None
    activeBranchId: str | None
    createdAt: datetime
    updatedAt: datetime
    user: User | None = None
    members: list[ConversationMember] | None = None


class ConversationBranch(Record):
    conversationId: str
    parentBranchId: str | None
    branchPointIndex: int
    branchKind: str | None
    preservedMessages: Any
    baseMessages: Any
    associatedSnapshotId: str | None
    createdByUserId: str | None
    createdAt: datetime
    updatedAt: datetime
    createdByUser: User | None = None


class ConversationVisualizationBranch(Record):
    conversationId: str
    messageId: str | None
    messageIndex: int
    eventIndex: int
    toolName: str
    sequence: int
    output: str
    active: bool
    createdByUserId: str | None
    createdAt: datetime
    updatedAt: datetime
    createdByUser: User | None = None


class ChatTask(Record):
    conversationId: str
    status: ChatTaskStatus
    userMessage: str
    streamingState: Any
    responseContent: str | None
    executionPolicy: Any
    terminationReason: str | None
    outcomeSummary: Any
    errorMessage: str | None
    createdAt: datetime
    startedAt: datetime | None
    completedAt: datetime | None
    lastUpdateAt: datetime


class ChatQueuedMessage(Record):
    conversationId: str
    userId: str | None
    workspaceId: str | None
    message: str
    segments: Any
    requestContext: Any
    seq: int
    dispatchError: str | None
    createdAt: datetime
    updatedAt: datetime


class ToolGroup(Record):
    name: str
    description: str
    sortOrder: int
    createdAt: datetime
    updatedAt: datetime


class ToolConfig(Record):
    name: str
    toolType: ToolType
    enabled: bool
    groupId: str | None
    description: str
    connectionConfig: Any = Field(repr=False)
    maxResults: int
    timeoutMaxSeconds: int
    allowWrite: bool
    sortOrder: int
    lastTestAt: datetime | None
    lastTestResult: bool | None
    lastTestError: str | None
    createdAt: datetime
    updatedAt: datetime
    group: ToolGroup | None = None
    instructionSkills: list[InstructionSkill] | None = None


class ToolAccessPolicy(Record):
    toolConfigId: str
    defaultChatAccess: ToolAccessLevel
    defaultWorkspaceAccess: ToolAccessLevel
    defaultMcpAccess: ToolAccessLevel = ToolAccessLevel.deny
    createdAt: datetime
    updatedAt: datetime


class IndexAccessPolicy(Record):
    indexMetadataId: str
    defaultChatAccess: ToolAccessLevel = ToolAccessLevel.deny
    defaultWorkspaceAccess: ToolAccessLevel = ToolAccessLevel.deny
    defaultMcpAccess: ToolAccessLevel = ToolAccessLevel.deny
    createdAt: datetime
    updatedAt: datetime


class ConversationToolSelection(Record):
    conversationId: str
    toolConfigId: str
    createdAt: datetime


class ConversationToolGroupSelection(Record):
    conversationId: str
    toolGroupId: str
    createdAt: datetime


class ConversationToolOption(Record):
    conversationId: str
    toolConfigId: str
    options: Any
    createdAt: datetime
    updatedAt: datetime


class ContentProtectionConfig(Record):
    revision: int
    config: Any
    updatedAt: datetime
    updatedBy: str | None


class ContentProtectionDecision(Record):
    requestId: str
    metadata: Any
    createdAt: datetime


class AuthGroupMembership(Record):
    userId: str
    groupId: str
    sourceProvider: AuthProvider
    sourceSyncedAt: datetime | None
    expiresAt: datetime | None
    createdAt: datetime
    updatedAt: datetime


class UserUsageAttempt(Record):
    userId: str
    conversationId: str | None
    chatTaskId: str | None
    requestSource: str
    provider: str
    model: str
    requestCount: int
    inputTokens: int
    outputTokens: int
    totalTokens: int
    tokensEstimated: bool
    status: UsageAttemptStatus
    failureReason: str | None
    startedAt: datetime
    finalizedAt: datetime | None


class ProviderPromptDebugRecord(Record):
    conversationId: str
    chatTaskId: str | None
    userId: str | None
    provider: str
    model: str
    mode: str
    requestKind: str
    renderedSystemPrompt: str
    renderedUserInput: str
    renderedProviderMessages: Any
    renderedChatHistory: Any
    toolScopePrompt: str
    promptAdditions: str
    turnReminders: str
    debugMetadata: Any
    messageIndex: int | None
    createdAt: datetime
