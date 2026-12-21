from datetime import datetime
from typing import Annotated, List, Literal, Optional, Union
from uuid import UUID
from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictV2Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Page(StrictV2Model):
    flowId: Optional[str] = Field(default=None, min_length=1, max_length=128)
    stageId: Optional[str] = Field(default=None, min_length=1, max_length=128)
    dateField: Optional[Literal["CREATED_AT", "DUE_AT", "CLOSED_AT"]] = None
    period: Optional[Literal["CURRENT_MONTH", "CURRENT_QUARTER", "ALL"]] = None
    selectedTicketIds: Optional[List[str]] = Field(default=None, max_length=50)


class HistoryMessage(StrictV2Model):
    seq: int = Field(ge=1, le=2147483647)
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=16000)


class Source(StrictV2Model):
    ref: str = Field(min_length=1, max_length=128)
    kind: Literal["PREFERENCE", "ALIAS", "EXPERIENCE", "ARCHIVE", "FLOW", "MESSAGE", "RECEIPT"]
    version: int = Field(ge=1, le=2147483647)
    content: str = Field(min_length=1, max_length=2048)


class Observation(StrictV2Model):
    step: int = Field(ge=1, le=3)
    action: Literal["LOOKUP_MEMORY", "GET_FLOW"]
    items: List[Source] = Field(max_length=5)
    match: Literal["EXACT", "CANDIDATES", "EMPTY"]

    @model_validator(mode="after")
    def validate_match_items(self) -> "Observation":
        if self.match == "EMPTY" and len(self.items) != 0:
            raise ValueError("match=EMPTY 时 items 必须为空")
        if self.match == "EXACT" and len(self.items) != 1:
            raise ValueError("match=EXACT 时 items 必须恰好包含 1 项")
        if self.match == "CANDIDATES" and len(self.items) < 1:
            raise ValueError("match=CANDIDATES 时 items 至少包含 1 项")
        return self


ClarificationField = Literal[
    "OBJECT",
    "DATE",
    "METRIC",
    "SCOPE",
    "FLOW",
    "STATUS",
    "MULTIPLE_INTENTS",
    "LIMIT",
    "MEMORY_SCOPE",
    "MEMORY_VALUE",
    "TASK",
]


class PendingQuestion(StrictV2Model):
    missing: ClarificationField
    question: str = Field(min_length=1, max_length=300)


class StepRequest(StrictV2Model):
    requestRef: UUID
    step: int = Field(ge=1, le=4)
    mode: Literal["NORMAL", "READ_ONLY", "PRIVATE"]
    intent: Literal["AUTO", "TICKETS"]
    message: str = Field(min_length=1, max_length=12000)
    page: Page
    summary: str = Field(min_length=0, max_length=3000)
    recent: List[HistoryMessage] = Field(max_length=100)
    focusTicketIds: List[str] = Field(max_length=50)
    filters: List[str] = Field(max_length=12)
    sources: List[Source] = Field(max_length=12)
    observations: List[Observation] = Field(max_length=3)
    profile: str = Field(min_length=1, max_length=128)
    inputTokenLimit: int = Field(ge=1, le=2147483647)
    pushTokenLimit: int = Field(ge=0, le=2147483647)
    deadline: datetime
    capabilities: List[str] = Field(max_length=40)
    pending: Optional[PendingQuestion] = None

    @model_validator(mode="after")
    def validate_rules(self) -> "StepRequest":
        if len(set(self.capabilities)) != len(self.capabilities):
            raise ValueError("capabilities 不能包含重复项")
        if self.mode == "PRIVATE":
            if self.pending is not None:
                raise ValueError("PRIVATE 模式禁止携带 pending")
            if self.summary != "":
                raise ValueError("PRIVATE 模式 summary 必须为空")
            if self.recent or self.focusTicketIds or self.filters:
                raise ValueError("PRIVATE 模式禁止携带历史消息、焦点或筛选条件")
            if any(s.kind != "FLOW" for s in self.sources):
                raise ValueError("PRIVATE 模式仅允许 FLOW 来源")
            for obs in self.observations:
                if obs.action != "GET_FLOW" or any(item.kind != "FLOW" for item in obs.items):
                    raise ValueError("PRIVATE 模式仅允许 GET_FLOW 观察值")
        return self


class UserBasis(StrictV2Model):
    from_: Literal["USER"] = Field(alias="from")
    excerpt: str = Field(min_length=1, max_length=300)
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class PageOrFocusBasis(StrictV2Model):
    from_: Literal["PAGE", "FOCUS"] = Field(alias="from")
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class RefBasis(StrictV2Model):
    from_: Literal["REF"] = Field(alias="from")
    ref: str = Field(min_length=1, max_length=128)
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


QueryOrigin = Union[UserBasis, PageOrFocusBasis, RefBasis]


class QueryBasis(StrictV2Model):
    metric: QueryOrigin
    scope: QueryOrigin
    flowId: Optional[QueryOrigin] = None
    stageId: Optional[QueryOrigin] = None
    dateField: Optional[QueryOrigin] = None
    period: Optional[QueryOrigin] = None
    selectedTicketIds: Optional[QueryOrigin] = None
    status: Optional[QueryOrigin] = None
    limit: Optional[UserBasis] = None


class Mutation(StrictV2Model):
    operation: Literal["CREATE", "REPLACE", "REVOKE"]
    type: Literal["ALIAS", "PREFERENCE", "EXPERIENCE"]
    key: str = Field(min_length=1, max_length=128)
    scope: str = Field(min_length=1, max_length=128)
    value: Optional[str] = Field(default=None, min_length=1, max_length=2048)
    targetFlowId: Optional[str] = Field(default=None, min_length=1, max_length=128)
    targetStageId: Optional[str] = Field(default=None, min_length=1, max_length=128)
    sourceExcerpt: str = Field(min_length=1, max_length=300)

    @model_validator(mode="after")
    def validate_mutation_value(self) -> "Mutation":
        if self.operation in {"CREATE", "REPLACE"} and not self.value:
            raise ValueError(f"{self.operation} 提案必须提供 value")
        return self


class LookupMemoryAction(StrictV2Model):
    action: Literal["LOOKUP_MEMORY"]
    kind: Literal["PREFERENCE", "ALIAS", "EXPERIENCE", "ARCHIVE"]
    query: str = Field(min_length=1, max_length=256)
    excerpt: str = Field(min_length=1, max_length=300)
    alternatives: Optional[List[str]] = Field(default=None, min_length=1, max_length=2)

    @model_validator(mode="after")
    def validate_alternatives(self) -> "LookupMemoryAction":
        if self.alternatives is not None:
            if self.kind in {"ALIAS", "PREFERENCE"}:
                raise ValueError(f"{self.kind} 类型检索不允许携带 alternatives")
            if len(set(self.alternatives)) != len(self.alternatives):
                raise ValueError("alternatives 不能重复")
        return self


class GetFlowAction(StrictV2Model):
    action: Literal["GET_FLOW"]
    flowId: Optional[str] = Field(default=None, min_length=1, max_length=128)
    name: Optional[str] = Field(default=None, min_length=1, max_length=128)

    @model_validator(mode="after")
    def validate_xor(self) -> "GetFlowAction":
        has_id = self.flowId is not None
        has_name = self.name is not None
        if has_id == has_name:
            raise ValueError("GET_FLOW 必须且仅能提供 flowId 或 name 其一")
        return self


class QueryTicketsAction(StrictV2Model):
    action: Literal["QUERY_TICKETS"]
    filters: Page
    status: Optional[str] = Field(default=None, min_length=1, max_length=128)
    limit: Optional[int] = Field(default=None, ge=1, le=50)
    scope: Literal["DISPLAYED_IDS", "FILTER_SET"]
    aliasRef: Optional[str] = Field(default=None, min_length=1, max_length=128)
    mutation: Optional[Mutation] = None
    metric: Literal["COUNT", "LIST", "OWNER", "OVERDUE_DAYS", "STATUS", "DUE_DATE"]
    basis: QueryBasis

    @model_validator(mode="after")
    def validate_basis_sync(self) -> "QueryTicketsAction":
        if self.metric == "COUNT" and self.limit is not None:
            raise ValueError("COUNT 指标禁止携带 limit")

        page_fields = ("flowId", "stageId", "dateField", "period", "selectedTicketIds")
        for field_name in page_fields:
            has_filter = getattr(self.filters, field_name) is not None
            has_basis = getattr(self.basis, field_name) is not None
            if has_filter != has_basis:
                raise ValueError(f"filters.{field_name} 与 basis.{field_name} 必须同时存在或同时省略")

        if (self.status is not None) != (self.basis.status is not None):
            raise ValueError("status 与 basis.status 必须同时存在或同时省略")

        if (self.limit is not None) != (self.basis.limit is not None):
            raise ValueError("limit 与 basis.limit 必须同时存在或同时省略")

        if self.aliasRef is not None:
            if self.filters.flowId is None or self.basis.flowId is None:
                raise ValueError("携带 aliasRef 时必须指定 filters.flowId 与 basis.flowId")
            if not isinstance(self.basis.flowId, RefBasis) or self.basis.flowId.ref != self.aliasRef:
                raise ValueError("aliasRef 必须与 basis.flowId.ref 完全一致")
        return self


class UseSourceAction(StrictV2Model):
    action: Literal["USE_SOURCE"]
    ref: str = Field(min_length=1, max_length=128)
    field: Literal[
        "FLOW_RULE",
        "FLOW_STAGES",
        "PREFERENCE",
        "ALIAS",
        "MESSAGE_QUOTE",
        "RECEIPT_STATE",
        "EXPERIENCE_QUOTE",
    ]


class ProposeAction(StrictV2Model):
    action: Literal["PROPOSE"]
    mutation: Mutation


class ClarifyAction(StrictV2Model):
    action: Literal["CLARIFY"]
    missing: ClarificationField


class NoticeAction(StrictV2Model):
    action: Literal["NOTICE"]
    reason: Literal["UNSUPPORTED", "NO_RECORD", "SOCIAL"]


Action = Annotated[
    Union[
        LookupMemoryAction,
        GetFlowAction,
        QueryTicketsAction,
        UseSourceAction,
        ProposeAction,
        ClarifyAction,
        NoticeAction,
    ],
    Field(discriminator="action"),
]


class StepResponse(StrictV2Model):
    requestRef: UUID
    decision: Action
    sentRefs: List[str] = Field(max_length=50)
    droppedRefs: List[str] = Field(max_length=50)
    inputTokens: int = Field(ge=0, le=2147483647)
    meter: Literal["MEASURED", "ESTIMATED"]
    promptVersion: str = Field(min_length=1, max_length=128)


class SummaryRequest(StrictV2Model):
    requestRef: UUID
    kind: Literal["ROLLING", "ARCHIVE"]
    previousThrough: int = Field(ge=0, le=2147483647)
    previousSummary: str = Field(min_length=0, max_length=3000)
    messages: List[HistoryMessage] = Field(max_length=100)
    excludedSeqs: List[int] = Field(max_length=100)
    targetSeq: int = Field(ge=1, le=2147483647)
    profile: str = Field(min_length=1, max_length=128)
    deadline: datetime

    @model_validator(mode="after")
    def validate_continuity(self) -> "SummaryRequest":
        if self.targetSeq <= self.previousThrough:
            raise ValueError("targetSeq 必须大于 previousThrough")
        msg_seqs = [m.seq for m in self.messages]
        if len(set(msg_seqs)) != len(msg_seqs):
            raise ValueError("messages 中的 seq 不能重复")
        if msg_seqs != sorted(msg_seqs):
            raise ValueError("messages 必须按 seq 升序排列")
        if len(set(self.excludedSeqs)) != len(self.excludedSeqs):
            raise ValueError("excludedSeqs 不能重复")
        for s in self.excludedSeqs:
            if s < 1 or s > 2147483647:
                raise ValueError("excludedSeqs 序号超出有效范围")
        expected = set(range(self.previousThrough + 1, self.targetSeq + 1))
        msg_set = set(msg_seqs)
        excl_set = set(self.excludedSeqs)
        if not msg_set.isdisjoint(excl_set):
            raise ValueError("messages 与 excludedSeqs 不能存在重叠序号")
        if (msg_set | excl_set) != expected:
            raise ValueError("messages 与 excludedSeqs 必须连续且完整覆盖 previousThrough + 1 到 targetSeq")
        return self


class SummaryResponse(StrictV2Model):
    requestRef: UUID
    throughSeq: int = Field(ge=1, le=2147483647)
    summary: str = Field(min_length=1, max_length=3000)
    sourceSeqs: List[int] = Field(max_length=100)
    openItems: List[str] = Field(max_length=12)

    @model_validator(mode="after")
    def validate_items(self) -> "SummaryResponse":
        for item in self.openItems:
            if not item or len(item) > 256:
                raise ValueError("openItems 每项长度必须为 1 至 256")
        return self
