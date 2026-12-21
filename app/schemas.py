from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class PageContext(BaseModel):
    """① 当前环境：前端页面实时快照（用完即弃，不进长期库）"""
    pageType: str = Field(default="chat")
    flowId: str = Field(default="")
    stageName: str = Field(default="")
    timeRange: str = Field(default="本月")
    selectedTicketIds: List[str] = Field(default_factory=list)


class ChatMessageItem(BaseModel):
    """单条对话消息（新增可选 id，用于滑动窗口精确标记 is_summarized）"""
    id: Optional[int] = None
    role: str
    content: str


class WorkingState(BaseModel):
    """② 短期记忆 · 任务工作状态"""
    focusTicketIds: List[str] = Field(default_factory=list)
    activeFilters: Dict[str, Any] = Field(default_factory=dict)


class SessionSnapshot(BaseModel):
    """② 短期记忆完整快照"""
    sessionId: str
    title: str = "新对话"
    workingState: WorkingState = Field(default_factory=WorkingState)
    rollingSummary: str = ""
    recentMessages: List[ChatMessageItem] = Field(default_factory=list)
    unsummarizedMessages: List[ChatMessageItem] = Field(default_factory=list)


class UserProfileInfo(BaseModel):
    """由 Java 鉴权底座传来的可信身份"""
    tenantId: str
    userId: str
    displayName: str
    allowedDepts: List[str] = Field(default_factory=list)


class BuiltContext(BaseModel):
    systemPrompt: str
    messages: List[Dict[str, str]]
    pushSummary: Dict[str, Any]


class AgentChatRequest(BaseModel):
    """Java /api/chat 打包转发给 Python /agent/chat 的完整请求"""
    user: UserProfileInfo
    pageContext: PageContext = Field(default_factory=PageContext)
    pushBundle: Dict[str, Any] = Field(default_factory=dict)
    session: SessionSnapshot
    message: str
    incognito: bool = False
    llmApiKey: Optional[str] = None
    llmBaseUrl: Optional[str] = None
    llmModel: Optional[str] = None


class AgentChatResponse(BaseModel):
    sessionId: str
    answer: str
    workingState: WorkingState
    rollingSummary: str
    compressionTriggered: bool = False
    trace: Dict[str, Any] = Field(default_factory=dict)