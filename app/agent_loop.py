import copy
import json
from typing import Any, Dict, List
from openai import OpenAI
from app.config import settings
from app.context_builder import ContextBuilder, PROMPT_VERSION
from app.java_client import JavaPlatformClient
from app.schemas import AgentChatRequest, AgentChatResponse, SessionSnapshot, WorkingState
from app.summarizer import compress_summary_with_status
from app.tools import ToolExecutor, get_tool_schemas


class AgentRunner:
    def __init__(self, java_client: JavaPlatformClient | None = None):
        self.java_client = java_client or JavaPlatformClient()
        self.context_builder = ContextBuilder()

    def run(self, req: AgentChatRequest) -> AgentChatResponse:
        # 生产默认仅使用服务端配置，不接受请求体携带的密钥或地址覆盖
        if settings.ALLOW_CLIENT_LLM_OVERRIDE:
            api_key = req.llmApiKey or settings.LLM_API_KEY
            base_url = req.llmBaseUrl or settings.LLM_BASE_URL
            model_name = req.llmModel or settings.LLM_MODEL
        else:
            api_key = settings.LLM_API_KEY
            base_url = settings.LLM_BASE_URL
            model_name = settings.LLM_MODEL

        if not api_key or api_key == "your_api_key_here":
            raise ValueError("尚未配置有效的大模型 API Key，请检查 python-agent-service/.env")

        llm_client = OpenAI(api_key=api_key, base_url=base_url)

        unsummarized = req.session.unsummarizedMessages
        recent_slice = (
            unsummarized[-settings.RECENT_MSG_LIMIT :]
            if unsummarized
            else req.session.recentMessages[-settings.RECENT_MSG_LIMIT :]
        )
        session_for_prompt = SessionSnapshot(
            sessionId=req.session.sessionId,
            title=req.session.title,
            workingState=req.session.workingState,
            rollingSummary=req.session.rollingSummary,
            recentMessages=recent_slice,
        )

        built = self.context_builder.build(
            user=req.user,
            page_ctx=req.pageContext,
            push_bundle=req.pushBundle,
            session=session_for_prompt,
            user_query=req.message,
            incognito=req.incognito,
        )

        executor = ToolExecutor(
            java_client=self.java_client,
            user_id=req.user.userId,
            incognito=req.incognito,
        )
        tool_schemas = get_tool_schemas(incognito=req.incognito)
        messages: List[Dict[str, Any]] = list(built.messages)

        final_answer = ""
        for step in range(6):
            completion = llm_client.chat.completions.create(
                model=model_name,
                messages=messages,
                tools=tool_schemas if step < 5 else None,
                temperature=0.2,
            )
            assistant_msg = completion.choices[0].message
            tool_calls = getattr(assistant_msg, "tool_calls", None)

            if not tool_calls:
                final_answer = (assistant_msg.content or "").strip()
                break

            messages.append(
                {
                    "role": "assistant",
                    "content": assistant_msg.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments or "{}",
                            },
                        }
                        for tc in tool_calls
                    ],
                }
            )

            for tc in tool_calls:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                tool_result_str = executor.execute(tc.function.name, args)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": tool_result_str,
                    }
                )

        if not final_answer:
            if executor.traces:
                final_answer = "已执行相关读取操作，但模型未生成回复内容，请重试。"
            else:
                final_answer = "未执行工具查询且模型未生成回复内容，请明确问题或重试。"

        before_ws = copy.deepcopy(req.session.workingState)
        after_ws = WorkingState(
            focusTicketIds=executor.captured_ticket_ids if executor.captured_ticket_ids else list(before_ws.focusTicketIds),
            activeFilters=dict(before_ws.activeFilters),
        )
        if req.pageContext.flowId:
            after_ws.activeFilters["lastPageFlowId"] = req.pageContext.flowId

        new_summary, summarized_ids, compression_status = compress_summary_with_status(
            llm_client=llm_client,
            model_name=model_name,
            old_summary=req.session.rollingSummary,
            unsummarized_messages=unsummarized,
        )
        final_summary = new_summary if new_summary is not None else req.session.rollingSummary

        self.java_client.commit_session(
            user_id=req.user.userId,
            payload={
                "sessionId": req.session.sessionId,
                "title": req.message,
                "userMessage": req.message,
                "assistantMessage": final_answer,
                "workingState": after_ws.model_dump(),
                "newRollingSummary": new_summary,
                "summarizedMessageIds": summarized_ids,
            },
        )

        trace = {
            "model": model_name,
            "promptVersion": PROMPT_VERSION,
            "appMode": settings.APP_MODE,
            "incognito": req.incognito,
            "pushSummary": built.pushSummary,
            "toolCalls": executor.traces,
            "workingStateBefore": before_ws.model_dump(),
            "workingStateAfter": after_ws.model_dump(),
            "compressionTriggered": new_summary is not None,
            "compressionStatus": compression_status,
            "compressedMessageIds": summarized_ids,
            "systemPrompt": built.systemPrompt,
        }

        return AgentChatResponse(
            sessionId=req.session.sessionId,
            answer=final_answer,
            workingState=after_ws,
            rollingSummary=final_summary,
            compressionTriggered=new_summary is not None,
            trace=trace,
        )
