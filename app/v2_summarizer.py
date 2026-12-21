from datetime import datetime, timezone
import json
from typing import Any, Callable, Dict, List, Optional, Tuple
from openai import OpenAI

from app.config import settings
from app.v2_planner import ContextLimitError, estimate_tokens
from app.v2_schemas import SummaryRequest, SummaryResponse


DEFAULT_SUMMARY_TOKEN_LIMIT = 6656
OUTPUT_RESERVE_TOKENS = 600


class V2Summarizer:
    """
    V2 连续范围摘要器（POST /internal/v2/summaries）：
    - 仅基于传入的连续序号范围与前情摘要生成客观中文摘要与待跟进事项；
    - 严格校验上下文预算，超限时抛出 ContextLimitError；
    - 不包含任何业务规则示例、固定别名或测试答案。
    """

    def __init__(
        self,
        llm_caller: Optional[Callable[[List[Dict[str, str]], float], Tuple[str, Optional[int]]]] = None,
        token_limit: int = DEFAULT_SUMMARY_TOKEN_LIMIT,
    ):
        self.llm_caller = llm_caller
        self.token_limit = token_limit

    def summarize(self, req: SummaryRequest) -> SummaryResponse:
        if not req.messages:
            fallback = req.previousSummary.strip() if req.previousSummary.strip() else "本区间无有效可摘要对话记录。"
            return SummaryResponse(
                requestRef=req.requestRef,
                throughSeq=req.targetSeq,
                summary=fallback[:3000],
                sourceSeqs=[],
                openItems=[],
            )

        messages = self._build_messages(req)
        est_tokens = sum(estimate_tokens(m["content"]) for m in messages) + OUTPUT_RESERVE_TOKENS
        if est_tokens > self.token_limit:
            raise ContextLimitError("待摘要文本超出上下文预算上限")

        now = datetime.now(timezone.utc)
        deadline = req.deadline if req.deadline.tzinfo else req.deadline.replace(tzinfo=timezone.utc)
        remaining_sec = (deadline - now).total_seconds()
        if remaining_sec <= 0.5:
            raise TimeoutError("摘要任务预算时间已耗尽")
        timeout_sec = min(12.0, max(1.0, remaining_sec))

        if self.llm_caller is not None:
            raw_text, _ = self.llm_caller(messages, timeout_sec)
        else:
            raw_text, _ = self._call_openai(messages, timeout_sec)

        summary_text, open_items = self._parse_output(raw_text)
        return SummaryResponse(
            requestRef=req.requestRef,
            throughSeq=req.targetSeq,
            summary=summary_text,
            sourceSeqs=[m.seq for m in req.messages],
            openItems=open_items,
        )

    def _build_messages(self, req: SummaryRequest) -> List[Dict[str, str]]:
        mode_desc = "会话归档完整摘要" if req.kind == "ARCHIVE" else "滚动前情摘要"
        prev_text = req.previousSummary.strip() if req.previousSummary.strip() else "无"
        dialogue_lines = "\n".join(f"[{m.seq}] {m.role}: {m.content}" for m in req.messages)
        system_prompt = (
            "你是对话摘要器。请基于已有前情摘要与本次连续对话原文，生成客观、简洁的中文摘要，"
            "保留明确提到的业务对象、时间范围、关键结论与未决问题；禁止编造原文未出现的数字或结论；"
            "只输出纯 JSON 对象：{\"summary\": \"...\", \"openItems\": [\"...\"]}，其中 openItems 为 0 到 12 条待跟进事项。"
        )
        user_prompt = (
            f"摘要类型：{mode_desc}\n"
            f"覆盖范围：seq {req.previousThrough + 1}..{req.targetSeq}\n"
            f"已有前情摘要：\n{prev_text}\n\n"
            f"本次新增对话：\n{dialogue_lines}"
        )
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def _call_openai(self, messages: List[Dict[str, str]], timeout_sec: float) -> Tuple[str, Optional[int]]:
        if not settings.LLM_API_KEY or settings.LLM_API_KEY == "your_api_key_here":
            raise ValueError("未配置有效的 LLM_API_KEY")
        client = OpenAI(
            api_key=settings.LLM_API_KEY,
            base_url=settings.LLM_BASE_URL,
            timeout=timeout_sec,
            max_retries=0,
        )
        completion = client.chat.completions.create(
            model=settings.LLM_MODEL,
            messages=messages,
            response_format={"type": "json_object"},
            temperature=0.0,
        )
        content = (completion.choices[0].message.content or "").strip()
        return content, None

    @staticmethod
    def _parse_output(raw_text: str) -> Tuple[str, List[str]]:
        if not raw_text:
            raise ValueError("模型未返回摘要内容")
        text = raw_text.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            text = "\n".join(lines).strip()
        data: Dict[str, Any] = json.loads(text)
        summary = str(data.get("summary") or "").strip()
        if not summary:
            raise ValueError("摘要正文不能为空")
        if len(summary) > 3000:
            summary = summary[:3000]
        raw_items = data.get("openItems") or []
        if not isinstance(raw_items, list):
            raise ValueError("openItems 必须为数组")
        open_items = [str(it).strip()[:256] for it in raw_items if str(it).strip()][:12]
        return summary, open_items
