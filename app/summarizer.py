from typing import List, Optional, Tuple
from openai import OpenAI
from app.config import settings
from app.schemas import ChatMessageItem


def compress_summary_with_status(
    llm_client: OpenAI,
    model_name: str,
    old_summary: str,
    unsummarized_messages: List[ChatMessageItem],
) -> Tuple[Optional[str], List[int], str]:
    """
    滚动摘要生成并显式返回状态：SKIPPED | SUCCEEDED | FAILED。
    M0 清理：移除了具体业务流程示例编号，同时不再吞掉压缩失败状态。
    """
    projected_total = len(unsummarized_messages) + 2
    if projected_total < settings.SUMMARY_TRIGGER_COUNT:
        return None, [], "SKIPPED"

    batch = [m for m in unsummarized_messages[: settings.SUMMARY_BATCH_SIZE] if m.id is not None]
    if not batch:
        return None, [], "SKIPPED"

    dialogue_text = "\n".join(f"{m.role}: {m.content}" for m in batch)
    prompt = f"""你是任务对话摘要器。请将【已有前情摘要】和【即将移出上下文窗口的早先对话】合并压缩为一段 150 字以内的客观中文摘要。
要求：
1. 必须保留关键流程编号、用户明确提到的目标以及查出的关键工单编号；
2. 禁止编造没出现过的数字，保持第三人称客观叙述。

【已有前情摘要】：
{old_summary.strip() or '无'}

【即将移出窗口的早先对话】：
{dialogue_text}

请直接输出合并后的新摘要正文："""

    try:
        resp = llm_client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
        )
        new_summary = (resp.choices[0].message.content or "").strip()
        if new_summary:
            return new_summary, [m.id for m in batch if m.id is not None], "SUCCEEDED"
        return None, [], "FAILED"
    except Exception:
        return None, [], "FAILED"


def maybe_compress_summary(
    llm_client: OpenAI,
    model_name: str,
    old_summary: str,
    unsummarized_messages: List[ChatMessageItem],
) -> Tuple[Optional[str], List[int]]:
    new_summary, ids, _ = compress_summary_with_status(
        llm_client=llm_client,
        model_name=model_name,
        old_summary=old_summary,
        unsummarized_messages=unsummarized_messages,
    )
    return new_summary, ids
