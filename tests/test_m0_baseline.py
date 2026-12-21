import json
import secrets
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from app.agent_loop import AgentRunner
from app.config import settings
from app.context_builder import ContextBuilder, PROMPT_VERSION
from app.schemas import (
    AgentChatRequest,
    ChatMessageItem,
    PageContext,
    SessionSnapshot,
    UserProfileInfo,
    WorkingState,
)
from app.summarizer import compress_summary_with_status
from app.tools import ToolExecutor, get_tool_schemas


FORBIDDEN_PROMPT_LEAKS = [
    "架构工单",
    "建筑/架构工单",
    "核心单",
    "P02",
    "P05",
    "系统架构设计",
    "前3条",
    "最严重的1条",
    "研发部",
    "8 条",
    "JG-008",
    "CG-001",
]


def verify_ticket_count_assertion(case_id: str, expected_count: int, rows: list[dict]) -> None:
    """B04 校验器：结果数量不符时必须明确失败并报告 case_id、期望值与实际值。"""
    actual_count = len(rows)
    if actual_count != expected_count:
        raise AssertionError(
            f"[{case_id}] 期望工单行数={expected_count}，实际返回={actual_count}"
        )


class M0BaselineTests(unittest.TestCase):
    def test_b03_n01_random_alias_and_zero_prompt_leaks(self):
        random_alias = f"代号_{secrets.token_hex(4)}"
        user = UserProfileInfo(
            tenantId="tenant_iso",
            userId="u_new",
            displayName="新账号",
            allowedDepts=["部门甲"],
        )
        page_ctx = PageContext(pageType="chat", flowId="", timeRange="本月", selectedTicketIds=[])
        session = SessionSnapshot(sessionId="sess_new", workingState=WorkingState(), rollingSummary="", recentMessages=[])
        push_bundle = {"selected": [], "droppedByBudget": [], "totalChars": 0, "maxChars": 600}

        built = ContextBuilder().build(
            user=user,
            page_ctx=page_ctx,
            push_bundle=push_bundle,
            session=session,
            user_query=f"帮我查一下 {random_alias} 还有几单？",
            incognito=False,
        )
        tool_schemas = get_tool_schemas(incognito=False, allow_write_tools=False)
        serialized_system_and_tools = json.dumps(
            {"system": built.systemPrompt, "tools": tool_schemas},
            ensure_ascii=False,
        )

        for leaked in FORBIDDEN_PROMPT_LEAKS:
            self.assertNotIn(leaked, serialized_system_and_tools, f"发现示例泄漏: {leaked}")
        # 随机代号只应存在于最终用户输入，绝不应出现在系统模板或工具定义中
        self.assertNotIn(random_alias, serialized_system_and_tools)
        self.assertIn(random_alias, built.messages[-1]["content"])
        self.assertEqual(built.pushSummary["promptVersion"], PROMPT_VERSION)

    def test_b04_verifier_fails_when_stub_row_count_mismatches(self):
        stub_wrong = [{"ticketId": "T-1"}]
        with self.assertRaises(AssertionError) as ctx:
            verify_ticket_count_assertion("B04-CASE-1", 3, stub_wrong)
        msg = str(ctx.exception)
        self.assertIn("B04-CASE-1", msg)
        self.assertIn("3", msg)
        self.assertIn("1", msg)

        stub_right = [{"ticketId": "T-1"}, {"ticketId": "T-2"}, {"ticketId": "T-3"}]
        verify_ticket_count_assertion("B04-CASE-1", 3, stub_right)

    def test_b05_prod_disables_legacy_write_tools_and_client_llm_override(self):
        with patch.object(settings, "APP_MODE", "prod"), \
             patch.object(settings, "ALLOW_LEGACY_WRITE_TOOLS", False), \
             patch.object(settings, "ALLOW_CLIENT_LLM_OVERRIDE", False), \
             patch.object(settings, "LLM_API_KEY", "server-key"), \
             patch.object(settings, "LLM_BASE_URL", "https://server.local/v1"), \
             patch.object(settings, "LLM_MODEL", "server-model"):
            names = [t["function"]["name"] for t in get_tool_schemas(incognito=False)]
            self.assertEqual(names, ["search_memory", "query_tickets", "get_flow_knowledge"])

            java_client = MagicMock()
            executor = ToolExecutor(java_client=java_client, user_id="u1", incognito=False)
            res = json.loads(executor.execute("save_memory", {"memory_key": "k", "memory_value": "v"}))
            self.assertIn("error", res)
            java_client.upsert_memory.assert_not_called()

            fake_completion = SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=None))]
            )
            fake_openai = MagicMock()
            fake_openai.chat.completions.create.return_value = fake_completion

            req = AgentChatRequest(
                user=UserProfileInfo(tenantId="t1", userId="u1", displayName="用户", allowedDepts=["部门甲"]),
                session=SessionSnapshot(sessionId="s1"),
                message="你好",
                llmApiKey="client-injected-key",
                llmBaseUrl="https://evil.example/v1",
                llmModel="evil-model",
            )
            with patch("app.agent_loop.OpenAI", return_value=fake_openai) as openai_cls:
                resp = AgentRunner(java_client=java_client).run(req)

            openai_cls.assert_called_once_with(api_key="server-key", base_url="https://server.local/v1")
            called_model = fake_openai.chat.completions.create.call_args.kwargs["model"]
            self.assertEqual(called_model, "server-model")
            self.assertNotIn("已完成工具查询", resp.answer)
            self.assertEqual(resp.trace["appMode"], "prod")
            self.assertEqual(resp.trace["promptVersion"], PROMPT_VERSION)

    def test_summarizer_reports_failed_status_instead_of_silent_skip(self):
        failing_llm = MagicMock()
        failing_llm.chat.completions.create.side_effect = RuntimeError("upstream timeout")
        unsummarized = [ChatMessageItem(id=i, role="user", content=f"msg {i}") for i in range(1, 9)]

        summary, ids, status = compress_summary_with_status(
            llm_client=failing_llm,
            model_name="m",
            old_summary="",
            unsummarized_messages=unsummarized,
        )
        self.assertIsNone(summary)
        self.assertEqual(ids, [])
        self.assertEqual(status, "FAILED")


if __name__ == "__main__":
    unittest.main()
