import json
from typing import Any, Dict, List
from app.config import settings
from app.java_client import JavaPlatformClient

# ============================================================================
# 第一组：只读与业务查询工具（无任何硬编码业务简称、流程编号或测试答案示例）
# ============================================================================
READ_AND_BIZ_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_memory",
            "description": "按关键词检索当前用户的个人记忆与已归档历史摘要。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "待检索的关键词、用户简称名称或主题词；传空字符串列出最近允许的记录。",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_tickets",
            "description": "在当前用户权限范围内实时查询业务工单数据。所有工单数量和状态必须通过本工具实时获取。",
            "parameters": {
                "type": "object",
                "properties": {
                    "flow_id": {"type": "string", "description": "已授权流程目录中的流程编号"},
                    "stage_name": {"type": "string", "description": "流程中的环节名称"},
                    "ticket_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "指定查询的工单编号列表",
                    },
                    "status": {"type": "string", "description": "工单状态过滤值（按当前已授权能力定义取值）"},
                    "limit": {"type": "integer", "description": "最多返回的展示条数（1 至 50，未指定时使用生效默认设置）"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_flow_knowledge",
            "description": "查询当前可见的企业标准流程定义、节点清单与滞后判定口径（只读）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "flow_id": {"type": "string", "description": "流程编号；省略时返回所有可见流程"}
                },
            },
        },
    },
]

# ============================================================================
# 第二组：旧版直写工具（仅非生产且显式允许兼容模式时加载；V2 生产默认物理卸载）
# ============================================================================
MEMORY_WRITE_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "save_memory",
            "description": "保存用户的长期个人偏好、业务简称映射或排查经验。禁止写入一次性临时条件。",
            "parameters": {
                "type": "object",
                "properties": {
                    "memory_type": {
                        "type": "string",
                        "enum": ["PREFERENCE", "ALIAS", "EXPERIENCE"],
                        "description": "记忆类型：PREFERENCE(偏好) | ALIAS(业务简称) | EXPERIENCE(排查经验)",
                    },
                    "slot_topic": {
                        "type": "string",
                        "description": "记忆槽位分组主题",
                    },
                    "memory_key": {
                        "type": "string",
                        "description": "规范化的记忆槽位键",
                    },
                    "memory_value": {
                        "type": "string",
                        "description": "清晰自包含的记忆内容",
                    },
                    "scope_ref": {
                        "type": "string",
                        "description": "适用流程编码，全局通用偏好填 GLOBAL",
                    },
                    "is_always_on": {
                        "type": "boolean",
                        "description": "是否每次对话预加载；常驻偏好为 true，特定简称或经验为 false",
                    },
                    "source_msg": {
                        "type": "string",
                        "description": "触发本次记录的本轮用户原话摘录",
                    },
                },
                "required": ["memory_type", "slot_topic", "memory_key", "memory_value", "source_msg"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_memory",
            "description": "按既有槽位键更新用户已有的长期记忆。",
            "parameters": {
                "type": "object",
                "properties": {
                    "memory_key": {"type": "string", "description": "待修改的记忆槽位键"},
                    "memory_value": {"type": "string", "description": "更新后的新内容"},
                    "memory_type": {"type": "string", "enum": ["PREFERENCE", "ALIAS", "EXPERIENCE"]},
                    "slot_topic": {"type": "string"},
                    "scope_ref": {"type": "string"},
                    "is_always_on": {"type": "boolean"},
                    "source_msg": {"type": "string", "description": "用户要求修改的原话摘录"},
                },
                "required": ["memory_key", "memory_value", "source_msg"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "forget_memory",
            "description": "当用户明确要求移除某条长期简称或偏好时调用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "memory_key": {"type": "string", "description": "待移除的记忆槽位键"},
                    "source_msg": {"type": "string", "description": "用户要求移除的原话摘录"},
                },
                "required": ["memory_key", "source_msg"],
            },
        },
    },
]


def get_tool_schemas(
    incognito: bool = False,
    allow_write_tools: bool | None = None,
) -> List[Dict[str, Any]]:
    """
    M0 能力防线：
    - 无痕/暂停模式下禁止写入工具；
    - 生产模式下默认禁止直接写删工具（除非非生产环境显式启用 ALLOW_LEGACY_WRITE_TOOLS）。
    """
    if incognito:
        return list(READ_AND_BIZ_TOOLS)
    writes_allowed = (
        allow_write_tools
        if allow_write_tools is not None
        else (settings.APP_MODE != "prod" and settings.ALLOW_LEGACY_WRITE_TOOLS)
    )
    if not writes_allowed:
        return list(READ_AND_BIZ_TOOLS)
    return list(READ_AND_BIZ_TOOLS) + list(MEMORY_WRITE_TOOLS)


class ToolExecutor:
    """受控工具执行器：身份 user_id 永远来自外层认证上下文。"""

    def __init__(
        self,
        java_client: JavaPlatformClient,
        user_id: str,
        incognito: bool = False,
        allow_write_tools: bool | None = None,
    ):
        self.java_client = java_client
        self.user_id = user_id
        self.incognito = incognito
        self.allow_write_tools = (
            allow_write_tools
            if allow_write_tools is not None
            else (settings.APP_MODE != "prod" and settings.ALLOW_LEGACY_WRITE_TOOLS)
        )
        self.traces: List[Dict[str, Any]] = []
        self.captured_ticket_ids: List[str] = []

    def execute(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        if tool_name in {"save_memory", "update_memory", "forget_memory"}:
            if self.incognito:
                result = {"error": "当前为暂停写入记忆模式，禁止写入或修改长期记忆"}
                self.traces.append({"tool": tool_name, "args": arguments, "result": result})
                return json.dumps(result, ensure_ascii=False)
            if not self.allow_write_tools:
                result = {"error": "当前部署模式已禁用模型直写记忆工具，请通过确认流程提交变更"}
                self.traces.append({"tool": tool_name, "args": arguments, "result": result})
                return json.dumps(result, ensure_ascii=False)

        if tool_name == "search_memory":
            res = self.java_client.search_memory(self.user_id, arguments.get("query", ""))

        elif tool_name in {"save_memory", "update_memory"}:
            payload = {
                "memoryType": arguments.get(
                    "memory_type",
                    "ALIAS" if str(arguments.get("memory_key", "")).startswith("alias:") else "PREFERENCE",
                ),
                "slotTopic": arguments.get("slot_topic", "general"),
                "memoryKey": arguments.get("memory_key", ""),
                "memoryValue": arguments.get("memory_value", ""),
                "scopeRef": arguments.get("scope_ref", "GLOBAL"),
                "isAlwaysOn": arguments.get("is_always_on"),
                "sourceMsg": arguments.get("source_msg", ""),
            }
            res = self.java_client.upsert_memory(self.user_id, payload)

        elif tool_name == "forget_memory":
            res = self.java_client.delete_memory(
                self.user_id,
                arguments.get("memory_key", ""),
                arguments.get("source_msg", ""),
            )

        elif tool_name == "query_tickets":
            res = self.java_client.query_tickets(
                self.user_id,
                flow_id=arguments.get("flow_id"),
                stage_name=arguments.get("stage_name"),
                ticket_ids=arguments.get("ticket_ids"),
                status=arguments.get("status"),
                limit=arguments.get("limit"),
            )
            if isinstance(res, list) and res:
                self.captured_ticket_ids = [item["ticketId"] for item in res if "ticketId" in item]

        elif tool_name == "get_flow_knowledge":
            res = self.java_client.get_flow_knowledge(self.user_id, arguments.get("flow_id", ""))

        else:
            res = {"error": f"未知工具: {tool_name}"}

        self.traces.append({"tool": tool_name, "args": arguments, "result": res})
        return json.dumps(res, ensure_ascii=False)
