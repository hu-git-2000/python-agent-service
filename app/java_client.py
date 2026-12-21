from typing import Any, Dict, List, Optional
import httpx
from app.config import settings


class JavaPlatformClient:
    """与 Java 底座（唯一真相源 + 权限守门层）通信的受控客户端（相当于 Java 里的 Feign / RestTemplate 封装类）"""

    def __init__(self, base_url: str = settings.JAVA_BASE_URL, timeout: float = 10.0):
        """
        构造方法（相当于 Java 的 public JavaPlatformClient(String baseUrl, double timeout)）
        :param base_url: Java 服务地址，默认取自 config.py 中的 http://localhost:8083
        :param timeout:  HTTP 请求超时时间（秒），默认 10 秒，防止网络卡死
        """
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _headers(self, user_id: str) -> Dict[str, str]:
        """
        私有辅助方法（Python 习惯用单下划线 _ 开头表示 private）：
        校验并组装可信身份请求头 X-User-Id
        """
        # 等价于 Java 的 if (userId == null || userId.isBlank())
        if not user_id or not user_id.strip():
            # 等价于 Java 的 throw new IllegalArgumentException(...)
            raise ValueError("调用 Java 底座必须提供可信 user_id")
        return {"X-User-Id": user_id.strip()}

    def get_user_context(self, user_id: str) -> Dict[str, Any]:
        """调用 Java GET /api/whoami，获取经数据库校验后的真实身份与允许访问的部门列表"""
        # with ... as client 相当于 Java 的 try-with-resources，用完自动关闭 HTTP 连接
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.get(f"{self.base_url}/api/whoami", headers=self._headers(user_id))
            # 若 Java 返回 401/404/500 等非 2xx 状态码，直接抛异常中断，防止把错误当正常数据
            resp.raise_for_status()
            # 把返回的 JSON 字符串反序列化为 Python 字典（等价于 Map<String, Object>）
            return resp.json()

    def get_push_memories(
        self,
        user_id: str,
        flow_id: str = "",
        max_items: int = settings.PUSH_MAX_ITEMS,
        max_chars: int = settings.PUSH_MAX_CHARS,
    ) -> Dict[str, Any]:
        """调用 Java GET /internal/memory/push，按当前流程和字符预算预加载热记忆（Push）"""
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.get(
                f"{self.base_url}/internal/memory/push",
                headers=self._headers(user_id),
                # params 会自动拼接成 URL 查询参数：?flowId=...&maxItems=...&maxChars=...
                params={"flowId": flow_id or "", "maxItems": max_items, "maxChars": max_chars},
            )
            resp.raise_for_status()
            return resp.json()

    def search_memory(self, user_id: str, query: str) -> Dict[str, Any]:
        """调用 Java GET /internal/memory/search，按关键词检索冷记忆与已归档历史会话（Pull）"""
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.get(
                f"{self.base_url}/internal/memory/search",
                headers=self._headers(user_id),
                params={"q": query or ""},
            )
            resp.raise_for_status()
            return resp.json()

    def upsert_memory(self, user_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """调用 Java POST /internal/memory/upsert，新增或按槽位覆盖写入长期记忆（自动记 AGENT_TOOL 审计）"""
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(
                f"{self.base_url}/internal/memory/upsert",
                headers=self._headers(user_id),
                # json=payload 会自动转为 JSON 请求体并附带 Content-Type: application/json
                json=payload,
            )
            resp.raise_for_status()
            return resp.json()

    def delete_memory(self, user_id: str, memory_key: str, source_msg: str = "") -> Dict[str, Any]:
        """调用 Java DELETE /internal/memory，删除指定 memoryKey 的长期记忆（保留 DELETE 审计可回滚）"""
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.delete(
                f"{self.base_url}/internal/memory",
                headers=self._headers(user_id),
                params={"memoryKey": memory_key, "sourceMsg": source_msg},
            )
            resp.raise_for_status()
            return resp.json()

    def query_tickets(
        self,
        user_id: str,
        flow_id: Optional[str] = None,
        stage_name: Optional[str] = None,
        ticket_ids: Optional[List[str]] = None,
        status: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """调用 Java POST /internal/biz/tickets/query，在 Java 部门权限锁保护下实时查询工单"""
        # 组装与 Java 端 TicketQueryRequest 字段完全一致的 JSON 请求体
        body = {
            "flowId": flow_id,
            "stageName": stage_name,
            "ticketIds": ticket_ids,
            "status": status,
            "limit": limit,
        }
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(
                f"{self.base_url}/internal/biz/tickets/query",
                headers=self._headers(user_id),
                json=body,
            )
            resp.raise_for_status()
            return resp.json()

    def get_flow_knowledge(self, user_id: str, flow_id: str = "") -> List[Dict[str, Any]]:
        """调用 Java GET /internal/biz/flows，只读获取企业标准流程定义与滞后口径"""
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.get(
                f"{self.base_url}/internal/biz/flows",
                headers=self._headers(user_id),
                params={"flowId": flow_id or ""},
            )
            resp.raise_for_status()
            return resp.json()

    def commit_session(self, user_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """调用 Java POST /internal/session/commit，落盘本轮消息、短期焦点工单与新滚动摘要"""
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(
                f"{self.base_url}/internal/session/commit",
                headers=self._headers(user_id),
                json=payload,
            )
            resp.raise_for_status()
            return resp.json()