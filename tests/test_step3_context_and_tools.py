import json
import sys
from app.context_builder import ContextBuilder
from app.java_client import JavaPlatformClient
from app.schemas import ChatMessageItem, PageContext, SessionSnapshot, UserProfileInfo, WorkingState
from app.tools import ToolExecutor, get_tool_schemas

# 防止 Windows 控制台默认编码导致打印中文报错（强制标准输出使用 UTF-8）
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def main():
    # 初始化 Java 受控客户端 与 五层上下文拼装器
    client = JavaPlatformClient()
    builder = ContextBuilder()

    print("=== 1. 从 Java 底座获取张三真实权限 & 写入两条测试记忆 ===")
    # 调 Java GET /api/whoami，拿到类似 {"tenantId":"ebpm_corp", ...} 的字典
    user_raw = client.get_user_context("zhangsan")
    # **user_raw 叫“字典解包”：把字典里的键值对自动对应传给 UserProfileInfo 的字段
    user = UserProfileInfo(**user_raw)
    # model_dump() 相当于把 Pydantic 对象转回普通字典，方便打印查看
    print("当前身份:", user.model_dump())

    # 给张三写两条典型记忆（1条常驻偏好 isAlwaysOn=True，1条绑定 P02 的冷简称 isAlwaysOn=False）
    client.upsert_memory("zhangsan", {
        "memoryType": "PREFERENCE",
        "slotTopic": "output_format",
        "memoryKey": "reply_style",
        "memoryValue": "先给总结，再按滞后天数倒序列出最严重的 3 条",
        "scopeRef": "GLOBAL",
        "isAlwaysOn": True,
        "sourceMsg": "以后做分析先列前3条",
    })
    client.upsert_memory("zhangsan", {
        "memoryType": "ALIAS",
        "slotTopic": "flow_alias",
        "memoryKey": "alias:架构工单",
        "memoryValue": "系统开发流程(P02)的“系统架构设计”环节工单",
        "scopeRef": "P02",
        "isAlwaysOn": False,
        "sourceMsg": "以后我说架构工单就是指P02的系统架构设计",
    })

    print("\n=== 2. 模拟【在空白页提问】vs【在 P02 页面提问】Push 预加载差异 ===")
    # 空白页（flow_id=""）：只加载常驻偏好 reply_style（1条）
    push_blank = client.get_push_memories("zhangsan", flow_id="")
    # P02 页面（flow_id="P02"）：常驻偏好 + 绑定 P02 的 alias:架构工单 都会加载（2条）
    push_p02 = client.get_push_memories("zhangsan", flow_id="P02")
    print("空白页 Push 选中条数:", len(push_blank["selected"]), [m["memoryKey"] for m in push_blank["selected"]])
    print("P02 页面 Push 选中条数:", len(push_p02["selected"]), [m["memoryKey"] for m in push_p02["selected"]])

    print("\n=== 3. 拼装并透视最终喂给大模型的 System Prompt ===")
    page_ctx = PageContext(pageType="ticket_list", flowId="", timeRange="本月")
    session = SessionSnapshot(
        sessionId="sess_demo_1",
        workingState=WorkingState(focusTicketIds=["JG-008", "JG-003"], activeFilters={"dept": "研发部"}),
        rollingSummary="前情提要：用户刚排查了本月 P02 流程的滞后工单。",
        recentMessages=[
            ChatMessageItem(role="user", content="查一下本月架构工单"),
            ChatMessageItem(role="assistant", content="共查到 10 条滞后，最严重的是 JG-008（12天）。"),
        ],
    )
    # 演示本轮指令与长期偏好冲突的场景（长期偏好要求列3条，本轮指令要求“这次只看这 1 条详情”）
    built = builder.build(
        user=user,
        page_ctx=page_ctx,
        push_bundle=push_blank,
        session=session,
        user_query="这几个里面，JG-008 谁负责的？这次只看这 1 条详情。",
        incognito=False,
    )
    # 打印完整 System Prompt，直观透视发给大模型的 XML 分段指令
    print(built.systemPrompt)
    print("\n[Push 预算摘要]:", built.pushSummary)

    print("\n=== 4. 校验工具安全边界（剔除 user_id + 无痕模式物理卸载写工具） ===")
    normal_tools = [t["function"]["name"] for t in get_tool_schemas(incognito=False)]
    incognito_tools = [t["function"]["name"] for t in get_tool_schemas(incognito=True)]
    print("正常模式可用工具:", normal_tools)
    print("无痕模式可用工具:", incognito_tools)
    # assert 断言：确保没有任何一个工具向大模型暴露 user_id 参数，否则直接抛 AssertionError
    for t in get_tool_schemas(incognito=False):
        props = t["function"]["parameters"].get("properties", {})
        assert "user_id" not in props, f"安全漏洞！{t['function']['name']} 暴露了 user_id"
    print("安全检查通过：所有工具 Schema 均未暴露 user_id 参数！")

    print("\n=== 5. 实战模拟 ToolExecutor 调 Java（张三 vs 李四越权隔离） ===")
    zs_exec = ToolExecutor(client, user_id="zhangsan")
    ls_exec = ToolExecutor(client, user_id="lisi")

    # 模拟大模型触发 Pull 按需检索，查找“架构工单”到底对应哪个流程
    mem_res = json.loads(zs_exec.execute("search_memory", {"query": "架构工单"}))
    print("张三 Pull search_memory('架构工单') 命中条数:", len(mem_res["memories"]))

    # 同样的查 P02 工单请求，对比张三与李四的返回结果
    zs_tickets = json.loads(zs_exec.execute("query_tickets", {"flow_id": "P02", "status": "OPEN"}))
    ls_tickets = json.loads(ls_exec.execute("query_tickets", {"flow_id": "P02", "status": "OPEN"}))
    print("张三查 P02 工单条数:", len(zs_tickets), "| 自动捕获的短期焦点工单ID:", zs_exec.captured_ticket_ids)
    print("李四查 P02 工单条数:", len(ls_tickets), "(被 Java 权限底座强制拦成 0 条)")


# Python 程序主入口写法（相当于 Java 的 public static void main(String[] args)）
if __name__ == "__main__":
    main()