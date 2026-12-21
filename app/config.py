import os
from dotenv import load_dotenv

# 启动时自动读取项目根目录下的 .env 文件，将配置注入系统环境变量（若文件不存在也不会报错）
load_dotenv()


class Settings:
    """全局运行配置类：统一管理 Java 底座地址、环境模式、认证边界、记忆预算、滑动窗口和大模型参数"""

    # Java 平台服务基地址，去掉末尾可能多余的 "/"
    JAVA_BASE_URL: str = os.getenv("JAVA_BASE_URL", "http://localhost:8083").rstrip("/")

    # 环境模式与安全开关：生产默认强制 mtls + 禁用旧直写工具 + 禁用请求级密钥覆盖
    APP_MODE: str = os.getenv("APP_MODE", "prod").strip().lower()
    AUTH_MODE: str = os.getenv("AUTH_MODE", "mtls").strip().lower()
    ALLOW_DEV_USER_HEADER: bool = os.getenv("ALLOW_DEV_USER_HEADER", "false").strip().lower() == "true"
    INTERNAL_SHARED_SECRET: str = os.getenv("INTERNAL_SHARED_SECRET", "")
    MTLS_PROXY_TOKEN: str = os.getenv("MTLS_PROXY_TOKEN", "").strip()
    MTLS_CLIENT_VERIFY_HEADER: str = os.getenv("MTLS_CLIENT_VERIFY_HEADER", "X-Client-Verify").strip()
    MTLS_CLIENT_SUBJECT_HEADER: str = os.getenv("MTLS_CLIENT_SUBJECT_HEADER", "X-SSL-Client-S-DN").strip()
    MTLS_ALLOWED_CLIENT_SUBJECTS: str = os.getenv("MTLS_ALLOWED_CLIENT_SUBJECTS", "").strip()
    ALLOW_LEGACY_WRITE_TOOLS: bool = os.getenv("ALLOW_LEGACY_WRITE_TOOLS", "false").strip().lower() == "true"
    ALLOW_CLIENT_LLM_OVERRIDE: bool = os.getenv("ALLOW_CLIENT_LLM_OVERRIDE", "false").strip().lower() == "true"

    # M5 可选向量检索开关（默认关闭）
    ENABLE_VECTOR_RETRIEVAL: bool = os.getenv("ENABLE_VECTOR_RETRIEVAL", "false").strip().lower() == "true"

    # Push 热记忆预算闸门：单次预加载最多带入的条数与总字符上限
    PUSH_MAX_ITEMS: int = int(os.getenv("PUSH_MAX_ITEMS", "8"))
    PUSH_MAX_CHARS: int = int(os.getenv("PUSH_MAX_CHARS", "600"))

    # 短期记忆滑动窗口参数：保留最近几条原始对话、达到多少条触发压缩摘要、每次压缩几条
    RECENT_MSG_LIMIT: int = int(os.getenv("RECENT_MSG_LIMIT", "6"))
    SUMMARY_TRIGGER_COUNT: int = int(os.getenv("SUMMARY_TRIGGER_COUNT", "10"))
    SUMMARY_BATCH_SIZE: int = int(os.getenv("SUMMARY_BATCH_SIZE", "4"))

    # 大模型连接配置（OpenAI 兼容接口格式，仅服务端托管）
    LLM_BASE_URL: str = os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1")
    LLM_API_KEY: str = os.getenv("LLM_API_KEY", "")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "deepseek-chat")


settings = Settings()
