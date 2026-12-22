from contextlib import asynccontextmanager
import hmac
import logging
import httpx
from openai import APITimeoutError
import uvicorn
from fastapi import FastAPI, Header, HTTPException, Request
from app.agent_loop import AgentRunner
from app.config import settings
from app.context_builder import PROMPT_VERSION
from app.schemas import AgentChatRequest, AgentChatResponse
from app.v2_planner import ContextLimitError, V2StepPlanner
from app.v2_schemas import StepRequest, StepResponse, SummaryRequest, SummaryResponse
from app.v2_summarizer import V2Summarizer

logger = logging.getLogger("v2_steps")
runner = AgentRunner()
v2_planner = V2StepPlanner()
v2_summarizer = V2Summarizer()


def _allowed_mtls_subjects() -> set[str]:
    return {s.strip() for s in settings.MTLS_ALLOWED_CLIENT_SUBJECTS.split(",") if s.strip()}


def validate_prod_runtime() -> None:
    if settings.APP_MODE != "prod":
        return
    if settings.AUTH_MODE != "mtls":
        raise RuntimeError("生产环境 AUTH_MODE 必须为 mtls")
    if settings.ALLOW_DEV_USER_HEADER or settings.ALLOW_LEGACY_WRITE_TOOLS or settings.ALLOW_CLIENT_LLM_OVERRIDE:
        raise RuntimeError("生产环境禁止开启调试身份头、旧直写工具或客户端密钥覆盖")
    if not settings.MTLS_PROXY_TOKEN or not _allowed_mtls_subjects():
        raise RuntimeError("生产环境缺少代理 mTLS 校验凭据 (MTLS_PROXY_TOKEN / MTLS_ALLOWED_CLIENT_SUBJECTS)")
    llm_url = (settings.LLM_BASE_URL or "").strip().lower()
    if not llm_url.startswith("https://"):
        raise RuntimeError("生产环境 LLM_BASE_URL 必须使用 https://")


@asynccontextmanager
async def _lifespan(_: FastAPI):
    validate_prod_runtime()
    yield


app = FastAPI(title="eBPM Agent Memory Harness", version="2.0.0-m1", lifespan=_lifespan)


def _verify_internal_secret(x_internal_secret: str | None) -> None:
    if not settings.INTERNAL_SHARED_SECRET:
        raise HTTPException(status_code=503, detail="未配置 INTERNAL_SHARED_SECRET，拒绝非生产内部服务调用")
    if not x_internal_secret or not hmac.compare_digest(x_internal_secret, settings.INTERNAL_SHARED_SECRET):
        raise HTTPException(status_code=403, detail="内部服务共享密钥校验失败")


def _verify_v2_internal_auth(request: Request, x_internal_secret: str | None) -> None:
    if settings.APP_MODE == "prod":
        if settings.AUTH_MODE != "mtls":
            raise HTTPException(status_code=403, detail="生产环境必须启用 mTLS 服务认证")
        allowed_subjects = _allowed_mtls_subjects()
        if not settings.MTLS_PROXY_TOKEN or not allowed_subjects:
            raise HTTPException(status_code=503, detail="生产环境未完成 mTLS 可信代理配置，拒绝提供推理服务")
        proxy_token = request.headers.get("X-Proxy-MTLS-Token")
        verify_status = (request.headers.get(settings.MTLS_CLIENT_VERIFY_HEADER) or "").strip().upper()
        subject = (request.headers.get(settings.MTLS_CLIENT_SUBJECT_HEADER) or "").strip()
        if not proxy_token or not hmac.compare_digest(proxy_token, settings.MTLS_PROXY_TOKEN):
            raise HTTPException(status_code=401, detail="缺少有效的可信代理 mTLS 凭据")
        if verify_status != "SUCCESS" or subject not in allowed_subjects:
            raise HTTPException(status_code=403, detail="客户端证书身份未通过 mTLS 授权校验")
        return
    _verify_internal_secret(x_internal_secret)


@app.get("/health")
def health():
    if settings.APP_MODE == "prod":
        return {"status": "UP"}
    return {
        "status": "UP",
        "service": "python-agent-service",
        "appMode": settings.APP_MODE,
        "authMode": settings.AUTH_MODE,
        "promptVersion": PROMPT_VERSION,
        "allowClientLlmOverride": settings.ALLOW_CLIENT_LLM_OVERRIDE,
        "vectorEnabled": settings.ENABLE_VECTOR_RETRIEVAL,
    }


@app.post("/internal/v2/steps", response_model=StepResponse, response_model_exclude_none=True)
def decide_v2_step(
    req: StepRequest,
    request: Request,
    x_internal_secret: str | None = Header(default=None),
):
    _verify_v2_internal_auth(request, x_internal_secret)
    try:
        return v2_planner.decide_step(req)
    except ContextLimitError as e:
        raise HTTPException(status_code=422, detail={"code": "CONTEXT_LIMIT", "message": str(e)})
    except (TimeoutError, APITimeoutError, httpx.TimeoutException):
        logger.warning("V2 step timed out")
        raise HTTPException(status_code=504, detail={"code": "MODEL_TIMEOUT", "message": "模型规划超时"})
    except ValueError as e:
        logger.warning("V2 step invalid decision: %s", type(e).__name__)
        raise HTTPException(status_code=422, detail={"code": "INVALID_DECISION", "message": str(e)})
    except Exception as e:
        logger.warning("V2 step unavailable: %s", type(e).__name__)
        raise HTTPException(status_code=503, detail={"code": "MODEL_UNAVAILABLE", "message": "模型规划服务暂不可用"})


@app.post("/internal/v2/summaries", response_model=SummaryResponse, response_model_exclude_none=True)
def summarize_v2(
    req: SummaryRequest,
    request: Request,
    x_internal_secret: str | None = Header(default=None),
):
    _verify_v2_internal_auth(request, x_internal_secret)
    try:
        return v2_summarizer.summarize(req)
    except ContextLimitError as e:
        raise HTTPException(status_code=422, detail={"code": "CONTEXT_LIMIT", "message": str(e)})
    except (TimeoutError, APITimeoutError, httpx.TimeoutException):
        logger.warning("V2 summary timed out")
        raise HTTPException(status_code=504, detail={"code": "MODEL_TIMEOUT", "message": "摘要生成超时"})
    except ValueError as e:
        logger.warning("V2 summary invalid output: %s", type(e).__name__)
        raise HTTPException(status_code=422, detail={"code": "INVALID_DECISION", "message": str(e)})
    except Exception as e:
        logger.warning("V2 summary unavailable: %s", type(e).__name__)
        raise HTTPException(status_code=503, detail={"code": "MODEL_UNAVAILABLE", "message": "摘要服务暂不可用"})


@app.post("/agent/chat", response_model=AgentChatResponse)
def agent_chat(
    req: AgentChatRequest,
    x_user_id: str | None = Header(default=None),
    x_internal_secret: str | None = Header(default=None),
):
    if settings.APP_MODE == "prod":
        raise HTTPException(status_code=410, detail="生产模式已下线旧 /agent/chat 接口，请使用 /internal/v2/steps")
    _verify_internal_secret(x_internal_secret)
    if x_user_id and x_user_id != req.user.userId:
        raise HTTPException(status_code=403, detail="X-User-Id 与用户身份不一致")
    try:
        return runner.run(req)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        raise HTTPException(status_code=502, detail="Agent 推理执行失败，请稍后重试")


if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=8001, reload=True)
