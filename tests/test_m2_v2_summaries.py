from datetime import datetime, timedelta, timezone
import json
import os
import sys
import unittest
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import main as main_module
from app.v2_planner import ContextLimitError
from app.v2_schemas import SummaryRequest
from app.v2_summarizer import V2Summarizer


class M2V2SummariesTests(unittest.TestCase):
    def _base_req(self, **overrides):
        data = {
            "requestRef": str(uuid4()),
            "kind": "ROLLING",
            "previousThrough": 0,
            "previousSummary": "",
            "messages": [
                {"seq": 1, "role": "user", "content": "查一下 P02 未办结工单"},
                {"seq": 2, "role": "assistant", "content": "已查询 P02 未办结工单共 10 条。"},
            ],
            "excludedSeqs": [],
            "targetSeq": 2,
            "profile": "approved-default",
            "deadline": (datetime.now(timezone.utc) + timedelta(seconds=30)).isoformat(),
        }
        data.update(overrides)
        return data

    def test_summary_request_requires_contiguous_coverage(self):
        # 漏掉 seq 2 且不在 excludedSeqs 中 -> 校验失败
        with self.assertRaises(ValueError):
            SummaryRequest.model_validate(self._base_req(
                messages=[{"seq": 1, "role": "user", "content": "hi"}],
                excludedSeqs=[],
                targetSeq=2,
            ))
        # messages 与 excludedSeqs 重叠 -> 校验失败
        with self.assertRaises(ValueError):
            SummaryRequest.model_validate(self._base_req(
                messages=[{"seq": 1, "role": "user", "content": "hi"}],
                excludedSeqs=[1, 2],
                targetSeq=2,
            ))
        # targetSeq <= previousThrough -> 校验失败
        with self.assertRaises(ValueError):
            SummaryRequest.model_validate(self._base_req(previousThrough=2, targetSeq=2))

    def test_summarizer_handles_excluded_seqs_and_returns_valid_response(self):
        req = SummaryRequest.model_validate(self._base_req(
            kind="ARCHIVE",
            messages=[
                {"seq": 1, "role": "user", "content": "查一下 P02 工单"},
                {"seq": 4, "role": "assistant", "content": "共 10 条未办结。"},
            ],
            excludedSeqs=[2, 3],
            targetSeq=4,
        ))
        summarizer = V2Summarizer(
            llm_caller=lambda msgs, _: (json.dumps({
                "summary": "用户查询了 P02 未办结工单，共 10 条。",
                "openItems": ["跟进 P02 超期工单"],
            }, ensure_ascii=False), 120)
        )
        resp = summarizer.summarize(req)
        self.assertEqual(resp.throughSeq, 4)
        self.assertEqual(resp.sourceSeqs, [1, 4])
        self.assertEqual(resp.openItems, ["跟进 P02 超期工单"])
        self.assertIn("P02", resp.summary)

    def test_m03_context_limit_raises_422(self):
        req = SummaryRequest.model_validate(self._base_req(
            messages=[{"seq": 1, "role": "user", "content": "超长内容" * 1500}],
            excludedSeqs=[2],
            targetSeq=2,
        ))
        summarizer = V2Summarizer(
            llm_caller=lambda msgs, _: ("{}", None),
            token_limit=500,
        )
        with self.assertRaises(ContextLimitError):
            summarizer.summarize(req)

        client = TestClient(main_module.app)
        with patch.object(main_module.settings, "APP_MODE", "demo"), \
             patch.object(main_module.settings, "INTERNAL_SHARED_SECRET", "test-internal-secret"), \
             patch.object(main_module, "v2_summarizer", summarizer):
            headers = {"X-Internal-Secret": "test-internal-secret"}
            r = client.post("/internal/v2/summaries", json=self._base_req(
                messages=[{"seq": 1, "role": "user", "content": "超长内容" * 1500}],
                excludedSeqs=[2],
                targetSeq=2,
            ), headers=headers)
            self.assertEqual(r.status_code, 422)
            self.assertEqual(r.json()["detail"]["code"], "CONTEXT_LIMIT")

    def test_prod_mtls_required_for_summaries(self):
        client = TestClient(main_module.app)
        with patch.object(main_module.settings, "APP_MODE", "prod"), \
             patch.object(main_module.settings, "AUTH_MODE", "mtls"), \
             patch.object(main_module.settings, "MTLS_PROXY_TOKEN", "proxy-tok"), \
             patch.object(main_module.settings, "MTLS_ALLOWED_CLIENT_SUBJECTS", "CN=java-platform"):
            r = client.post("/internal/v2/summaries", json=self._base_req())
            self.assertEqual(r.status_code, 401)


if __name__ == "__main__":
    unittest.main()
