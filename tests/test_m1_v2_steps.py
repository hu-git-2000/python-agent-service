import datetime
import json
import secrets
import unittest
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient

from app.config import settings
from app.main import app, validate_prod_runtime, v2_planner
from app.v2_planner import ContextLimitError, V2StepPlanner, V2_PROMPT_VERSION
from app.v2_schemas import StepRequest
try:
    from test_m0_openapi_contract import validate_against_schema, OPENAPI_PATH, validate_action_cross_field_rules
except ImportError:
    from tests.test_m0_openapi_contract import validate_against_schema, OPENAPI_PATH, validate_action_cross_field_rules


class M1V2StepsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.api = json.loads(OPENAPI_PATH.read_text(encoding="utf-8"))
        cls.components = cls.api["components"]

    def _base_request(self, **overrides):
        deadline = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=30)).isoformat()
        data = {
            "requestRef": str(uuid4()),
            "step": 1,
            "mode": "NORMAL",
            "intent": "AUTO",
            "message": "帮我看看本月进度",
            "page": {"flowId": "FLOW-1", "period": "CURRENT_MONTH", "dateField": "CREATED_AT"},
            "summary": "",
            "recent": [],
            "focusTicketIds": [],
            "filters": [],
            "sources": [],
            "observations": [],
            "profile": "approved-default",
            "inputTokenLimit": 6656,
            "pushTokenLimit": 600,
            "deadline": deadline,
            "capabilities": ["tickets.count", "tickets.list", "flow.read", "memory.preference.read"],
        }
        data.update(overrides)
        return data

    def test_step_endpoint_outputs_openapi_compliant_json_without_none_fields(self):
        mock_action = {
            "action": "QUERY_TICKETS",
            "filters": {"flowId": "FLOW-1", "period": "CURRENT_MONTH", "dateField": "CREATED_AT"},
            "status": "OPEN",
            "scope": "FILTER_SET",
            "metric": "COUNT",
            "basis": {
                "metric": {"from": "USER", "excerpt": "看看"},
                "scope": {"from": "USER", "excerpt": "本月进度"},
                "flowId": {"from": "PAGE"},
                "period": {"from": "USER", "excerpt": "本月"},
                "dateField": {"from": "PAGE"},
                "status": {"from": "USER", "excerpt": "进度"},
            },
        }
        captured_messages = []

        def fake_caller(messages, timeout):
            captured_messages.extend(messages)
            return json.dumps(mock_action, ensure_ascii=False), 412

        client = TestClient(app)
        with patch.object(settings, "APP_MODE", "demo"), \
             patch.object(settings, "INTERNAL_SHARED_SECRET", "test-internal-secret"), \
             patch.object(v2_planner, "llm_caller", side_effect=fake_caller):
            resp = client.post(
                "/internal/v2/steps",
                json=self._base_request(),
                headers={"X-Internal-Secret": "test-internal-secret"},
            )

        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        self.assertEqual(body["meter"], "MEASURED")
        self.assertEqual(body["inputTokens"], 412)
        self.assertEqual(body["promptVersion"], V2_PROMPT_VERSION)

        # 用真实的 openapi-v2.json StepResponse Schema 严格校验线上传输 JSON
        errs = validate_against_schema(body, self.components["schemas"]["StepResponse"], self.components)
        self.assertEqual(errs, [], f"StepResponse 不符合 OpenAPI draft.3: {errs}")
        self.assertEqual(validate_action_cross_field_rules(body["decision"]), [])

    def test_budget_trims_low_priority_memory_and_reports_dropped_refs(self):
        req = StepRequest.model_validate(
            self._base_request(
                pushTokenLimit=25,
                sources=[
                    {"ref": "f1", "kind": "FLOW", "version": 1, "content": "流程定义与超期规则说明"},
                    {"ref": "p1", "kind": "PREFERENCE", "version": 1, "content": "偏好一：较短内容"},
                    {"ref": "p2", "kind": "PREFERENCE", "version": 2, "content": "偏好二：" + ("很长的个人偏好文本" * 10)},
                ],
            )
        )
        planner = V2StepPlanner(
            llm_caller=lambda msgs, t: ('{"action":"NOTICE","reason":"SOCIAL"}', None)
        )
        resp = planner.decide_step(req)
        self.assertIn("f1", resp.sentRefs)
        self.assertIn("p2", resp.droppedRefs)
        self.assertEqual(resp.meter, "ESTIMATED")

    def test_budget_exceeded_without_removable_memory_raises_context_limit(self):
        req = StepRequest.model_validate(
            self._base_request(
                inputTokenLimit=120,
                message="a" * 800,
                sources=[],
            )
        )
        planner = V2StepPlanner(
            llm_caller=lambda msgs, t: ('{"action":"NOTICE","reason":"SOCIAL"}', None)
        )
        with self.assertRaises(ContextLimitError):
            planner.decide_step(req)

    def test_prompt_has_no_test_leaks_with_random_alias(self):
        random_alias = f"随机词_{secrets.token_hex(4)}"
        captured = []
        req = StepRequest.model_validate(
            self._base_request(message=f"{random_alias} 还有几单？")
        )
        planner = V2StepPlanner(
            llm_caller=lambda msgs, t: (captured.extend(msgs) or '{"action":"LOOKUP_MEMORY","kind":"ALIAS","query":"' + random_alias + '","excerpt":"' + random_alias + '"}', 100)
        )
        planner.decide_step(req)
        system_msg = captured[0]["content"]
        for leaked in ["架构工单", "P02", "P05", "前3条", "最严重的1条", "研发部", random_alias]:
            self.assertNotIn(leaked, system_msg)

    def test_private_mode_rejects_pending_or_history(self):
        client = TestClient(app)
        bad_private = self._base_request(
            mode="PRIVATE",
            pending={"missing": "SCOPE", "question": "查哪批？"},
        )
        with patch.object(settings, "APP_MODE", "demo"), \
             patch.object(settings, "INTERNAL_SHARED_SECRET", "test-internal-secret"):
            resp = client.post(
                "/internal/v2/steps",
                json=bad_private,
                headers={"X-Internal-Secret": "test-internal-secret"},
            )
        self.assertEqual(resp.status_code, 422)

    def test_invalid_cross_field_alias_ref_from_llm_is_rejected(self):
        bad_action = {
            "action": "QUERY_TICKETS",
            "filters": {"flowId": "F17"},
            "scope": "FILTER_SET",
            "metric": "COUNT",
            "aliasRef": "a7",
            "basis": {
                "metric": {"from": "USER", "excerpt": "几条"},
                "scope": {"from": "USER", "excerpt": "全部"},
                "flowId": {"from": "REF", "ref": "a9"},
            },
        }
        client = TestClient(app)
        with patch.object(settings, "APP_MODE", "demo"), \
             patch.object(settings, "INTERNAL_SHARED_SECRET", "test-internal-secret"), \
             patch.object(v2_planner, "llm_caller", return_value=(json.dumps(bad_action), 100)):
            resp = client.post(
                "/internal/v2/steps",
                json=self._base_request(),
                headers={"X-Internal-Secret": "test-internal-secret"},
            )
        self.assertEqual(resp.status_code, 422)
        self.assertEqual(resp.json()["detail"]["code"], "INVALID_DECISION")

    def test_observation_refs_merged_into_sent_refs_for_use_source(self):
        req = StepRequest.model_validate(
            self._base_request(
                step=2,
                sources=[{"ref": "p1", "kind": "PREFERENCE", "version": 1, "content": "偏好"}],
                observations=[
                    {
                        "step": 1,
                        "action": "GET_FLOW",
                        "match": "EXACT",
                        "items": [{"ref": "f1", "kind": "FLOW", "version": 1, "content": "流程规则"}],
                    },
                    {
                        "step": 2,
                        "action": "LOOKUP_MEMORY",
                        "match": "EXACT",
                        "items": [{"ref": "f1", "kind": "FLOW", "version": 1, "content": "流程规则"}],
                    },
                ],
            )
        )
        planner = V2StepPlanner(
            llm_caller=lambda msgs, t: ('{"action":"USE_SOURCE","ref":"f1","field":"FLOW_RULE"}', 120)
        )
        resp = planner.decide_step(req)
        self.assertEqual(resp.sentRefs, ["p1", "f1"])

    def test_prod_mtls_fails_closed_without_trusted_proxy_and_client_identity(self):
        called = False

        def fail_if_called(messages, timeout):
            nonlocal called
            called = True
            return '{"action":"NOTICE","reason":"SOCIAL"}', 50

        client = TestClient(app)
        with patch.object(settings, "APP_MODE", "prod"), \
             patch.object(settings, "AUTH_MODE", "mtls"), \
             patch.object(settings, "INTERNAL_SHARED_SECRET", ""), \
             patch.object(settings, "MTLS_PROXY_TOKEN", ""), \
             patch.object(settings, "MTLS_ALLOWED_CLIENT_SUBJECTS", ""), \
             patch.object(v2_planner, "llm_caller", side_effect=fail_if_called):
            with self.assertRaises(RuntimeError):
                validate_prod_runtime()
            resp = client.post("/internal/v2/steps", json=self._base_request())
            self.assertEqual(resp.status_code, 503)
            self.assertFalse(called)

        with patch.object(settings, "APP_MODE", "prod"), \
             patch.object(settings, "AUTH_MODE", "mtls"), \
             patch.object(settings, "LLM_BASE_URL", "https://llm.internal.local/v1"), \
             patch.object(settings, "MTLS_PROXY_TOKEN", "proxy-token-xyz"), \
             patch.object(settings, "MTLS_ALLOWED_CLIENT_SUBJECTS", "CN=java-platform-service"), \
             patch.object(v2_planner, "llm_caller", return_value=('{"action":"NOTICE","reason":"SOCIAL"}', 60)):
            validate_prod_runtime()
            bad = client.post("/internal/v2/steps", json=self._base_request())
            self.assertEqual(bad.status_code, 401)
            wrong_subj = client.post(
                "/internal/v2/steps",
                json=self._base_request(),
                headers={
                    "X-Proxy-MTLS-Token": "proxy-token-xyz",
                    "X-Client-Verify": "SUCCESS",
                    "X-SSL-Client-S-DN": "CN=untrusted-svc",
                },
            )
            self.assertEqual(wrong_subj.status_code, 403)
            ok = client.post(
                "/internal/v2/steps",
                json=self._base_request(),
                headers={
                    "X-Proxy-MTLS-Token": "proxy-token-xyz",
                    "X-Client-Verify": "SUCCESS",
                    "X-SSL-Client-S-DN": "CN=java-platform-service",
                },
            )
            self.assertEqual(ok.status_code, 200)

    def test_legacy_agent_chat_disabled_in_prod_mode(self):
        client = TestClient(app)
        with patch.object(settings, "APP_MODE", "prod"):
            resp = client.post(
                "/agent/chat",
                json={
                    "user": {"tenantId": "t1", "userId": "u1", "displayName": "u", "allowedDepts": []},
                    "session": {"sessionId": "s1"},
                    "message": "hi",
                },
            )
            self.assertEqual(resp.status_code, 410)

    def test_non_prod_internal_auth_fails_closed_and_prod_https_and_health_hardened(self):
        client = TestClient(app)
        with patch.object(settings, "APP_MODE", "demo"), patch.object(settings, "INTERNAL_SHARED_SECRET", ""):
            r_no_cfg = client.post("/internal/v2/steps", json=self._base_request())
            self.assertEqual(r_no_cfg.status_code, 503)

        with patch.object(settings, "APP_MODE", "demo"), patch.object(settings, "INTERNAL_SHARED_SECRET", "s3cr3t"):
            r_missing = client.post("/internal/v2/steps", json=self._base_request())
            self.assertEqual(r_missing.status_code, 403)
            r_wrong = client.post("/internal/v2/steps", json=self._base_request(), headers={"X-Internal-Secret": "wrong"})
            self.assertEqual(r_wrong.status_code, 403)
            demo_health = client.get("/health").json()
            self.assertEqual(demo_health["status"], "UP")
            self.assertIn("appMode", demo_health)

        with patch.object(settings, "APP_MODE", "prod"), \
             patch.object(settings, "AUTH_MODE", "mtls"), \
             patch.object(settings, "ALLOW_DEV_USER_HEADER", False), \
             patch.object(settings, "ALLOW_LEGACY_WRITE_TOOLS", False), \
             patch.object(settings, "ALLOW_CLIENT_LLM_OVERRIDE", False), \
             patch.object(settings, "MTLS_PROXY_TOKEN", "proxy-token-xyz"), \
             patch.object(settings, "MTLS_ALLOWED_CLIENT_SUBJECTS", "CN=java-platform-service"), \
             patch.object(settings, "LLM_BASE_URL", "http://insecure.llm.local/v1"):
            with self.assertRaises(RuntimeError):
                validate_prod_runtime()
            prod_health = client.get("/health").json()
            self.assertEqual(prod_health, {"status": "UP"})

    def test_openai_schema_self_repair_sums_measured_tokens(self):
        req = StepRequest.model_validate(self._base_request())
        planner = V2StepPlanner()
        bad_first = json.dumps({"action": "NOTICE", "reason": "INVALID_REASON"})
        good_second = json.dumps({"action": "NOTICE", "reason": "UNSUPPORTED"})
        with patch.object(
            planner,
            "_call_openai",
            side_effect=[(bad_first, 100), (good_second, 150)],
        ) as mocked_call:
            res = planner.decide_step(req)
            self.assertEqual(mocked_call.call_count, 2)
            self.assertEqual(res.decision.action, "NOTICE")
            self.assertEqual(res.inputTokens, 250)
            self.assertEqual(res.meter, "MEASURED")


if __name__ == "__main__":
    unittest.main()
