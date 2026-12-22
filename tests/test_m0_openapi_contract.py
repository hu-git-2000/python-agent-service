import copy
import datetime
import json
import os
import pathlib
import re
import unittest
import uuid
from typing import Any


ROOT = pathlib.Path(__file__).resolve().parents[2]


def _resolve_plan_dir() -> pathlib.Path:
    candidates = []
    env_dir = os.environ.get("V2_PLAN_DIR")
    if env_dir:
        candidates.append(pathlib.Path(env_dir))
    candidates.extend([
        ROOT / "V2升级方案",
        pathlib.Path(r"D:\jiyixitong\v1-memory-system\V2升级方案"),
    ])
    for candidate in candidates:
        if (candidate / "openapi-v2.json").is_file():
            return candidate
    return ROOT / "V2升级方案"


PLAN_DIR = _resolve_plan_dir()
OPENAPI_PATH = PLAN_DIR / "openapi-v2.json"


def _is_valid_format(value: str, fmt: str) -> bool:
    if fmt == "uuid":
        try:
            uuid.UUID(value)
            return True
        except ValueError:
            return False
    if fmt == "date-time":
        try:
            v = value[:-1] + "+00:00" if value.endswith("Z") else value
            datetime.datetime.fromisoformat(v)
            return True
        except ValueError:
            return False
    return True


def _matches_type(value: Any, expected_type: str) -> bool:
    if expected_type == "object":
        return isinstance(value, dict)
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "null":
        return value is None
    return True


def validate_against_schema(value: Any, schema: dict, components: dict) -> list[str]:
    """轻量 JSON Schema 2020-12 校验器（覆盖 openapi-v2.json 使用的全部关键字）。"""
    errors: list[str] = []

    if "$ref" in schema:
        ref_name = schema["$ref"].split("/")[-1]
        return validate_against_schema(value, components["schemas"][ref_name], components)

    if "const" in schema and value != schema["const"]:
        errors.append(f"期望常量 {schema['const']!r}，实际 {value!r}")

    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"值 {value!r} 不在枚举 {schema['enum']!r} 内")

    if "type" in schema:
        allowed_types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_matches_type(value, t) for t in allowed_types):
            errors.append(f"类型不匹配: 期望 {allowed_types}，实际 {type(value).__name__}")
            return errors

    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            errors.append(f"字符串过短: {len(value)} < {schema['minLength']}")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errors.append(f"字符串过长: {len(value)} > {schema['maxLength']}")
        if "format" in schema and not _is_valid_format(value, schema["format"]):
            errors.append(f"格式 {schema['format']} 非法: {value!r}")

    if isinstance(value, int) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"整数过小: {value} < {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"整数过大: {value} > {schema['maximum']}")

    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            errors.append(f"数组过短: {len(value)} < {schema['minItems']}")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append(f"数组过长: {len(value)} > {schema['maxItems']}")
        if schema.get("uniqueItems"):
            encoded = [json.dumps(x, sort_keys=True, ensure_ascii=False) for x in value]
            if len(set(encoded)) != len(encoded):
                errors.append("数组包含重复元素")
        if "items" in schema:
            for idx, item in enumerate(value):
                for err in validate_against_schema(item, schema["items"], components):
                    errors.append(f"[{idx}] {err}")

    if isinstance(value, dict):
        props = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            extra = set(value.keys()) - set(props.keys())
            if extra:
                errors.append(f"存在未允许的额外字段: {sorted(extra)}")
        for req_key in schema.get("required", []):
            if req_key not in value:
                errors.append(f"缺少必填字段: {req_key}")
        for prop_name, prop_schema in props.items():
            if prop_name in value:
                for err in validate_against_schema(value[prop_name], prop_schema, components):
                    errors.append(f"{prop_name}.{err}")

    if "not" in schema:
        if not validate_against_schema(value, schema["not"], components):
            errors.append("命中了 forbidden schema (`not`)")

    if "oneOf" in schema:
        matches = sum(1 for sub in schema["oneOf"] if not validate_against_schema(value, sub, components))
        if matches != 1:
            errors.append(f"oneOf 期望恰好匹配 1 个分支，实际匹配 {matches} 个")

    if "allOf" in schema:
        for sub in schema["allOf"]:
            if "if" in sub:
                cond_ok = not validate_against_schema(value, sub["if"], components)
                if cond_ok and "then" in sub:
                    errors.extend(validate_against_schema(value, sub["then"], components))
                elif not cond_ok and "else" in sub:
                    errors.extend(validate_against_schema(value, sub["else"], components))
            else:
                errors.extend(validate_against_schema(value, sub, components))

    return errors


def validate_action_cross_field_rules(action: dict) -> list[str]:
    """跨字段规则校验（补充 JSON Schema 2020-12 无法直接表达的相等约束）。"""
    errors: list[str] = []
    if action.get("action") == "QUERY_TICKETS" and "aliasRef" in action:
        flow_basis = (action.get("basis") or {}).get("flowId") or {}
        if flow_basis.get("from") != "REF" or flow_basis.get("ref") != action["aliasRef"]:
            errors.append("aliasRef 必须与 basis.flowId.ref 相同")
    return errors


class OpenApiV2ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.api = json.loads(OPENAPI_PATH.read_text(encoding="utf-8"))
        cls.components = cls.api["components"]

    def assert_schema(self, schema_name: str, payload: Any, expect_valid: bool, label: str = ""):
        schema = self.components["schemas"][schema_name]
        errs = validate_against_schema(payload, schema, self.components)
        if schema_name == "Action" and isinstance(payload, dict):
            errs.extend(validate_action_cross_field_rules(payload))
        if expect_valid:
            self.assertEqual(errs, [], f"{label} ({schema_name}) 预期合法但校验失败: {errs}")
        else:
            self.assertNotEqual(errs, [], f"{label} ({schema_name}) 预期非法却通过了校验")

    def test_all_openapi_and_markdown_examples_valid(self):
        example_count = 0
        for path, ops in self.api["paths"].items():
            for op in ops.values():
                if not isinstance(op, dict):
                    continue
                messages = []
                if "requestBody" in op:
                    messages.append(op["requestBody"])
                for resp in op.get("responses", {}).values():
                    messages.append(resp)
                for msg in messages:
                    content = (msg.get("content") or {}).get("application/json") or {}
                    if "example" not in content:
                        continue
                    schema_name = content["schema"]["$ref"].split("/")[-1]
                    self.assert_schema(schema_name, content["example"], True, path)
                    example_count += 1
        self.assertGreaterEqual(example_count, 15)

        doc_expectations = {
            "自由表达与动态检索改造方案.md": ["Action", "Observation", "Action"],
            "记忆管理引擎设计.md": ["TurnRequest", "Action", "Result", "Decision", "DecisionReceipt"],
            "意图误判防护方案.md": ["Action"],
        }
        doc_count = 0
        for filename, expected_schemas in doc_expectations.items():
            md_text = (PLAN_DIR / filename).read_text(encoding="utf-8")
            blocks = re.findall(r"```json\r?\n(.*?)\r?\n```", md_text, flags=re.DOTALL)
            self.assertEqual(len(blocks), len(expected_schemas), f"{filename} JSON 样例个数不匹配")
            for idx, (raw, schema_name) in enumerate(zip(blocks, expected_schemas), start=1):
                self.assert_schema(schema_name, json.loads(raw), True, f"{filename}#{idx}")
                doc_count += 1
        self.assertEqual(doc_count, 9)

    def test_boundary_cases_including_three_hardened_rules(self):
        cases = [
            ("Action", True, {"action": "LOOKUP_MEMORY", "kind": "ARCHIVE", "query": "流程退回", "excerpt": "上回怎么解决的", "alternatives": ["审批驳回", "重新提交"]}),
            ("Action", True, {"action": "GET_FLOW", "name": "费用审批"}),
            ("Action", True, {"action": "CLARIFY", "missing": "MEMORY_SCOPE"}),
            ("Action", False, {"action": "LOOKUP_MEMORY", "query": "老样子"}),
            ("Action", False, {"action": "LOOKUP_MEMORY", "kind": "ALIAS", "query": "X", "excerpt": "X", "alternatives": ["Y"]}),
            ("Action", False, {"action": "LOOKUP_MEMORY", "kind": "EXPERIENCE", "query": "A", "excerpt": "A", "alternatives": ["B", "C", "D"]}),
            ("Action", False, {"action": "GET_FLOW", "flowId": "F17", "name": "审批"}),
            ("Action", False, {"action": "QUERY_TICKETS", "metric": "LIST", "scope": "FILTER_SET", "filters": {}, "limit": 20}),
            ("Observation", False, {"step": 1, "action": "LOOKUP_MEMORY", "match": "EXACT", "items": []}),
            ("Observation", False, {"step": 1, "action": "LOOKUP_MEMORY", "match": "EMPTY", "items": [{"ref": "r", "version": 1, "kind": "ALIAS", "content": "X"}]}),
        ]
        for schema_name, expect_valid, payload in cases:
            self.assert_schema(schema_name, payload, expect_valid, str(payload))

        step_post = self.api["paths"]["/internal/v2/steps"]["post"]
        q = copy.deepcopy(step_post["responses"]["200"]["content"]["application/json"]["example"]["decision"])
        q["limit"] = 8
        q["basis"]["limit"] = {"from": "USER", "excerpt": "八条"}
        self.assert_schema("Action", q, False, "COUNT 禁带 limit")

        q["metric"] = "LIST"
        self.assert_schema("Action", q, True, "LIST 显式带 limit")

        del q["basis"]["limit"]
        self.assert_schema("Action", q, False, "limit 缺少 basis")

        del q["limit"]
        self.assert_schema("Action", q, True, "LIST 省略 limit")

        del q["basis"]["period"]
        self.assert_schema("Action", q, False, "period 缺少 basis")

        req = copy.deepcopy(step_post["requestBody"]["content"]["application/json"]["example"])
        req["pending"] = {"missing": "SCOPE", "question": "查这一页还是全部？"}
        self.assert_schema("StepRequest", req, True, "NORMAL 允许 pending")

        req["mode"] = "PRIVATE"
        req["capabilities"] = ["tickets.list"]
        self.assert_schema("StepRequest", req, False, "PRIVATE 禁止携带 pending")

        del req["pending"]
        self.assert_schema("StepRequest", req, True, "PRIVATE 无历史无 pending")

        del req["capabilities"]
        self.assert_schema("StepRequest", req, False, "StepRequest 必传 capabilities")

        # === 用户新增的 3 项强约束回归用例 ===
        # 1. aliasRef 与 basis.flowId.ref 不一致
        mismatch_alias_action = {
            "action": "QUERY_TICKETS",
            "filters": {"flowId": "F17"},
            "scope": "FILTER_SET",
            "metric": "COUNT",
            "aliasRef": "a7",
            "basis": {
                "metric": {"from": "USER", "excerpt": "几条"},
                "scope": {"from": "USER", "excerpt": "全部"},
                "flowId": {"from": "REF", "ref": "a99"},
            },
        }
        self.assert_schema("Action", mismatch_alias_action, False, "aliasRef 与 basis.flowId.ref 不一致必须拦截")

        # 2. CREATE / REPLACE 记忆提案缺少 value
        create_missing_value_propose = {
            "action": "PROPOSE",
            "mutation": {
                "operation": "CREATE",
                "type": "PREFERENCE",
                "key": "ticket.list.limit",
                "scope": "GLOBAL",
                "sourceExcerpt": "以后默认列5条",
            },
        }
        self.assert_schema("Action", create_missing_value_propose, False, "CREATE 提案缺少 value 必须拦截")

        replace_missing_value_query = {
            "action": "QUERY_TICKETS",
            "filters": {"flowId": "F17"},
            "scope": "FILTER_SET",
            "metric": "LIST",
            "basis": {
                "metric": {"from": "USER", "excerpt": "查列表"},
                "scope": {"from": "USER", "excerpt": "全部"},
                "flowId": {"from": "PAGE"},
            },
            "mutation": {
                "operation": "REPLACE",
                "type": "PREFERENCE",
                "key": "ticket.list.limit",
                "scope": "FLOW:F17",
                "sourceExcerpt": "以后默认列5条",
            },
        }
        self.assert_schema("Action", replace_missing_value_query, False, "REPLACE 提案缺少 value 必须拦截")

        revoke_without_value = {
            "action": "PROPOSE",
            "mutation": {
                "operation": "REVOKE",
                "type": "PREFERENCE",
                "key": "ticket.list.limit",
                "scope": "GLOBAL",
                "sourceExcerpt": "取消平时默认设置",
            },
        }
        self.assert_schema("Action", revoke_without_value, True, "REVOKE 允许省略 value")

        # 3. 首次创建会话（省略 sessionId）时 expectedSessionVersion 不为 0
        bad_first_turn = {
            "expectedSessionVersion": 1,
            "mode": "NORMAL",
            "intent": "AUTO",
            "message": "你好",
        }
        self.assert_schema("TurnRequest", bad_first_turn, False, "新建会话 expectedSessionVersion != 0 必须拦截")

        good_first_turn = {
            "expectedSessionVersion": 0,
            "mode": "NORMAL",
            "intent": "AUTO",
            "message": "你好",
        }
        self.assert_schema("TurnRequest", good_first_turn, True, "新建会话 expectedSessionVersion == 0 通过")

        existing_session_turn = {
            "sessionId": "653b53ba-d54f-4975-a462-f08ceb91cb16",
            "expectedSessionVersion": 2,
            "mode": "NORMAL",
            "intent": "AUTO",
            "message": "继续查询",
        }
        self.assert_schema("TurnRequest", existing_session_turn, True, "已有会话允许 version >= 1")


if __name__ == "__main__":
    unittest.main()
