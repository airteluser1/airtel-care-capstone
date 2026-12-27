import json
import re

CONTRACT = {
    "reasoning": {"type": "str", "required": True},
    "customer_name": {"type": "str_or_null", "required": True},
    "product": {"type": "str_or_null", "required": True},
    "issue_type": {
        "type": "enum",
        "required": True,
        "allowed": ["billing", "technical", "cancellation", "other"],
    },
    "urgency": {
        "type": "enum",
        "required": True,
        "allowed": ["urgent", "normal", "low"],
    },
    "refund_requested": {"type": "bool", "required": True},
    "amount_inr": {"type": "num_or_null", "required": True},
}


def clean_for_prompt(text: str) -> str:
    return " ".join(text.replace("!", "").split())


def build_prompt(text: str, feedback: str = "") -> str:
    contract_json = json.dumps(CONTRACT, indent=2)
    parts = [
        "Write only valid JSON following this contract.",
        f"CONTRACT:\n{contract_json}",
    ]
    if feedback:
        parts.append(feedback)
    parts.append(f"MESSAGE: {text}")
    return "\n".join(parts)


def parse(raw: str) -> dict:
    if not isinstance(raw, str):
        raise ValueError("Response must be a string")
    stripped = raw.strip()
    if stripped.startswith("```"):
        raise ValueError("Code fences are not allowed")
    try:
        obj = json.loads(stripped)
    except Exception as exc:
        raise ValueError(f"Invalid JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError("JSON root must be an object")
    return obj


def check(result: dict) -> list[str]:
    problems = []
    for key, rule in CONTRACT.items():
        if key not in result:
            problems.append(f"missing key: {key}")
            continue
        val = result[key]
        kind = rule["type"]
        if kind == "str":
            if not isinstance(val, str) or not val.strip():
                problems.append(f"{key}: expected non-empty str")
        elif kind == "str_or_null":
            if val is not None and not isinstance(val, str):
                problems.append(f"{key}: expected str or null")
        elif kind == "num_or_null":
            if val is not None and (isinstance(val, bool) or not isinstance(val, (int, float))):
                problems.append(f"{key}: expected number or null")
        elif kind == "bool":
            if not isinstance(val, bool):
                problems.append(f"{key}: expected bool")
        elif kind == "enum":
            if val not in rule["allowed"]:
                problems.append(f"{key}: expected one of {rule['allowed']}")
    return problems