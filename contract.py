import json

NONE = type(None)

# the single definition: used for the prompt AND for checking
CONTRACT = {
    "reasoning": {"types": ["string"]},
    "customer_name": {"types": ["string", "null"]},
    "product": {"types": ["string", "null"]},
    "issue_type": {"types": ["string"], "allowed": ["billing", "technical", "cancellation", "other"]},
    "urgency": {"types": ["string"], "allowed": ["urgent", "normal", "low"]},
    "refund_requested": {"types": ["boolean"]},
    "amount_inr": {"types": ["number", "null"]},
}

PYTHON_TYPES = {"string": (str,), "null": (NONE,), "boolean": (bool,), "number": (int, float)}


def clean_for_prompt(text):
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    lines = ["Write only valid JSON following this contract", json.dumps(CONTRACT)]
    if feedback:
        lines.append(feedback)
    lines.append(f"MESSAGE: {text}")  # must stay last
    return "\n".join(lines)


def parse(raw):
    result = json.loads(raw)  # bad JSON raises a ValueError
    if not isinstance(result, dict):
        raise ValueError("reply is not a JSON object")
    return result


def check(result):
    problems = []
    for key, rule in CONTRACT.items():
        if key not in result:
            problems.append(f"missing key {key}")
            continue
        value = result[key]
        # type() is exact, so True is not accepted as a number
        if not any(type(value) in PYTHON_TYPES[name] for name in rule["types"]):
            problems.append(f"wrong type for {key}")
        elif "allowed" in rule and value not in rule["allowed"]:
            problems.append(f"{key} must be one of {rule['allowed']}")
    return problems