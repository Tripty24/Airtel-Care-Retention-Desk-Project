import json

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

CATEGORY_TO_ISSUE = {"billing": "billing", "router": "technical", "roaming": "technical",
                     "sim": "technical", "cancellation": "cancellation", "other": "other"}


def extract(ticket_id, text, max_attempts):
    feedback = ""
    prompt_chars = 0
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        prompt_chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)
        try:
            result = parse(raw)
        except ValueError as error:
            reason, detail = "parse", str(error)
        else:
            problems = check(result)
            if not problems:
                return {"status": "accepted", "attempts": attempt, "failure_reason": "",
                        "result": result, "prompt_chars": prompt_chars}
            reason, detail = "validation", "; ".join(problems)
        feedback = f"Your previous response was invalid: {detail}"
    return {"status": "rejected", "attempts": max_attempts, "failure_reason": reason,
            "result": {}, "prompt_chars": prompt_chars}


if __name__ == "__main__":
    tickets = pd.read_csv("data/clean/tickets.csv").sort_values("ticket_id").head(300)
    texts = tickets["text"].map(clean_for_prompt)

    tradeoff = []
    for max_attempts in [1, 2, 3]:
        outcomes = [extract(i, t, max_attempts) for i, t in zip(tickets["ticket_id"], texts)]
        accepted = sum(o["status"] == "accepted" for o in outcomes)
        tradeoff.append((max_attempts, accepted, 300 - accepted,
                         round(sum(o["attempts"] for o in outcomes) / 300, 4),
                         sum(o["prompt_chars"] for o in outcomes)))

        if max_attempts == 2:
            rows = [(i, o["status"], o["attempts"], o["failure_reason"],
                     o["result"].get("issue_type", ""), o["result"].get("urgency", ""))
                    for i, o in zip(tickets["ticket_id"], outcomes)]
            pd.DataFrame(rows, columns=["ticket_id", "status", "attempts", "failure_reason",
                                        "issue_type", "urgency"]).to_csv(
                "outputs/extraction_results.csv", index=False)

            matches = [o["result"]["issue_type"] == CATEGORY_TO_ISSUE[c]
                       for o, c in zip(outcomes, tickets["category"]) if o["status"] == "accepted"]
            quality = {"accepted": accepted,
                       "issue_type_agreement": round(sum(matches) / len(matches), 4)}
            with open("outputs/extraction_quality.json", "w") as f:
                json.dump(quality, f, indent=2)

    table = pd.DataFrame(tradeoff, columns=["max_attempts", "accepted", "rejected",
                                            "mean_attempts", "prompt_chars"])
    table.to_csv("outputs/extraction_tradeoff.csv", index=False)

    before = int(tickets["text"].str.len().sum())
    after = int(texts.str.len().sum())
    cleaning = {"chars_before": before, "chars_after": after,
                "reduction_pct": round(100 * (before - after) / before, 2)}
    with open("outputs/prompt_cleaning.json", "w") as f:
        json.dump(cleaning, f, indent=2)

    print(table.to_string(index=False))
    print(cleaning)
    print(quality)