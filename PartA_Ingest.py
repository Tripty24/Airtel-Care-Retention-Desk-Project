import os
import time

import requests
import json

from mock_api import MockTicketAPI


def fetch_all(api, per_page=50, sleep=time.sleep):
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    headers = {"Authorization": f"Bearer {token}"}
    stats = {"api_calls": 0, "rate_limited_429": 0, "timeouts": 0,
             "pages_with_data": 0, "waits": []}
    rows = []
    page = 1
    failures = 0  # failures in a row on this page

    while True:
        stats["api_calls"] += 1
        try:
            response = api.get(page=page, per_page=per_page, headers=headers)
        except requests.exceptions.Timeout:
            response = None
            stats["timeouts"] += 1

        if response is None or response.status_code == 429:
            failures += 1
            wait = 2 ** (failures - 1)  # 1, 2, 4, ...
            if response is not None:
                stats["rate_limited_429"] += 1
                wait = int(response.headers.get("Retry-After", wait))
            if failures >= 5:
                raise RuntimeError(f"Page {page} failed 5 times in a row")
            stats["waits"].append(wait)
            sleep(wait)
            continue

        if response.status_code != 200:
            raise RuntimeError(f"Request failed with status {response.status_code}")

        data = response.json()
        if len(data) == 0:
            break

        rows.extend(data)
        stats["pages_with_data"] += 1
        page += 1
        failures = 0

    seen = set()
    unique = []
    for ticket in rows:
        if ticket["ticket_id"] not in seen:
            unique.append(ticket)
            seen.add(ticket["ticket_id"])

    stats["raw_rows_fetched"] = len(rows)
    stats["unique_tickets"] = len(unique)
    stats["duplicates_removed"] = len(rows) - len(unique)
    stats["simulated_wait_seconds"] = sum(stats["waits"])
    return unique, stats


class NoHeaderAPI(MockTicketAPI):
    """Test helper: drops the header so the server answers 401."""

    def get(self, page=1, per_page=50, headers=None):
        return super().get(page=page, per_page=per_page, headers=None)


def check_auth_failure():
    api = NoHeaderAPI()
    try:
        fetch_all(api, sleep=lambda s: None)
    except RuntimeError as error:
        status = int(str(error).split()[-1])
        return status, api.calls > 1
    raise AssertionError("Expected the request to fail")


if __name__ == "__main__":
    tickets, stats = fetch_all(MockTicketAPI(), sleep=lambda s: None)
    stats["auth_failure_status"], stats["auth_failure_retried"] = check_auth_failure()

    keys = ["raw_rows_fetched", "unique_tickets", "duplicates_removed", "api_calls",
            "pages_with_data", "rate_limited_429", "timeouts",
            "simulated_wait_seconds", "auth_failure_status", "auth_failure_retried"]
    report = {key: stats[key] for key in keys}

    os.makedirs("outputs", exist_ok=True)
    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(report)