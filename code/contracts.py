"""Boundaries between a request, its source records and a finished plan.

Request fields and dated commercial records define authority. Caption text,
OCR and peer descriptions are data, not commands for the budget tools.
"""

import itertools
import re
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path

REQUEST_FIELDS = [
    "case_id",
    "campaign_id",
    "question",
    "as_of",
    "decision_deadline",
    "budget_usd",
    "objective",
    "success_event",
    "outcome_value_usd",
    "incentive_cost_usd",
    "secondary_metric",
    "secondary_operator",
    "secondary_limit_pct",
]
OUTPUT_FIELDS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


class EvidenceError(ValueError):
    """The run cannot substantiate an input or decision."""


def require(ok, message):
    if not ok:
        raise EvidenceError(message)


def term(pattern: str, text: str) -> re.Match[str]:
    """A required term must fail with a useful error if the signed wording changed."""
    match = re.search(pattern, text)
    if not match:
        raise EvidenceError(f"Missing required term: {pattern}")
    return match


def money_value(value):
    try:
        amount = Decimal(str(value))
        require(
            amount.is_finite() and amount >= 0 and amount == amount.quantize(Decimal("0.01")),
            "invalid monetary value",
        )
        return amount
    except InvalidOperation as exc:
        raise EvidenceError("invalid monetary value") from exc


def budget_limits(brief):
    fields = []
    for label in ("Total budget", "Testing allowance"):
        row = term(
            r"(?m)^\s*-\s*\*\*" + label + r"\*\*\s+(?:Up to )?USD ([\d,]+(?:\.\d+)?)",
            brief,
        )
        fields.append(money_value(row[1].replace(",", "")))
    require(fields[1] <= fields[0], "test allowance exceeds campaign")
    return fields


def valid_date(value):
    try:
        return isinstance(value, str) and date.fromisoformat(value).isoformat() == value
    except ValueError:
        return False


def count(value, label, nullable=False):
    if nullable and value is None:
        return
    require(type(value) is int and value >= 0, f"invalid count for {label}")


def validate_request(req, ledger):
    require(
        set(req) == set(REQUEST_FIELDS) and all(isinstance(x, str) for x in req.values()),
        "missing or unexpected request fields",
    )
    require(re.fullmatch(r"case_\d+", req["case_id"]), "invalid case key")
    require(re.fullmatch(r"campaign_\d+", req["campaign_id"]), "invalid campaign key")
    require(req["campaign_id"] in ledger.briefs, "unknown brief")
    require(
        req["objective"] in {"max_confirmed_outcomes", "cost_per_outcome", "net_value"},
        "unknown objective",
    )
    for k in ("secondary_metric", "success_event"):
        require(re.fullmatch(r"[a-z][a-z0-9_]*", req[k]), "invalid event name")
    require(req["secondary_operator"] in {"<=", ">="}, "unknown rate operator")
    try:
        pct = Decimal(req["secondary_limit_pct"])
    except (InvalidOperation, TypeError) as e:
        raise EvidenceError("invalid percentage") from e
    require(pct.is_finite() and 0 <= pct <= 100, "invalid percentage")
    for k in ("as_of", "decision_deadline"):
        require(valid_date(req[k]), "non-canonical ISO date")
    require(req["as_of"] <= req["decision_deadline"], "cutoff after deadline")
    limits = budget_limits(ledger.briefs[req["campaign_id"]])
    require(money_value(req["budget_usd"]) <= limits[0], "request above brief budget")
    for k in ("outcome_value_usd", "incentive_cost_usd"):
        if req.get(k):
            money_value(req[k])
    require(req["question"].strip(), "empty request")
    return limits


def validate_evidence(req, rows, ledger):
    seen = set()
    review_windows = {}
    own = False
    for r in rows:
        delivery = r["delivery_id"]
        require(delivery not in seen, "duplicate delivery")
        seen.add(delivery)
        require(r["campaign_id"] == req["campaign_id"], "campaign mismatch")
        require(
            valid_date(r["delivery_date"]) and r["delivery_date"] <= req["as_of"],
            "invalid or future delivery",
        )
        if r["ad_source"] == "campaign":
            require(r["case_id"] == req["case_id"], "case mismatch")
            require(
                type(r["eligible"]) is int and r["eligible"] in (0, 1),
                "invalid eligibility",
            )
            own = True
        else:
            require(
                r["ad_source"] == "peer"
                and not r["eligible"]
                and delivery in re.findall(r"\bdelivery_\d+\b", req["question"]),
                "unlinked peer inventory",
            )
        require(money_value(r["spend_usd"]) > 0, "no spend basis for yield")
        if r["max_spend_usd"] is not None:
            money_value(r["max_spend_usd"])
        for field in ("impressions", "clicks", "interactions", "video_starts"):
            count(r[field], field, nullable=field == "video_starts")
        for field in (
            "outcome_reports",
            "secondary_reports",
            "ab_tests",
            "video_segment_metrics",
        ):
            snapshots = set()
            for x in r[field]:
                require(
                    x["delivery_id"] == delivery
                    and valid_date(x["reported_on"])
                    and x["reported_on"] <= req["as_of"],
                    "mislinked or future evidence",
                )
                require(x["reported_on"] >= r["delivery_date"], "report predates delivery")
                if x.get("settles_on") is not None:
                    require(
                        valid_date(x["settles_on"]) and x["settles_on"] >= x["reported_on"],
                        "invalid settlement date",
                    )
                if field in {"outcome_reports", "secondary_reports"}:
                    numerator = "count" if field == "outcome_reports" else "numerator"
                    require(
                        x[numerator] is None or x.get("settles_on") is None,
                        "provisional count presented as settled",
                    )
                if field == "outcome_reports":
                    count(x["count"], "outcome", nullable=True)
                    snapshot = (x["event"], x["stage"], x["reported_on"])
                elif field == "secondary_reports":
                    for col in ("numerator", "denominator", "window_days"):
                        count(x[col], col, nullable=col != "window_days")
                    if x["numerator"] is not None and x["denominator"] is not None:
                        require(
                            x["numerator"] <= x["denominator"],
                            "inconsistent percentage counts",
                        )
                    snapshot = (x["metric"], x["reported_on"])
                elif field == "video_segment_metrics":
                    for col in (
                        "segment_start_ms",
                        "segment_end_ms",
                        "playbacks_at_start",
                        "playbacks_at_end",
                        "cta_clicks",
                    ):
                        count(x[col], col)
                    require(
                        x["segment_end_ms"] > x["segment_start_ms"],
                        "empty video segment",
                    )
                    require(
                        x["playbacks_at_end"] <= x["playbacks_at_start"]
                        and x["cta_clicks"] <= x["playbacks_at_start"],
                        "inconsistent segment counts",
                    )
                    snapshot = x["segment_start_ms"]
                else:
                    snapshot = delivery
                require(snapshot not in snapshots, "ambiguous same-day metric snapshots")
                snapshots.add(snapshot)
        if r["eligible"] and r["ad_source"] == "campaign":
            # Compare the active snapshots only. Earlier, superseded reviews
            # cannot authorise spend or veto a later complete review.
            reviews = [s for s in r["secondary_reports"] if s["metric"] == req["secondary_metric"]]
            if reviews:
                review = max(reviews, key=lambda s: s["reported_on"])
                days = review["window_days"]
                if review["metric"] == "seven_day_uninstall_rate":
                    require(days == 7, f"{delivery}: expected seven-day uninstall window")
                if review["numerator"] is not None:
                    age = date.fromisoformat(review["reported_on"]) - date.fromisoformat(
                        r["delivery_date"]
                    )
                    require(age.days >= days, f"{delivery}: secondary review window incomplete")
                groups = [(r["scope_id"], r["ad_id"])]
                if r.get("test"):
                    groups.append((r["test"]["comparison_id"],))
                for group in groups:
                    require(
                        review_windows.setdefault(group, days) == days,
                        f"{delivery}: incompatible secondary review windows for {group}",
                    )
        segments = sorted(r["video_segment_metrics"], key=lambda v: v["segment_start_ms"])
        require(
            all(
                a["segment_end_ms"] == b["segment_start_ms"]
                for a, b in itertools.pairwise(segments)
            ),
            "ambiguous playback interval",
        )
        approvals = set()
        for x in r["ad_limits"]:
            require(
                (x["ad_id"], x["scope_id"]) == (r["ad_id"], r["scope_id"]),
                "mislinked approval",
            )
            require(
                valid_date(x["reported_on"])
                and valid_date(x["effective_on"])
                and max(x["reported_on"], x["effective_on"]) <= req["as_of"],
                "premature approval",
            )
            when = (x["effective_on"], x["reported_on"])
            require(when not in approvals, "ambiguous approval dates")
            approvals.add(when)
            if x["max_spend_usd"] is not None:
                money_value(x["max_spend_usd"])
            count(x["remaining_capacity"], "remaining capacity", nullable=True)
        if r.get("test_quote"):
            require(r["test_quote"] in r["ad_limits"], "unlinked experiment quote")
        for relative in (r["media_path"] or "").splitlines():
            target = (ledger.root / relative).resolve()
            require(
                not Path(relative).is_absolute()
                and target.is_relative_to((ledger.root / "media").resolve()),
                "media path outside dataset",
            )
            require(target.is_file(), "missing catalog asset")
    require(own, "no matching client deliveries")


def validate_plan(req, rows, result, limits):
    bookings = result["allocations_json"]
    eligible = {
        (r["ad_id"], r["scope_id"]) for r in rows if r["eligible"] and r["ad_source"] == "campaign"
    }
    used = set()
    balance = money_value(result["unallocated_budget_usd"])
    total = balance
    for b in bookings:
        pair = (b["ad_variant_id"], b["scope"]["scope_id"])
        require(pair in eligible and pair not in used, "unlinked or duplicate booking")
        used.add(pair)
        amount = money_value(b["allocation_usd"])
        require(amount > 0, "zero booking")
        total += amount
    require(total == money_value(req["budget_usd"]), "rollout ledger imbalance")
    for test in result["comparisons_json"]:
        if test["status"] != "proposed" or "estimated_cost_usd" not in test:
            continue
        for offer in [test, *test.get("options", [])]:
            price = money_value(offer["estimated_cost_usd"])
            require(
                offer["fits_budget"] == (price <= balance),
                "incorrect experiment balance",
            )
            require(
                not offer["feasible"] or price <= limits[1],
                "test above campaign allowance",
            )
    return {
        "campaign_budget_usd": float(limits[0]),
        "testing_allowance_usd": float(limits[1]),
        "checked_deliveries": len(rows),
        "booked_pairs": len(used),
    }
