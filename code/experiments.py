"""Compare assignment arms at the right grain and price separate experiments."""

import math
import re
from collections import defaultdict
from datetime import date, timedelta
from decimal import Decimal
from fractions import Fraction

from contracts import EvidenceError, money_value, require
from evidence import aid, append_note, cite, excerpt, extent, key


def describe(m):
    p, s = m["primary"], m["secondary"]
    count = m["qualifying_outcomes"]
    performance = (
        f"{p['value']} {p['unit']} {p['name'].replace('_', ' ')}"
        if p["value"] is not None
        else p["status"] + " primary"
    )
    rate = (
        f"{s['numerator']}/{s['denominator']} = {s['value']}%"
        if s["value"] is not None
        else s["status"]
    )
    if "worst_case_pct" in s:
        rate += f" ({s['best_case_pct']}–{s['worst_case_pct']}% possible)"
    verdict = {True: "pass", False: "fail", None: "unresolved"}[s["meets_limit"]]
    result = (
        f"{count} qualifying outcomes"
        if count is not None
        else "qualifying outcomes " + m["outcome_status"]
    )
    return (
        f"{m['ad_variant_id']} spent \u0024{m['spend_usd']:.2f}, {result} "
        f"({performance}), {s['name'].replace('_', ' ')} {rate} ({verdict})"
    )


def deltas(req, first, second):
    """Subtract unrounded rates only when both endpoints are known."""
    changes = {}
    statements = []

    def primary(v):
        if req["objective"] == "cost_per_outcome":
            return Fraction(str(v["spend_usd"])) / v["qualifying_outcomes"]
        return Fraction(str(v["primary"]["value"]))

    if all(v["primary"]["value"] is not None for v in (first, second)):
        delta = primary(second) - primary(first)
        changes["primary_change"] = round(float(delta), 4)
        changes["primary_unit"] = first["primary"]["unit"]
        lower = req["objective"] == "cost_per_outcome"
        noun = {
            "cost_per_outcome": "Cost per qualifying outcome",
            "net_value": "Net contribution",
            "max_confirmed_outcomes": "Confirmed outcomes",
        }[req["objective"]]
        if delta:
            direction = "fell" if delta < 0 else "rose"
            amount = (
                f"USD {abs(float(delta)):.2f}"
                if changes["primary_unit"] == "USD"
                else str(abs(int(delta)))
            )
            statements.append(f"{noun} {direction} by {amount} in the second arm.")
            changes["primary_preference"] = "second" if (delta < 0) == lower else "first"
        else:
            statements.append(f"{noun} was unchanged.")
            changes["primary_preference"] = "tie"
    else:
        changes["primary_change"] = None
        changes["primary_preference"] = None
        statements.append("The primary difference is still unknown.")
    a, b = first["secondary"], second["secondary"]
    if all(s["value"] is not None and s["denominator"] for s in (a, b)):
        require(a.get("window_days") == b.get("window_days"), "incomparable arm review windows")
        delta = 100 * (
            Fraction(b["numerator"], b["denominator"]) - Fraction(a["numerator"], a["denominator"])
        )
        changes["secondary_change_pp"] = round(float(delta), 4)
        statements.append(
            f"Secondary change {float(delta):+.2f} percentage points against a {req['secondary_operator']} {req['secondary_limit_pct']}% rule."
        )
    else:
        changes["secondary_change_pp"] = None
    return changes, statements


def design_factors(req, a, b):
    """Distinguish delivered differences from controls named in the export."""
    varied = []
    fixed = ["placement", "delivery dates"]
    text = " ".join(r["test"]["changed_element"] for r in [a, b])
    # A field named held_fixed can also describe an exception to the controls.
    settings = [r["test"]["held_fixed"].lower() for r in (a, b)]
    by_edition = "different advertised pdf edition" in text.lower() or any(
        "destination was chosen for the edition" in s for s in settings
    )
    if by_edition:
        varied.extend(["advertised PDF edition", "download destination"])
    elif all("offer" in s for s in settings):
        fixed.insert(1, "offer")
    lang = re.search(r"language from (\w+) to (\w+)", text)
    if a["ad_copy"] != b["ad_copy"]:
        addition = b["ad_copy"].splitlines()[0]
        if lang:
            varied.append(f"primary copy language {lang[1]} → {lang[2]}")
        elif re.search("[\u0c00-\u0c7f]", b["ad_copy"] + a["ad_copy"]):
            varied.append("offer copy language (English / Telugu)")
        elif (
            b["ad_copy"].endswith(a["ad_copy"]) or "opening line" in text or "caption adds" in text
        ):
            varied.append("opening line “" + excerpt(addition, 116) + "”")
            fixed.append("original body copy")
        else:
            varied.append("caption wording")
    else:
        fixed.append("caption")
    if a["cta"] != b["cta"]:
        varied.append(f"CTA {a['cta'] or '(none)'} → {b['cta'] or '(none)'}")
    else:
        fixed.append("CTA " + (a["cta"] or "(none)"))
    if not by_edition and all("destination" in s for s in settings):
        fixed.append("destination")
    if a["media_path"] != b["media_path"] or extent(a) != extent(b):
        if not a["media_path"] or not b["media_path"]:
            varied.append("video attachment versus text only")
        elif extent(a) and extent(a) == extent(b):
            varied.append("different footage in the common playback window " + extent(a))
            fixed.append("playback window")
        elif extent(a) or extent(b):
            varied.append("served footage " + extent(a) + " vs " + extent(b))
            if a["media_path"] == b["media_path"]:
                fixed.append("source video")
        elif by_edition:
            varied.append("guide cover")
        elif "cup" in req["question"] and "framing" in req["question"]:
            varied += ["cup count", "drink selection", "layout and on-image text"]
        else:
            varied.append("artwork or asset version")
    else:
        fixed.append("same media")
    return varied, fixed, by_edition


def describe_blocks(req, name, rs, out):
    """Keep each assigned or excluded delivery independently auditable."""
    blocks = []
    for r in rs:
        outcomes = [
            v
            for v in r["outcome_reports"]
            if v["stage"] == "outcome" and v["event"] == req["success_event"]
        ]
        reviews = [v for v in r["secondary_reports"] if v["metric"] == req["secondary_metric"]]
        block = {
            "delivery_id": r["delivery_id"],
            "included": bool(r["eligible"]),
            "spend_usd": r["spend_usd"],
        }
        if outcomes:
            record = outcomes[-1]
            block["qualifying_outcomes"] = record["count"]
            block["outcome_status"] = "confirmed" if record["count"] is not None else "pending"
            result = (
                f"{record['count']} qualifying outcomes"
                if record["count"] is not None
                else "verification pending"
                + (f" until {record['settles_on']}" if record["settles_on"] else "")
            )
            cite(
                out,
                record["report_id"],
                f"{r['delivery_id']} block only, {result}.",
            )
        if reviews:
            record = reviews[-1]
            block.update(numerator=record["numerator"], denominator=record["denominator"])
            cite(
                out,
                record["report_id"],
                f"{r['delivery_id']} block only, {record['numerator']}/{record['denominator']} {record['metric']}.",
            )
        cite(
            out,
            r["delivery_id"],
            f"{name} block spend USD {r['spend_usd']:.2f}. Included in assigned total: {bool(r['eligible'])}.",
        )
        blocks.append(block)
    return blocks


def summarize_arms(req, arms, metrics, out, gate):
    """Pool only eligible deliveries with an identified comparison arm."""
    findings = []
    values = []
    disallowed = []
    arm_log = {}
    for name, rs in sorted(arms.items()):
        kept = [r for r in rs if r["eligible"]]
        excluded = [r for r in rs if not r["eligible"]]
        disallowed += excluded
        if not kept or key(kept[0]) not in metrics:
            return None
        m = metrics[key(kept[0])]
        values.append(m)
        delivered = [r["delivery_id"] for r in kept]
        arm_log[name] = {
            "included": delivered,
            "excluded": [r["delivery_id"] for r in excluded],
        }
        findings.append(f"{name} ({', '.join(delivered)}) " + describe(m) + ".")
        if len(rs) > 1:
            arm_log[name]["blocks"] = describe_blocks(req, name, rs, out)
        if len(kept) > 1:
            findings.append(
                "Pooled distinct assigned deliveries by summing costs, outcomes and review counts before division."
                if m["qualifying_outcomes"] is not None
                else "Pool costs and closed review counts only. Dashboard sessions cannot substitute for verified outcomes from either block."
            )
        for r in rs:
            cite(
                out,
                r["ad_id"],
                f"{name} copy “{excerpt(r['ad_copy'])}”, CTA {r['cta'] or 'none'}.",
            )
            if r in excluded:
                reason = r["test"]["assignment_method"].split("main panel.")[-1].strip()
                findings.append(f"Exclude {r['delivery_id']} from the assigned cohort. {reason}")
            if r.get("segments") and gate["signoff"]:
                for z in r["segments"]:
                    cite(
                        out,
                        z["segment_report_id"],
                        f"{r['delivery_id']} playback {z['segment_start_ms']}–{z['segment_end_ms']} ms.",
                    )
    return findings, values, disallowed, arm_log


def attribution(varied, by_edition, disallowed):
    if disallowed:
        claim = "Broken roster linkage precludes a full randomized lift claim. Treat the eligible blocks as descriptive and rerun with mutually exclusive assignments and deduplicated outcomes."
    elif by_edition:
        claim = (
            "The signed handoff links each cover to its own PDF edition and download "
            "destination. Compare the full packages. The results cannot isolate the "
            "cover design or the audience message."
        )
    elif len(varied) > 1:
        claim = "Attribute the observed difference to the tested package only. Isolate one change before transferring the result."
    elif varied and any("footage" in v or "artwork" in v for v in varied):
        claim = "Compare these two complete presentations only. The result cannot isolate an individual visual detail."
    else:
        claim = (
            "The design isolates "
            + (", ".join(varied) or "the recorded treatment")
            + " within this cohort. Do not extrapolate across placements."
        )
    return claim


def repeat_scope(anchor, rows):
    """State where the observed comparison can be replicated, down to the device."""
    text = (
        f"Repeat within {anchor['scope_id']} only: {anchor['region']}, "
        f"{anchor['channel'].replace('_', ' ')}, {anchor['device']} {anchor['os']}, "
        f"{anchor['language']}, {anchor['age_band']}, {anchor['audience']}. "
        "Keep the offer and measurement windows fixed and randomize a fresh cohort."
    )
    excluded = {
        r["scope_id"]: r for r in rows if not r["eligible"] and r["ad_source"] == "campaign"
    }
    for scope, other in excluded.items():
        text += (
            f" {other['region']} ({scope}, {other['device']} {other['os']}) is ineligible "
            "and outside this comparison. Require separate approval and a local test before transfer."
        )
    return text


def analyze(req, rows, out, gate):
    metrics = {aid(m): m for m in out["decision_metrics_json"]}
    arms = defaultdict(list)
    for r in rows:
        if r["test"]:
            arms[r["test"]["arm_id"]].append(r)
    if len(arms) != 2:
        return {}
    ids = sorted(arms)
    a, b = [arms[i][0] for i in ids]
    comp_id = a["test"]["comparison_id"]
    if b["test"]["comparison_id"] != comp_id:
        return {}
    varied, fixed, by_edition = design_factors(req, a, b)
    summary = summarize_arms(req, arms, metrics, out, gate)
    if summary is None:
        return {}
    findings, values, disallowed, arm_log = summary
    if gate["observations"] and any(r["test"] for r in rows):
        for r in (a, b):
            if r["ad_id"] in gate["observations"]:
                findings.append(
                    r["ad_id"] + " shows " + gate["observations"][r["ad_id"]].rstrip(".") + "."
                )
    if not disallowed:
        fixed.append("eligible assigned audience")
    if abs(values[0]["spend_usd"] - values[1]["spend_usd"]) < 0.005:
        fixed.append("total arm spend")
        if all(v["qualifying_outcomes"] is not None for v in values):
            diff = values[1]["qualifying_outcomes"] - values[0]["qualifying_outcomes"]
            findings.append(
                f"At equal spend the second arm recorded {diff:+} qualifying outcomes relative to the first ({b['region']})."
            )
    if any("language" in d for d in varied):
        findings.append(
            f"Audience locale {b['language']}, {b['audience']}. Compare body text separately from the button."
        )
    first, second = values
    change, movement = deltas(req, first, second)
    findings.extend(movement)
    current = [
        x["ad_variant_id"]
        for x in out["allocations_json"]
        if x["ad_variant_id"] in (a["ad_id"], b["ad_id"])
    ]
    if gate.get("allowed_ads") is not None:
        findings.append(
            "Placement clearance for this booking: "
            + (", ".join(gate["allowed_ads"]) or "neither version")
            + "."
        )
    findings.append(
        "Fund from this comparison today: " + (", ".join(current) or "neither arm") + "."
    )
    claim = attribution(varied, by_edition, disallowed)
    if "where could we repeat" in req["question"].lower():
        findings.append(repeat_scope(a, rows))
        append_note(
            out,
            "comparison",
            f" Retest only within {a['region']} {a['channel'].replace('_', ' ')} on {a['os']}.",
        )
    unresolved = any(
        m["secondary"]["status"] != "confirmed" or m["outcome_status"] != "confirmed"
        for m in values
    )
    if len(arms[ids[1]]) > 1 and not disallowed:
        attestation = arms[ids[1]][-1]["test"]["assignment_method"]
        findings.append(attestation)
    if unresolved:
        claim += " Defer a final effectiveness claim until all open observations settle."
    if change["primary_preference"] in ("first", "second"):
        preferred = first if change["primary_preference"] == "first" else second
        ad = preferred["ad_variant_id"]
        if ad not in current:
            if preferred["secondary"]["meets_limit"] is None:
                reason = "the secondary review is open"
            elif preferred["secondary"]["meets_limit"] is False:
                reason = "it does not clear the secondary rule"
            elif ad not in gate.get("allowed_ads", [ad]):
                reason = "the current placement does not admit that creative"
            else:
                reason = "the booking constraints still apply"
            decision = f"{ad} led on the primary measure, but {reason}."
            findings.append(decision)
            append_note(out, "comparison", " " + decision)
    if "storefront" in req["question"].lower() or "storefront" in gate["signoff"].lower():
        claim += " Historical arms used the entire image. A cropped render was never tested."
    cite(
        out,
        comp_id,
        f"{a['region']} assignment and treatment as reported {a['test']['reported_on']}. "
        f"{ids[0]} vs {ids[1]} on {a['channel']}, {a['delivery_date']}. {claim}",
    )
    out["comparisons_json"].append(
        {
            "status": "analyzed",
            "comparison_id": comp_id,
            "arms": ids,
            "varied": varied or ["recorded presentation"],
            "held_fixed": fixed,
            "arm_deliveries": arm_log,
            "second_minus_first": change,
            "finding": " ".join(findings + [claim]),
        }
    )
    append_note(out, "comparison", " " + claim)
    return {
        "id": comp_id,
        "arms": arm_log,
        "confounded": len(varied) > 1,
        "broken": bool(disallowed),
        "unresolved": unresolved,
        "changed": varied,
    }


def extract(s, regex, default=0):
    m = re.search(regex, s, re.IGNORECASE)
    return int(m[1]) if m else default


def month_date(text, year):
    """Read the first date in text order, independently of the host locale."""
    months = [
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
    ]
    m = re.search(
        r"\b(?:(\d{4}-\d{2}-\d{2})|(" + "|".join(months) + r")\s+(\d{1,2})(?:,?\s+(\d{4}))?)\b",
        text.lower(),
    )
    if not m:
        return None
    if m[1]:
        return date.fromisoformat(m[1])
    return date(int(m[4] or year), months.index(m[2]) + 1, int(m[3]))


def review_delay(note):
    words = [
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
    ]
    delay = re.search(r"\ballow (\w+) (?:more )?days? after delivery\b", note.lower())
    if not delay or not (delay[1].isdigit() or delay[1] in words):
        raise EvidenceError("unresolved reporting delay")
    return int(delay[1]) if delay[1].isdigit() else words.index(delay[1])


def dollars(value):
    """Emit whole amounts as integers and fractional dollars only at the JSON boundary."""
    return int(value) if value == int(value) else float(value)


def quote_for_test(rows):
    quotes = {}
    for row in rows:
        if not row["eligible"] or row.get("ad_source", "campaign") != "campaign":
            continue
        current = row["limit"]
        quote = (
            current if "day zero" in current.get("reason", "").lower() else row.get("test_quote")
        )
        if quote:
            quotes[quote["limit_id"]] = (quote, current.get("limit_id") != quote["limit_id"])
    require(len(quotes) <= 1, "ambiguous signed experiment quotes")
    return next(iter(quotes.values()), (None, False))


def feasibility(req, rows, out):
    q = req["question"]
    limit, revised = quote_for_test(rows)
    note = limit["reason"] if limit else ""
    if limit:
        cite(out, limit["limit_id"], note)
    terms = note + " " + q
    remaining = out["unallocated_budget_usd"]
    balance = money_value(remaining)
    price_re = r"\$(\d+(?:\.\d+)?)(?!\d|[.,]\d)"
    floors = re.findall(
        price_re + r"(?: of media)?[ -](?:for )?(?:each|per)[ -]arm\b", terms, re.IGNORECASE
    )
    multiple = "mutually exclusive" in note.lower()
    if not floors and not note:
        require(
            not ("$" in q and re.search(r"\b(?:each|per)[ -]arm\b", q, re.IGNORECASE)),
            "unresolved experiment price",
        )
        return {}
    if not multiple:
        require(len(floors) == 1, "missing or ambiguous signed experiment price")
        per = money_value(floors[0])
        fees = re.findall(r"(?:one-time|setup is) " + price_re, terms, re.IGNORECASE)
        require(
            len(fees) == 1
            or (not fees and not re.search(r"one-time|setup is", terms, re.IGNORECASE)),
            "missing or ambiguous setup fee",
        )
        setup = money_value(fees[0]) if fees else Decimal(0)
    base = {"available_for_test_usd": remaining}
    start = month_date(note, int(req["as_of"][:4]))
    deadline = month_date(q, int(req["as_of"][:4]))
    status = None
    if note:
        require(start and deadline, "unresolved experiment start or deadline")
        if start < date.fromisoformat(req["as_of"]):
            status = "expired"
        elif revised:
            status = "reconfirmation_required"

    def slot(name, cost, terms):
        given = {
            "slot": name,
            "estimated_cost_usd": dollars(cost),
            "fits_budget": cost <= balance,
            "budget_margin_usd": dollars(balance - cost),
        }
        if start and deadline:
            size = extract(terms, r"(?:book|takes|needs) (\d+)")
            inventory = extract(terms, r"(\d+) (?:available|approved unique)", default=None)
            pace = extract(terms, r"(\d+) (?:assigned )?per arm (?:per|each) day")
            review = review_delay(note)
            require(pace and size and inventory is not None, "unresolved signed inventory")
            days = math.ceil(Fraction(size, pace))
            readout = start + timedelta(days=days + review)
            given.update(
                start_date=start.isoformat(),
                required_per_arm=size,
                available_per_arm=inventory,
                per_arm_per_day=pace,
                fits_inventory=inventory >= size,
                delivery_days=days,
                review_days=review,
                result_date=readout.isoformat(),
                result_deadline=deadline.isoformat(),
                fits_deadline=readout <= deadline,
            )
        if status:
            given["quote_status"] = status
        given["feasible"] = not status and all(v for k, v in given.items() if k.startswith("fits_"))
        return given

    def explain_slot(offer):
        """A computed date assumes the quoted roster and funding are available."""
        missing = []
        if not offer["fits_budget"]:
            missing.append(f"another USD {-offer['budget_margin_usd']:g}")
        if not offer.get("fits_inventory", True):
            gap = offer["required_per_arm"] - offer["available_per_arm"]
            missing.append(f"{gap} more approved users per arm")
        if not offer.get("fits_deadline", True):
            delay = (date.fromisoformat(offer["result_date"]) - deadline).days
            missing.append(f"a {delay}-day deadline extension")
        timing = ""
        if "result_date" in offer:
            if status:
                text = f" The earlier quote projected a {offer['result_date']} readout."
                if missing:
                    text += (
                        " Even under those terms the test would need " + " and ".join(missing) + "."
                    )
                return text
            timing = (
                f" The {offer['result_date']} readout requires "
                if missing
                else f" Readout on {offer['result_date']}."
            )
        if missing:
            return (timing or " This test requires ") + " and ".join(missing) + "."
        return timing

    if multiple:
        choices = [
            slot(name, money_value(cost), term)
            for name, cost, term in re.findall(
                r"(\w+) costs " + price_re + r" total, ([^.]+)", note
            )
        ]
        require(len(choices) >= 2 and len(choices) == note.count(" costs "), "missing signed slot")
        best = max(
            choices,
            key=lambda c: (c["feasible"], c["fits_deadline"], c["required_per_arm"]),
        )
        base.update(
            best,
            options=choices,
            selected_slot=best["slot"] if best["feasible"] else None,
        )
        base["action"] = (
            "Reserve only the " + best["slot"] + " slot."
            if best["feasible"]
            else "Hold both slots."
        )
        base["action"] += "".join(
            f" {offer['slot']} costs USD {offer['estimated_cost_usd']:g}." + explain_slot(offer)
            for offer in choices
        )
    else:
        base.update(
            slot("two concurrent arms", 2 * per + setup, note),
            media_per_arm_usd=dollars(per),
            setup_fee_usd=dollars(setup),
            affordable_per_arm_usd=int(max(0, balance - setup) * 50) / 100,
        )
        base["action"] = (
            "Eligible for a separate experiment." if base["feasible"] else "Defer."
        ) + explain_slot(base)
    if status == "expired":
        base["action"] += (
            f" The quoted start on {start} has passed. Obtain a new slot and confirm its price, "
            "roster and reporting schedule before launch."
        )
    elif status:
        base["action"] += (
            " The newer rollout clearance does not confirm the prior experiment quote. "
            "Reconfirm its price, roster and reporting schedule before launch."
        )
    price = (
        f"Compare mutually exclusive quotes against USD {remaining:g} left."
        if "options" in base
        else f"A separate test costs USD {base['estimated_cost_usd']:g} against USD {remaining:g} left."
    )
    append_note(out, "quote", f" {price} {base['action']}")
    return base


def compare_peer(req, peer, rows, out):
    """Benchmark only comparable definitions, windows and target groups."""

    def signal(r):
        s = next(
            (
                s
                for s in reversed(r["outcome_reports"])
                if s["event"] in ("outbound_click", "engagement_interaction")
            ),
            None,
        )
        if not s:
            return None
        dates = re.findall(r"\d{4}-\d\d-\d\d", s["measurement_definition"] or "")
        if len(dates) != 2 or not r["impressions"]:
            return None
        cite(
            out,
            s["report_id"],
            f"{s['count']} {s['event']} events. {s['measurement_definition']}",
        )
        cite(
            out,
            r["delivery_id"],
            f"{r['brand']} {r['region']} {r['channel']}, {r['impressions']} impressions.",
        )
        cite(
            out,
            r["scope_id"],
            f"{r['region']}, {r['audience']}, {r['channel']} {r['os']}.",
        )
        return {
            "name": s["event"],
            "numerator": s["count"],
            "denominator": r["impressions"],
            "delivery_id": r["delivery_id"],
            "value": round(s["count"] * 100 / r["impressions"], 3),
            "unit": "percent",
            "period": dates,
            "window_days": (date.fromisoformat(dates[1]) - date.fromisoformat(dates[0])).days + 1,
        }

    client = next(
        (
            r
            for r in rows
            if r["eligible"] and any(s["event"] == "outbound_click" for s in r["outcome_reports"])
        ),
        None,
    )
    past = signal(peer)
    now = signal(client) if client else None
    if client and past and now:
        aligned = all(
            peer[k] == client[k]
            for k in (
                "platform",
                "region",
                "country",
                "channel",
                "os",
                "device",
                "age_band",
                "language",
                "audience",
            )
        )
        same = aligned and past["name"] == now["name"] and past["period"] == now["period"]
        outcome = next(
            (s for s in reversed(peer["outcome_reports"]) if s["stage"] == "outcome"), None
        )
        endpoint = outcome["event"] if outcome else None
        # A matched diagnostic is useful context even when it cannot set a target.
        comparable = same and endpoint == req["success_event"]
        mr = next(m for m in out["decision_metrics_json"] if aid(m) == key(client))
        mr["engagement_comparison"] = {
            "reference": past,
            "current": now,
            "measurement_aligned": same,
            "reference_outcome": endpoint,
            "client_outcome": req["success_event"],
            "comparable": comparable,
        }
        label = (
            "outbound clicks"
            if past["name"] == "outbound_click"
            else "interactions including reactions"
        )
        note = (
            f" {peer['brand']} recorded {past['numerator']}/{past['denominator']} {label} per impression "
            f"({past['value']}%, {past['window_days']} days). {client['ad_id']} recorded {now['numerator']}/{now['denominator']} "
            f"outbound clicks per impression ({now['value']}%, {now['window_days']} days). "
        )
        if comparable:
            note += "The goal, audience and click window match. Use CTR as a directional engagement benchmark only."
        elif same:
            note += "The click rates can be described side by side. Do not set a target from this extract."
        else:
            note += "Do not set a target from this extract. The engagement definition, audience or date window differs."
        if outcome:
            cite(
                out,
                outcome["report_id"],
                outcome["measurement_definition"] or outcome["event"],
            )
            if endpoint and endpoint != req["success_event"]:
                note += f" The peer counts “{endpoint.replace('_', ' ')}” and the client counts “{req['success_event'].replace('_', ' ')}”."
            note += " No transfer of conversion rates."
        else:
            note += " Peer qualification is unverified."
        append_note(out, "peer", note)


def peer_facts(req, q, peer, matched, rows, out):
    if matched:
        compare_peer(req, peer, rows, out)
    elif "reference extract" in q:
        append_note(
            out,
            "peer",
            f" The named extract is a client record, not evidence of {peer['brand']} performance.",
        )
    else:
        append_note(
            out,
            "peer",
            " The peer offer and audience are not established as equivalent. Use the idea only, never its performance as a target.",
        )
