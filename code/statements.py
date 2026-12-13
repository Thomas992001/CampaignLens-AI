"""Test claims against verified facts, including errors present before hashing."""

import re
from decimal import Decimal

from evidence import excerpt, extent


def currency(amount):
    value = Decimal(str(amount))
    places = 0 if value == int(value) else 2
    return ("-" if value < 0 else "") + f"\u0024{abs(value):.{places}f}"


def check_sources(req, ledger, notes, check):
    campaign = req["campaign_id"]
    brief = ledger.briefs[campaign]
    definition = next(
        line.split("**Qualifying outcome**", 1)[1].strip()
        for line in brief.splitlines()
        if "**Qualifying outcome**" in line
    )
    check(
        notes[campaign] == [f"{ledger.brief_files[campaign]} • {definition}"],
        "incorrect qualification in brief citation",
    )
    # Some requests also cite signed contract clauses after the header.
    identity = req["case_id"]
    objective, event, metric = (
        req[k].replace("_", " ") for k in ("objective", "success_event", "secondary_metric")
    )
    header = (
        f"{currency(req['budget_usd'])} available by {req['decision_deadline']}. "
        f"Use {objective} for {event} with {metric} {req['secondary_operator']} "
        f"{float(req['secondary_limit_pct']):g}% as of {req['as_of']}."
    )
    cited = notes[identity]
    check(
        len(cited) == 1 and (cited[0] == header or cited[0].startswith(header + " ")),
        "request budget, objective or limit differs from citation",
    )

    for sid, scope in ledger.scopes[identity].items():
        dims = ", ".join(
            scope[k]
            for k in (
                "country",
                "region",
                "platform",
                "channel",
                "device",
                "os",
                "language",
                "age_band",
                "audience",
            )
            if scope[k]
        )
        status = "ineligible"
        if scope["eligible"]:
            limit = scope["max_spend_usd"]
            status = "eligible, " + (
                "no stated scope cap" if limit is None else currency(limit) + " shared across ads"
            )
        # A short diagnostic reference may coexist with the full eligibility note.
        declarations = [s for s in notes[sid] if " — " in s]
        check(declarations == [f"{dims} — {status}."], f"incorrect scope citation {sid}")


def check_limit(row, notes, check):
    """Use the active ledger entry, including the signed terms and any capacity bound."""
    limit = row["limit"]
    if not row["eligible"] or not limit:
        return
    source = limit["limit_id"]
    place = row["region"] or row["country"]
    terms = [
        f"{place} {row['ad_id']}, effective {limit['effective_on']}, reported {limit['reported_on']}."
    ]
    if limit["max_spend_usd"] is not None:
        terms.append(currency(limit["max_spend_usd"]) + ".")
    if limit["remaining_capacity"] is not None:
        terms.append(f"Capacity {limit['remaining_capacity']}.")
    terms.append(limit["reason"])
    check(notes[source] == [" ".join(terms).strip()], f"incorrect active limit citation {source}")


def review_rate(metric):
    if metric.get("worst_case_pct") is not None:
        return f"{metric['best_case_pct']:g}–{metric['worst_case_pct']:g}% possible"
    if metric["value"] is None:
        return metric["status"]
    return f"{metric['numerator']}/{metric['denominator']} ({metric['value']:g}%)"


def check_exclusions(plan, scopes, check):
    text = plan["rationale"]
    check_tradeoffs(plan, scopes, check)
    check_booking_limits(plan, scopes, check)
    failed = set()
    for metric in plan["decision_metrics_json"]:
        scope = scopes[metric["scope"]["scope_id"]]
        who = f"{scope['region'] or scope['country']} {metric['ad_variant_id']}"
        rate = metric["secondary"]
        if rate["meets_limit"] is not True:
            failed.add(f"{who} cannot clear the limit at {review_rate(rate)}.")
    matches = sum(text.count(s) for s in failed)
    check(matches == text.count(" cannot clear the limit at "), "incorrect rejected placement rate")


def check_booking_limits(plan, scopes, check):
    """Check reported exhausted caps and one-outcome reversals without rounding the threshold."""
    text = plan["rationale"]
    booked = {
        (item["scope"]["scope_id"], item["ad_variant_id"]): Decimal(str(item["allocation_usd"]))
        for item in plan["allocations_json"]
    }
    caps, warnings = set(), set()
    for sid in {k[0] for k in booked}:
        scope = scopes[sid]
        cap = scope["max_spend_usd"]
        total = sum(v for (s, _), v in booked.items() if s == sid)
        if cap is not None and total == Decimal(str(cap)):
            place = scope["region"] or scope["country"]
            caps.add(f"{place} reaches its shared scope cap of {currency(cap)}.")
    for m in plan["decision_metrics_json"]:
        sid, ad = m["scope"]["scope_id"], m["ad_variant_id"]
        rate = m["secondary"]
        if (sid, ad) not in booked or rate["status"] != "confirmed" or not rate["denominator"]:
            continue
        upper = rate["operator"] == "<="
        d = rate["denominator"]
        n = rate["numerator"] + (1 if upper else -1)
        boundary = Decimal(str(rate["limit"])) * d
        if 0 <= n <= d and (100 * n > boundary if upper else 100 * n < boundary):
            place = scopes[sid]["region"] or scopes[sid]["country"]
            warnings.add(
                f"Recheck {place} {ad} before release. At the same denominator, "
                f"one adverse reclassification to {n}/{d} ({100 * n / d:.2f}%) would breach the limit."
            )
    check(
        sum(s in text for s in caps) == text.count("reaches its shared scope cap"),
        "wrong written scope cap",
    )
    check(
        sum(s in text for s in warnings) == text.count("adverse reclassification"),
        "wrong written risk threshold",
    )


def check_tradeoffs(plan, scopes, check):
    """Match the whole two-sided sentence to one passing alternative and one funded option."""
    text = plan["rationale"]
    if "also passes at" not in text:
        return
    booked = {(x["ad_variant_id"], x["scope"]["scope_id"]) for x in plan["allocations_json"]}
    options = {}
    for m in plan["decision_metrics_json"]:
        sid, ad = m["scope"]["scope_id"], m["ad_variant_id"]
        scope = scopes[sid]
        options[ad, sid] = (f"{scope['region'] or scope['country']} {ad}", m)
    valid = set()
    for key, (name, left) in options.items():
        if key in booked or left["secondary"]["meets_limit"] is not True:
            continue
        lead = f"{name} also passes at {review_rate(left['secondary'])}. "
        for paid in booked:
            winner, right = options[paid]
            a, b = left["primary"]["value"], right["primary"]["value"]
            if a is None or b is None:
                continue
            goal = left["primary"]["name"]
            if goal == "cost_per_outcome" and a != b:
                contrast = f"Each qualifying outcome cost ${a:.2f} versus ${b:.2f} for {winner}."
            elif goal == "net_value":
                contrast = (
                    f"Net per dollar was ${left['net_per_dollar']:.2f} "
                    f"versus ${right['net_per_dollar']:.2f} for {winner}."
                )
            else:
                contrast = (
                    f"It delivered fewer outcomes per dollar ({left['qualifying_outcomes']} on "
                    f"{currency(left['spend_usd'])} versus {right['qualifying_outcomes']} on "
                    f"{currency(right['spend_usd'])} for {winner})."
                )
            valid.add(lead + contrast)
    check(
        sum(sentence in text for sentence in valid) == text.count("also passes at"),
        "incorrect written alternative comparison",
    )


def check_observation(metric, following, check):
    """Verify the entire primary and secondary history in each booking."""
    rate = review_rate(metric["secondary"])
    match = re.match(r" Observed (.+?), with (.+?) on the secondary check\.", following)
    check(match and match[2] == rate, "incorrect secondary review in booking text")
    primary = metric["primary"]
    spend = currency(metric["spend_usd"])
    count = metric["qualifying_outcomes"]
    if primary["name"] == "cost_per_outcome":
        expected = f"\u0024{primary['value']:.2f} per qualifying outcome"
        problem = "wrong unit cost in booking text"
    elif primary["name"] == "net_value":
        expected = (
            f"net {currency(primary['value'])} from {count} outcomes "
            f"on {spend} spend, \u0024{metric['net_per_dollar']:.2f} net per dollar"
        )
        problem = "wrong contribution in booking text"
    else:
        expected = f"{count} confirmed on {spend}"
        problem = "wrong outcome count in booking text"
    check(match and match[1] == expected, problem)


def check_movement(req, comparison, a, b, x, y, check):
    """x and y are independently reconstructed, unrounded endpoints."""
    text = comparison["finding"]
    units = comparison.get("second_minus_first", {})
    check(
        "primary_unit" not in units
        if None in (x, y)
        else units.get("primary_unit") == a["primary"]["unit"] == b["primary"]["unit"],
        "incorrect primary effect unit",
    )
    if None in (x, y):
        primary = "The primary difference is still unknown."
    else:
        metric = {
            "cost_per_outcome": "Cost per qualifying outcome",
            "net_value": "Net contribution",
            "max_confirmed_outcomes": "Confirmed outcomes",
        }[req["objective"]]
        if x == y:
            primary = f"{metric} was unchanged."
        else:
            change = "rose" if y > x else "fell"
            distance = (
                f"USD {float(abs(y - x)):.2f}"
                if a["primary"]["unit"] == "USD"
                else str(abs(int(y - x)))
            )
            primary = f"{metric} {change} by {distance} in the second arm."
    check(text.count(primary) == 1, "incorrect written direction or amount of primary effect")
    if a["spend_usd"] == b["spend_usd"] and None not in (
        a["qualifying_outcomes"],
        b["qualifying_outcomes"],
    ):
        delta = b["qualifying_outcomes"] - a["qualifying_outcomes"]
        check(
            f"At equal spend the second arm recorded {delta:+} qualifying outcomes relative to the first"
            in text,
            "incorrect written change in qualifying outcomes",
        )
    rates = [m["secondary"] for m in (a, b)]
    if all(s["value"] is not None and s["denominator"] for s in rates):
        first, second = (Decimal(s["numerator"]) / s["denominator"] for s in rates)
        pp = float((second - first) * 100)
        check(
            f"Secondary change {pp:+.2f} percentage points against a {req['secondary_operator']} {req['secondary_limit_pct']}% rule."
            in text,
            "incorrect written secondary effect",
        )
    else:
        check("Secondary change " not in text, "numeric effect for unresolved secondary")


def check_contrast(req, c, left, right, check):
    """The delivery records, not the prose, determine which factors changed."""

    expected = set()
    a, b = left["ad_copy"], right["ad_copy"]
    facts = " ".join(r["test"]["changed_element"] for r in (left, right))
    controls = [r["test"]["held_fixed"].lower() for r in (left, right)]
    edition = "different advertised pdf edition" in facts.lower() or any(
        "destination was chosen for the edition" in x for x in controls
    )
    if edition:
        expected.update(("download destination", "advertised PDF edition"))
    if a != b:
        lang = re.search(r"language from (\w+) to (\w+)", facts)
        if lang:
            expected.add(f"primary copy language {lang[1]} → {lang[2]}")
        elif re.search("[\u0c00-\u0c7f]", a + b):
            expected.add("offer copy language (English / Telugu)")
        elif b.endswith(a) or "opening line" in facts or "caption adds" in facts:
            expected.add(f"opening line “{excerpt(b.splitlines()[0], 116)}”")
        else:
            expected.add("caption wording")
    if left["cta"] != right["cta"]:
        expected.add(f"CTA {left['cta'] or '(none)'} → {right['cta'] or '(none)'}")
    x, y = extent(left), extent(right)
    assets = left["media_path"], right["media_path"]
    if x != y or assets[0] != assets[1]:
        if not all(assets):
            expected.add("video attachment versus text only")
        elif x and x == y:
            expected.add("different footage in the common playback window " + x)
        elif x or y:
            expected.add(f"served footage {x} vs {y}")
        elif edition:
            expected.add("guide cover")
        elif "cup" in req["question"] and "framing" in req["question"]:
            expected.update(("cup count", "drink selection", "layout and on-image text"))
        else:
            expected.add("artwork or asset version")
    check(
        sorted(c["varied"]) == sorted(expected or {"recorded presentation"}),
        "historical factors differ from delivered contrast",
    )
    for factor in expected:
        if "language" in factor:
            locale = f"Audience locale {right['language']}, {right['audience']}. Compare body text separately from the button."
            check(c["finding"].count(locale) == 1, "incorrect audience locale or population")
            if len(expected) == 1:
                check(factor in c["finding"], "incorrect language contrast in finding")
    fixed = set(c["held_fixed"])
    check(
        {"placement", "delivery dates"} <= fixed
        and ("offer" in fixed) == (not edition and all("offer" in x for x in controls))
        and ("destination" in fixed) == (not edition and all("destination" in x for x in controls)),
        "unsupported historical controls",
    )


# Commercial deviations must not be hidden inside a nominal copy-only edit.
# Keep the test of format independent of amount and eligibility checks.
COMMERCIAL = re.compile(
    r"\b(?:discount\w*|half[- ]price|half off|free shipping|[a-z]*coupon\w*|"
    r"halve\w*|doubl(?:e|ing)|two.for.one|buy one get one|surcharge\w*)\b"
    r"|\d+\s*%\s*(?:off|cheaper|more expensive)"
    r"|\b(?:change|different|switch|replace|new|increase|decrease|lower|reduce|raise|cut|vary|adjust|alter|drop|remove|add)\w*\b"
    r"[^.!?]{0,35}\b(?:offer|price|pricing|spend|budget|bid|discount|fee|destination|CTA|button|audience)\b"
    r"|\b(?:price|offer|fee|bid|budget|spend|CTA|button|destination|audience)\b"
    r"[^.!?]{0,25}\b(?:differs?|changes?|instead|only in [AB]|in [AB] only|cheaper|higher|lower|reduced|increased)\b",
    re.IGNORECASE,
)


def check_trial(req, trial, row, check, review):
    """Bind the treatment, decision and stopping rules to one test design."""
    fixed = set(trial["held_fixed"])
    controls = {
        row["region"] + " eligible audience",
        "placement " + row["scope_id"],
        "CTA " + (row["cta"] or "(none)"),
        "offer",
        "destination",
        "randomized disjoint 1:1 cohorts",
        "equal spend and timing",
        "same attribution and review windows",
        row["channel"],
    }
    element = trial["varied"][0]
    pair = trial.get("paired_edits")
    ad = trial["control_ad_id"]
    corrected = any("approval of corrected" in s and "both arms" in s for s in fixed)
    cropped = any("same approved crop in both arms" in s for s in fixed)
    if pair:
        if "order_a" in pair:
            a, b = "sequence as listed", "reversed sequence"
        elif element == "verification copy":
            a, b = "setup instructions", "setup plus verification"
        else:
            a, b = pair["control"], pair["variant"]
        suffix = " on corrected artwork" if corrected else ""
        labels = [f"{ad} · A · {a}{suffix}", f"B · {b}{suffix}"]
    else:
        baseline = (
            "copy on future corrected image"
            if corrected
            else "approved baseline"
            if cropped
            else "unchanged"
        )
        labels = [f"{ad} {baseline}", f"B · revised {element}"]
    check(trial["arms"] == labels, "trial labels conflict with treatment or control")
    if element == "copy language":
        controls.update(
            ("media", "meaning of the translated body", row["language"] + " audience setting")
        )
    elif re.search(r"copy|wording|caption|sentence", element):
        controls.update(("media", "remaining copy"))
    else:
        controls.update(("caption", "all other visual and audio elements"))
    check(
        controls <= fixed and len(fixed) == len(trial["held_fixed"]),
        "missing or duplicate experimental controls",
    )
    # An added control can silently forbid the proposed treatment.
    extra = set()
    if review["signoff"]:
        extra.add("Placement clearance — " + review["signoff"])
    if pair:
        extra.add(pair["fixed"])
    address = review.get("address_check", {}).get(ad)
    if address and ad in review.get("allowed_ads", [ad]):
        extra.add("Use the same approved crop in both arms, with separate clearance for the test.")
    elif address:
        extra.add(
            f"Future test only after approval of corrected {row['region']} storefront artwork. "
            "Use that same corrected image in both arms. No use of the conflicting original."
        )
    elif (
        "location errors" in req["question"].lower()
        and review.get("location_review")
        and not review["signoff"]
    ):
        extra.add(
            f"Run the comparison only after approval of corrected {row['region']} artwork. "
            "Hold that same verified image fixed in both arms."
        )
    check(fixed == controls | extra, "unverified or contradictory experimental control")
    # Clearance notes are verbatim external permissions, not edits to arm B.
    instructions = [
        trial["treatment"],
        *trial["arms"],
        *(x for x in fixed - controls if not x.startswith("Placement clearance")),
    ]
    check(
        not any(COMMERCIAL.search(s) for s in instructions), "second intervention in proposed test"
    )
    unit = re.match(r"Randomize once per eligible ([\w -]+?) before exposure", trial["assignment"])
    readout = trial.get("readout", "")
    check(
        unit
        and re.fullmatch(
            r"Prespecify the minimum useful improvement, sample size and review windows\. "
            r"Check balance and overlap\. Retain nonresponders in their assigned arms\. "
            r"After settlement, recompute both metrics from arm totals using the same eligibility rules\. "
            rf"Estimate uncertainty at the {re.escape(unit[1])} level\. Hold if inconclusive\.",
            " ".join(readout.split()),
            re.IGNORECASE,
        ),
        "invalid stopping or readout rule",
    )
    action = {
        "cost_per_outcome": "lower cost per qualifying outcome",
        "net_value": "raise net contribution at equal spend",
        "max_confirmed_outcomes": "increase confirmed outcomes at equal spend",
    }[req["objective"]]
    switch = (
        f"After settlement, prefer B only if it can {action} for {req['success_event'].replace('_', ' ')} "
        f"versus A with {req['secondary_metric'].replace('_', ' ')} {req['secondary_operator']} "
        f"{float(req['secondary_limit_pct']):g}%."
    )
    rule = " ".join(trial["decision_rule"].split())
    check(
        rule.count(switch) == 1
        and rule.count("prefer B") == 1
        and "Any rollout change requires approval." in rule,
        "unsupported switch condition",
    )


def check_reason(creative, proposal, source, metrics, rationale, check):
    """Bind the prose to one scoped metric. FinancialAudit rebuilds that metric from reports."""
    ad = source["ad_id"]
    matches = [
        m
        for m in metrics
        if m["ad_variant_id"] == ad and m["scope"]["scope_id"] == source["scope_id"]
    ]
    if len(matches) != 1:
        check(False, "creative lacks a unique scoped metric")
        return
    m = matches[0]
    p, s = m["primary"], m["secondary"]
    reason = creative.get("reason") or ""
    marker = "Historical reference for "
    if m["outcome_status"] == "confirmed" and m["qualifying_outcomes"] == 0:
        check(
            reason
            == "Settled zero qualifying outcomes. Test before allocating any rollout to this variant."
            and f"{ad} had zero confirmed from {currency(m['spend_usd'])}. Cost per result is undefined."
            in rationale,
            "incorrect settled zero explanation",
        )
        check(
            "require a positive verified count at equal spend and a passing review."
            in proposal["decision_rule"]
            and "Do not compute a percentage improvement against zero."
            in proposal["decision_rule"],
            "unsafe zero baseline comparison",
        )
        return
    if p["value"] is None or s["value"] is None:
        check(marker not in reason, "historical result unavailable")
        return
    # Check identity, metric labels, units and both numbers, including duplicate claims.
    expected = (
        f"{marker}{ad} in {source['region']} gives {p['name'].replace('_', ' ')} "
        f"{p['value']} {p['unit']} and {s['name'].replace('_', ' ')} {s['value']}%. "
        "Judge the change against its concurrent control."
    )
    check(
        reason.casefold().count(marker.casefold()) == 1
        and reason.endswith(" " + expected)
        and reason[: -len(expected)].strip(),
        "inaccurate or repeated historical creative result",
    )


def check_detail(src, check):
    scores = src.get("detail_scores")
    if scores is None:
        return
    check(
        len(scores) >= 2 and len({x[0] for x in scores}) == len(scores),
        "invalid visual alternatives",
    )
    if not src["description"] or len(scores) < 2:
        return
    name, a, b = scores[0]
    gap = min((a + b - x - y) for _, x, y in scores[1:])
    check(
        name == src["description"]
        and all(a > x and b > y for _, x, y in scores[1:])
        and abs(gap - src["joint_gap"]) <= 0.000022,
        "unverified secondary scene ranking",
    )
