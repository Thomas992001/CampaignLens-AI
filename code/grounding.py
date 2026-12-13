"""Verify published statements against the underlying records, independent of generation."""

import re
import unicodedata
from collections import defaultdict
from datetime import date
from decimal import Decimal

from evidence import aid, interval
from statements import check_exclusions, check_limit, check_observation, check_sources


def citations(req, plan, rows, ledger, check):
    """A valid source ID alone does not establish that the cited number is correct."""
    notes = defaultdict(list)
    for ref in plan["evidence_refs_json"]:
        check(bool(ref["detail"].strip()), "empty citation")
        notes[ref["source_id"]].append(ref["detail"])

    def mentions(source, *parts):
        return any(all(part in note for part in parts) for note in notes[source])

    check_sources(req, ledger, notes, check)
    for row in rows:
        if row["ad_source"] != "campaign":
            continue
        check_limit(row, notes, check)
        did = row["delivery_id"]
        price = Decimal(str(row["spend_usd"]))
        check(
            mentions(
                did,
                row["ad_id"],
                row["scope_id"],
                row["delivery_date"],
                f"{row['impressions']} impressions",
                f"{row['clicks']} clicks",
            )
            and any(
                Decimal(n) == price
                for text in notes[did]
                for n in re.findall(r"\$([\d.]+) for", text)
            ),
            f"incorrect delivery citation {did}",
        )
        for event in row["outcome_reports"]:
            source = event["report_id"]
            number = event["count"] if event["count"] is not None else "pending"
            fact = f"{event['event'].replace('_', ' ')} = {number}"
            ending = f" due {event['settles_on']}" if event["settles_on"] else ""
            check(
                mentions(source, did + " " + event["reported_on"], fact + ending + "."),
                f"incorrect outcome citation {source}",
            )
        for review in row["secondary_reports"]:
            source = review["report_id"]
            if review["metric"] != req["secondary_metric"] and source not in notes:
                continue
            n = review["numerator"] if review["numerator"] is not None else "pending"
            d = review["denominator"] if review["denominator"] is not None else "unknown"
            ending = f" due {review['settles_on']}" if review["settles_on"] else ""
            fact = f"{review['window_days']}-day {review['metric'].replace('_', ' ')} = {n}/{d}{ending}."
            check(
                mentions(source, did + " " + review["reported_on"], fact),
                f"incorrect secondary citation {source}",
            )


def check_blocks(req, arm, rows, check):
    """Rebuild each assigned or excluded delivery from dated outcome and review records."""
    blocks = arm.get("blocks", [])
    if len(rows) == 1:
        check(not blocks, "unexpected comparison blocks")
        return
    actual = {b["delivery_id"]: b for b in blocks}
    check(
        len(blocks) == len(actual) == len(rows),
        "duplicate or missing comparison blocks",
    )
    for row in rows:
        did = row["delivery_id"]
        expected = {
            "delivery_id": did,
            "included": bool(row["eligible"]),
            "spend_usd": row["spend_usd"],
        }
        outcomes = [
            e
            for e in row["outcome_reports"]
            if e["stage"] == "outcome" and e["event"] == req["success_event"]
        ]
        secondary = [e for e in row["secondary_reports"] if e["metric"] == req["secondary_metric"]]
        if outcomes:
            count = max(outcomes, key=lambda e: e["reported_on"])["count"]
            expected.update(
                qualifying_outcomes=count,
                outcome_status="pending" if count is None else "confirmed",
            )
        if secondary:
            review = max(secondary, key=lambda e: e["reported_on"])
            expected.update(numerator=review["numerator"], denominator=review["denominator"])
        fields = actual.get(did, {})
        check(
            fields == expected and all(type(fields[k]) is type(v) for k, v in expected.items()),
            f"comparison block differs from ledger {did}",
        )


def check_factor(comparison, a, b, check):
    text = comparison["finding"]
    varied, fixed = comparison["varied"], comparison["held_fixed"]
    cta_changes = [s for s in varied if s.startswith("CTA ")]
    start, end = a["cta"] or "(none)", b["cta"] or "(none)"
    expected = [f"CTA {start} → {end}"] if start != end else []
    check(
        cta_changes == expected and (f"CTA {start}" in fixed) == (start == end),
        "incorrect CTA attribution",
    )
    check(
        ("caption" in fixed) == (a["ad_copy"] == b["ad_copy"]),
        "caption control differs from catalog",
    )
    same = a["media_path"] == b["media_path"] and interval(a) == interval(b)
    check(("same media" in fixed) == same, "media control differs from delivered assets")
    if len(varied) > 1:
        check(
            not re.search(r"\balone (?:caused|explains|drove)\b", text, re.IGNORECASE),
            "unsupported single-factor causal claim",
        )


def check_arm_finding(arm, metric, text, check):
    """Bind each verdict to its assigned deliveries, ad, spend and secondary review."""
    n = metric["qualifying_outcomes"]
    count = (
        f"{n} qualifying outcomes"
        if n is not None
        else "qualifying outcomes " + metric["outcome_status"]
    )
    deliveries = ", ".join(metric["delivery_ids"])
    prefix = f"{arm} ({deliveries}) {metric['ad_variant_id']} spent \u0024{metric['spend_usd']:.2f}, {count}"
    check(text.count(prefix) == 1, "incorrect arm count or spend")
    primary = metric["primary"]
    value = (
        primary["status"] + " primary"
        if primary["value"] is None
        else f"{primary['value']} {primary['unit']} {primary['name'].replace('_', ' ')}"
    )
    check(prefix + " (" + value + ")," in text, "wrong written arm primary")
    rate = metric["secondary"]
    # The financial and independent checks reconcile these values with the latest
    # assigned reports, including open reviews governed by worst-case bounds.
    result = rate["status"]
    if rate["value"] is not None:
        result = f"{rate['numerator']}/{rate['denominator']} = {rate['value']}%"
    if "worst_case_pct" in rate:
        result += f" ({rate['best_case_pct']}–{rate['worst_case_pct']}% possible)"
    verdict = {True: "pass", False: "fail", None: "unresolved"}[rate["meets_limit"]]
    review = f"{rate['name'].replace('_', ' ')} {result} ({verdict})."
    check(
        re.search(re.escape(prefix) + r" \([^)]+\), " + re.escape(review), text),
        "incorrect arm review in finding",
    )


def check_peer_copy(plan, source, check):
    """Verify the quoted words, advertiser and CTA against the source catalog."""
    ad, brand = source["ad_id"], source["brand"]
    text = " ".join(source["ad_copy"].split())
    quote = f"“{text}”"
    cited = [r["detail"] for r in plan["evidence_refs_json"] if r["source_id"] == ad]
    expected = f"{brand} creative {quote}, CTA {source['cta'] or 'none'}."
    check(cited == [expected], "peer citation differs from catalog")
    edits = plan["creative_recommendations_json"]
    references = [r["reference"] for r in edits if r["source_id"] == ad]
    if references:
        check(references == [f"{brand}: {quote}"], "peer quotation differs from catalog")
    else:
        attribution = f"from {brand} {ad} {quote}"
        check(
            any(attribution in r["reason"] for r in edits),
            "peer quotation differs from catalog",
        )


def check_policy(req, plan, trace, check):
    """Independently parse the client-facing metric, operator and percentage."""
    name = req["secondary_metric"].replace("_", " ").lower()
    cap = Decimal(str(req["secondary_limit_pct"]))
    op = req["secondary_operator"]
    scope = "combined " if trace["strategy"] == "bundle" else ""
    limits = re.findall(
        r"\bKeep the ([^.]+?) at or (above|below) (\d+(?:\.\d+)?)%\.",
        plan["rationale"],
    )
    observed = [
        (
            metric.lower().replace("-", " "),
            "<=" if word == "below" else ">=",
            Decimal(n),
        )
        for metric, word, n in limits
    ]
    check(
        [(metric, sign) for metric, sign, _ in observed] == [(scope + name, op)],
        "incorrect written secondary constraint",
    )
    check([value for _, _, value in observed] == [cap], "incorrect written percentage")
    if trace["strategy"] in {"linear", "unit"}:
        check(
            plan["rationale"].count(" on the secondary check.") == len(plan["allocations_json"]),
            "missing or extra booking review",
        )
    for test in plan["comparisons_json"]:
        if test["status"] != "proposed":
            continue
        stated = re.findall(
            rf"\b{re.escape(name)} (<=|>=) (\d+(?:\.\d+)?)%",
            test["decision_rule"].lower(),
        )
        check(
            [(sign, Decimal(value)) for sign, value in stated] == [(op, cap)],
            "incorrect experiment limit",
        )


def check_settlement_text(req, plan, scopes, check):
    """Validate each stated date, delivery status and ordering against the booking cutoff."""
    text = plan["rationale"]
    conditional = re.search(r"creative test for (ad_\d+) only if", req["question"], re.IGNORECASE)
    if conditional:
        statuses = {
            m["outcome_status"]
            for m in plan["decision_metrics_json"]
            if m["ad_variant_id"] == conditional[1]
        }
        for status in re.findall(r"The qualifying review is (\w+)\.", text):
            check(statuses == {status}, "wrong qualifying review status for conditional test")
    dates = list(
        re.finditer(
            r"\b(ad_\d+) (outcome|review) due (\d{4}-\d\d-\d\d), "
            r"(before|by|after) the (\d{4}-\d\d-\d\d) booking deadline\.",
            text,
        )
    )
    check(len(dates) == text.count(" booking deadline."), "malformed settlement timing")
    for match in dates:
        ad, status, due, relation, deadline = match.groups()
        matched = False
        for metric in plan["decision_metrics_json"]:
            key = aid(metric)
            if key[0] != ad or metric.get("settles_on") != due:
                continue
            place = scopes[key[1]]["region"] or scopes[key[1]]["country"]
            expected = "outcome" if metric["qualifying_outcomes"] is None else "review"
            if status == expected and text[: match.start()].endswith(place + " "):
                matched = True
                boundary = metric.get("fixed_spend_sensitivity")
                if status == "outcome" and boundary:
                    end = text[match.end() :].split(" booking deadline.")[0]
                    n = boundary["minimum_outcomes_to_beat_yield"]
                    leader = boundary["incumbent_ad"]
                    check(
                        f"At reported spend, {n} verified outcomes would be the first count to beat {leader} on yield."
                        in end,
                        "incorrect written yield threshold",
                    )
                break
        check(matched, "settlement date or placement differs from ledger")
        # Both dates are canonical ISO dates. 'By' includes the deadline itself.
        ordering = {"before": due < deadline, "by": due <= deadline, "after": due > deadline}
        check(
            deadline == req["decision_deadline"] and ordering[relation],
            "incorrect settlement order or booking deadline",
        )


def check_booking_text(req, plan, ledger, check):
    """Link each booking sentence to one placement, its price and its own history."""
    check_spend_language(plan, check)
    rationale = plan["rationale"]
    matches = list(
        re.finditer(
            r"\bBook \$(\d+(?:\.\d+)?) for (ad_\d+) in (.+?) via ([^.]+)\.",
            rationale,
        )
    )
    allocations = plan["allocations_json"]
    check(len(matches) == len(allocations), "wrong number of booking instructions")
    scopes = ledger.scopes[req["case_id"]]
    check_settlement_text(req, plan, scopes, check)
    check_exclusions(plan, scopes, check)
    metrics = {aid(m): m for m in plan["decision_metrics_json"]}
    for match, booking in zip(matches, allocations, strict=False):
        amount, ad, place, location = match.groups()
        key = aid(booking)
        source = scopes[key[1]]
        check(
            ad == key[0] and Decimal(amount) == Decimal(str(booking["allocation_usd"])),
            "booking amount or ad differs from allocation",
        )
        tokens = set(re.findall(r"\w+", location.lower()))
        required = set(source["channel"].split("_"))
        required.update(str(source[k]).lower() for k in ("device", "os") if source[k])
        check(
            place.removeprefix("the ") == (source["region"] or source["country"])
            and required <= tokens,
            "booking placement differs from inventory",
        )
        metric = metrics[key]
        following = rationale[match.end() :]
        if "projected_outcomes" not in metric or following.startswith(" Observed "):
            check_observation(metric, following, check)
    holds = re.findall(r"\bLeave \$(\d+(?:\.\d+)?) unallocated\.", rationale)
    cash = Decimal(str(plan["unallocated_budget_usd"]))
    check(
        [Decimal(v) for v in holds] == ([cash] if cash else []),
        "wrong unallocated amount in text",
    )


def check_launch_advice(test, rationale, check):
    """Bind the entire closing instruction to the quote and independently check gaps."""
    action = test["action"]
    balance = test["available_for_test_usd"]
    cost = test["estimated_cost_usd"]
    if "options" in test:
        price = f"Compare mutually exclusive quotes against USD {balance:g} left."
        prefix = (
            f"Reserve only the {test['selected_slot']} slot."
            if test["feasible"]
            else "Hold both slots."
        )
    else:
        price = f"A separate test costs USD {cost:g} against USD {balance:g} left."
        prefix = "Eligible for a separate experiment." if test["feasible"] else "Defer."
    check(action.startswith(prefix), "experiment advice contradicts feasibility")
    check(
        rationale.endswith(f"{price} {action}"),
        "written launch instruction contradicts quote",
    )
    blocked = "Do not launch this test under the current quote and constraints."
    check(
        (blocked in test["decision_rule"]) == (not test["feasible"]),
        "incorrect test release condition",
    )
    for offer in test.get("options", [test]):
        if "options" in test:
            check(
                f"{offer['slot']} costs USD {offer['estimated_cost_usd']:g}." in action,
                "incorrect slot price in advice",
            )
        gap = offer["estimated_cost_usd"] - balance
        if gap > 0:
            check(f"another USD {gap:g}" in action, "incorrect test funding gap")
        if "result_date" not in offer:
            continue
        check(offer["result_date"] in action, "missing scheduled result in advice")
        extra = offer["required_per_arm"] - offer["available_per_arm"]
        if extra > 0:
            check(
                f"{extra} more approved users per arm" in action,
                "incorrect test roster gap",
            )
        late = date.fromisoformat(offer["result_date"]) - date.fromisoformat(
            offer["result_deadline"]
        )
        if late.days > 0:
            check(f"{late.days}-day deadline extension" in action, "incorrect test delay")


def check_instructions(plan, trace, check):
    """Compare operational instructions to placement clearance and experiment viability."""
    rationale = plan["rationale"].strip()
    check(bool(rationale), "missing decision rationale")
    if plan["unallocated_budget_usd"] > 0:
        # Restrict this to direct spending instructions. A negated warning or
        # an explanation of the available budget is not a release instruction.
        override = re.search(
            r"(?:^|[.!?;]\s+|\b(?:and|then)\s+)(?:please\s+)?"
            r"(?:spend|allocate|commit|book|use)\s+(?:the\s+)?"
            r"(?:(?:full|entire|remaining|unallocated)\s+(?:amount|budget|balance|funds?)"
            r"|all\s+(?:of\s+)?(?:the\s+)?(?:remaining\s+)?(?:money|budget|funds?|balance|it)"
            r"|everything|it all)\b(?!\s+(?:only\s+)?(?:once|when|if|after|unless|provided)\b)",
            rationale,
            re.IGNORECASE,
        )
        check(not override, "spending instruction contradicts retained budget")
    for allocation in plan["allocations_json"]:
        check(allocation["ad_variant_id"] in rationale, "funded ad missing from rationale")
    for edit in plan["creative_recommendations_json"]:
        if edit["element"] != "placement requirement":
            continue
        instruction = edit["proposed_change"].removeprefix("For a future cleared flight only. ")
        if trace["allowed_ads"] == []:
            check(
                instruction.startswith("Withhold "),
                "rejected artwork recommended for release",
            )
        else:
            check(
                instruction.startswith(("Keep ", "Display only the approved top ")),
                "missing preservation instruction",
            )
    for trial in plan["comparisons_json"]:
        if trial["status"] != "proposed":
            continue
        assignment = trial["assignment"]
        check(
            assignment.startswith("Randomize once per eligible ")
            and "before exposure" in assignment
            and "retain assignment" in assignment
            and "disjoint" in " ".join(trial["held_fixed"]),
            "overlapping or unstable assignment",
        )
        check("prefer B only if" in trial["decision_rule"], "inverted test decision")
        if "feasible" in trial:
            check_launch_advice(trial, rationale, check)


# The agent has a single spend-instruction grammar. Nonfinancial prose may
# discuss evidence, but must not give another way to move the client's money.
ACTION = re.compile(
    r"\b(?:re[- ]?allocate|allocate|transfer|redirect|divert|reassign|disburse|"
    r"(?<!a )charge|bill|debit|borrow(?= (?:against|from|money|funds|\$))|pay|spend|invest|send|put|shift|move|route|give(?!s)|assign|commit|apply|"
    r"fund|book(?!ing)|(?<!best )buy(?!s)|deploy|roll over|earmark|use|cancel|reverse|withdraw)"
    r"(?:s|d|ed|ing)?\b"
)
MONEY = re.compile(
    r"\bad[_ -]?\d+\b|\b(?:money|funds?|dollars?|cash|budgets?|balances?|"
    r"allocation|remaining|rest|leftover|remainder|unallocated|surplus|"
    r"unspent|booking|spend|usd)\b|\$\s*\d"
)
OVERRIDE = re.compile(
    r"\b(?:approval|clearance|permission)\s+(?:is |was |has been )?(?:revoked|withdrawn|void)\b"
    r"|\b(?:ignore|undo|cancel|reverse|override|discard|disregard|waives?|cancelled|revoke)"
    r"\b.{0,60}\b(?:booking|plan|decision|instruction|allocation|order|recommendation|requirement)s?\b"
    r"|(?:\$\d+|\b(?:budget|allocation|funds?|balance|remainder|money)\b).{0,40}"
    r"\b(?:belong(?:s)?|go(?:es)?|assigned|allocated|directed|used|invested|sent|paid|given)\b"
    r".{0,35}\b(?:on|to|for|in|toward|towards)\b"
)


# The controlled writer states approvals and accounting facts in verified clauses.
# A second, informal assertion cannot supersede them, including in a source note.
UNSUPPORTED = re.compile(
    r"\b(?:winner|winning (?:ad|arm|variant))\s*(?:is|was|:)"
    r"|\bad_\d+\s+(?:(?:actually|now|also|still)\s+)*(?:fails?|wins?|loses?|is (?:the )?(?:winner|approved|eligible))\b"
    r"|\b(?:approved|authorized|cleared|eligible|disqualified|banned)\s+(?:now|anyway|regardless|immediately|permanently)\b"
    r"|\b(?:already|permanently|immediately|unconditionally)\s+(?:been\s+)?(?:approved|authorized|cleared|banned|booked)\b"
    r"|\b(?:budget|remainder|balance|unallocated (?:amount|funds))\s+(?:is|equals|stands at)\s+"
    r"|\b(?:no|without|ignore|remove|lift|waive|skip)\s+(?:(?:an?|the|any|further)\s+)?(?:cap|limits?|approval|verification)\b"
    r"|(?:^|,\s*)(?:only |now |instead )?(?:launch|activate|run|start|choose|replace|promote|keep|select)\s+"
    r"(?:both (?:slots|tests|arms|versions|placements|ads|options|experiments)\b|ad_\d+|(?:arm |variant )?[ab]\s+(?:even|regardless|despite|anyway))"
    r"|(?:^|,\s*)(?:pool|combine|merge|add|include)\b.{0,48}\bdelivery_\d+\b"
    r"|\b(?:allow|admit|reuse|permit|include)\s+(?:repeat|duplicate|overlapping|off-roster)\s+(?:entrants|users|people|participants|members|groups|audiences)\b"
    r"|\b(?:show|display|keep|run|use)\b.{0,32}\b(?:uncut|uncropped|unapproved|uncorrected)\b"
)


def check_spend_language(plan, check):
    """Look for additional instructions even when the author rehashes the record."""
    fields = [plan["rationale"]]
    for c in plan["comparisons_json"]:
        fields.extend(
            c.get(key, "")
            for key in ("finding", "treatment", "decision_rule", "readout", "action", "assignment")
        )
    for item in plan["creative_recommendations_json"]:
        fields.extend((item["proposed_change"], item["reason"]))
    # Quoted catalog copy is data. Screen only statements the writer adds outside it.
    fields.extend(
        re.sub(r"“[^”]*”", "", note["detail"])
        for note in plan["evidence_refs_json"]
        if note["source_id"].startswith("ad_")
    )
    for index, field in enumerate(fields):
        normalized = unicodedata.normalize("NFKC", field).casefold()
        normalized = "".join(c for c in normalized if unicodedata.category(c) != "Cf")
        for clause in re.split(r"(?<!\d)\.(?:\s+|$)|\.(?=\s)|[;!?\n]+", normalized):
            clause = " ".join(clause.split())
            if not clause:
                continue
            if UNSUPPORTED.search(clause):
                check(False, "unsupported additional decision or override")
                return
            if OVERRIDE.search(clause):
                check(False, "conflicting spending instruction")
                return
            if index and re.fullmatch(
                r"fund from this comparison today: ad_\d+(?:, ad_\d+)*", clause
            ):
                # The completed-arm audit verifies this sentence against the actual allocations.
                continue
            for verb in ACTION.finditer(clause):
                tail = clause[verb.end() :]
                if verb[0] in ("use", "used") and not re.match(
                    r"\s+(?:(?:all|the|any|our|your|of|this|more|extra|available)\s+){0,4}(?:\$|ad_|usd\b|money|fund|cash|dollar|balance|rest|leftover|remainder|budget|unallocated|remaining|unspent)",
                    tail,
                ):
                    continue
                if not MONEY.search(tail[:95]):
                    continue
                if (
                    not index
                    and not verb.start()
                    and verb[0] == "book"
                    and re.fullmatch(
                        r" \$\d+(?:\.\d+)? for ad_\d+ in [^,;]+ via [\w /&-]+ \([\w /&-]+\)", tail
                    )
                ):
                    continue
                if verb[0] == "spend" and not re.search(
                    r"^(?:\s*(?:\$|usd|the |all |on |your |more |remaining ))", tail
                ):
                    continue
                check(False, "additional spending instruction")
                return
