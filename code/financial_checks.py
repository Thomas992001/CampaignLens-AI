"""Independent quantitative checks on a submitted plan and a fresh evidence ledger.

This module has no dependency on the planner. It uses Decimal dollars and a
one-dollar exchange test for divisible buying, and enumerates fixed alternatives.
The creative eligibility list is the only external judgment used by the numeric
optimizer. The media evaluator must separately verify that judgment.
"""

import re
from collections import defaultdict
from decimal import ROUND_FLOOR, Decimal, InvalidOperation
from fractions import Fraction
from math import floor

from contracts import term


def number(x):
    if x is None or isinstance(x, bool):
        raise ValueError("missing number or boolean in numeric field")
    d = Decimal(str(x))
    if not d.is_finite():
        raise ValueError("non-finite number")
    return d


def public_key(item):
    return item["ad_variant_id"], item["scope"]["scope_id"]


def latest_by_delivery(group, table, when, valid):
    result = []
    for d in group:
        candidates: list[dict] = [
            row
            for row in d[table]
            if row["reported_on"] <= when and row["delivery_id"] == d["delivery_id"] and valid(row)
        ]
        result.append(max(candidates, key=lambda x: x["reported_on"], default=None))
    return result


def summed(rows, field):
    if not all(x and x[field] is not None for x in rows):
        return None
    return sum(x[field] for x in rows)


def audit(req: dict, plan: dict, trace: dict, rows: list[dict]) -> list[str]:
    """Return hard failures as plain descriptions, with any soft notices marked WARN."""
    problems = []
    try:
        FinancialAudit(req, plan, trace, rows, problems).run()
    except (
        KeyError,
        TypeError,
        AttributeError,
        ValueError,
        InvalidOperation,
        ZeroDivisionError,
        IndexError,
        StopIteration,
    ) as exc:
        problems.append(f"Malformed financial input ({type(exc).__name__}, {str(exc)[:100]})")
    return problems


class FinancialAudit:
    """Reconstruct one request from its source rows using decimal arithmetic."""

    def __init__(self, request, plan, trace, rows, problems):
        self.request = request
        self.plan = plan
        self.trace = trace
        self.rows = rows
        self.problems = problems
        self.question, self.cutoff = self.request["question"], self.request["as_of"]
        self.goal = self.request["objective"]
        self.operator, self.threshold = (
            self.request["secondary_operator"],
            number(self.request["secondary_limit_pct"]),
        )
        self.budget = number(self.request["budget_usd"])
        self.allowed = self.trace.get("allowed_ads")
        self.quoted = (
            "at most one complete block" in self.question.casefold()
            or "reservation price" in self.question.casefold()
        )
        self.fixed_mix = "booking options and projected counts are fixed" in self.question
        self.unit_contract = "signed contribution per qualifying unit" in self.question
        min_n = re.search(r"(\d+) confirmed outcomes before funding", self.question)
        self.minimum = int(min_n[1]) if min_n else 1
        self.credit = number(self.request["incentive_cost_usd"] or 0)
        self.yields, self.caps, self.scope_caps, self.counts = {}, {}, {}, {}

    def run(self):
        if (
            self.cutoff != self.trace.get("cutoff")
            or self.cutoff > self.request["decision_deadline"]
        ):
            self.problems.append("Cutoff does not match trace or exceeds booking deadline")
        if self.trace.get("minimum_count") != self.minimum:
            self.problems.append("Qualification minimum misread")
        self.inventory()
        self.reconcile_budget()
        for pair, deliveries in self.groups.items():
            self.check_pair(pair, deliveries)
        self.check_selection()

    def check(self, field, actual, expected, rounded=False):
        if expected is None or type(expected) is bool:
            ok = actual is expected
        elif isinstance(expected, str):
            ok = actual == expected
        else:
            ok = type(actual) in (int, float) and abs(number(actual) - number(expected)) <= (
                Decimal("0.005") if rounded else 0
            )
        if not ok:
            self.problems.append(f"{field} expected {expected}, found {actual}")

    def inventory(self):
        # Independent source inventory. No peer, historical-only market or other
        # request's delivery can enter the set of candidate rollout keys.
        self.groups = defaultdict(list)
        for d in self.rows:
            if d["delivery_date"] > self.cutoff:
                self.problems.append(f"Post-cutoff delivery {d['delivery_id']}")
                continue
            if (
                d["case_id"] == self.request["case_id"]
                and d["campaign_id"] == self.request["campaign_id"]
                and d["eligible"] == 1
                and d["ad_source"] == "campaign"
            ):
                self.groups[d["ad_id"], d["scope_id"]].append(d)
        self.cited = {x["source_id"] for x in self.plan["evidence_refs_json"]}
        self.metrics = {public_key(m): m for m in self.plan["decision_metrics_json"]}
        if len(self.metrics) != len(self.plan["decision_metrics_json"]) or set(self.groups) != set(
            self.metrics
        ):
            self.problems.append("Metrics must cover eligible ad/scope pairs exactly once")
        self.captured = {(x["ad"], x["scope"]): x for x in self.trace["candidates"]}

    def reconcile_budget(self):
        self.paid, self.local = {}, defaultdict(Decimal)
        for item in self.plan["allocations_json"]:
            k = public_key(item)
            amount = number(item["allocation_usd"])
            if (
                k in self.paid
                or k not in self.groups
                or amount <= 0
                or amount * 100 != int(amount * 100)
                or type(item["allocation_usd"]) not in (int, float)
            ):
                self.problems.append(f"Invalid, repeated or ineligible booking {k}")
            self.paid[k] = amount
            self.local[k[1]] += amount
        self.remaining = number(self.plan["unallocated_budget_usd"])
        if (
            sum(self.paid.values()) + self.remaining != self.budget
            or self.remaining < 0
            or type(self.plan["unallocated_budget_usd"]) not in (int, float)
        ):
            self.problems.append(
                "Allocated spend and balance do not reconcile to available dollars"
            )

        self.jointly_capped, self.shared = set(), None
        cap_text = " ".join(self.question.lower().split())
        if "shared cap covers" in cap_text:
            scope = cap_text.split("shared cap covers", 1)[1].split("together", 1)[0]
            self.jointly_capped = set(re.findall(r"ad_\d+", scope))
            changes = re.findall(
                r"shared cap published and effective on (\S+) \w+ \$(\d+(?:\.\d+)?)",
                cap_text,
            )
            published = {day: number(v) for day, v in changes if day <= self.cutoff}
            self.shared = published[max(published)] if published else None
            spent = sum(v for (a, _), v in self.paid.items() if a in self.jointly_capped)
            if spent > (self.shared or 0):
                self.problems.append("Combined ad cap exceeded")
            self.check("Active shared cap", self.trace.get("shared_cap_usd"), self.shared)

    def handoff_applies(self, reports):
        """Identify the audited delivery from its own assigned copy language."""
        if len(reports) != 1 or "worst-case" not in self.question:
            return False
        target = term(r"for the (\w+) delivery\.", self.question)[1]
        matching = []
        for group in self.groups.values():
            tests = latest_by_delivery(group, "ab_tests", self.cutoff, lambda _: True)
            for test in tests:
                if not test:
                    continue
                text = test["changed_element"]
                languages = re.search(r"language from (\w+) to (\w+)", text, re.IGNORECASE)
                arm = re.search(r"\bArm ([AB]) ", test["assignment_method"])
                if arm and languages and languages[1 if arm[1] == "A" else 2] == target:
                    matching.append(test["delivery_id"])
        return matching == [reports[0]["delivery_id"]]

    def guardrail(self, k, reports, obj, name, sign, bound):
        """Use the request operator, full denominator and worst case where required."""
        n, d = summed(reports, "numerator"), summed(reports, "denominator")
        periods = {x["window_days"] for x in reports if x}
        state = (
            "unavailable"
            if not all(reports) or d == 0 or len(periods) != 1
            else "pending"
            if n is None
            else "confirmed"
        )
        rate = number(n) * 100 / d if state == "confirmed" and d else None
        passed = None if rate is None else (rate <= bound if sign == "<=" else rate >= bound)
        if state == "pending" and self.handoff_applies(reports):
            total = int(term(r"fixed (\d+)-checkout cohort", self.question)[1])
            judged = int(term(r"(\d+) have been adjudicated", self.question)[1])
            fails = int(term(r"(\d+) misroutes among", self.question)[1])
            if total != d or not 0 <= fails <= judged <= total:
                self.problems.append("Audit cohort size conflicts with latest pending report")
            upper = number(fails + total - judged) * 100 / total
            lower = number(fails) * 100 / total
            passed = upper <= bound
            for field, expected in [
                ("best_case_pct", lower),
                ("worst_case_pct", upper),
                ("adjudicated", judged),
                ("confirmed_misroutes", fails),
                ("unresolved", total - judged),
                ("max_additional_misroutes", max(0, floor(total * bound / 100) - fails)),
                ("decision_basis", "worst_case"),
            ]:
                self.check(f"{k} {field}", obj.get(field), expected)
        elif "decision_basis" in obj or "worst_case_pct" in obj:
            self.problems.append(f"{k} no delivery-specific handoff for worst-case authorization")
        expected = {
            "name": name,
            "unit": "percent",
            "operator": sign,
            "limit": bound,
            "numerator": n,
            "denominator": d,
            "value": rate,
            "status": state,
            "window_days": next(iter(periods)) if len(periods) == 1 else None,
            "meets_limit": passed,
        }
        for key, value in expected.items():
            if key not in obj:
                self.problems.append(f"{k} missing {name}.{key}")
            else:
                self.check(f"{k} {name}.{key}", obj[key], value, key == "value")
        return passed is True

    def check_pair(self, k, ds):
        """Validate delivery membership, caps, price and supported marginal value."""
        ad, sid = k
        obj, log = self.metrics.get(k, {}), self.captured.get(k, {})
        dids = {x["delivery_id"] for x in ds}
        if (
            set(log.get("deliveries", [])) != dids
            or set(obj.get("delivery_ids", [])) != dids
            or not dids.issubset(self.cited)
            or sid not in self.cited
        ):
            self.problems.append(f"{k} missing or contaminated delivery evidence")
        spent = sum(number(x["spend_usd"]) for x in ds)
        self.check(f"{k} actual spend", obj.get("spend_usd"), spent)
        self.check(f"{k} traced allocation", log.get("allocation_usd"), self.paid.get(k, 0))
        limit = max(
            (
                v
                for v in ds[0]["ad_limits"]
                if v["ad_id"] == ad
                and v["scope_id"] == sid
                and max(v["reported_on"], v["effective_on"]) <= self.cutoff
            ),
            key=lambda v: (v["effective_on"], v["reported_on"]),
            default={},
        )
        if limit.get("limit_id") != log.get("limit_id") or (
            limit and limit["limit_id"] not in self.cited
        ):
            self.problems.append(f"{k} wrong current approval")
        self.scope_caps[sid] = (
            self.budget if ds[0]["max_spend_usd"] is None else number(ds[0]["max_spend_usd"])
        )
        if self.local[sid] > self.scope_caps[sid]:
            self.problems.append(f"{sid} combined scope spend exceeded")
        count, state, passed = self.settled_metrics(k, ds, obj, log)
        cap = limit.get("max_spend_usd")
        cap = number(cap) if cap is not None else None
        capacity = limit.get("remaining_capacity")
        if capacity is not None and count:
            feasible = (spent * capacity / count).quantize(Decimal("0.01"), rounding=ROUND_FLOOR)
            cap = min(cap, feasible) if cap is not None else feasible
        self.check(f"{k} traced ad cap", log.get("cap_usd"), cap)
        self.caps[k] = min(self.budget, cap) if cap is not None else self.budget
        if self.paid.get(k, 0) > self.caps[k]:
            self.problems.append(f"{k} ad or fulfillment capacity exceeded")

        signed_market = self.fixed_mix and f"on {ad} in {ds[0]['region']} for " in self.question
        ok = (
            (
                signed_market
                or (passed and count is not None and count >= self.minimum and spent > 0)
            )
            and (self.allowed is None or ad in self.allowed)
            and self.caps[k] > 0
            and self.scope_caps[sid] > 0
        )
        qty, basis = count, spent
        reason = limit.get("reason", "")
        offer = re.match(
            r"Signed (?!.*provisional).*?\$(\d+(?:\.\d+)?) (?:total|booking)\b",
            reason,
            re.IGNORECASE,
        )
        if self.quoted and offer and cap is not None and qty is not None and spent > 0:
            price = number(offer[1])
            if cap != price or (k in self.paid and price != self.paid[k]):
                self.problems.append(f"{k} signed price differs from quote or allocation")
            qty = int(price * qty // spent)
            state, basis = "projected", price
            ok = ok and price <= min(self.scope_caps[sid], self.budget) and qty > 0
            self.check(f"{k} projected count", obj.get("projected_outcomes"), qty)
            self.check(f"{k} quoted spend", obj.get("booking_cost_usd"), price)
        elif self.quoted:
            ok = False
            if "projected_outcomes" in obj or "booking_cost_usd" in obj:
                self.problems.append(f"{k} projection without an authorized fixed price")
        value, ok = self.check_value(k, obj, limit, qty, basis, state, ok)
        if ok:
            if self.fixed_mix:
                # Membership only. _verify_mix rebuilds all booking values.
                self.yields[k] = None
            elif self.quoted:
                self.yields[k] = Fraction(value)
            else:
                gain = value if self.goal == "net_value" else count
                self.yields[k] = Fraction(gain) / Fraction(spent)
        elif k in self.paid:
            self.problems.append(f"{k} spent on unsupported, premature or failing evidence")

    def settled_metrics(self, k, ds, obj, log):
        def qualifies(x):
            definition = (x["measurement_definition"] or "").casefold()
            if "seven-day reconciliation" in self.question and "signed seven-day" not in definition:
                return False
            return x["event"] == self.request["success_event"] and x["stage"] == "outcome"

        events = latest_by_delivery(ds, "outcome_reports", self.cutoff, qualifies)
        reviews = latest_by_delivery(
            ds,
            "secondary_reports",
            self.cutoff,
            lambda x: x["metric"] == self.request["secondary_metric"],
        )
        extra = []
        passed = self.guardrail(
            k,
            reviews,
            obj["secondary"],
            self.request["secondary_metric"],
            self.operator,
            self.threshold,
        )
        if "zero live-mode" in self.question:
            extra = latest_by_delivery(
                ds,
                "secondary_reports",
                self.cutoff,
                lambda x: x["metric"] == "live_mode_misrouting_rate",
            )
            zero = self.guardrail(
                k,
                extra,
                obj["additional_guardrail"],
                "live_mode_misrouting_rate",
                "<=",
                0,
            )
            passed = passed and zero
        for label, items in (("reviews", reviews + extra), ("outcomes", events)):
            expected = {x["report_id"] for x in items if x}
            if set(log.get(label, [])) != expected or not expected.issubset(self.cited):
                self.problems.append(f"{k} {label} unsupported by latest admissible records")
        dates = [x["settles_on"] for x in events + reviews if x and x["settles_on"]]
        self.check(f"{k} pending date", obj.get("settles_on"), max(dates, default=None))

        count = summed(events, "count")
        self.counts[k] = count
        state = "unavailable" if None in events else "pending" if count is None else "confirmed"
        if "qualifying_outcomes" not in obj:
            self.problems.append(f"{k} missing outcome field")
        self.check(f"{k} qualifying outcomes", obj.get("qualifying_outcomes"), count)
        self.check(f"{k} outcome status", obj.get("outcome_status"), state)
        return count, state, passed

    def check_value(self, k, obj, limit, qty, basis, state, ok):
        ad = k[0]
        value = None
        if self.goal == "net_value":
            unit = self.request["outcome_value_usd"]
            if self.unit_contract:
                day = term(r"published and effective on (\d{4}-\d\d-\d\d)", self.question)[1]
                if day > self.cutoff:
                    self.problems.append("Terms not in force")
                unit = term(
                    r"\$(\d+(?:\.\d+)?)(?: per qualifying unit)? for " + re.escape(ad) + r"\b",
                    self.question,
                )[1]
            if self.quoted:
                unit = term(r"\$([\d.]+) per qualifying order", limit["reason"])[1]
            contribution = number(unit)
            self.check(f"{k} signed contribution", obj.get("outcome_value_usd"), contribution)
            self.check(f"{k} incentive", obj.get("incentive_cost_usd"), self.credit)
            if qty is not None:
                value = contribution * qty - self.credit * qty - basis
                ok = ok and value > 0
                if basis:
                    self.check(
                        f"{k} net per dollar",
                        obj.get("net_per_dollar"),
                        value / basis,
                        True,
                    )
                if self.quoted:
                    self.check(f"{k} projection", obj.get("projected_net_value_usd"), value)
        elif self.goal == "max_confirmed_outcomes":
            value = qty
        elif self.goal == "cost_per_outcome":
            if qty:
                value = basis / qty
            elif qty == 0:
                state = "unavailable"
        else:
            self.problems.append(f"Unknown goal {self.goal}")

        for field, expected in [
            ("name", self.goal),
            ("status", state),
            ("value", value),
            ("unit", "count" if self.goal == "max_confirmed_outcomes" else "USD"),
        ]:
            if field not in obj["primary"]:
                self.problems.append(f"{k} missing primary {field}")
            else:
                self.check(
                    f"{k} primary {field}",
                    obj["primary"][field],
                    expected,
                    field == "value",
                )
        return value, ok

    def check_selection(self):
        trigger = re.search(r"test for (ad_\d+) only if", self.question)
        if trigger:
            settled_zero = any(a == trigger[1] and qty == 0 for (a, _), qty in self.counts.items())
            self.check(
                "Creative test authorization",
                self.trace.get("test_trigger"),
                settled_zero,
            )

        if self.fixed_mix:
            _verify_mix(
                self.question,
                self.budget,
                self.threshold,
                self.groups,
                self.metrics,
                self.paid,
                self.caps,
                self.scope_caps,
                self.yields,
                self.problems,
                self.check,
            )
        elif self.quoted or self.unit_contract:
            if len(self.paid) > 1:
                self.problems.append("Multiple mutually exclusive reservations")
            if self.unit_contract and self.paid and sum(self.paid.values()) != self.budget:
                self.problems.append("Contribution block must use the signed full amount")
            if max((self.yields.get(k, 0) for k in self.paid), default=0) != max(
                self.yields.values(), default=0
            ):
                self.problems.append("Did not select best qualifying fixed booking")
        else:
            # A positive-return ad with headroom should either be funded or lose
            # to equally productive dollars. In these requests each shared group
            # spans entire scopes. For nested caps the one-dollar exchange test
            # is an exact certificate, including agreement on ties.
            joint_total = sum(v for (a, _), v in self.paid.items() if a in self.jointly_capped)
            for k, gain in self.yields.items():
                if self.paid.get(k, 0) >= self.caps[k]:
                    continue
                scope_full = self.local[k[1]] >= self.scope_caps[k[1]]
                group_full = k[0] in self.jointly_capped and joint_total >= (self.shared or 0)
                if not scope_full and not group_full and self.remaining > 0:
                    self.problems.append(f"{k} eligible room left unused")
                for src in self.paid:
                    if scope_full and src[1] != k[1]:
                        continue
                    if group_full and src[0] not in self.jointly_capped:
                        continue
                    if src in self.yields and self.yields[src] < gain:
                        self.problems.append(f"{src} can yield more by moving spend to {k}")


def _verify_mix(q, budget, limit, groups, metrics, paid, caps, scopes, yields, problems, check):
    """Read each complete signed booking independently, then compare all legal buys."""
    by_region = {(a, ds[0]["region"]): (a, sid) for (a, sid), ds in groups.items()}
    place_limit = None
    if "uninstall cap in every funded market" in q.casefold():
        prefix = q.casefold().split("uninstall cap in every funded market")[0].rstrip()
        place_limit = number(prefix.split()[-1].removesuffix("%"))
    report = q.split("Buy each option", 1)[0]
    singles, deal = {}, {}
    for text in report.split(". "):
        if "bundle" in text and "spend" in text:
            for dollars, region, ad, orders in re.findall(
                r"\$(\d+) on (\w+) (ad_\d+) for (\d+)", text
            ):
                deal[by_region[ad, region]] = [int(dollars), int(orders)]
        elif "spend $" in text:
            a = term(r"(ad_\d+) in (.+?) for", text)
            amount, orders, installs, losses = map(
                int, re.findall(r"\b\d+\b", text.split("spend ", 1)[1])
            )
            singles[by_region[a[1], a[2]]] = [amount, orders, installs, losses]
        elif "projects" in text:
            for (ad, sid), fields in deal.items():
                region = groups[ad, sid][0]["region"]
                n, d = term(r"(\d+)[^0-9]+from (\d+) " + re.escape(region), text).groups()
                fields.extend((int(d), int(n)))
    if len(singles) != 2 or set(singles) != set(deal):
        problems.append("Incomplete signed booking table")
        return
    valid = []
    for choice in [deal, singles, *({k: [*v]} for k, v in singles.items())]:
        cost, orders, installs, losses = map(sum, zip(*choice.values(), strict=True))
        if cost > budget or 100 * losses > limit * installs:
            continue
        if any(
            k not in yields
            or val[0] > min(caps[k], scopes[k[1]])
            or (place_limit is not None and 100 * val[3] > place_limit * val[2])
            for k, val in choice.items()
        ):
            continue
        valid.append((orders, choice))
    if not valid:
        if paid:
            problems.append("No qualifying signed option")
        return
    target = max(n for n, _ in valid)
    picked = next(
        (
            choice
            for n, choice in valid
            if n == target and {k: v[0] for k, v in choice.items()} == paid
        ),
        None,
    )
    if not picked:
        problems.append("Signed mix is infeasible, overlapping, partial or suboptimal")
        return
    for k, (cost, n, d, lost) in picked.items():
        obj = metrics[k]
        f = obj["forecast"]
        check("forecast status", f["status"], "projected")
        check("forecast market limit", f["market_limit_pct"], place_limit)
        check("forecast dollars", f["allocation_usd"], cost)
        for label, field, val in [
            ("projected_outcomes", "projected_outcomes", n),
            ("projected_installs", "installs", d),
            ("projected_uninstalls", "uninstalls", lost),
        ]:
            check(f"{k} {label}", obj[label], val)
            check(f"{k} {field}", f[field], val)
        check(
            f"{k} projected rate",
            obj["projected_rate_pct"],
            100 * number(lost) / d,
            True,
        )
        totals = list(map(sum, zip(*picked.values(), strict=True)))
        for field, val in zip(
            (
                "spend_usd",
                "projected_outcomes",
                "projected_installs",
                "projected_uninstalls",
            ),
            totals,
            strict=True,
        ):
            check(f"Combined {field}", f["combined"][field], val)
        check(
            "Combined projected rate",
            f["combined"]["projected_rate_pct"],
            100 * number(totals[3]) / totals[2],
            True,
        )
