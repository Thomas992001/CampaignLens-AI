"""Source-to-allocation audit independent of the production ranker.

The only exogenous classification is the approved creative list. Rebuild
numeric eligibility from fresh ledger rows and the contract, ignoring the
planner's blockers, prices, winning set and scores. Cross-check trace claims
after reconstruction. The check neither invokes generation nor edits plans.
"""

import re
from collections import defaultdict
from datetime import date, timedelta
from fractions import Fraction
from itertools import combinations
from math import ceil, floor

from contracts import term


def _num(x):
    if isinstance(x, bool):
        raise TypeError("boolean instead of numeric value")
    return Fraction(str(x))


def _key(item):
    return item["scope"]["scope_id"], item["ad_variant_id"]


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def _intersection(lines):
    """Intersect independent active equalities exactly. Skip singular bases."""
    a = [[Fraction(x) for x in left] + [Fraction(right)] for left, right in lines]
    for i in range(len(a)):
        pivot = next((j for j in range(i, len(a)) if a[j][i]), None)
        if pivot is None:
            return None
        a[i], a[pivot] = a[pivot], a[i]
        v = a[i][i]
        a[i] = [x / v for x in a[i]]
        for j, row in enumerate(a):
            if j != i and row[i]:
                a[j] = [x - row[i] * y for x, y in zip(row, a[i], strict=True)]
    return tuple(row[-1] for row in a)


def _vertices(keys, constraints):
    """All vertices of a bounded polytope, including the all-zero decision.

    Each vertex has at least n linearly independent tight inequalities. Budget,
    ad, scope and group rows have 0/1 coefficients. All official bounds are
    integral cents and these nested constraints give integral-cent vertices.
    """
    if any(len(coefficients) != len(keys) for coefficients in constraints):
        raise ValueError("constraint dimension does not match the decision variables")
    unique = set()
    for basis in combinations(constraints.items(), len(keys)):
        x = _intersection(basis)
        if x is None or x in unique:
            continue
        if all(_dot(coefficients, x) <= bound for coefficients, bound in constraints.items()):
            if any((v * 100).denominator != 1 for v in x):
                raise ValueError("fractional-cent LP vertex requires integer optimization")
            unique.add(x)
            yield {k: amount for k, amount in zip(keys, x, strict=True) if amount}


def _latest(records, when, **filters):
    return max(
        (
            x
            for x in records
            if x["reported_on"] <= when
            and x.get("effective_on", "") <= when
            and all(x[k] == v for k, v in filters.items())
        ),
        key=lambda rec: (rec.get("effective_on", ""), rec["reported_on"]),
        default=None,
    )


def _total(records, field):
    if not records or any(x is None or x[field] is None for x in records):
        return None
    return sum(x[field] for x in records)


def _signed_blocks(text, locations):
    """Read indivisible order/install forecasts keyed to the actual markets.

    Each returned option contains one or more rows of (USD, sales, installs,
    losses). Simultaneously selecting overlapping market options is forbidden.
    """
    standalone = []
    package = {}
    for clause in text.split(". "):
        if ": spend $" not in clause:
            continue
        items = clause.split(": spend ")[1].split(" and $")
        for item in items:
            ad = term(r"ad_\d+", item)[0]
            key = next(k for k, region in locations.items() if k[1] == ad and region in item)
            region = locations[key]
            price = _num(term(r"^\$?(\d+)", item)[1])
            units = int(term(r"for (\d+)", item)[1])
            if len(items) == 1:
                installs, losses = term(r"from (\d+) installs with (\d+)", item).groups()
                standalone.append({key: (price, units, int(installs), int(losses))})
            else:
                losses, installs = term(
                    r"(\d+) (?:uninstalls? )?from (\d+) " + re.escape(region) + r" installs",
                    text,
                ).groups()
                package[key] = price, units, int(installs), int(losses)
    if not package or len(standalone) != len(package):
        raise ValueError("could not reconstruct mutually exclusive offers")
    return standalone + [package]


def _frontier(offers, threshold, local_bound):
    """Every nonoverlapping subset of signed options satisfying projected limits."""
    for n in range(len(offers) + 1):
        for components in combinations(offers, n):
            lines = {k: val for c in components for k, val in c.items()}
            if sum(map(len, components)) != len({k[0] for k in lines}):
                continue
            if local_bound is not None and any(
                100 * x[3] > local_bound * x[2] for x in lines.values()
            ):
                continue
            if sum(x[3] * 100 - threshold * x[2] for x in lines.values()) > 0:
                continue
            yield lines


class Review:
    def __init__(self, req, plan, trace, rows):
        self.req, self.plan = req, plan
        self.trace = trace.get("planner", trace)
        self.rows = rows
        self.q = req["question"]
        self.cut = req["as_of"]
        self.goal = req["objective"]
        self.total = _num(req["budget_usd"])
        self.guard = _num(req["secondary_limit_pct"])
        self.problems = []
        self.summary = {}
        self.catalog = {}
        self.quotes = {}
        self.metrics = {}
        self.memo = {}
        self.options = {}
        self.raw_counts = {}
        self.cited = set()
        self.costs = {}
        self.limits = {}
        self.bound = {}
        self.method = "exact LP vertices"
        self.strategy = "linear"
        self.group = set()
        self.share = None
        self.external = self.trace.get("allowed_ads")
        self.unit_terms = {}
        self.extra_live = "zero live-mode" in self.q.lower()
        self.minimum = 1

    def require(self, condition, message):
        if not condition:
            self.problems.append(message)

    def fields(self, tag, obj, wanted, rounded=()):
        for key, expected in wanted.items():
            actual = obj.get(key)
            if expected is None or type(expected) is bool:
                good = actual is expected
            elif type(expected) in (Fraction, int, float):
                tol = Fraction(1, 200) if key in rounded else 0
                good = type(actual) in (int, float) and abs(_num(actual) - expected) <= tol
            elif isinstance(expected, set):
                good = (
                    isinstance(actual, list)
                    and len(actual) == len(expected)
                    and set(actual) == expected
                )
            else:
                good = expected == actual
            if key not in obj or not good:
                self.problems.append(f"{tag} {key} disagrees with source calculation")

    def parse(self):
        q = self.q
        if "standalone buys" in q and "cannot be prorated" in q:
            self.strategy, self.method = "bundle", "signed set packing"
        elif "quoted budget" in q.casefold() and "round the projected count down" in q.casefold():
            self.strategy, self.method = "block", "whole-block enumeration"
        elif "before incentives" in q and "subtract the reservation price" in q:
            self.strategy, self.method = "reservation", "net reservation enumeration"
        elif "signed contribution terms published" in q:
            self.strategy, self.method = "unit", "signed unit enumeration"
            details = q.split("signed contribution terms published")[1].split(". ")[0]
            self.require(
                term(r"\d{4}-\d\d-\d\d", details)[0] <= self.cut,
                "Future unit terms",
            )
            for terms in details.split(" and "):
                if "$" in terms:
                    self.unit_terms[term(r"ad_\d+", terms)[0]] = _num(term(r"\$([\d.]+)", terms)[1])
            self.require(len(self.unit_terms) >= 2, "Incomplete per-product terms")
        qualifier = re.search(r"(\d+) confirmed outcomes", q)
        if qualifier:
            self.minimum = int(qualifier[1])
        lines = [
            x for x in re.split(r"(?<=\.)\s+", q.casefold()) if re.search(r"\bshared\s+cap\b", x)
        ]
        if lines:
            self.group = set(re.findall(r"ad_\d+", " ".join(lines)))
            offers = {}
            for line in lines:
                activation = re.search(r"\d{4}-\d\d-\d\d", line)
                if activation and activation[0] <= self.cut:
                    offers[activation[0]] = _num(term(r"\$(\d+(?:\.\d+)?)", line)[1])
            self.share = offers[max(offers)] if offers else None
        self.fields(
            "trace",
            self.trace,
            {
                "cutoff": self.cut,
                "brief": self.req["campaign_id"],
                "minimum_count": self.minimum,
                "shared_cap_usd": self.share,
                "strategy": self.strategy,
            },
        )
        self.require(self.cut <= self.req["decision_deadline"], "Invalid decision timeline")
        if "case_id" in self.trace:
            self.require(self.trace["case_id"] == self.req["case_id"], "Wrong trace request")
        if "media_review" in self.trace:
            self.require(
                self.external == self.trace["media_review"].get("allowed_ads"),
                "External authorization differs from reviewer",
            )
        self.require(
            self.plan.get("case_id", self.req["case_id"]) == self.req["case_id"],
            "Wrong plan identifier",
        )

    def inventory(self):
        r = self.req
        self.metrics = {_key(m): m for m in self.plan["decision_metrics_json"]}
        self.memo = {(t["scope"], t["ad"]): t for t in self.trace["candidates"]}
        self.cited = {
            e["source_id"] for e in self.plan["evidence_refs_json"] if e["detail"].strip()
        }
        allowed_evidence = {r["campaign_id"], r["case_id"]}
        retrieved = set()
        groups = defaultdict(list)
        scope_ids = set()
        for d in self.rows:
            if d["delivery_date"] > self.cut or d["campaign_id"] != r["campaign_id"]:
                self.problems.append("Out-of-scope delivery in reviewer ledger")
                continue
            did = d["delivery_id"]
            retrieved.add(did)
            allowed_evidence.add(did)
            for table, label in (
                ("ad_limits", "limit_id"),
                ("outcome_reports", "report_id"),
                ("secondary_reports", "report_id"),
                ("ab_tests", "comparison_id"),
                ("video_segment_metrics", "segment_report_id"),
            ):
                for x in d[table]:
                    if (
                        x["reported_on"] > self.cut
                        or x.get("effective_on", "") > self.cut
                        or x.get("delivery_id", did) != did
                        or x.get("scope_id", d["scope_id"]) != d["scope_id"]
                        or x.get("ad_id", d["ad_id"]) != d["ad_id"]
                    ):
                        self.problems.append(f"{x[label]} is premature or outside its delivery")
                        continue
                    allowed_evidence.add(x[label])
            if d["ad_source"] != "campaign":
                continue
            if d["case_id"] != r["case_id"]:
                self.problems.append("Foreign client row in ledger")
                continue
            k = d["scope_id"], d["ad_id"]
            groups[k].append(d)
            scope_ids.add(k[0])
            self.catalog[k] = d["region"] or d["country"]
        self.require(
            len(self.memo) == len(self.trace["candidates"]) and set(groups) == set(self.memo),
            "Candidate trace coverage or uniqueness",
        )
        expected = {k for k, ds in groups.items() if ds[0]["eligible"]}
        self.require(
            expected == set(self.metrics)
            and len(expected) == len(self.plan["decision_metrics_json"]),
            "Decision metrics do not cover eligible placements exactly once",
        )
        self.require(
            scope_ids <= set(self.trace["scopes"]) and scope_ids <= self.cited,
            "Untraced or uncited delivery scope",
        )
        self.require(
            {r["campaign_id"], r["case_id"]} <= self.cited,
            "Missing brief or contract evidence",
        )
        # Empty reserve scopes and creative-only catalog entries are verified by
        # the separate media/scope reviewer. Every numeric citation must resolve.
        extra = {x for x in self.cited - allowed_evidence if not x.startswith(("scope_", "ad_"))}
        self.require(not extra, f"Unrecognized or late numeric citations {sorted(extra)}")
        if "retrieved" in self.trace:
            self.require(
                retrieved == set(self.trace["retrieved"]),
                "Retrieval trace omits delivery",
            )
        if "sources" in self.trace:
            self.require(self.cited == set(self.trace["sources"]), "Source manifest disagreement")
        for k, group in groups.items():
            self.rebuild(k, group)
        if "only if the current cohort" in self.q:
            target = term(r"test for (ad_\d+)", self.q)[1]
            trigger = any(n == 0 for (_, a), n in self.raw_counts.items() if a == target)
            self.fields("conditional test", self.trace, {"test_trigger": trigger})
            if "comparisons_json" in self.plan:
                self.require(
                    trigger
                    == any(x["status"] == "proposed" for x in self.plan["comparisons_json"]),
                    "Proposed test trigger contradicts the outcome snapshot",
                )
        if "reference extract" in self.q and "comparisons_json" in self.plan:
            self.check_benchmark()

    def check_benchmark(self):
        """Reconstruct the two diagnostic rates independently of placement ranking."""
        target = term(r"delivery_\d+", self.q)[0]
        metrics = [x for x in self.metrics.values() if "engagement_comparison" in x]
        self.require(len(metrics) == 1, "Missing or repeated engagement benchmark")
        if len(metrics) != 1:
            return
        comparison = metrics[0]["engagement_comparison"]
        self.require(
            comparison["reference"]["delivery_id"] == target,
            "Benchmark uses a delivery other than the requested extract",
        )
        self.require(
            comparison["current"]["delivery_id"] in metrics[0]["delivery_ids"],
            "Client benchmark is detached from its placement",
        )
        descriptors = []
        peer, reference_goal = False, None
        complete = True
        for side in ("reference", "current"):
            shown = comparison[side]
            row = next(x for x in self.rows if x["delivery_id"] == shown["delivery_id"])
            events = {
                e["event"]: e
                for e in sorted(row["outcome_reports"], key=lambda x: x["reported_on"])
                if e["reported_on"] <= self.cut
            }
            if side == "reference" and row["ad_source"] == "peer":
                peer = True
                settled = [e for e in events.values() if e["stage"] == "outcome"]
                if settled:
                    latest = max(settled, key=lambda e: e["reported_on"])
                    reference_goal = latest["event"]
                    self.require(latest["report_id"] in self.cited, "Uncited peer endpoint")
            names = set(events) & {
                "outbound_click",
                "engagement_interaction",
                "landing_engaged_session",
            }
            self.require(len(names) == 1, "Ambiguous benchmark numerator")
            name = next(iter(names))
            numerator = events[name]
            session = name == "landing_engaged_session"
            denominator = events["landing_page_session"]["count"] if session else row["impressions"]
            definition = numerator["measurement_definition"]
            period = re.findall(r"\d{4}-\d\d-\d\d", definition)
            days = 1 + (date.fromisoformat(period[1]) - date.fromisoformat(period[0])).days
            partial = "partial" in definition.lower()
            self.require(
                numerator["report_id"] in self.cited and row["delivery_id"] in self.cited,
                f"Uncited diagnostic {side}",
            )
            if session:
                self.require(
                    events["landing_page_session"]["report_id"] in self.cited,
                    "Missing engagement denominator evidence",
                )
            self.fields(
                f"Engagement {side}",
                shown,
                {
                    "unit": "percent",
                    "period": period,
                    "window_days": days,
                    "numerator": numerator["count"],
                    "denominator": denominator,
                    "value": Fraction(numerator["count"] * 100, denominator),
                },
                ("value",),
            )
            if partial or "status" in shown:
                self.fields(
                    f"Engagement {side}",
                    shown,
                    {"status": "partial_window" if partial else "confirmed"},
                )
            aliases = {
                "outbound_click": "outbound_click_through_rate",
                "landing_engaged_session": "engaged_session_rate",
            }
            self.require(
                shown["name"] in {name, aliases.get(name, name)},
                "Engagement definition does not match its evidence",
            )
            complete &= not partial and "pooled" not in definition.lower()
            dimensions = (
                "country",
                "region",
                "channel",
                "platform",
                "language",
                "device",
                "os",
                "age_band",
                "audience",
            )
            descriptors.append((name, days, *(row[k] for k in dimensions)))
        aligned = complete and len(set(descriptors)) == 1
        expected: dict[str, object] = {"comparable": aligned}
        if peer:
            aligned = (
                aligned and comparison["reference"]["period"] == comparison["current"]["period"]
            )
            use = aligned and reference_goal == self.req["success_event"]
            expected.update(
                measurement_aligned=aligned,
                reference_outcome=reference_goal,
                client_outcome=self.req["success_event"],
                comparable=use,
            )
            text = self.plan["rationale"]
            self.require(
                ("Do not set a target from this extract." in text) == (not use),
                "Peer target advice conflicts with evidence",
            )
            if reference_goal and reference_goal != self.req["success_event"]:
                self.require(
                    all(
                        event.replace("_", " ") in text
                        for event in (reference_goal, self.req["success_event"])
                    ),
                    "Missing goal distinction",
                )
        self.fields("Benchmark", comparison, expected)
        self.summary["engagement_aligned"] = comparison["comparable"]

    def audit_target(self, reports):
        """Recover the unique named copy arm from dated trial assignments."""
        named = re.search(r"audit for the (\w+) delivery", self.q, re.IGNORECASE)
        if not named or len(reports) != 1:
            return False
        eligible = []
        for row in self.rows:
            if not row["eligible"] or row["ad_source"] != "campaign":
                continue
            test = _latest(row["ab_tests"], self.cut, delivery_id=row["delivery_id"])
            if test:
                change = test["changed_element"]
                langs = re.search(r"copy language from (\w+) to (\w+)", change, re.IGNORECASE)
                arm = re.search(r"\bArm (A|B)\b", test["assignment_method"])
                if langs and arm and langs[1 if arm[1] == "A" else 2].lower() == named[1].lower():
                    eligible.append(row["delivery_id"])
        return eligible == [reports[0]["delivery_id"]]

    def review_counts(self, k, reports, field, name, op, limit):
        n, d = _total(reports, "numerator"), _total(reports, "denominator")
        windows = {x["window_days"] for x in reports if x}
        rate, passes = None, None
        extra = {}
        if not all(reports) or d == 0 or len(windows) != 1:
            state = "unavailable"
        elif n is None:
            state = "pending"
            if (
                "unresolved checkout" in self.q
                and "worst-case" in self.q
                and self.audit_target(reports)
            ):
                settled = int(term(r"(\d+) have been adjudicated", self.q)[1])
                prior = int(term(r"records (\d+) misroutes", self.q)[1])
                self.require(
                    int(term(r"(\d+)-checkout cohort", self.q)[1]) == d
                    and 0 <= prior <= settled <= d,
                    "Audit denominator does not match the signed cohort",
                )
                # Enumerate all possible completions of the fixed partial review.
                rates = [Fraction(100 * (prior + x), d) for x in range(d - settled + 1)]
                passes = all(x <= limit for x in rates)
                extra.update(
                    best_case_pct=min(rates),
                    worst_case_pct=max(rates),
                    max_additional_misroutes=max(0, floor(d * limit / 100) - prior),
                    confirmed_misroutes=prior,
                    adjudicated=settled,
                    unresolved=d - settled,
                    decision_basis="worst_case",
                )
        else:
            state = "confirmed"
            rate = Fraction(100 * n, d)
            passes = rate >= limit if op == ">=" else rate <= limit
        expected = dict(
            name=name,
            unit="percent",
            value=rate,
            numerator=n,
            denominator=d,
            window_days=next(iter(windows)) if len(windows) == 1 else None,
            status=state,
            operator=op,
            limit=limit,
            meets_limit=passes,
            **extra,
        )
        if field == "secondary":
            self.fields(f"Trace {k}", self.memo[k]["secondary"], expected, ("value",))
            if not extra:
                audited = [self.memo[k]["secondary"]]
                if k in self.metrics:
                    audited.append(self.metrics[k][field])
                self.require(
                    all("decision_basis" not in x and "worst_case_pct" not in x for x in audited),
                    f"{k} unsupported audit bounds",
                )
        if k in self.metrics:
            self.fields(f"Metric {k}", self.metrics[k][field], expected, ("value",))
        return passes is True

    def matching_reports(self, k, ds, active):
        """Filter incompatible event definitions and keep funnel counts separate."""
        outcomes, reviews, live = [], [], []
        funnel = defaultdict(int)
        for row in ds:
            did = row["delivery_id"]
            events = row["outcome_reports"]
            if active and "seven-day reconciliation" in self.q:
                events = [
                    z
                    for z in events
                    if "signed seven-day" in (z["measurement_definition"] or "").lower()
                ]
            outcomes.append(
                _latest(
                    events,
                    self.cut,
                    delivery_id=did,
                    stage="outcome",
                    event=self.req["success_event"],
                )
            )
            reviews.append(
                _latest(
                    row["secondary_reports"],
                    self.cut,
                    delivery_id=did,
                    metric=self.req["secondary_metric"],
                )
            )
            if self.extra_live:
                live.append(
                    _latest(
                        row["secondary_reports"],
                        self.cut,
                        delivery_id=did,
                        metric="live_mode_misrouting_rate",
                    )
                )
            for label in {z["event"] for z in row["outcome_reports"] if z["stage"] == "funnel"}:
                data = _latest(row["outcome_reports"], self.cut, delivery_id=did, event=label)
                if data and data["count"] is not None:
                    funnel[label] += data["count"]
                    self.require(data["report_id"] in self.cited, f"{k} uncited funnel counts")
        return outcomes, reviews, live, funnel

    def check_primary(self, k, item, count, cost, state, terms):
        a = k[1]
        value = None
        if self.goal == "net_value":
            if self.strategy == "reservation":
                gross = _num(term(r"\$([\d.]+) per qualifying order", terms)[1])
            elif self.strategy == "unit":
                gross = self.unit_terms[a]
            else:
                gross = _num(self.req["outcome_value_usd"])
            credit = _num(self.req["incentive_cost_usd"] or 0)
            self.fields(str(k), item, {"outcome_value_usd": gross, "incentive_cost_usd": credit})
            if count is not None:
                value = count * gross - (count * credit + cost)
                if cost:
                    self.fields(
                        str(k),
                        item,
                        {"net_per_dollar": value / cost},
                        ("net_per_dollar",),
                    )
                if state == "projected":
                    self.fields(str(k), item, {"projected_net_value_usd": value})
        elif self.goal == "max_confirmed_outcomes":
            value = count
        elif count:
            value = cost / count
        elif count == 0:
            state = "unavailable"
        self.fields(
            f"Primary {k}",
            item["primary"],
            {
                "name": self.goal,
                "unit": "count" if self.goal == "max_confirmed_outcomes" else "USD",
                "value": value,
                "status": state,
            },
            ("value",),
        )
        return value

    def rebuild(self, k, ds):
        s, a = k
        d = ds[0]
        active = d["eligible"] == 1
        cost = sum(_num(e["spend_usd"]) for e in ds)
        effective = _latest(d["ad_limits"], self.cut, scope_id=s, ad_id=a)
        terms = effective["reason"] if effective else ""
        if active and effective:
            # Look through dated records ourselves. A more recent clearance
            # for rollout need not authorize a previously priced experiment.
            quote = _latest(
                (row for row in d["ad_limits"] if "day zero" in row["reason"].lower()),
                self.cut,
                scope_id=s,
                ad_id=a,
            )
            if quote:
                self.quotes[quote["limit_id"]] = (quote["reason"], quote != effective)
        outcomes, reviews, live, funnel = self.matching_reports(k, ds, active)
        count = _total(outcomes, "count")
        state = "confirmed" if count is not None else "pending" if all(outcomes) else "unavailable"
        if len(ds) > 1:
            assignments = {(_latest(x["ab_tests"], self.cut) or {}).get("arm_id") for x in ds}
            comparisons = {
                (_latest(x["ab_tests"], self.cut) or {}).get("comparison_id") for x in ds
            }
            self.require(
                None not in assignments and len(assignments) == len(comparisons) == 1,
                f"{k} ambiguous cross-delivery pooling",
            )
        bound = None
        if effective:
            if effective["max_spend_usd"] is not None:
                bound = _num(effective["max_spend_usd"])
            if effective["remaining_capacity"] is not None and count:
                volume = Fraction(floor(100 * effective["remaining_capacity"] * cost / count), 100)
                bound = volume if bound is None else min(volume, bound)
        ids = {row["delivery_id"] for row in ds}
        events = {x["report_id"] for x in outcomes if x}
        checks = {x["report_id"] for x in reviews + live if x}
        if effective:
            self.require(effective["limit_id"] in self.cited, f"{k} missing current approval")
        self.require(ids | events | checks <= self.cited, f"{k} missing numeric support")
        self.fields(
            f"Trace {k}",
            self.memo[k],
            {
                "deliveries": ids,
                "outcomes": events,
                "reviews": checks,
                "spend_usd": cost,
                "qualifying_outcomes": count,
                "cap_usd": bound,
                "limit_id": effective["limit_id"] if effective else None,
            },
        )
        guard = self.review_counts(
            k,
            reviews,
            "secondary",
            self.req["secondary_metric"],
            self.req["secondary_operator"],
            self.guard,
        )
        if live:
            zero = self.review_counts(
                k, live, "additional_guardrail", "live_mode_misrouting_rate", "<=", 0
            )
            guard = guard and zero
        if not active:
            return
        self.raw_counts[k] = count
        item = self.metrics[k]
        self.fields(
            str(k),
            item,
            {
                "delivery_ids": ids,
                "spend_usd": cost,
                "qualifying_outcomes": count,
                "outcome_status": state,
            },
        )
        self.require(item.get("diagnostics", {}) == dict(funnel), f"{k} diagnostic counts differ")
        eta = max(
            (x["settles_on"] for x in outcomes + reviews if x and x["settles_on"]),
            default=None,
        )
        self.require(eta == item.get("settles_on"), f"{k} settlement timing differs")
        cap = _num(d["max_spend_usd"]) if d["max_spend_usd"] is not None else self.total
        self.limits[s] = cap
        allowed = self.external is None or a in self.external
        feasible = allowed and cap > 0 and (bound is None or bound > 0)
        if self.strategy == "bundle" and f"on {self.catalog[k]} {a} for " in self.q:
            # Historical KPIs are still checked, but a signed offer supplies
            # its own fixed order count and uninstall forecast at each price.
            self.check_primary(k, item, count, cost, state, terms)
            if feasible:
                self.bound[k] = min(self.total, bound) if bound is not None else self.total
                self.options[k] = 0  # Only membership matters for set packing.
            return
        feasible = feasible and count is not None and count >= self.minimum and cost > 0 and guard
        if self.strategy in {"block", "reservation"}:
            quote = re.search(r"\$(\d+(?:\.\d+)?) (booking|total)\b", terms, re.IGNORECASE)
            if (
                not quote
                or not re.match(r"Signed\b", terms, re.IGNORECASE)
                or "provisional" in terms.lower()
            ):
                self.require(
                    not {"booking_cost_usd", "projected_outcomes"}.intersection(item),
                    f"{k} projection without a signed fixed offer",
                )
                if self.strategy == "block":
                    self.check_primary(k, item, count, cost, state, terms)
                return
            price = _num(quote[1])
            self.require(price == bound, f"{k} price and authorization differ")
            feasible = feasible and price <= min(self.total, cap) and count is not None
            if count is not None and cost:
                count = floor(price * count / cost)
                cost = price
                state = "projected"
                self.fields(
                    str(k),
                    item,
                    {"projected_outcomes": count, "booking_cost_usd": price},
                )
            if self.strategy == "reservation":
                self.require(price == self.total, f"{k} full-budget reservation price mismatch")
        value = self.check_primary(k, item, count, cost, state, terms)
        if self.goal == "net_value" and self.strategy == "linear":
            feasible = feasible and value is not None and value > 0
        if feasible and count:
            self.bound[k] = min(self.total, bound) if bound is not None else self.total
            gain = value if self.goal == "net_value" else count
            self.options[k] = gain / cost
            self.costs[k] = cost

    def constraints(self, keys):
        """Express a nonnegative spend vector with individual and shared caps."""
        system = {}

        def add(row, bound):
            row = tuple(int(v) for v in row)
            if any(row):
                system[row] = min(system.get(row, bound), bound)

        for i, key in enumerate(keys):
            add((-int(i == j) for j in range(len(keys))), 0)
            add((i == j for j in range(len(keys))), self.bound[key])
        for s, bound in self.limits.items():
            add((scope == s for scope, _ in keys), bound)
        if self.group:
            add((a in self.group for _, a in keys), self.share or 0)
        add((1 for _ in keys), self.total)
        return system

    def verify_forecast(self, forecast, local):
        """Reconstruct the projected bundle from the signed market lines."""
        usd, orders, installed, losses = map(sum, zip(*forecast.values(), strict=True))
        for k, (cost, count, den, num) in forecast.items():
            item = self.metrics[k]
            self.fields(
                f"Booking {k}",
                item,
                {
                    "projected_outcomes": count,
                    "projected_installs": den,
                    "projected_uninstalls": num,
                    "projected_rate_pct": Fraction(100 * num, den),
                },
                ("projected_rate_pct",),
            )
            self.fields(
                f"Forecast {k}",
                item["forecast"],
                {
                    "status": "projected",
                    "market_limit_pct": local,
                    "allocation_usd": cost,
                    "projected_outcomes": count,
                    "installs": den,
                    "uninstalls": num,
                },
            )
            self.fields(
                "Fixed mix",
                item["forecast"]["combined"],
                {
                    "projected_outcomes": orders,
                    "projected_installs": installed,
                    "projected_uninstalls": losses,
                    "spend_usd": usd,
                    "projected_rate_pct": Fraction(100 * losses, installed),
                    "feasible": True,
                },
                ("projected_rate_pct",),
            )

    def evaluate_withdrawals(self, paid, best, evaluated):
        # Losing a placement restricts the feasible set to x_k = 0. This is a
        # face of the nonnegative LP, so its vertices already occur above.
        # For discrete offers we have enumerated every valid alternative.
        # Reoptimize from scratch within that subset, including a full hold.
        backups = []
        for key in sorted(paid):
            replacements = [(p, v) for p, v in evaluated if not p.get(key, 0)]
            if not replacements:
                self.problems.append("Missing hold alternative")
                continue
            substitute, gain = min(
                replacements,
                key=lambda z: (-z[1], sum(z[0].values()), sorted(z[0].items())),
            )
            backups.append(
                {
                    "without": key,
                    "replacement": [(s, a, float(x)) for (s, a), x in sorted(substitute.items())],
                    "balance": float(self.total - sum(substitute.values())),
                    "value": round(float(gain), 8),
                    "loss": round(float(best - gain), 8),
                }
            )
        self.summary["fallbacks"] = backups

    def optimize(self):
        allocations = self.plan["allocations_json"]
        paid = {_key(a): _num(a["allocation_usd"]) for a in allocations}
        hold = _num(self.plan["unallocated_budget_usd"])
        self.require(len(paid) == len(allocations), "Duplicate rollout pair")
        self.require(
            all(v > 0 and (100 * v).denominator == 1 for v in paid.values()),
            "Invalid rollout amount",
        )
        self.require(
            sum(paid.values()) + hold == self.total and hold >= 0,
            "Rollout balance mismatch",
        )
        if "decision" in self.trace:
            self.require(
                allocations == self.trace["decision"] and _num(self.trace["balance"]) == hold,
                "Rollout and trace differ",
            )
        for k, entry in self.memo.items():
            self.fields(f"Trace {k}", entry, {"allocation_usd": paid.get(k, 0)})
        keys = sorted(self.options)
        limits = self.constraints(keys)
        self.summary.update(
            variables=len(keys),
            inequalities=len(limits),
            eligibility="external creative approval plus recalculated ledger checks",
            objective_units="USD net" if self.goal == "net_value" else "qualified outcomes",
        )

        def admissible(candidate):
            if not set(candidate) <= set(keys):
                return False
            x = tuple(candidate.get(k, 0) for k in keys)
            return all(_dot(a, x) <= b for a, b in limits.items())

        def objective(candidate):
            return sum(v * self.options.get(k, 0) for k, v in candidate.items())

        evaluated = []
        forecast = None
        if self.strategy == "linear":
            evaluated = [(point, objective(point)) for point in _vertices(keys, limits)]
        elif self.strategy == "bundle":
            local = None
            for clause in self.q.casefold().split(". "):
                if "uninstall cap in every funded market" in clause:
                    local = _num(term(r"\b(\d+(?:\.\d+)?)%", clause)[1])
            blocks = _signed_blocks(self.q, self.catalog)
            for pack in _frontier(blocks, self.guard, local):
                dollars = {k: data[0] for k, data in pack.items()}
                if not admissible(dollars):
                    continue
                evaluated.append((dollars, sum(data[1] for data in pack.values())))
                if dollars == paid:
                    forecast = pack
            if forecast:
                self.verify_forecast(forecast, local)
        else:
            # Holding every dollar is always a candidate. Even a strictly
            # loss-making offer is evaluated and can lose to the zero return.
            evaluated.append(({}, 0))
            for k in keys:
                amount = self.total if self.strategy == "unit" else self.costs[k]
                one = {k: amount}
                if admissible(one):
                    evaluated.append((one, objective(one)))

        best = max(gain for _, gain in evaluated)
        self.evaluate_withdrawals(paid, best, evaluated)
        points = [x for x, gain in evaluated if gain == best]
        chosen = next((gain for p, gain in evaluated if p == paid), None)
        if self.strategy == "linear" and admissible(paid):
            # A tied optimum may be an interior point of an optimal face.
            chosen = objective(paid)
        self.require(
            admissible(paid),
            "Booking breaches cash, scope, ad or eligibility constraints",
        )
        self.require(chosen is not None, "Decision is outside signed alternatives")
        if chosen is not None:
            self.require(
                chosen == best,
                f"Suboptimal by {float(best - chosen):.6f} objective units",
            )
        self.summary.update(
            tested_points=len(evaluated),
            optimal_points=len(points),
            best_value=round(float(best), 8),
            chosen_value=None if chosen is None else round(float(chosen), 8),
            optimum_gap=None if chosen is None else round(float(best - chosen), 8),
            optimum_example=[
                {"scope": s, "ad": a, "amount_usd": float(x)}
                for (s, a), x in sorted(points[0].items())
            ],
            available_usd=float(hold),
        )
        if "comparisons_json" in self.plan or "decision" in self.trace:
            self.test_terms(self.total - sum(paid.values()))

    def test_terms(self, balance):
        """Regenerate experimental envelopes from request and signed quote text."""
        proposed = [x for x in self.plan.get("comparisons_json", []) if x["status"] == "proposed"]
        signed, superseded, status = "", False, None
        if self.quotes:
            self.require(len(self.quotes) == 1, "Ambiguous signed test quotes")
            source, (signed, superseded) = next(iter(self.quotes.items()))
            self.require(source in self.cited, "Uncited experiment quote")
        # Case-independent parsing of the supplied expressions. Two parallel
        # arms incur two media floors, one setup fee and one reporting delay.
        needed = bool(
            signed
            or re.search(
                r"of media (?:per|for each) arm|\$[\d.]+-per-arm|placement quote to price"
                r"|signed quote, with the setup"
                r"|experiment from the signed|signed timeline|signed test inventory|approved slot quotes",
                self.q,
                re.IGNORECASE,
            )
        )
        self.summary["priced_experiment"] = needed
        if not needed:
            self.require(
                all("estimated_cost_usd" not in x for x in proposed),
                "Experiment priced without a supplied quote",
            )
            return
        self.require(len(proposed) == 1, "Missing or ambiguous priced test")
        if len(proposed) != 1:
            return
        proposal = proposed[0]
        self.fields("Test balance", proposal, {"available_for_test_usd": balance})

        def price(text):
            amount = _num(text)
            if amount < 0 or (amount * 100).denominator != 1:
                raise ValueError("Experiment price must be payable in cents")
            return amount

        def check_cost(slot, total, sample=None, pace=None, reach=None):
            fits = total <= balance
            self.fields(
                "Experiment",
                slot,
                {
                    "estimated_cost_usd": total,
                    "fits_budget": fits,
                    "budget_margin_usd": balance - total,
                },
            )
            if sample is not None:
                days = ceil(Fraction(sample, pace))
                result = start + timedelta(days=days + review_days)
                self.fields(
                    "Experiment",
                    slot,
                    {
                        "required_per_arm": sample,
                        "available_per_arm": reach,
                        "per_arm_per_day": pace,
                        "fits_inventory": reach >= sample,
                        "start_date": start.isoformat(),
                        "review_days": review_days,
                        "delivery_days": days,
                        "result_date": result.isoformat(),
                        "result_deadline": deadline.isoformat(),
                        "fits_deadline": result <= deadline,
                    },
                )
                fits = fits and reach >= sample and result <= deadline
            self.require(slot.get("quote_status") == status, "Wrong experiment quote_status")
            fits = fits and status is None
            self.fields("Experiment", slot, {"feasible": fits})
            return fits

        if signed:
            # Published calendar dates use the request year. Never substitute
            # the rollout deadline for the potentially later test deadline.
            months = [
                "January",
                "February",
                "March",
                "April",
                "May",
                "June",
                "July",
                "August",
                "September",
                "October",
                "November",
                "December",
            ]

            def month_day(text):
                iso = re.search(r"\b\d{4}-\d{2}-\d{2}\b", text)
                if iso:
                    return date.fromisoformat(iso[0])
                m = term(r"\b(" + "|".join(months) + r") (\d{1,2})(?:,? (\d{4}))?\b", text)
                return date(int(m[3] or self.cut[:4]), months.index(m[1]) + 1, int(m[2]))

            iso = re.search(r"begins (\d{4}-\d\d-\d\d)", signed)
            start = date.fromisoformat(iso[1]) if iso else month_day(signed)
            deadline = month_day(self.q)
            delay = term(r"allow (\w+)(?: more)? days? after delivery", signed.lower())[1]
            days: str = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen"
            names: dict[str, int] = {name: n for n, name in enumerate(days.split())}
            review_days = int(delay) if delay.isdigit() else names[delay]
            if start.isoformat() < self.cut:
                status = "expired"
            elif superseded:
                status = "reconfirmation_required"
            if status:
                self.require(proposal.get("selected_slot") is None, "Stale test slot selected")
        if "slots are mutually exclusive" in signed.lower():
            options = proposal["options"]
            quotes = re.findall(r"(\w+) costs \$(\d+(?:\.\d+)?) total, ([^.]+)", signed)
            self.require(
                len(quotes) == signed.count(" costs ") == len(options) >= 2,
                "Not all signed slots evaluated",
            )
            feasible = []
            for name, dollars, text in quotes:
                slot = next(row for row in options if row["slot"].lower() == name.lower())
                needed = int(term(r"needs (\d+)", text)[1])
                reach = int(term(r"has (\d+)", text)[1])
                pace = int(term(r"deliver\w* (\d+) per arm per day", text)[1])
                if check_cost(slot, price(dollars), needed, pace, reach):
                    feasible.append((needed, name))
                if proposal["slot"] == name:
                    check_cost(proposal, price(dollars), needed, pace, reach)
            self.require(
                proposal.get("slot") in {name for name, _, _ in quotes},
                "Summary does not describe a signed test slot",
            )
            expected = max(feasible)[1] if feasible else None
            self.require(proposal.get("selected_slot") == expected, "Wrong feasible test slot")
            if expected:
                self.require(
                    expected == proposal["slot"],
                    "Test fields describe a different slot",
                )
            return

        terms = (signed or self.q).casefold()
        floors = re.findall(r"\$(\d+(?:\.\d+)?)(?: of media)?[ -](?:for each|per)[ -]arm\b", terms)
        if len(floors) != 1:
            raise ValueError("Missing or ambiguous experiment price")
        arm = price(floors[0])
        charges = re.findall(r"(?:one-time|setup is) \$(\d+(?:\.\d+)?)\b(?![.,]\d)", terms)
        if len(charges) != int(bool(re.search(r"one-time|setup is", terms))):
            raise ValueError("Missing or ambiguous experiment setup charge")
        fee = price(charges[0]) if charges else 0
        self.fields(
            "Test terms",
            proposal,
            {
                "media_per_arm_usd": arm,
                "setup_fee_usd": fee,
                "affordable_per_arm_usd": Fraction(floor(max(0, balance - fee) * 50), 100),
            },
        )
        if not signed:
            check_cost(proposal, 2 * arm + fee)
            return
        needed = int(term(r"(?:book|takes) (\d+) (?:distinct|unique)", signed)[1])
        reach = int(term(r"(\d+) available per arm", signed)[1])
        pace = int(term(r"(\d+)(?: assigned)? per arm (?:per|each) day", signed)[1])
        check_cost(proposal, 2 * arm + fee, needed, pace, reach)

    def result(self):
        self.parse()
        self.inventory()
        self.optimize()
        info = self.summary
        summary = (
            f"{info['tested_points']} feasible points, optimum {info['best_value']:.6g} "
            f"{info['objective_units']}, gap {info['optimum_gap']}."
        )
        return dict(method=self.method, summary=summary, problems=self.problems, **info)


def check(req: dict, plan: dict, trace: dict, rows: list[dict]) -> dict:
    """Audit a native plan against fresh Ledger.fetch rows without modifying it."""
    audit = Review(req, plan, trace, rows)
    try:
        return audit.result()
    except (
        TypeError,
        KeyError,
        StopIteration,
        ValueError,
        ZeroDivisionError,
        ArithmeticError,
        AttributeError,
        IndexError,
    ) as exc:
        why = f"Independent review incomplete ({type(exc).__name__}, {str(exc)[:100]})"
        return {
            "method": audit.method,
            "summary": why,
            "problems": audit.problems + [why],
        }
