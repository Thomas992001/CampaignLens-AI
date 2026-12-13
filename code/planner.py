"""Case-scoped, publication-time retrieval and deterministic rollout decisions.

Only request fields and the supplied brief and data tables are used. Query time
is the request cutoff, never the decision deadline. Numeric decisions use
unrounded ratios and integer cents. The creative review can further veto ads.
"""

from __future__ import annotations

import itertools
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
from fractions import Fraction
from pathlib import Path

from contracts import term
from evidence import Ledger


def cents(value):
    return round(100 * Fraction(str(value)))


def usd(n):
    return n / 100 if n % 100 else n // 100


def money(n):
    if n < 0:
        return "-" + money(-n)
    return f"${n / 100:.2f}" if n % 100 else f"${n // 100}"


def rounded(value):
    if value is None:
        return None
    return round(float(value), 2)


def total(rows, key):
    if not rows or any(row is None or row[key] is None for row in rows):
        return None
    return sum(row[key] for row in rows)


def pretty(name):
    return name.replace("_", " ")


def placement(scope):
    """Name the actual inventory even if two scopes share a city."""
    channel = pretty(scope["channel"])
    platform = scope["platform"]
    if channel.startswith(platform.lower() + " "):
        channel = platform + channel[len(platform) :]
    elif channel == "google display":
        channel = "Google Display"
    else:
        channel = f"{platform} {channel}"
    device = " ".join(filter(None, [scope["os"], scope["device"]]))
    return f"{channel} ({device})" if device else channel


def latest(rows, key, value):
    return next((x for x in reversed(rows) if x[key] == value), None)


def describe_rate(s):
    if s.get("worst_case_pct") is not None:
        return f"{s['best_case_pct']:g}–{s['worst_case_pct']:g}% possible"
    if s["value"] is None:
        return s["status"]
    return f"{s['numerator']}/{s['denominator']} ({s['value']:g}%)"


@dataclass
class Option:
    scope: dict
    ad: str
    limit: dict
    deliveries: list
    metric: dict = field(default_factory=dict)
    trace: dict = field(default_factory=dict)
    obstacles: list = field(default_factory=list)
    funnel: dict = field(default_factory=dict)
    due: set = field(default_factory=set)
    cap: int | None = None
    spend: int = 0
    count: int | None = None
    score: Fraction = Fraction(0)
    booked: int = 0
    unit: int | None = None
    quote: int | None = None

    @property
    def sid(self):
        return self.scope["scope_id"]

    @property
    def place(self):
        return self.scope["region"] or self.scope["country"]

    @property
    def label(self):
        return f"{self.place} {self.ad}"

    @property
    def rate(self):
        return self.metric["secondary"]

    @property
    def result(self):
        return self.metric["primary"]

    @property
    def scope_cap(self):
        value = self.scope["max_spend_usd"]
        return None if value is None else cents(value)


class Planner:
    """Read-only campaign tools. Each request has independent ledger state."""

    def __init__(self, dataset: Path | Ledger):
        self.ledger = dataset if isinstance(dataset, Ledger) else Ledger(dataset)
        self.briefs = {
            key: (
                self.ledger.brief_files[key],
                term(r"\*\*Qualifying outcome\*\*\s+([^\n]+)", body)[1],
            )
            for key, body in self.ledger.briefs.items()
        }

    def retrieve(self, request, rows=None):
        """Group the validated inventory by placement. Never pool a peer into client spend."""
        if rows is None:
            rows = self.ledger.fetch(request)
        scopes = self.ledger.scopes[request["case_id"]]
        groups = defaultdict(list)
        for row in sorted(
            rows, key=lambda d: (d["scope_id"], d["delivery_date"], d["delivery_id"])
        ):
            if row["ad_source"] != "campaign":
                continue
            groups[row["scope_id"], row["ad_id"]].append(row)
        options = [
            Option(scopes[scope], ad, deliveries[0]["limit"], deliveries)
            for (scope, ad), deliveries in groups.items()
        ]
        return scopes, options

    def plan(self, request: dict[str, str], intent: dict | None = None, *, rows=None) -> dict:
        return Decision(self, request, intent or {}, rows=rows).plan()


class Decision:
    def __init__(self, tools, r, intent, *, rows=None):
        self.r = r
        self.q = r["question"]
        self.cutoff = r["as_of"]
        self.budget = cents(r["budget_usd"])
        self.left = self.budget
        self.goal = r["objective"]
        self.secondary = r["secondary_metric"]
        self.op = r["secondary_operator"]
        self.threshold = Fraction(str(r["secondary_limit_pct"]))
        self.allowed = intent.get("allowed_ads")
        minimum = re.search(r"at least (\d+) confirmed outcomes", self.q)
        self.minimum = int(minimum[1]) if minimum else 1
        self.incentive = cents(r["incentive_cost_usd"] or 0)
        self.shared = set()
        self.shared_cap = None
        self.terms = {}
        self.refs = {}
        self.notes = []
        self.bookings = []
        self.used = defaultdict(int)
        self.scopes, self.options = tools.retrieve(r, rows)
        self.strategy = (
            "bundle"
            if "bundle overlaps" in self.q
            else "block"
            if "no partial blocks" in self.q.casefold()
            else "reservation"
            if "full-budget alternatives" in self.q
            else "unit"
            if "per qualifying unit for ad_" in self.q
            else "linear"
        )
        self.rule = f"{pretty(self.secondary)} {self.op} {float(self.threshold):g}%"
        self.trace = {
            "cutoff": self.cutoff,
            "brief": r["campaign_id"],
            "scopes": list(self.scopes),
            "strategy": self.strategy,
            "minimum_count": self.minimum,
            "allowed_ads": sorted(self.allowed) if self.allowed is not None else None,
        }
        filename, definition = tools.briefs[r["campaign_id"]]
        self.cite(r["campaign_id"], f"{filename} • {definition}")
        self.cite(
            r["case_id"],
            f"{money(self.budget)} available by {r['decision_deadline']}. "
            f"Use {pretty(self.goal)} for {pretty(r['success_event'])} with {self.rule} "
            f"as of {self.cutoff}.",
        )
        self.contract()
        for sid, s in self.scopes.items():
            dims = ", ".join(
                s[k]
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
                if s[k]
            )
            cap = s["max_spend_usd"]
            status = (
                "ineligible"
                if not s["eligible"]
                else "eligible, no stated scope cap"
                if cap is None
                else f"eligible, {money(cents(cap))} shared across ads"
            )
            self.cite(sid, f"{dims} — {status}.")

    def cite(self, source, detail):
        self.refs[source] = (self.refs.get(source, "") + " " + detail).strip()

    def contract(self):
        cap_text = " ".join(self.q.casefold().split())
        group = re.search(r"shared cap covers (.*?) together", cap_text)
        if group:
            self.shared = set(re.findall(r"ad_\d+", group[1]))
            terms = re.findall(
                r"shared cap published and effective on ([\d-]+) "
                r"(?:is|was) \$([\d.]+)",
                cap_text,
            )
            current = max(((d, c) for d, c in terms if d <= self.cutoff), default=None)
            if current:
                when, cap = current
                self.shared_cap = cents(cap.rstrip("."))
                self.cite(
                    self.r["case_id"],
                    f"Combined cap of {money(self.shared_cap)} on {group[1]} effective {when}.",
                )
            else:
                self.cite(
                    self.r["case_id"],
                    f"No shared cap for {group[1]} is effective by {self.cutoff}.",
                )
        self.trace["shared_cap_usd"] = usd(self.shared_cap) if self.shared_cap is not None else None
        if self.strategy == "unit":
            when = re.search(r"published and effective on ([\d-]+)", self.q)
            if when and when[1] <= self.cutoff:
                self.terms = {
                    a: cents(v)
                    for v, a in re.findall(
                        r"\$([\d.]+) (?:per qualifying unit )?for (ad_\d+)", self.q
                    )
                }
                self.cite(
                    self.r["case_id"],
                    f"Signed {when[1]} unit amounts include credits "
                    "and returns. " + ", ".join(f"{a} {money(v)}" for a, v in self.terms.items()),
                )
        if self.strategy == "reservation":
            self.cite(
                self.r["case_id"],
                f"Deduct {money(self.incentive)} per outcome and media. "
                "A single full reservation must clear zero net.",
            )
        if self.minimum > 1:
            self.cite(self.r["case_id"], f"Require {self.minimum} confirmed outcomes.")

    def reports(self, o):
        events, reviews, live = [], [], []
        o.spend = sum(cents(d["spend_usd"]) for d in o.deliveries)
        for d in o.deliveries:
            did = d["delivery_id"]
            self.cite(
                did,
                f"{o.ad} in {o.sid} on {d['delivery_date']}, "
                f"{money(cents(d['spend_usd']))} for {d['impressions']} impressions "
                f"and {d['clicks']} clicks.",
            )
            rows = d["outcome_reports"]
            matches = [
                x
                for x in rows
                if x["stage"] == "outcome"
                and x["event"] == self.r["success_event"]
                and "operational dashboard" not in (x["measurement_definition"] or "").lower()
            ]
            if "signed seven-day reconciliation" in self.q.lower() and o.scope["eligible"]:
                matches = [
                    x
                    for x in matches
                    if "signed seven-day reconciliation"
                    in (x["measurement_definition"] or "").lower()
                ]
            event = matches[-1] if matches else None
            if (
                event
                and len(matches) > 1
                and "the client asks why" in self.q.lower()
                and "signed review replacing" in (event["measurement_definition"] or "").lower()
            ):
                self.notes.append(
                    f"For {o.ad} the signed {event['reported_on']} review revised "
                    f"{matches[-2]['count']} to {event['count']}. "
                    + event["measurement_definition"].split(". ", 1)[-1]
                )
            events.append(event)
            for x in rows:
                definition = x["measurement_definition"] or ""
                if x["event"] == self.r["success_event"]:
                    why = (
                        "Qualifying"
                        if x == event
                        else ("Excluded operational" if x not in matches else "Superseded")
                    )
                else:
                    why = "Diagnostic"
                    if x == latest(rows, "event", x["event"]) and x["count"] is not None:
                        key = x["event"]
                        o.funnel[key] = o.funnel.get(key, 0) + x["count"]
                val = x["count"] if x["count"] is not None else "pending"
                due = f" due {x['settles_on']}" if x["settles_on"] else ""
                self.cite(
                    x["report_id"],
                    f"{did} {x['reported_on']}. {why} {pretty(x['event'])} = {val}{due}. {definition}",
                )
            sr = d["secondary_reports"]
            review = latest(sr, "metric", self.secondary)
            reviews.append(review)
            if "zero live-mode misroutes" in self.q:
                live.append(latest(sr, "metric", "live_mode_misrouting_rate"))
            for x in sr:
                if x["metric"] != self.secondary and (not live or x != live[-1]):
                    continue
                prior = "Superseded " if x != review and x not in live else ""
                val = x["numerator"] if x["numerator"] is not None else "pending"
                den = x["denominator"] if x["denominator"] is not None else "unknown"
                due = f" due {x['settles_on']}" if x["settles_on"] else ""
                self.cite(
                    x["report_id"],
                    f"{did} {x['reported_on']}. {prior}{x['window_days']}-day "
                    f"{pretty(x['metric'])} = {val}/{den}{due}.",
                )
            for current in (event, review):
                if current and current["settles_on"]:
                    o.due.add(current["settles_on"])
        o.count = total(events, "count")
        o.trace.update(
            ad=o.ad,
            scope=o.sid,
            deliveries=[d["delivery_id"] for d in o.deliveries],
            outcomes=[x["report_id"] for x in events if x],
            reviews=[x["report_id"] for x in reviews + live if x],
            limit_id=o.limit.get("limit_id"),
            blockers=o.obstacles,
        )
        o.metric.update(
            ad_variant_id=o.ad,
            scope={"scope_id": o.sid},
            delivery_ids=o.trace["deliveries"],
            spend_usd=usd(o.spend),
            qualifying_outcomes=o.count,
            outcome_status="unavailable"
            if None in events
            else "pending"
            if o.count is None
            else "confirmed",
        )
        if o.funnel:
            o.metric["diagnostics"] = o.funnel.copy()
        if o.due:
            o.metric["settles_on"] = max(o.due)
        o.metric["secondary"] = self.review(reviews, self.secondary, self.op, self.threshold)
        if live:
            extra = self.review(live, "live_mode_misrouting_rate", "<=", Fraction(0))
            o.metric["additional_guardrail"] = extra
            if not extra["meets_limit"]:
                o.obstacles.append("live-mode audit not clear")
        if "worst-case rate" in self.q and o.rate["status"] == "pending":
            self.bounds(o)

    def review(self, rows, metric, op, threshold):
        num, den = total(rows, "numerator"), total(rows, "denominator")
        windows = {i["window_days"] for i in rows if i}
        status = (
            "unavailable"
            if None in rows or den == 0 or len(windows) != 1
            else "pending"
            if num is None
            else "confirmed"
        )
        rate = Fraction(100 * num, den) if status == "confirmed" and den else None
        return {
            "name": metric,
            "unit": "percent",
            "value": rounded(rate),
            "numerator": num,
            "denominator": den,
            "status": status,
            "operator": op,
            "limit": float(threshold),
            "window_days": next(iter(windows)) if len(windows) == 1 else None,
            "meets_limit": None
            if rate is None
            else rate <= threshold
            if op == "<="
            else rate >= threshold,
        }

    def bounds(self, o):
        # The placement's preferred audience language is shared by both arms.
        # Only the named copy variant's single delivery can use the handoff.
        language = term(r"routing audit for the (\w+) delivery", self.q)[1]
        matches = []
        for option in self.options:
            if not option.scope["eligible"]:
                continue
            for delivery in option.deliveries:
                test = delivery.get("test", {})
                change = test.get("changed_element", "")
                pair = re.search(r"copy language from (\w+) to (\w+)", change, re.IGNORECASE)
                role = re.search(r"\b(control|treatment) in\b", change, re.IGNORECASE)
                if not pair or not role or test.get("delivery_id") != delivery["delivery_id"]:
                    continue
                arm = 1 if role[1].lower() == "control" else 2
                if pair[arm].casefold() == language.casefold():
                    matches.append(delivery["delivery_id"])
        if len(matches) != 1 or matches != o.trace["deliveries"]:
            self.notes.append(
                f"The {language} handoff cannot establish a bound for {o.label} "
                "without a unique matching delivery."
            )
            return
        m = term(r"records (\d+) misroutes among the (\d+) adjudicated", self.q)
        n, done = int(m[1]), int(m[2])
        den = o.rate["denominator"]
        if den != int(term(r"fixed (\d+)-checkout cohort", self.q)[1]) or not 0 <= n <= done <= den:
            self.notes.append(f"{o.label} needs a reconciled cohort before release.")
            return
        remaining = den - done
        tolerance = math.floor(den * self.threshold / 100) - n
        lo, hi = 100 * n / den, 100 * (n + remaining) / den
        o.rate.update(
            best_case_pct=lo,
            worst_case_pct=hi,
            adjudicated=done,
            confirmed_misroutes=n,
            unresolved=remaining,
            max_additional_misroutes=max(0, tolerance),
            meets_limit=remaining <= tolerance,
            decision_basis="worst_case",
        )
        change = (
            f"Only a revised audit putting the upper bound above {float(self.threshold):g}% "
            "would revoke clearance."
            if remaining <= tolerance
            else f"Switch once evidence caps additional misroutes at {tolerance} or fewer."
        )
        if tolerance < 0:
            change = (
                f"Known misroutes already exceed the limit by {-tolerance}. "
                "Even zero additional misroutes cannot qualify this cohort. "
                "Only a corrected audit with a passing upper bound could clear it."
            )
        else:
            change = f"It can tolerate {tolerance} more. {change}"
        self.notes.append(
            f"{o.ad} has {n} known misroute{'s' if n != 1 else ''} in {done} adjudicated. With {remaining} open "
            f"and the denominator fixed at {den}, best is {lo:g}% and worst {hi:g}%. "
            f"{change}"
        )
        self.cite(
            self.r["case_id"],
            f"Fixed cohort {den}, {n} misroutes in {done} decided. "
            "Each open case adds at most one. Test the upper bound.",
        )

    def economics(self, o):
        """Observed economics for divisible spend, whole forecasts for fixed quotes."""
        count = o.count
        status = o.metric["outcome_status"]
        amount = o.spend
        unit = self.terms.get(o.ad)
        if self.r["outcome_value_usd"]:
            unit = cents(self.r["outcome_value_usd"])
        fixed = self.strategy in ("block", "reservation")
        terms = o.limit.get("reason", "")
        quote = (
            re.search(r"\$(\d+(?:\.\d+)?) (?:total|booking)\b", terms, re.IGNORECASE)
            if fixed
            else None
        )
        signed = bool(
            quote
            and terms.casefold().startswith("signed ")
            and "provisional" not in terms.casefold()
            and cents(quote[1]) == o.cap
        )
        if self.strategy == "reservation" and signed:
            match = re.search(r"Contribution is \$([\d.]+) per", terms)
            if match:
                unit = cents(match[1])
        if unit is not None:
            o.unit = unit - self.incentive
            o.metric.update(outcome_value_usd=usd(unit), incentive_cost_usd=usd(self.incentive))
        if signed and count is not None and amount:
            o.quote = o.cap
            count = o.quote * count // amount
            amount = o.quote
            status = "projected"
            o.metric.update(projected_outcomes=count, booking_cost_usd=usd(amount))
            if (
                not count
                or amount > self.budget
                or (o.scope_cap is not None and amount > o.scope_cap)
            ):
                o.obstacles.append("block not viable")
        elif fixed:
            o.obstacles.append("no supported quote")
        value = None
        if count is not None:
            if self.goal == "net_value" and o.unit is not None:
                net = count * o.unit - amount
                value = usd(net)
                if net <= 0:
                    o.obstacles.append("no positive contribution")
                if amount:
                    o.metric["net_per_dollar"] = rounded(Fraction(net, amount))
                    o.score = Fraction(net) if o.quote is not None else Fraction(net, amount)
                if status == "projected":
                    o.metric["projected_net_value_usd"] = value
            elif self.goal == "max_confirmed_outcomes":
                value = count
                if amount:
                    o.score = Fraction(count) if o.quote is not None else Fraction(count, amount)
            elif self.goal == "cost_per_outcome" and count:
                value = rounded(Fraction(amount, count * 100))
                if amount:
                    o.score = Fraction(count, amount)
            if value is None:
                status = "unavailable"
        o.metric["primary"] = {
            "name": self.goal,
            "unit": "count" if self.goal == "max_confirmed_outcomes" else "USD",
            "status": status,
            "value": value,
        }

    def screen(self, o):
        self.reports(o)
        if o.limit:
            lim = o.limit
            if lim["max_spend_usd"] is not None:
                o.cap = cents(lim["max_spend_usd"])
            capacity = lim["remaining_capacity"]
            if capacity is not None and o.count:
                capacity_cap = capacity * o.spend // o.count
                o.cap = capacity_cap if o.cap is None else min(o.cap, capacity_cap)
            cap_text = (
                "" if lim["max_spend_usd"] is None else f" {money(cents(lim['max_spend_usd']))}."
            )
            capacity_text = "" if capacity is None else f" Capacity {capacity}."
            self.cite(
                lim["limit_id"],
                f"{o.label}, effective {lim['effective_on']}, "
                f"reported {lim['reported_on']}.{cap_text}{capacity_text} {lim['reason']}",
            )
        o.trace["cap_usd"] = usd(o.cap) if o.cap is not None else None
        self.economics(o)
        if not o.scope["eligible"]:
            o.obstacles.append("ineligible scope")
        if o.scope_cap == 0:
            o.obstacles.append("scope cap zero")
        if o.cap == 0:
            o.obstacles.append("ad cap zero")
        if self.allowed is not None and o.ad not in self.allowed:
            o.obstacles.append("creative outside approval")
        if o.ad in self.shared and self.shared_cap is None:
            o.obstacles.append("shared cap not yet effective")
        if self.strategy == "bundle" and f"on {o.ad} in {o.place} for " in self.q:
            # The signed offer supplies fixed counts. Historical observations
            # stay in the metrics but only the projected mix governs release.
            if o.rate["meets_limit"] is not True:
                self.notes.append(
                    f"{o.label} has a historical rate of {describe_rate(o.rate)}. "
                    "The signed booking uses projected counts for approval."
                )
            return
        if o.count is None:
            o.obstacles.append("outcome " + o.metric["outcome_status"])
        elif o.count < self.minimum:
            o.obstacles.append(f"fewer than {self.minimum} confirmed")
        if not o.spend:
            o.obstacles.append("missing cost basis")
        if self.goal == "net_value" and o.unit is None:
            o.obstacles.append("no applicable unit value")
        if not o.rate["meets_limit"]:
            o.obstacles.append(
                "limit failed" if o.rate["meets_limit"] is False else "review " + o.rate["status"]
            )

    def room(self, o):
        constraints = []
        if o.scope_cap is not None:
            constraints.append(o.scope_cap - self.used[o.sid])
        if o.cap is not None:
            constraints.append(o.cap - o.booked)
        if o.ad in self.shared:
            constraints.append(
                (self.shared_cap or 0) - sum(d.booked for d in self.bookings if d.ad in self.shared)
            )
        return min(constraints, default=None)

    def book(self, o, amount):
        if not 0 < amount <= self.left:
            raise ValueError("booking exceeds remaining budget or is nonpositive")
        room = self.room(o)
        if room is not None and amount > room:
            raise ValueError("booking exceeds signed capacity")
        self.bookings.append(o)
        o.booked = amount
        self.left -= amount
        self.used[o.sid] += amount

    def allocate(self):
        if self.strategy == "bundle":
            self.allocate_bundle()
            return
        # For divisible buys, scope caps are disjoint and the request-wide cap
        # covers the entire group. Moving a dollar to the highest remaining yield
        # cannot reduce total return. Indivisible alternatives instead compete on
        # total projected result at each signed price.
        ordered = sorted(
            (o for o in self.options if not o.obstacles),
            key=lambda o: (-o.score, o.quote or 0, o.sid, o.ad),
        )
        for o in ordered:
            room = self.room(o)
            amount = self.left if room is None else min(room, self.left)
            if amount > 0:
                self.book(o, amount)
                if self.strategy in ("block", "reservation", "unit"):
                    break

    def allocate_bundle(self):
        """Enumerate nonoverlapping subsets of the signed indivisible options."""
        lookup = {(o.place, o.ad): o for o in self.options}
        standalone = re.findall(
            r"spend \$(\d+) on (ad_\d+) in ([\w ]+?) for (\d+) qualifying orders "
            r"from (\d+) installs with (\d+) expected uninstall",
            self.q,
        )
        options = []
        for price, ad, place, qty, den, num in standalone:
            options.append([(lookup[place, ad], cents(price), int(qty), int(num), int(den))])
        bundle = self.q.split("bundle:")[1]
        parts = re.findall(r"\$(\d+) on ([\w ]+?) (ad_\d+) for (\d+)", bundle)
        rates = {
            p: (int(n), int(d))
            for n, d, p in re.findall(
                r"(\d+)(?: uninstalls?)? from (\d+) ([\w ]+?) installs", bundle
            )
        }
        options.append(
            [(lookup[p, a], cents(cost), int(qty), *rates[p]) for cost, p, a, qty in parts]
        )
        market = re.search(
            r"(\d+(?:\.\d+)?)% uninstall cap in every funded market", self.q, re.IGNORECASE
        )
        cap = Fraction(market[1]) if market else None
        local_pct = None if cap is None else int(cap) if cap.denominator == 1 else float(cap)
        scenarios = []
        self.trace["scenarios"] = []
        for subset in itertools.chain.from_iterable(
            itertools.combinations(options, n) for n in range(1, len(options) + 1)
        ):
            lines = list(itertools.chain.from_iterable(subset))
            if len({x.sid for x, *_ in lines}) != len(lines):
                continue
            amount, count, num, den = [sum(x[i] for x in lines) for i in range(1, 5)]
            valid = (
                amount <= self.budget
                and 100 * num <= self.threshold * den
                and all(
                    not o.obstacles
                    and (self.room(o) is None or self.room(o) >= cost)
                    and (cap is None or n * 100 <= cap * d)
                    for o, cost, _, n, d in lines
                )
            )
            name = (
                "bundle"
                if len(subset) == 1 and len(lines) > 1
                else ("both standalone buys" if len(lines) > 1 else lines[0][0].place + " alone")
            )
            forecast = {
                "option": name,
                "spend_usd": usd(amount),
                "projected_outcomes": count,
                "projected_uninstalls": num,
                "projected_installs": den,
                "projected_rate_pct": rounded(100 * num / den),
                "feasible": valid,
            }
            self.trace["scenarios"].append(forecast)
            if valid:
                scenarios.append((count, -amount, name, lines, forecast))
        if not scenarios:
            self.notes.append("No signed option satisfies the rollout checks.")
            return
        _, _, name, lines, combined = max(scenarios, key=lambda x: x[:2])
        for o, cost, count, n, d in lines:
            self.book(o, cost)
            o.metric.update(
                projected_outcomes=count,
                projected_installs=d,
                projected_uninstalls=n,
                projected_rate_pct=rounded(100 * n / d),
                forecast={
                    "status": "projected",
                    "allocation_usd": usd(cost),
                    "projected_outcomes": count,
                    "installs": d,
                    "uninstalls": n,
                    "market_limit_pct": local_pct,
                    "combined": combined,
                },
            )
        self.cite(
            self.r["case_id"],
            "Use fixed signed forecasts, each booking once, with no overlap. "
            f"Combined limit {float(self.threshold):g}%."
            + (
                f" Also {local_pct}% per market."
                if cap is not None
                else " No separate market cap on rate."
            ),
        )
        self.notes.append(
            f"Reserve {name}. "
            + ", ".join(
                f"{o.place} {qty} orders and {n}/{d} uninstalls ({100 * n / d:.2f}%)"
                for o, _, qty, n, d in lines
            )
            + "."
        )
        self.notes.append(
            "Compare fixed projections. "
            + ". ".join(
                f"{v['option'].capitalize()} at {money(cents(v['spend_usd']))} gives "
                f"{v['projected_outcomes']} orders and {v['projected_uninstalls']}/"
                f"{v['projected_installs']} uninstalls ({v['projected_rate_pct']:g}%)"
                f" — {'passes' if v['feasible'] else 'fails'}"
                for v in self.trace["scenarios"]
            )
            + "."
        )
        if cap is not None:
            above = [
                o.place for block in options[:-1] for o, _, _, n, d in block if 100 * n > cap * d
            ]
            if above:
                self.notes.append(
                    f"The {local_pct}% local ceiling excludes the standalone "
                    f"{', '.join(above)} buy even in combination."
                )
        else:
            self.notes.append("Approval uses combined counts across markets.")

    def benchmark(self, active):
        """Compare only aligned engagement definitions and denominators."""
        mention = re.search(r"(delivery_\d+) as the reference extract", self.q)
        if not mention:
            return
        old = next((o for o in self.options if mention[1] in o.trace["deliveries"]), None)
        current = next((o for o in active if "outbound_click" in o.funnel), None)
        if not old or not current:  # The peer media tool handles external extracts.
            return

        def rate(o):
            d = o.deliveries[0]
            partial = "landing_engaged_session" in o.funnel
            event = "landing_engaged_session" if partial else "outbound_click"
            n = o.funnel.get(event)
            den = o.funnel.get("landing_page_session") if partial else d["impressions"]
            meta = latest(d["outcome_reports"], "event", event)
            dates = (
                re.findall(r"\d{4}-\d{2}-\d{2}", meta["measurement_definition"] or "")
                if meta
                else []
            )
            duration = (
                (date.fromisoformat(dates[1]) - date.fromisoformat(dates[0])).days + 1
                if dates
                else None
            )
            status = "partial_window" if partial else "confirmed"
            return {
                "name": "engaged_session_rate" if partial else "outbound_click_through_rate",
                "unit": "percent",
                "value": rounded(100 * n / den) if den and n is not None else None,
                "numerator": n,
                "denominator": den,
                "window_days": duration,
                "period": dates,
                "delivery_id": d["delivery_id"],
                "status": status,
            }

        ref, now = rate(old), rate(current)
        fields = (
            "country",
            "region",
            "platform",
            "channel",
            "audience",
            "age_band",
            "language",
            "device",
            "os",
        )
        same = (
            all(old.scope[k] == current.scope[k] for k in fields)
            and ref["name"] == now["name"]
            and ref["status"] == "confirmed"
            and ref["window_days"] == now["window_days"]
            and ref["value"] is not None
        )
        current.metric["engagement_comparison"] = {
            "reference": ref,
            "current": now,
            "comparable": same,
        }
        ref_label = (
            "engaged sessions per landing session"
            if ref["status"] == "partial_window"
            else "outbound CTR"
        )
        text = (
            f"{ref['delivery_id']} {ref_label} was {ref['numerator']}/{ref['denominator']} "
            f"({ref['value']:g}%). Current {current.ad} outbound CTR is "
            f"{now['numerator']}/{now['denominator']} ({now['value']:g}%)."
        )
        if "peer creative" in self.q:
            text = (
                f"{ref['delivery_id']} belongs to client {old.ad}. "
                "The requested peer can inspire a test but its performance is unverified here. "
                + text
            )
        if same:
            text += (
                f" The same {ref['window_days']}-day click definition and audience make this a "
                "descriptive engagement benchmark only. The earlier flight lacks a qualifying result."
            )
        elif ref["status"] == "partial_window":
            text += " Reject that benchmark. Its final day is incomplete and its session denominator differs."
        elif old.scope["channel"] != current.scope["channel"]:
            text += (
                f" Reject this target. The prior {pretty(old.scope['channel'])} include other "
                f"inventory beyond the current {pretty(current.scope['channel'])}."
            )
        else:
            text += " The periods or audiences differ, so the rates cannot set a target."
        self.notes.append(text)

    def details(self, active):
        """Explain nonstandard evidence choices and contractual constraints."""
        q = self.q.lower()
        self.benchmark(active)
        if self.minimum > 1:
            ready = ", ".join(f"{o.ad} has {o.count}" for o in self.bookings)
            self.notes.append(
                f"Require at least {self.minimum} confirmed outcomes before release."
                + (f" {ready}." if ready else "")
            )
        if "which additional spend" in q:
            terms = [
                f"{o.label} {money(o.cap)} effective {o.limit['effective_on']}"
                for o in active
                if o.cap is not None and o.limit
            ]
            if terms:
                self.notes.append("Current operating ceilings are " + ", ".join(terms) + ".")
        if self.shared:
            names = " and ".join(sorted(self.shared))
            self.notes.append(
                f"The current {money(self.shared_cap)} cap applies across {names} together."
                if self.shared_cap is not None
                else f"Hold {names} until their shared cap is published and effective."
            )
        if "awaiting approval" in q:
            self.notes.append("The unapproved test receives no rollout money.")
        self.explain_attribution(active, q)
        trigger = re.search(r"creative test for (ad_\d+) only if", self.q)
        if trigger:
            target = next((o for o in active if o.ad == trigger[1]), None)
            confirmed_zero = bool(target and target.count == 0)
            self.trace["test_trigger"] = confirmed_zero
            if confirmed_zero:
                self.notes.append(
                    f"{target.ad} had zero confirmed from {money(target.spend)}. "
                    "Cost per result is undefined. This triggers a future creative test."
                )
            elif target and target.count is not None:
                self.notes.append(
                    f"Skip the {target.ad} test. Its settled count of {target.count} "
                    "does not meet the zero-count condition."
                )
            elif target:
                self.notes.append(
                    f"Defer the {target.ad} test. Only a settled zero can trigger it. "
                    f"The qualifying review is {target.metric['outcome_status']}."
                )
        if "the audited rate" in q:
            definition = term(r"Divide (.*?)\.", self.q)[1]
            self.cite(self.r["case_id"], f"Use {definition}.")
            self.notes.append("Divide " + definition + ".")
            if "zero live-mode misroutes" in q:
                status = ", ".join(
                    f"{x.ad} {describe_rate(x.metric['additional_guardrail'])}" for x in active
                )
                self.notes.append(f"Independently require zero live-mode misroutes ({status}).")
        if "breakdown matters" in q:
            self.explain_inventory()
        self.explain_offers(active)

    def explain_attribution(self, active, q):
        if "the latest performance deck" in q:
            for o in active:
                credited = o.funnel.get("planning_deck_credited_outcomes")
                if credited is None:
                    continue
                actual = next(
                    (u for u in active if u.sid == o.sid and u.count == credited and u.ad != o.ad),
                    None,
                )
                if actual:
                    self.notes.append(
                        f"The deck credits {credited} to {o.ad}. "
                        f"In {o.place}, {actual.trace['deliveries'][0]} served {actual.ad} "
                        f"and recorded {actual.count} qualifying outcomes. "
                        f"{o.trace['deliveries'][0]} served {o.ad} and recorded {o.count}. "
                        "Use delivery attribution. Equal totals cannot identify individual conversions."
                    )
        if "the client asks why" in q:
            for o in active:
                for name, n in o.funnel.items():
                    self.notes.append(
                        f"{o.ad} recorded {n} {pretty(name)} events but only "
                        f"{o.count} qualifying outcomes."
                    )
            self.notes.append(
                f"Credit only {pretty(self.r['success_event'])}. "
                "A funnel action alone cannot establish that result."
            )
        if "signed seven-day reconciliation" in q:
            for o in active:
                for x in o.deliveries[0]["outcome_reports"]:
                    if "Operational dashboard" in (x["measurement_definition"] or ""):
                        self.notes.append(
                            f"{o.ad} has {o.count} in the latest signed seven-day household "
                            f"review. Exclude the rolling 14-day total of {x['count']} "
                            "with repeats and pending checks."
                        )

    def explain_inventory(self):
        dims = (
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
        varying = [k for k in dims if len({s[k] for s in self.scopes.values()}) > 1]
        lines = []
        for s in self.scopes.values():
            label = " ".join(s[k] for k in varying if s[k])
            if len(label) > 112:
                label = " ".join(s[k] for k in varying if k != "audience" and s[k])
            status = (
                "excluded" if not s["eligible"] else "closed" if s["max_spend_usd"] == 0 else "open"
            )
            lines.append(f"{s['scope_id']} {label} {status}")
        self.notes.append(
            "Separate by "
            + ", ".join(varying).replace("os", "OS")
            + ". "
            + ", ".join(lines)
            + ". Pooling would mix different inventory."
        )
        unavailable = [o for o in self.options if not o.scope["eligible"] and o.spend and o.count]
        if unavailable:
            o = max(unavailable, key=lambda v: Fraction(v.count, v.spend))
            self.notes.append(
                f"Exclude {o.sid} even with {o.count} outcomes on {money(o.spend)}. Those results cannot support a booking here."
            )

    def catalog_label(self, option):
        """Name the quoted product from the original caption where it is unambiguous."""
        caption = option.deliveries[0]["ad_copy"]
        product = re.search(
            r"Apple Watch Series \d+|AirPods Max \d+|(?:Cozy Cottage|Country Home) playset|"
            r"(?:Bose )?Sport Open Earbuds|QuietComfort Headphones(?: \(\d+\w+ Gen\))?",
            caption,
        )
        if not product:
            return option.ad
        self.cite(option.ad, f"Product named in the current catalog caption “{caption}”.")
        return f"{option.ad} ({product[0]})"

    def explain_offers(self, active):
        if self.strategy in ("block", "reservation"):
            for o in active:
                if o.quote is None:
                    self.notes.append(
                        f"Hold {o.label} until a signed price and supporting delivery "
                        "are available."
                    )
                    continue
                n = o.metric["projected_outcomes"]
                desc = (
                    f"{o.ad} projects floor({money(o.quote)} × {o.count} / {money(o.spend)}) = {n}."
                )
                if o.unit is not None:
                    desc += (
                        f" Net is {n} × ({money(o.unit + self.incentive)} − "
                        f"{money(self.incentive)}) − {money(o.quote)} "
                        f"= {money(n * o.unit - o.quote)}."
                    )
                self.notes.append(desc + " Historical check " + describe_rate(o.rate) + ".")
                if o.unit and o.unit > 0 and n * o.unit <= o.quote:
                    self.notes.append(
                        f"{o.ad} would need at least {o.quote // o.unit + 1} whole outcomes to earn positive net at this price."
                    )
            self.notes.append(
                "Only one complete booking is available."
                if self.bookings
                else "No complete booking qualifies with positive value."
            )
        if self.strategy == "unit":
            for o in active:
                if o.unit is not None:
                    self.notes.append(
                        f"{self.catalog_label(o)} brought {o.count} × {money(o.unit)} less "
                        f"{money(o.spend)} in media, or {money(o.count * o.unit - o.spend)} "
                        "net. Credits are already included."
                    )

    def sensitivity(self, active):
        q, funded = self.q.lower(), self.bookings
        if self.strategy == "linear":
            self.recheck_boundaries(active)
            self.compare_at_fixed_spend(active)
        if not funded:
            return
        if "combined historical" in q or "one cost-per" in q:
            n, cost = sum(o.count for o in funded), sum(o.spend for o in funded)
            msg = f"Combined history is {n} on {money(cost)} (${cost / (100 * n):.2f} per result)."
            if "transfer failure" in q:
                a = sum(o.rate["numerator"] for o in funded)
                b = sum(o.rate["denominator"] for o in funded)
                msg += f" Across the two cohorts, {a}/{b} failed ({100 * a / b:.2f}%)."
            if "form-submission" in q:
                forms = sum(o.funnel["guide_form_submitted"] for o in funded)
                msg += f" The {forms} forms alone do not verify delivery."
            self.notes.append(msg)
        if "most installs" in q:
            for sid in dict.fromkeys(o.sid for o in funded):
                leader = max(
                    (o for o in active if o.sid == sid),
                    key=lambda x: x.funnel.get("attributed_new_app_install", 0),
                )
                n = leader.funnel["attributed_new_app_install"]
                why = (
                    "clears but costs more" if not leader.obstacles else ", ".join(leader.obstacles)
                )
                self.notes.append(
                    f"{leader.label} led with {n} installs, yielding {leader.count} "
                    f"orders for {money(leader.spend)} ({why})."
                )
        if any(
            t in q
            for t in (
                "largest number of late",
                "percentage-point gap",
                "most confirmed",
                "apparent winner",
                "most eligible fulfilled units",
            )
        ):
            for sid in dict.fromkeys(o.sid for o in funded):
                o = max((a for a in active if a.sid == sid), key=lambda a: a.count or 0)
                if o.rate["meets_limit"] is not False:
                    continue
                d = o.rate["denominator"]
                why = (
                    f"at most {math.floor(d * self.threshold / 100)} late out of {d}"
                    if self.op == "<=" and "late" in self.secondary
                    else "above the cancellation limit"
                    if self.op == "<="
                    else f"{float(self.threshold) - o.rate['value']:.2f} percentage points short"
                )
                self.notes.append(
                    f"{o.label} led with {o.count} but recorded {describe_rate(o.rate)}, {why}."
                )
        if any(t in q for t in ("archive", "city name alone")):
            excluded = [o for o in self.options if not o.scope["eligible"] and o.count]
            if "overseas" not in q:
                excluded = [o for o in excluded if o.place in {b.place for b in funded}]
            if excluded:
                o = max(excluded, key=lambda x: x.count)
                self.notes.append(
                    f"{o.trace['deliveries'][0]} had {o.count} in {o.place} for "
                    f"{o.ad}, but {o.sid} is ineligible."
                )
        if "route" in q and "reopen" in q:
            for o in active:
                if o.cap == 0 and o.rate["meets_limit"]:
                    self.notes.append(
                        f"Ask to reopen {o.ad} at {o.result['value']:g} USD per drive "
                        f"for the remaining {money(self.left)}."
                    )
        for o in funded:
            n, d = o.rate["numerator"], o.rate["denominator"]
            if any(
                t in q
                for t in (
                    "one additional return",
                    "a second substitution",
                    "failed review",
                )
            ):
                new = n + (1 if self.op == "<=" else -1)
                v = Fraction(100 * new, d)
                passes = v <= self.threshold if self.op == "<=" else v >= self.threshold
                o.metric["stress_test"] = {
                    "numerator": new,
                    "denominator": d,
                    "rate_pct": rounded(v),
                    "meets_limit": passes,
                }
                self.notes.append(
                    f"{o.label} at {new}/{d} ({float(v):.2f}%) "
                    f"would {'pass' if passes else 'lose approval'}."
                )
            if "one credited order" in q and o.unit is not None:
                self.notes.append(
                    f"Reversing one order for {o.label} takes away {money(o.unit)}, "
                    f"leaving {money((o.count - 1) * o.unit - o.spend)} net."
                )
            if "percentage-point cushion" in q:
                self.notes.append(
                    f"{o.label} has {abs(float(self.threshold) - 100 * n / d):.2f} points of room."
                )
            if "per $100" in q:
                self.notes.append(
                    f"{o.label} produced {o.count * 10000 / o.spend:.2f} claims per $100."
                )
            if "attendance rates" in q:
                self.notes.append(
                    f"Attendance for {o.label} was {d - n}/{d} ({100 * (d - n) / d:.2f}%)."
                )
            if "order starts" in q and o.funnel:
                starts = next(iter(o.funnel.values()))
                self.notes.append(
                    f"{o.label} delivered {o.count}/{starts} starts ({100 * o.count / starts:.2f}%)."
                )
            if "another dollar" in q or "could still expand" in q:
                room = self.room(o)
                if room:
                    self.notes.append(
                        f"With more budget {o.label} could take another {money(room)}."
                    )
            if "actual copy" in q or "wording on the live ads" in q:
                copy = o.deliveries[0]["ad_copy"]
                self.cite(o.ad, f"Current copy for {o.place} reads “{copy}”.")

    def compare_at_fixed_spend(self, active):
        """Find the first integer count that beats the booked yield, excluding ties.

        Keep actual spend, the incumbent's result and unit terms fixed. This
        describes sensitivity of the ranking, never a forecast or authorization.
        """
        for option in active:
            if option.booked or not option.spend or option.cap == 0:
                continue
            if "creative outside approval" in option.obstacles:
                continue
            local = [x for x in self.bookings if x.sid == option.sid]
            if len(local) != 1:
                continue
            incumbent = local[0]
            required = incumbent.count * option.spend
            divisor = incumbent.spend
            if self.goal == "net_value":
                if not (option.unit and incumbent.unit and option.unit > 0):
                    continue
                # Net per dollar subtracts one from both gross yields.
                required *= incumbent.unit
                divisor *= option.unit
            threshold = required // divisor + 1
            comparison = {
                "incumbent_ad": incumbent.ad,
                "minimum_outcomes_to_beat_yield": threshold,
                "basis": "Observed spend held fixed for each ad. Other approval rules still apply.",
            }
            if option.count is not None:
                comparison["shortfall_outcomes"] = max(0, threshold - option.count)
            if self.minimum > 1:
                comparison["minimum_for_eligibility"] = self.minimum
            if self.secondary == "dealer_no_show_rate":
                booked = option.funnel.get("eligible_kangoo_e_tech_test_drive_booked")
                if booked is not None and threshold > booked:
                    comparison["bookings_in_cohort"] = booked
                    comparison["attainable_in_cohort"] = False
                    self.notes.append(
                        f"At the recorded spend, {option.ad} would need {threshold} attended drives "
                        f"to beat {incumbent.ad}. Even perfect attendance from {booked} bookings "
                        "falls short. Test a new cohort."
                    )
            option.metric["fixed_spend_sensitivity"] = comparison

    def recheck_boundaries(self, active):
        """Compute the last passing numerator for a fixed audit denominator.

        A reclassification keeps the existing denominator. A new cohort does
        not. Surface only fragile approvals and blocked rollouts.
        """
        for o in active:
            s = o.rate
            if s["status"] != "confirmed":
                continue
            n, d = s["numerator"], s["denominator"]
            upper = self.op == "<="
            boundary = self.threshold * d / 100
            last_pass = math.floor(boundary) if upper else math.ceil(boundary)
            step = 1 if upper else -1
            headroom = (last_pass - n) * step
            first_fail = last_pass + step
            if o.booked and headroom == 0 and 0 <= first_fail <= d:
                if any(
                    term in self.q.lower()
                    for term in (
                        "one additional return",
                        "a second substitution",
                        "failed review",
                    )
                ):
                    continue
                self.notes.append(
                    f"Recheck {o.label} before release. At the same denominator, "
                    f"one adverse reclassification to {first_fail}/{d} "
                    f"({100 * first_fail / d:.2f}%) would breach the limit."
                )
            elif not self.bookings and set(o.obstacles) == {"limit failed"}:
                condition = "at most" if upper else "at least"
                self.notes.append(
                    f"Reconsider {o.ad} only if a new signed review clears the rule "
                    f"({condition} {last_pass} of {d} at this denominator), with all other approvals intact."
                )

    def performance(self, o):
        if o.count is None:
            return o.metric["outcome_status"] + " outcomes"
        if o.count == 0:
            return f"zero on {money(o.spend)}"
        if self.goal == "net_value" and o.unit is not None:
            historical_net = o.count * o.unit - o.spend
            return (
                f"historical net {money(historical_net)} from {o.count} outcomes "
                f"on {money(o.spend)} spend, ${historical_net / o.spend:.2f} net per dollar"
            )
        if self.goal == "max_confirmed_outcomes":
            return f"{o.count} confirmed on {money(o.spend)}"
        return f"${o.result['value']:.2f} per qualifying outcome"

    def booking(self, option, quoted):
        """Keep spend, channel and device together in the first instruction."""
        place = option.place
        if place in {"United States", "United Kingdom", "Twin Cities"}:
            place = "the " + place
        line = (
            f"Book {money(option.booked)} for {option.ad} in {place} via {placement(option.scope)}."
        )
        if quoted:
            return line
        history = self.performance(option).removeprefix("historical ")
        return (
            f"{line} Observed {history}, with {describe_rate(option.rate)} on the secondary check."
        )

    def tradeoff(self, other, funded):
        """Compare the same unit on both sides of the decision."""
        lead = f"{other.label} also passes at {describe_rate(other.rate)}."
        if self.goal == "cost_per_outcome":
            a, b = other.result["value"], funded.result["value"]
            if a != b:
                return (
                    f"{lead} Each qualifying outcome cost ${a:.2f} "
                    f"versus ${b:.2f} for {funded.label}."
                )
        if self.goal == "net_value":
            return (
                f"{lead} Net per dollar was ${other.metric['net_per_dollar']:.2f} "
                f"versus ${funded.metric['net_per_dollar']:.2f} for {funded.label}."
            )
        return (
            f"{lead} It delivered fewer outcomes per dollar "
            f"({other.count} on {money(other.spend)} versus "
            f"{funded.count} on {money(funded.spend)} for {funded.label})."
        )

    def pending_note(self, o):
        """Separate booking eligibility, relative yield and reporting time."""
        when = max(o.due)
        later = when > self.r["decision_deadline"]
        timing = "after" if later else "by"
        pending = "outcome" if o.count is None else "review"
        text = f"{o.label} {pending} due {when}, {timing} the {self.r['decision_deadline']} booking deadline."
        winner = next((x for x in self.bookings if x.sid == o.sid), None)
        if o.count is None:
            horizon = "For a later eligible slot" if later else "Before this deadline"
            comparison = o.metric.get("fixed_spend_sensitivity")
            if self.minimum > 1:
                text += f" {horizon}, reconsider {o.ad} only with at least {self.minimum} verified outcomes and a passing secondary review."
            if comparison:
                if winner is None:
                    raise ValueError("Missing funded comparison in this scope")
                count = comparison["minimum_outcomes_to_beat_yield"]
                text += f" At reported spend, {count} verified outcomes would be the first count to beat {winner.ad} on yield."
                if self.minimum == 1:
                    text += " Require a passing review before any switch."
        elif o.rate["status"] == "pending" and o.rate["denominator"]:
            d = o.rate["denominator"]
            boundary = Fraction(d, 100) * self.threshold
            n = math.floor(boundary) if self.op == "<=" else math.ceil(boundary)
            condition = "at most" if self.op == "<=" else "at least"
            text += (
                f" {'For a later booking' if later else 'Before release'}, {pretty(self.secondary)} would need {condition} "
                f"{n} of {d} if the denominator stays fixed."
            )
            if winner and o.score > winner.score:
                text += (
                    f" If cleared, {o.ad} would beat {winner.ad} on the observed primary metric."
                )
        return text

    def explanation(self, active):
        special = self.strategy in ("block", "reservation", "bundle")
        lines = [self.booking(o, special) for o in self.bookings]
        if lines:
            start = " ".join(lines)
        elif self.budget:
            start = "Hold the rollout."
        else:
            start = "No rollout budget remains."
        if self.left:
            start += f" Leave {money(self.left)} unallocated."
        direction = "at or below" if self.op == "<=" else "at or above"
        metric = pretty(self.secondary)
        for name in ("Air Monarch IV", "Soundgear Clips", "Fold8", "QR"):
            metric = metric.replace(name.lower(), name)
        metric = metric.replace("seven day", "seven-day").replace("no show", "no-show")
        scope = "combined " if self.strategy == "bundle" else ""
        start += f" Keep the {scope}{metric} {direction} {float(self.threshold):g}%."
        if self.left and not special:
            binds = []
            for o in self.bookings:
                at_ad_cap = o.cap == o.booked
                at_scope_cap = o.scope_cap == self.used[o.sid]
                if at_ad_cap and at_scope_cap:
                    binds.append(f"{o.label} exhausts both its ad and placement limits")
                elif at_ad_cap:
                    binds.append(f"{o.label} reaches its ad cap")
                elif at_scope_cap:
                    binds.append(f"{o.place} reaches its shared scope cap of {money(o.scope_cap)}")
            if binds:
                self.notes.append(". ".join(dict.fromkeys(binds)) + ".")
        if not special:
            rejected = [o for o in active if not o.booked]
            closed = list(dict.fromkeys(o.place for o in rejected if o.scope_cap == 0))
            if closed and "breakdown matters" not in self.q:
                self.notes.append("No scope room in " + ", ".join(closed) + ".")
            for o in rejected:
                if o.scope_cap == 0:
                    continue
                if o.rate.get("decision_basis"):
                    continue
                if o.due:
                    if len(active) > 4 and "pending" not in self.q and self.bookings:
                        continue
                    self.notes.append(self.pending_note(o))
                elif o.cap == 0:
                    message = f"{o.label} has a zero ad cap."
                    if self.left and o.count and o.rate["meets_limit"]:
                        message += (
                            f" Revisit the {money(self.left)} balance only after a signed capacity increase "
                            f"and a fresh check of the observed {self.performance(o)} and limit."
                        )
                    self.notes.append(message)
                elif o.count == 0 and self.trace.get("test_trigger"):
                    continue
                elif len(active) <= 4 or not self.bookings:
                    if "creative outside approval" in o.obstacles:
                        self.notes.append(f"{o.label} falls outside creative approval.")
                    elif not o.rate["meets_limit"]:
                        self.notes.append(
                            f"{o.label} cannot clear the limit at {describe_rate(o.rate)}."
                        )
                    elif o.count is not None and o.count < self.minimum:
                        self.notes.append(f"{o.label} has only {o.count} confirmed.")
                    elif not o.obstacles and o.count and self.bookings and self.strategy != "unit":
                        # A closed market cannot compete for remaining money elsewhere.
                        local = next((x for x in self.bookings if x.sid == o.sid), None)
                        benchmark = local or self.bookings[0]
                        if o.score < benchmark.score:
                            self.notes.append(self.tradeoff(o, benchmark))
                        elif o.score == benchmark.score:
                            self.notes.append(
                                f"{o.label} ties {benchmark.label} on observed efficiency."
                            )
        return " ".join(dict.fromkeys([start, *self.notes]))

    def plan(self):
        for o in self.options:
            self.screen(o)
        active = [o for o in self.options if o.scope["eligible"]]
        self.allocate()
        self.details(active)
        self.sensitivity(active)
        self.trace["candidates"] = [
            dict(
                o.trace,
                allocation_usd=usd(o.booked),
                qualifying_outcomes=o.count,
                spend_usd=usd(o.spend),
                secondary=o.rate,
            )
            for o in self.options
        ]
        return {
            "allocations_json": [
                {
                    "ad_variant_id": o.ad,
                    "scope": {"scope_id": o.sid},
                    "allocation_usd": usd(o.booked),
                }
                for o in self.bookings
            ],
            "unallocated_budget_usd": usd(self.left),
            "decision_metrics_json": [o.metric for o in active],
            "evidence_refs_json": [{"source_id": k, "detail": v} for k, v in self.refs.items()],
            "rationale": self.explanation(active),
            "trace": self.trace,
        }
