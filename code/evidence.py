"""Bound SQL tools for the creative reviewer and the retrospective evaluator."""

import re
import sqlite3
from collections import defaultdict

from contracts import require, term

TABLES = (
    "ab_tests",
    "ad_limits",
    "ads",
    "case_scopes",
    "delivery_report",
    "outcome_reports",
    "secondary_reports",
    "video_segment_metrics",
)


def report_key(table, row):
    return (row["scope_id"], row["ad_id"]) if table == "ad_limits" else row["delivery_id"]


class Ledger:
    def __init__(self, root):
        self.root = root
        self.db = sqlite3.connect(":memory:", uri=True)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA trusted_schema=OFF")
        for i, table in enumerate(TABLES):
            path = root / (table + ".sqlite")
            require(path.resolve().parent == root.resolve(), "unexpected database location")
            self.db.execute(f"ATTACH DATABASE ? AS s{i}", (path.resolve().as_uri() + "?mode=ro",))
            objects = self.db.execute(
                f"SELECT type,name FROM s{i}.sqlite_schema WHERE type in ('table','view') AND name NOT LIKE 'sqlite_%'"
            )
            require(
                [tuple(row) for row in objects] == [("table", table)],
                "ambiguous source table",
            )
        self.db.execute("pragma query_only=ON")
        self.briefs = {}
        self.brief_files = {}
        for path in (root / "campaign_briefs").glob("*.md"):
            body = path.read_text(encoding="utf-8-sig")
            campaign = term(r"campaign_\d+", body)[0]
            require(campaign not in self.briefs, "duplicate brief identity")
            self.briefs[campaign] = body
            self.brief_files[campaign] = path.name
        self.scopes = defaultdict(dict)
        self.peers = {
            row["ad_id"]: row for row in self.sql("SELECT * FROM ads WHERE ad_source='peer'")
        }
        for scope in self.sql(
            "SELECT * FROM case_scopes WHERE case_id IS NOT NULL ORDER BY scope_id"
        ):
            self.scopes[scope["case_id"]][scope["scope_id"]] = scope
        # Join the immutable inventory once. Cutoffs still apply on each fetch.
        self.inventory = defaultdict(list)
        for row in self.sql(
            """SELECT s.*, d.*, a.* FROM case_scopes s
               JOIN delivery_report d USING(scope_id) JOIN ads a USING(ad_id)
               ORDER BY d.rowid"""
        ):
            self.inventory[row["case_id"], row["campaign_id"]].append(row)
        self.reports = {}
        for table in [
            "outcome_reports",
            "secondary_reports",
            "video_segment_metrics",
            "ab_tests",
            "ad_limits",
        ]:
            index = defaultdict(list)
            for r in self.sql(f"select * from {table} order by reported_on,rowid"):
                index[report_key(table, r)].append(r)
            self.reports[table] = index

    def sql(self, s, *args):
        return [dict(row) for row in self.db.execute(s, args)]

    def fetch(self, request):
        cutoff = request["as_of"]
        campaign = request["campaign_id"]
        rows = [
            row.copy()
            for row in self.inventory.get((request["case_id"], campaign), ())
            if row["case_id"] is not None and row["delivery_date"] <= cutoff
        ]
        # Only explicit, unscoped peer extracts can cross the case boundary.
        refs = set(re.findall(r"\bdelivery_\d+\b", request["question"]))
        if refs:
            refs.difference_update(r["delivery_id"] for r in rows)
            peers = self.inventory.get((None, campaign), ())
            rows.extend(
                p.copy()
                for p in sorted(peers, key=lambda p: p["delivery_id"])
                if p["delivery_id"] in refs
                and p["delivery_date"] <= cutoff
                and p["ad_source"] == "peer"
            )
        for r in rows:
            for t, idx in self.reports.items():
                k = report_key(t, r)
                r[t] = [
                    v.copy()
                    for v in idx.get(k, ())
                    if v["reported_on"] <= cutoff and (v.get("effective_on") or "") <= cutoff
                ]
            r["limit"] = max(
                r["ad_limits"],
                key=lambda limit: (limit["effective_on"], limit["reported_on"]),
                default={},
            )
            # A rollout revision can omit the separate test's terms. Keep
            # the last dated quote for an estimate, never as a spend limit.
            r["test_quote"] = max(
                (v for v in r["ad_limits"] if "day zero" in v["reason"].lower()),
                key=lambda v: (v["effective_on"], v["reported_on"]),
                default={},
            )
            r["test"] = next(reversed(r["ab_tests"]), {})
            r["segments"] = sorted(r["video_segment_metrics"], key=lambda z: z["segment_start_ms"])
        return rows


def frame_references(frames):
    """Keep replay coordinates even when a frame needs no neural comparison."""
    return [
        {"frame": frame["digest"], "card": frame["card"], "at_ms": frame["at"]} for frame in frames
    ]


def cite(out, source, detail):
    if not source:
        return
    refs = out["evidence_refs_json"]
    if any(z["source_id"] == source and detail in z["detail"] for z in refs):
        return
    refs.append({"source_id": source, "detail": detail})


def aid(obj):
    return (obj["ad_variant_id"], obj["scope"]["scope_id"])


def key(r):
    return r["ad_id"], r["scope_id"]


def stamp(t):
    seconds, millis = divmod(int(t), 1000)
    return (f"{seconds // 60:02}:{seconds % 60:02}.{millis:03}").rstrip("0").rstrip(".")


def interval(r):
    segments = r["segments"]
    if not segments:
        return None
    return segments[0]["segment_start_ms"], segments[-1]["segment_end_ms"]


def extent(r):
    bounds = interval(r)
    return "–".join(map(stamp, bounds)) if bounds else ""


def excerpt(t, n=128):
    clean = " ".join((t or "").split())
    if len(clean) <= n:
        return clean
    return clean[:n].rsplit(" ", 1)[0] + "…"


def append_note(plan, stage, text):
    """Keep the exact public text added by each review step, including separators."""
    if "trace" in plan:
        plan["trace"].setdefault(
            "public_notes", [{"stage": "budget", "text": plan["rationale"]}]
        ).append({"stage": stage, "text": text})
    plan["rationale"] += text


def ocr(f):
    return " ".join(z[0] for z in (f.get("lines") or []))


def shortlist(rows):
    return list(
        {
            (r["ad_id"], r["scope_id"]): r
            for r in rows
            if r["eligible"] and r["ad_source"] == "campaign"
        }.values()
    )


def current_note(r):
    return (
        r["limit"]
        .get("reason", "")
        .replace("Cross-check this unit against the same placement sign-off. ", "")
        .replace("Signed trafficking handoff for both trial variants in this placement. ", "")
    )
