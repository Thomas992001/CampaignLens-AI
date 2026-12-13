"""CSV/JSON contract shared by the public writer and the two audit entry points."""

import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

from contracts import OUTPUT_FIELDS, REQUEST_FIELDS, money_value, require


def read_csv(path: Path, expected=None) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as fp:
        reader = csv.DictReader(fp, strict=True)
        names = reader.fieldnames or ()
        require(names and len(names) == len(set(names)), "missing or duplicate CSV column")
        if expected is not None:
            require(set(names) == set(expected), "unexpected CSV schema")
        records = list(reader)
        require(
            all(None not in row and None not in row.values() for row in records),
            "ragged CSV row",
        )
        return records


def packed(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def digest(row: dict) -> str:
    """Hash the exact string-valued cells, in the public contract's column order."""
    return hashlib.sha256(packed([row[k] for k in OUTPUT_FIELDS]).encode()).hexdigest()


def _unique(pairs):
    obj = {}
    for key, value in pairs:
        require(key not in obj, f"duplicate JSON field {key!r}")
        obj[key] = value
    return obj


def _finite(text):
    number = float(text)
    require(math.isfinite(number), "non-finite JSON number")
    return number


def decode(text: str, context: str):
    try:
        return json.loads(
            text, object_pairs_hook=_unique, parse_constant=_finite, parse_float=_finite
        )
    except ValueError as error:
        raise ValueError(f"{context}: {error}") from error


def parse_plan(raw: dict) -> dict:
    """Reject ambiguity before a numerical checker gets a chance to coerce it."""
    cid = raw["case_id"]
    plan = dict(raw)
    require(raw["rationale"].strip(), f"{cid}: empty rationale")
    for field in OUTPUT_FIELDS:
        if field.endswith("_json"):
            value = decode(raw[field], f"{cid}/{field}")
            require(
                isinstance(value, list) and all(isinstance(v, dict) for v in value),
                f"{cid}/{field}: expected an array of objects",
            )
            plan[field] = value
    plan["unallocated_budget_usd"] = float(money_value(raw["unallocated_budget_usd"]))
    return plan


@dataclass(frozen=True)
class Record:
    request: dict
    raw: dict
    trace: dict

    @property
    def case_id(self) -> str:
        return self.request["case_id"]


def read_requests(dataset, samples):
    name = "sample_marketing_requests.csv" if samples else "marketing_requests.csv"
    requests = read_csv(dataset / name, REQUEST_FIELDS)
    ids = [r["case_id"] for r in requests]
    require(ids and all(ids) and len(ids) == len(set(ids)), "duplicate or missing requests")
    with (dataset / "output.csv").open(encoding="utf-8-sig", newline="") as fp:
        require(next(csv.reader(fp), None) == OUTPUT_FIELDS, "unexpected output contract")
    return requests


def _lf_only(path):
    with path.open("rb") as fp:
        return all(b"\r" not in line for line in fp)


def load_run(dataset: Path, dest: Path, trace_path: Path, samples=False) -> list[Record]:
    """Check the whole batch even if only one decision will be inspected."""
    requests = read_requests(dataset, samples)
    plans = read_csv(dest, OUTPUT_FIELDS)
    with trace_path.open(encoding="utf8") as stream:
        traces = [decode(line, f"trace line {i}") for i, line in enumerate(stream, 1)]
    keys = [r["case_id"] for r in requests]
    require(
        [p["case_id"] for p in plans] == keys
        and all(isinstance(t, dict) for t in traces)
        and [t.get("case_id") for t in traces] == keys
        and list(plans[0]) == OUTPUT_FIELDS
        and _lf_only(dest),
        "CSV format, order, trace or case coverage",
    )
    return [Record(*items) for items in zip(requests, plans, traces, strict=True)]


def submitted_run(root):
    """Load the scored files with the same strict contract in every offline suite."""
    return load_run(root / "dataset", root / "output.csv", root / "code/evaluation/traces.jsonl")
