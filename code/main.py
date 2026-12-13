"""Run the campaign agent once per input request."""

import argparse
import csv
import hashlib
import shutil
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from contracts import (
    OUTPUT_FIELDS,
    require,
    validate_evidence,
    validate_plan,
    validate_request,
)
from creative import enrich
from evidence import Ledger
from neural import Brain
from planner import Planner
from records import digest, packed, read_requests
from review import screen, visual_prompts

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


class CampaignAgent:
    def __init__(self, dataset):
        self.ledger = Ledger(dataset)
        self.planner = Planner(self.ledger)
        self.brain = Brain()

    def plan(self, request):
        """Public application API. Returns native plan fields and a separate tool trace."""
        before = self.brain.calls.copy()
        start = len(self.brain.inferences)
        tokens = self.brain.tokens.copy()
        limits = validate_request(request, self.ledger)
        rows = self.ledger.fetch(request)
        validate_evidence(request, rows, self.ledger)
        gate = screen(request, rows, self.brain, self.ledger.root)
        out = self.planner.plan(request, gate, rows=rows)
        out["case_id"] = request["case_id"]
        enrich(self.ledger, request, rows, out, gate, self.brain)
        checks = validate_plan(request, rows, out, limits)
        trace = out.pop("trace")
        trace.update(
            case_id=request["case_id"],
            contract=checks,
            model_calls=dict(self.brain.calls - before),
            inference_events=self.brain.inferences[start:],
            input_tokens=dict(self.brain.tokens - tokens),
            brief_digest=hashlib.sha256(
                self.ledger.briefs[request["campaign_id"]].encode()
            ).hexdigest(),
            retrieved=[r["delivery_id"] for r in rows],
            sources=[z["source_id"] for z in out["evidence_refs_json"]],
            decision=out["allocations_json"],
            balance=out["unallocated_budget_usd"],
        )
        return out, trace


def run(dataset, dest, report_dir, samples=False, verify=True):
    """Keep the last good result intact if generation or evaluation fails."""
    dataset, dest, report_dir = map(Path, (dataset, dest, report_dir))
    names = ["traces.jsonl"] + (["evaluation.md", "usage_report.md"] if verify else [])
    targets = [report_dir / n for n in names] + [dest]
    source = dataset.resolve()
    for p in targets:
        require(not p.resolve().is_relative_to(source), "output path inside source dataset")
        require(not p.exists() or p.is_file(), "output target is not a file")
    require(not report_dir.resolve().is_relative_to(dest.resolve()), "CSV contains report path")
    require(dest.resolve() not in [p.resolve() for p in targets[:-1]], "colliding output paths")
    dest.parent.mkdir(exist_ok=True, parents=True)
    report_dir.mkdir(exist_ok=True, parents=True)
    with (
        TemporaryDirectory(dir=dest.parent) as a,
        TemporaryDirectory(dir=report_dir) as b,
    ):
        candidate = Path(a) / "plans.csv"
        staged = Path(b)
        generate(dataset, candidate, staged, samples, verify)
        # A locked CSV must not leave a new report next to an older decision.
        staged_files = [staged / name for name in names] + [candidate]
        with ExitStack() as rollback:
            for src, target in zip(staged_files, targets, strict=True):
                backup = src.with_suffix(".bak")
                if target.exists():
                    shutil.copy2(target, backup)
                src.replace(target)
                if backup.exists():
                    rollback.callback(backup.replace, target)
                else:
                    rollback.callback(target.unlink)
            rollback.pop_all()


def generate(dataset, dest, report_dir, samples, verify):
    started = monotonic()
    reqs = read_requests(dataset, samples)
    agent = CampaignAgent(dataset)
    agent.brain.prime(visual_prompts(reqs, agent.ledger))
    trace_path = report_dir / "traces.jsonl"
    with (
        dest.open("w", encoding="utf8", newline="") as f,
        trace_path.open("w", encoding="utf8", newline="\n") as logs,
    ):
        writer = csv.DictWriter(f, fieldnames=OUTPUT_FIELDS, lineterminator="\n")
        writer.writeheader()
        for n, req in enumerate(reqs, 1):
            plan, trace = agent.plan(req)
            if n == 1:
                # Charge shared text inference to the first record exactly once.
                trace["inference_events"] = agent.brain.inferences.copy()
                trace["model_calls"] = dict(agent.brain.calls)
                trace["input_tokens"] = dict(agent.brain.tokens)
                trace["batch_setup"] = "Includes shared CLIP and SigLIP text prompts"
            row = {
                k: packed(plan[k]) if k.endswith("_json") else str(plan[k]) for k in OUTPUT_FIELDS
            }
            writer.writerow(row)
            trace["record_sha256"] = digest(row)
            print(packed(trace), file=logs)
            if n % 25 == 0 or n == len(reqs):
                print(
                    n,
                    req["case_id"],
                    round(monotonic() - started, 2),
                    dict(agent.brain.calls),
                    flush=True,
                )
    # Release model sessions and thumbnails before the independent decoder opens.
    del agent
    if verify:
        from evaluate import evaluate

        evaluate(dataset, dest, report_dir, samples)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--samples", action="store_true")
    p.add_argument("--dataset", type=Path, default=ROOT / "dataset")
    p.add_argument("--output", type=Path)
    p.add_argument("--reports", type=Path)
    a = p.parse_args()
    run(
        a.dataset,
        a.output or ROOT / ("sample_run.csv" if a.samples else "output.csv"),
        a.reports or (ROOT / "sample_eval" if a.samples else HERE / "evaluation"),
        a.samples,
    )
