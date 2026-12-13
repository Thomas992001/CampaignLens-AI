# CampaignLens AI

**Which ad should get the next dollar, and when should that dollar stay unspent?**

CampaignLens turns campaign briefs, dated performance reports and ad creatives into a placement plan. It records the evidence behind each recommendation, checks spending limits and explains what could change the decision. It never purchases ads.

[简体中文](README.zh-CN.md) · [Try the example](#try-the-example) · [Reproduce the full run](docs/reproduce.md) · [Inspect the design](docs/design.md) · [Check the results](docs/verification.md)

## Try the example

Run these commands from the repository root with Python 3.11. The example uses the standard library and a [synthetic coffee campaign](examples/cafe.sql). No installation, credentials or internet connection required.

```sh
python demo.py
python demo.py --as-of 2026-06-11
```

![Two allocations for a $125 budget. On June 10 the planner assigns $65 to ad 02 and $35 to ad 03. On June 11 it assigns $80 to ad 01 and $20 to ad 03. Both leave $25 unspent.](docs/decision.svg)

Juniper Coffee has **$125** to spend. Its cheapest ad costs **$2.50 per fulfilled order**, but the records available on June 10 show a 12% refund rate. The client allows at most 10%. The planner funds the other two ads and leaves $25 untouched because all three ads share a $100 cap.

On June 11, a correction removes a duplicate refund. The rate falls to 8%. The cheapest ad now qualifies and receives $80, the entire allowance for its market. The other market receives the remaining $20.

```sh
python demo.py --budget 70.25 --json
python -m unittest discover -s tests -v
```

The example runs the same SQLite reader, budget planner, financial checks and independent optimizer as the full application. The full run also inspects media and designs experiments.

## How a recommendation is made

| Step | Decision | Where to look |
| --- | --- | --- |
| 1. Retrieve | Which reports were available and effective on the decision date? | [Ledger](code/evidence.py) · [Input validation](code/contracts.py) |
| 2. Inspect | Does the delivered image or video window satisfy the placement brief? | [Creative review](code/review.py) · [Local models](code/neural.py) |
| 3. Allocate | What can be funded within the budget, inventory and quality limits? | [Planner](code/planner.py) |
| 4. Explain | What did the previous test establish, and can a follow-up settle in time? | [Experiments](code/experiments.py) · [Proposals](code/trial_design.py) |
| 5. Verify | Do the amounts reconcile? Could another feasible plan do better? | [Financial checks](code/financial_checks.py) · [Independent solver](code/independent.py) |

## Run the full application

The full pipeline uses MiniLM, CLIP, SigLIP 2 and RapidOCR on CPU. It needs the [original December starter data](https://github.com/interviewstreet/hackerrank-orchestrate-december26/tree/44cc3a7d4938176de59dc28420d9ce95839f380a/dataset), Python dependencies and about 565 MiB of model files. [Setup and troubleshooting](docs/reproduce.md) covers the exact layout, downloads and checksums.

Once set up, generate the decisions and inspect a case.

```sh
python code/main.py
python code/verify.py --case 37
python code/verify.py --quick
```

## What we verified locally

| Check | Observed result |
| --- | ---: |
| Published examples checked against reference fields | 37 / 37 |
| Campaign requests passing local checks | 500 / 500 |
| Money recommended for placement | $62,904 of $70,136 |
| Money left unallocated | $7,232 |
| Feasible points checked by the second solver | 1,543 |
| Funded placements withdrawn one at a time | 583 |

The checks establish reproducibility and consistency with the supplied evidence. They do not measure hidden-test accuracy. The planner and parts of the evaluator share a data reader, and both visual encoders can make the same mistake. [Verification notes](docs/verification.md) document these limitations and how to investigate them.

## Project background

Built for [HackerRank Orchestrate, December 2026](https://www.hackerrank.com/hackerrank-orchestrate-december26) with AI-assisted development. The core files under [`code/`](code/) retain the V16.3 submission bytes. The coffee example, its tests and these guides were added for readers after submission.

Generated answers, competition media, model binaries and private development transcripts stay outside this repository.
