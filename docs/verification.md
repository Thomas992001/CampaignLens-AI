# Verification notes

[Overview](../README.md) · [Reproduction guide](reproduce.md) · [Decision design](design.md)

These are local engineering checks for V16.3. Only the competition organizers can determine the contest score.

## What a reader can check

| Command | Inputs needed | What it checks |
| --- | --- | --- |
| `python -m unittest discover -s tests -v` | Python 3.11 | The portable example, cutoff dates, cents, price limits and deliberate mistakes |
| `python code/main.py --samples` | Starter data and models | 37 published examples, including reference allocations, balances and selected metrics |
| `python code/verify.py --quick` | Dataset, CSV and decision traces | Coverage, source evidence, financial limits, tests and feasible alternatives |
| `python code/verify.py` | Dataset, generated outputs and installed packages | Two regenerated reports and 15 offline suites, including frame checks |
| `python code/verify.py --replay` | All of the above and model weights | A fresh run against the saved decisions, inference traces and reports |

The portable test suite uses the standard library and creates its own databases under a temporary directory. The GitHub workflow runs only the portable checks and syntax validation on public repositories. It does not download contest media or load neural models.

## Why the portable tests include negative examples

The coffee demo checks both reporting dates across 126 whole-dollar budgets and eight additional cent amounts. That gives **268 combinations**. The [tests](../tests/test_demo.py) also challenge two plausible-looking plans.

- **Accounting alone misses a cap violation.** Move one dollar from the $25 balance to Market. The books still balance at $125, but total spend is now $101 against a $100 shared cap. The financial review rejects the change.
- **A feasible plan can be worse.** Move $5 from the $4-per-order ad to the $5-per-order ad. Spending and limits still reconcile. Expected orders fall by 0.25, and the second solver reports the gap.

## Reference run

A fresh checkout of the application was evaluated with the original data and the existing, checksum-verified model cache on Windows x64, CPython 3.11.15. The generated CSV, tool traces, evaluation report and model usage report matched the submitted artifacts byte for byte. The [SHA-256 manifest](reference.sha256) contains the four comparison values.

| Measurement | Local observation |
| --- | ---: |
| Published examples matching the checked fields | 37 of 37 |
| Scored requests passing the local evaluator | 500 of 500 |
| Funded placements | 583 |
| Available / allocated / unallocated | $70,136 / $62,904 / $7,232 |
| Completed comparisons / proposed tests | 96 / 156 |
| Feasible choices evaluated | 1,543 |
| Single-placement withdrawals | 583 |
| Withdrawals with a replacement / with all spending held | 423 / 160 |
| Distinct frames checked against recorded evidence | 504 |

For a checksum comparison after generating the default outputs, run the command for your platform from the repository root.

**Linux**

```sh
sha256sum --check docs/reference.sha256
```

**PowerShell**

```powershell
Get-Content docs/reference.sha256 | ForEach-Object {
    $expected, $file = $_ -split '  ', 2
    if ((Get-FileHash -LiteralPath $file -Algorithm SHA256 -ErrorAction Stop).Hash -ne $expected) {
        throw "Unexpected contents in $file"
    }
    "Matched $file"
}
```

## Model usage

| Component | Local inference calls |
| --- | ---: |
| MiniLM text | 239 |
| CLIP text / image | 107 / 304 |
| SigLIP 2 text / image | 107 / 304 |
| RapidOCR | 214 |
| **Total** | **1,275** |

The encoders processed 9,809 non-padding text tokens. No external model API was called during inference. The count excludes hardware, electricity and download costs.

## How to interpret a pass

A quick review can agree with a corrupted internal score if its sign, ranking, selected frame and public decision stay the same. During development, four such edited copies passed the individual checks. Comparing the traces against a known-good replay caught all four. Use a trusted reference when reviewing internal model changes.

A replay can reproduce the same mistake. Check the raw evidence if the reader omitted a placement, a requirement was phrased unexpectedly, or the two vision models made the same error. Changes to the visual checks were tested against the same perturbations used to improve them. Those results describe regression coverage, not performance on unseen campaigns.
