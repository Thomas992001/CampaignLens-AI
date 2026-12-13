# Reproduce the full run

[Overview](../README.md) · [Design](design.md) · [Verification](verification.md)

The coffee example and its tests work from a fresh clone with Python 3.11 alone. This guide covers the separate multimodal run. Use the repository root as the working directory throughout.

## 1. Supply the data

Get the [official starter at commit 44cc3a7](https://github.com/interviewstreet/hackerrank-orchestrate-december26/tree/44cc3a7d4938176de59dc28420d9ce95839f380a) in a separate directory. Copy only its `dataset/` folder into this checkout. Keep its filenames and subdirectories intact.

```text
CampaignLens-AI/
├── code/
│   ├── evaluation/
│   ├── main.py
│   └── verify.py
├── dataset/
│   ├── campaign_briefs/
│   ├── media/
│   ├── marketing_requests.csv
│   ├── sample_marketing_requests.csv
│   ├── sample_output.csv
│   └── … eight SQLite databases
├── examples/
└── demo.py
```

The template inside the starter's dataset is an input example. Generated decisions go to the repository root. The dataset, model cache and generated files are ignored by Git.

## 2. Prepare Python

The reference environment was CPython 3.11.15 on 64-bit Windows with CPU inference. Use a fresh environment to avoid mixing OpenCV distributions.

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS or Linux** (requires compatible wheels for the pinned dependencies)

```sh
python3.11 -m venv .venv
. .venv/bin/activate
```

**Install and cache the models**

```sh
python -m pip install -r code/requirements.txt
python code/weights.py
```

The first download needs internet access and about 565 MiB for the pinned Hugging Face files. [The downloader](../code/weights.py) verifies each file against [the manifest](../code/weights.sha256). RapidOCR uses the models bundled with its package. The default cache is `.models/`. To reuse a cache, set `CAMPAIGN_MODELS` to its absolute path before running the commands.

## 3. Generate and inspect

```sh
python code/main.py --samples
python code/main.py
python code/verify.py --case 37
python code/verify.py --case 459 --json
python code/verify.py --quick
```

The first command creates `sample_run.csv` and `sample_eval/` for the 37 examples. The second processes the 500 campaign requests and writes the following files.

| Local path | Contents |
| --- | --- |
| `output.csv` | Allocations, balance, metrics, proposals, citations and rationale |
| `code/evaluation/traces.jsonl` | One trace per request, including source IDs, decisions, model events and frame references |
| `code/evaluation/evaluation.md` | Per-request findings, financial checks and fallback analysis |
| `code/evaluation/usage_report.md` | Aggregate inference counts and cost assumptions |

Generation replaces the previous outputs after staging and evaluation. To preserve an earlier run, choose separate paths with `python code/main.py --output runs/trial/output.csv --reports runs/trial/evaluation`. The verification commands below read the **default** paths.

Case 37 illustrates a disagreement between a summary and the delivery ledger. Case 459 illustrates how two affordable test slots can both be infeasible.

## 4. Check the result

```sh
python code/verify.py
python code/verify.py --replay
```

The first command regenerates the evaluation reports and runs 15 offline suites. The second performs a fresh model run in temporary storage and compares the CSV, traces and both reports against your saved run. Run them sequentially on memory-constrained systems. The [reference checksums](reference.sha256) provide an additional comparison with the original V16.3 artifacts.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| A required database cannot be opened | Check that the root contains `dataset/ads.sqlite` and the seven other databases. Avoid nesting the folder under a second `dataset/`. |
| A weight fails its checksum | Keep the old cache for inspection, set `CAMPAIGN_MODELS` to a clean directory and fetch again. Keep the pinned hashes unchanged. |
| A verification command cannot find traces | Finish `python code/main.py` with default paths. The sample command produces a separate set of reports. |
| A run differs from the reference | Compare the source revision, input bytes, model hashes, installed packages and media decoder. A single changed float can affect a trace digest. Check the affected decision before drawing a conclusion. |
| The computer runs short of memory | Close other inference jobs and run one suite at a time. For a single decision on a saved run, use `--case` to avoid model loading. |
