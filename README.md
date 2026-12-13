# CampaignLens AI

CampaignLens turns a marketing request into a spending recommendation that reviewers can check against the evidence available on the decision date. It recommends placements and can leave money unspent. It never buys ads.

This is the Python 3.11 implementation from the December 2026 HackerRank Orchestrate submission, version 16.3. The campaign data, generated answers, model binaries and private development sessions are kept outside this repository.

## Reproduce a run

Place the [official starter dataset](https://github.com/interviewstreet/hackerrank-orchestrate-december26/tree/44cc3a7d4938176de59dc28420d9ce95839f380a/dataset) at `dataset/`. From a fresh Python 3.11 environment, run the following commands at the repository root.

```sh
python -m pip install -r code/requirements.txt
python code/weights.py
python code/main.py --samples
python code/main.py
python code/verify.py --quick
```

The models run on CPU. The initial download requires network access. The standard run writes `output.csv` and reports under `code/evaluation/`. Running it again replaces the previous local outputs.
