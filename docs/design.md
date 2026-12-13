# From a dated brief to a defensible allocation

[Overview](../README.md) · [Reproduce](reproduce.md) · [Verification](verification.md)

The central question is what the agency could justify spending **at the time of the decision**. New evidence can change tomorrow's plan. It must never change what was knowable yesterday.

## Follow a request

```mermaid
flowchart TD
    A[Request and client brief] --> B[Validate fields and dates]
    B --> C[Retrieve dated SQLite evidence]
    C --> D[Inspect eligible creative and playback windows]
    D -->|Allowed ads and supporting observations| E[Plan in integer cents]
    C -->|Costs, outcomes and limits| E
    E --> F[Explain placements and propose experiments]
    F --> G[Stage the result and its trace]
    G --> H[Recompute metrics and check the allocation]
    C -.->|Fresh read through the same ledger code| H
    H --> I[Report findings and compare against a replay]
```

### Evidence and creative eligibility

[Ledger.fetch](../code/evidence.py) groups deliveries by case and campaign. It filters observations by delivery and reporting dates, and checks when a spending limit became effective. Explicitly named peer records can support comparisons. They cannot receive campaign funds.

The [creative reviewer](../code/review.py) looks at what actually played. Two ads can share a master video and serve different segments. Segment timing, visible text and shot content can change which ad is eligible. MiniLM handles text similarity. CLIP and SigLIP 2 compare the sampled frames with candidate descriptions. RapidOCR reads text when a placement requires it.

Both encoders can be wrong together. A positive score against a generic baseline alone cannot establish that the customer's required object is present. For ambiguous scene descriptions the reviewer can compare finer alternatives and retain the score margin. [Frame evidence](../code/frame_evidence.py) and [scene checks](../code/scene_audit.py) support later review. The saved feature files are tied to the reference media. New material needs fresh validation.

### Budget decisions

The [planner](../code/planner.py) works in integer cents. It computes rates from unrounded counts using fractions. For a cost-per-outcome request, a divisible placement's observed yield is qualifying outcomes divided by historical spend. Each purchase consumes room in the applicable ad, placement and shared caps.

Within the supported linear structure, moving a dollar from a lower-yield placement to a higher-yield one improves the objective whenever the transfer is feasible. That argument depends on the constraint structure. Arbitrary overlapping pools, nonlinear response curves or frequency effects would require a different optimization model.

For indivisible purchases the planner compares signed alternatives. For a bundle that overlaps standalone options, it enumerates compatible combinations and evaluates the projected counts at the quoted prices. It cannot prorate a fixed offer.

### What changes in the coffee example

The [fixture](../examples/cafe.sql) has two placements. Harbor can absorb $80 and Market can absorb $50. Ad 02 also has a $65 limit. All three ads together have a $100 ceiling. Each ad has $100 of observed historical spend.

| Cutoff | Harbor | Market | Expected fulfilled orders at observed rates |
| --- | --- | --- | ---: |
| June 10 | $65 on ad 02 | $35 on ad 03 | 65 / 4 + 35 / 5 = 23.25 |
| June 11 | $80 on ad 01 | $20 on ad 03 | 80 / 2.50 + 20 / 5 = 36 |

The correction changes the refund numerator for ad 01 from 3 to 2, with the denominator fixed at 25. The cost per fulfilled order is unchanged. The order counts above are expectations under linear extrapolation. They are not outcomes observed after spending.

### Verification boundaries

The [financial audit](../code/financial_checks.py) reconstructs balances and rates using decimal arithmetic. A [second solver](../code/independent.py) builds candidate points without using the planner's ranking and measures the gap from the best feasible objective. It takes creative eligibility as an input. An incorrect visual approval can therefore produce a mathematically optimal plan for the wrong set of ads.

The [full evaluator](../code/evaluate.py) also checks historical tests, experiment design, citations and public statements. A follow-up must preserve the controls, identify what changes and state what outcome would justify switching. When prices are available, the planner checks cost, available funding, enrollment and timing separately.

### Known limits

- The evaluator and planner share parts of retrieval and language handling. A dropped row or unfamiliar phrasing can mislead both. Structured request fields should take priority over free-form prose in new deployments.
- Sampling can miss a short scene. A matching frame hash establishes what was decoded, not how a person would interpret it.
- [Three reviewed OCR transcriptions](../code/inscriptions.py) validate literal citations on the original artwork. They are specific to those assets and are used only in evaluation.
- The historical performance data supports planning comparisons. It does not establish causal lift outside a well-controlled experiment.
