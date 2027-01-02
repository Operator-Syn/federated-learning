# 01. Thesis Summary for Implementers

## General objective (Ch1 1.3.1)

Implement, adapt and evaluate an existing inclusion-aware client selection mechanism within a federated
learning framework for medicine surge classification across barangay health stations in Iligan City,
to address unequal client participation under intermittent connectivity while balancing classification
performance and training efficiency.

## Research questions and where the code answers them (Ch1 1.2 and 1.3.2 as of Dec 25)

| RQ (Ch1 1.2) | Specific objective (Ch1 1.3.2) | Ch3 section | Code that answers it | Main output |
|---|---|---|---|---|
| RQ1: Which existing inclusion-aware mechanism is best suited for adaptation to the 47 stations under intermittent connectivity? | SO1 (January 2027) | 3.2 | Not code: the review record. Code support: every shortlisted mechanism is a `selection` plugin so validation check 4 can test each | `docs/mechanism_review.md` |
| RQ2: How do registered patient counts, demand-level frequencies and months without allocation differ across the 47 stations, and what connectivity scenarios do these differences support? | SO2 (January to February 2027) | 3.3.3 (station characterization) and Table 3.2 (scenarios) | `data` (labels, characterization), `availability` (tiers, S0 to S4) | Client characterization table, class shares per split, tier table, scenario definitions |
| RQ3: How does availability-blind selection perform, in participation and in overall and station-level BA, when availability is intermittent? | SO3 (build) and SO4(a) | 3.4, 3.5 Experiment 1 | `selection.baseline`, `engine`, `experiments.exp1` | Baseline participation, overall and station-level BA under S0 to S4 |
| RQ4: Under tiered availability, which configuration (participation floor rho, stations per round K) keeps every station at or above the participation target of 0.10 while maximizing overall BA? | SO3 (floor) and SO4(b) | 3.4.5, 3.4.10, 3.5 Experiment 2 | `selection.floor`, mechanism plugin, `experiments.exp2` | Feasible (K, rho) set under S2 and the chosen configuration |
| RQ5: Under what connectivity conditions does the inclusion-aware configuration outperform the baseline in participation and overall and station-level BA, and at what cost in time to threshold and round duration? | SO4(c) | 3.5 Experiment 3, 3.5.3, 3.5.4, 3.5.5 sensitivity | `experiments.exp3`, `experiments.sensitivity`, `metrics`, `stats`, `timing` | Paired comparison with the outperform verdict per scenario, time to threshold, round duration (Eq 3.20), robustness table |

Terms to keep apart in code and reports: **participation floor** = rho, the selection rule's parameter
(Eq 3.12); **participation target** = 0.10, the feasibility bar on successful participation (RQ4, SO4(b),
Table 3.4). "Outperform" (RQ5) has a fixed meaning: minimum participation significantly higher and overall
BA not significantly lower (Wilcoxon, Holm). Full mapping in `16-traceability.md`.

## Independent and dependent variables (Ch3 3.1)

- Independent: client selection approach (baseline or adapted mechanism), connectivity condition (S0 to S4).
  Experiment 2 also varies K and rho.
- Dependent: participation rates, overall and station-level balanced accuracy, time to threshold, round duration.

## The four phases (Ch3 3.1, Ch4)

| Phase | Ch3 | Ch4 weeks | Dates |
|---|---|---|---|
| 1. Review and choice of the mechanism | 3.2 | 1 to 2 | Jan 18 to Jan 31, 2027 |
| 2. Data preparation and availability scenarios | 3.3 | 2 to 5 | Jan 25 to Feb 21, 2027 |
| 3. Implementation of baseline and adapted mechanism | 3.4 | 6 to 9 | Feb 22 to Mar 21, 2027 |
| 4. Experiments and evaluation | 3.5 | 10 to 15 | Mar 22 to May 2, 2027 |
| Writing | all | 10 to 15 | Mar 22 to May 2, 2027 |
| Defense | n/a | 16 | week of May 3 (no later than May 5, 2027) |
| Revisions | n/a | 17 | May 10 to May 14, 2027 |

Starting now (December 2026) puts phases 2 and 3 ahead of schedule and leaves Weeks 10 to 15 for the
full experiment runs and writing.

## What the system is and is not

- It is a single-machine simulation with 47 simulated clients. Nothing leaves the machine. This covers M0 to
  M9, which is everything the thesis reports. M10 (`13-milestones-and-checkpoints.md`) puts the finished
  system on real computers afterwards and changes no research question, experiment or reported result.
- It predicts relative demand levels, not quantities, and is decision support only (Ch1 1.4, Ch3 3.6).
- It does not implement secure aggregation or differential privacy (Ch1 1.4).
- Times are simulated and only meaningful as comparisons between approaches (Ch1 1.4, Ch3 3.4.9).

## Contributions the code must make visible (thesis doc Tab 13, under Chapter 3)

1. The mechanism change: a participation floor on actual selection counts, added before the mechanism's
   own rule, with a floor of 0 reproducing the published mechanism.
2. The evaluation method: tiers from real allocation gaps, four intermittent scenarios against full
   availability, paired seeds so both approaches face the same availability and station speeds.
3. Evidence on real data: inclusion against accuracy measured on 47 real stations.

What each of them is, and how the floor differs from what the three mechanisms already have, is explained in
[cs-contribution.md](../thesis-additions/cs-contribution.md).
