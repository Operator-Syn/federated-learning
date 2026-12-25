# Mechanism Review

This file is the Objective 1 record for the mechanism review in Ch3 3.2. It holds one table per mechanism against the five criteria, with page references, and it is extended during implementation as Ch3 3.4 adds each check. The tables, the excluded mechanisms and the checks are filled in M5 under T-DOC-02; this file currently holds the headings and criteria only.

## Five criteria (Ch3 3.2)

1. **C1, round participation.** It must decide which clients take part in a synchronous round, so that it can be compared with a baseline that also decides which clients take part.
2. **C2, intermittent availability and failures.** It must account for clients that are intermittently unavailable or that fail to return a model update.
3. **C3, participation floor or tracking.** It must either set a minimum level of participation for each client or keep track of how often each client takes part, so that the participation floor needed by the fourth research question can be set or added.
4. **C4, scale of the setting.** It must run with 47 clients over a finite number of rounds.
5. **C5, FedAvg weighted averaging.** It must work with the weighted averaging of model updates used in FedAvg (McMahan et al., 2017).

For each mechanism, the review records which criteria it meets as published and which it would meet only after a change.

## F3AST (Ribero et al., 2023)

| Criterion | As published | After adaptation | Page reference |
|---|---|---|---|
| C1, round participation | | | |
| C2, intermittent availability and failures | | | |
| C3, participation floor or tracking | | | |
| C4, scale of the setting | | | |
| C5, FedAvg weighted averaging | | | |

## RBCS-F (T. Huang et al., 2021)

| Criterion | As published | After adaptation | Page reference |
|---|---|---|---|
| C1, round participation | | | |
| C2, intermittent availability and failures | | | |
| C3, participation floor or tracking | | | |
| C4, scale of the setting | | | |
| C5, FedAvg weighted averaging | | | |

## E3CS (T. Huang et al., 2022)

| Criterion | As published | After adaptation | Page reference |
|---|---|---|---|
| C1, round participation | | | |
| C2, intermittent availability and failures | | | |
| C3, participation floor or tracking | | | |
| C4, scale of the setting | | | |
| C5, FedAvg weighted averaging | | | |

## Excluded mechanisms

The mechanisms excluded from the detailed review in Ch3 3.2 are MIFA, FedBuff, ColRel, FedBalancer, Power-of-Choice and FairFedCS. They are kept as related work. Reasons and page references are filled in M5.

| Mechanism | Reason excluded | Page reference |
|---|---|---|
| MIFA | | |
| FedBuff | | |
| ColRel | | |
| FedBalancer | | |
| Power-of-Choice | | |
| FairFedCS | | |

## Checks added during implementation

Placeholder for the checks added during implementation, as Ch3 3.4 asks. Every check made in this phase is added to the record started in Ch3 3.2. Filled in M5.

| Check | Mechanism or option | Result | Supporting run or page |
|---|---|---|---|

## Choice for Experiments 2 and 3

Placeholder for Yash's future decision at M5 (CP5): which mechanism is adapted for Experiments 2 and 3, or whether Experiment 2 runs for all three. The choice is recorded here and in [decisions.md](decisions.md) when made. No choice has been made yet.
