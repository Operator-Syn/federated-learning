# What every table and figure is for

This page leads from a research question of the thesis to the tables and figures that answer it, and from each of them to the measure
in Chapter 3 and the runs behind it. `ambagai results trace` reads the tables below and says when an output is missing here, or
when it does not lead back to its runs.

**State on January 2, 2027:** the tuning and the pilot are done. The tables of Experiments 1 to 3 and of the sensitivity runs are built and
were tried on small versions. Their results come with the full runs, after all milestones
([when](../docs/run-experiments.md#when-the-full-runs-start)). Until then their folders are missing here, and a trial lies in a
folder `trial` that Git leaves out.

## How to read this page

- **Output:** a table is a `.md` file to read and a `.csv` file with every digit. A figure is a `.pdf` for the thesis and a `.png` at 300 dpi.
- **Folder:** from `results/` on. `sensitivity_*` stands for the seven folders of the sensitivity runs.
- **Runs and settings:** where the runs are on the computer that made them, and the file with their settings. The exact runs, with the hash of
  their settings and of their model, are in the `.meta.json` file beside each output. It also has the hash of each file, so a changed number is noticed.
- **The heading above a table** names the research question, the objective and the part of it. The line below it leads to the row of
  that question in chapter 16 of the plan, with the modules and the settings in the code.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    NUMBER["A number in the thesis"]
    FIND["ambagai results trace --chapter<br/>finds the table that has it"]
    GUIDE(["This page:<br/>question, measure, command"])
    META(["The .meta.json beside the table:<br/>every run, with its hashes"])
    HERE{"Is the run folder<br/>on this computer?"}
    FOLDER(["Its folder in runs/<br/>round by round"])
    LIST(["results/run-summaries/<br/>the list of archived runs"])
    ZIP(["The archive of that experiment:<br/>summary, settings, code version"])

    NUMBER --> FIND
    FIND --> GUIDE
    FIND --> META
    META --> HERE
    HERE -->|"yes"| FOLDER
    HERE -->|"no"| LIST
    LIST --> ZIP

    classDef later fill:#fff1c2,stroke:#9a6700,color:#24292f
    class FIND,LIST later
```

Read it from the top. Yellow was not in the original plan. `--chapter` only says where a number stands. Nearly every number with up to three
decimals stands in some table, so it rarely notices a typing mistake: compare each place with the sentence yourself. The archives are not in the repository, because a summary has a value for each
station. The list has the hash of each one.

## RQ1: which mechanism suits the stations (SO1)

In chapter 16: [RQ1 mechanism best suited](../docs/plan/16-traceability.md#every-research-question-in-detail).

The answer is a review of papers, [`docs/mechanism_review.md`](../docs/mechanism_review.md), and no table of runs.

| Output | Folder | Shows | Measure, Chapter 3 | Runs and settings | Command |
|---|---|---|---|---|---|
| `check4` | `validation` | that F3AST, RBCS-F and E3CS behave as their papers say | validation check 4, 3.5.5 | no runs: made-up stations, drawn with the seed in the file; `configs/experiments/validation_check4.yaml` | `ambagai validate check4` |

## RQ2: how the stations differ (SO2)

In chapter 16: [RQ2 how counts, levels and gaps differ](../docs/plan/16-traceability.md#every-research-question-in-detail).

These files are made from the partner's records, so they stay on the computer and Git leaves them out.

| Output | Folder | Shows | Measure, Chapter 3 | Runs and settings | Command |
|---|---|---|---|---|---|
| `t_data_1_dataset_summary` | `tables` | T-data-1: the prepared dataset | Table 3.1, 3.3 | no runs: the prepared data, `configs/data/default.yaml` | `ambagai data report` |
| `t_data_2_class_shares` | `tables` | T-data-2: how many months of each demand level, for training, validation and test | demand level, 3.3.2, Eq 3.4 | no runs: the prepared data, `configs/data/default.yaml` | `ambagai data report` |
| `client_characterization` | `tables` | T-data-3: patients, demand levels and months without allocation of each station, with its tier. The plan calls the tiers T-tier; they are in here | 3.3.3 and 3.3.4, Table 3.2 | no runs: the prepared data, `configs/data/default.yaml` | `ambagai data report` |
| `check2` | `validation` | that the stations are online as often as the scenarios say | validation check 2, 3.5.5; Table 3.2, Eq 3.5 | no runs: drawn with the seed in the file; `configs/experiments/validation_check2.yaml` | `ambagai validate check2` |

## The settings of all experiments (SO3)

In chapter 16: [Settings fixed before any question](../docs/plan/16-traceability.md#every-research-question-in-detail).

They were fixed before any research question was looked at, with the baseline and the validation months only.

| Output | Folder | Shows | Measure, Chapter 3 | Runs and settings | Command |
|---|---|---|---|---|---|
| `T-tune` | `tuning/tables` | the 108 combinations of model and training settings, best first | overall validation BA, 3.4.10, Eq 3.18 | `runs/tuning/`, `configs/experiments/tuning.yaml` | `ambagai exp tuning` |
| `T-pilot` | `pilot/tables` | whether 150 rounds are enough | overall validation BA, 3.4.10, Eq 3.18 | `runs/pilot/`, `configs/experiments/pilot.yaml` | `ambagai exp pilot` |

## RQ3: how the baseline does when stations go offline (SO3 build, SO4(a))

In chapter 16: [RQ3 baseline under intermittency](../docs/plan/16-traceability.md#every-research-question-in-detail).

| Output | Folder | Shows | Measure, Chapter 3 | Runs and settings | Command |
|---|---|---|---|---|---|
| `T-exp1` | `exp1/tables` | the baseline in each scenario | participation rate, 3.5.1, Eq 3.17; balanced accuracy overall and by station, 3.5.2, Eq 3.18; round duration, 3.5.4, Eq 3.20 | `runs/exp1/`, `configs/experiments/exp1.yaml` | `ambagai results report --experiment exp1` |
| `T-exp1-tiers` | `exp1/tables` | how well each tier is predicted, and how many of its stations lack a level | balanced accuracy by station, 3.5.2, Eq 3.18 | `runs/exp1/`, `configs/experiments/exp1.yaml` | `ambagai results report --experiment exp1` |
| `T-exp1-paired` | `exp1/tables` | each scenario against S0, seed by seed | paired differences and tests, 3.5.5 | `runs/exp1/`, `configs/experiments/exp1.yaml` | `ambagai results report --experiment exp1` |
| `F-1` | `exp1/figures` | how the baseline learns, round by round | overall validation BA, 3.5.2, Eq 3.18 | `runs/exp1/`, `configs/experiments/exp1.yaml` | `ambagai results report --experiment exp1` |
| `F-2` | `exp1/figures` | how often each station took part, by tier | participation rate, 3.5.1, Eq 3.17 | `runs/exp1/`, `configs/experiments/exp1.yaml` | `ambagai results report --experiment exp1` |
| `F-3` | `exp1/figures` | how well each station is predicted, by tier | balanced accuracy by station, 3.5.2, Eq 3.18 | `runs/exp1/`, `configs/experiments/exp1.yaml` | `ambagai results report --experiment exp1` |
| `tau` | `.` | the threshold for the time to threshold, used by Experiment 3 | time to threshold, 3.5.3, Eq 3.19 | `runs/exp1/`, `configs/experiments/exp1.yaml` | `ambagai results all` |
| `check1` | `validation` | that federated and pooled training end close together | validation check 1, 3.5.5 | `runs/validation_check1/`, `configs/experiments/validation_check1.yaml` | `ambagai validate check1` |

## RQ4: which K and which participation floor (SO3 floor, SO4(b))

In chapter 16: [RQ4 configuration meeting the participation target](../docs/plan/16-traceability.md#every-research-question-in-detail).

| Output | Folder | Shows | Measure, Chapter 3 | Runs and settings | Command |
|---|---|---|---|---|---|
| `T-exp2` | `exp2/tables` | every combination of mechanism, K and floor, with whether every station reaches the target | participation rate against the target of 0.10, 3.5.1, Eq 3.17; overall validation BA, 3.5.2, Eq 3.18 | `runs/exp2/`, `configs/experiments/exp2.yaml` | `ambagai results report --experiment exp2` |
| `T-exp2-best` | `exp2/tables` | the best combination of each mechanism, the chosen one first | overall validation BA, 3.5.2, Eq 3.18 | `runs/exp2/`, `configs/experiments/exp2.yaml` | `ambagai results report --experiment exp2` |
| `F-4` | `exp2/figures` | accuracy and lowest participation over K and the floor | participation rate, 3.5.1, Eq 3.17; overall validation BA, 3.5.2, Eq 3.18 | `runs/exp2/`, `configs/experiments/exp2.yaml` | `ambagai results report --experiment exp2` |
| `exp2_choice` | `.` | the mechanism, K and floor that Experiment 3 compares | the rule of 3.5, Experiment 2 | `runs/exp2/`, `configs/experiments/exp2.yaml` | `ambagai results all` |
| `check3` | `validation` | that no online station behind the floor was left out while there was room | validation check 3, 3.5.5; participation floor, 3.4.5, Eq 3.12 | `runs/validation_check3/`, `configs/experiments/validation_check3.yaml` | `ambagai validate check3` |

## RQ5: when the adapted mechanism is better, and at what cost (SO4(c))

In chapter 16: [RQ5 when it outperforms, at what time cost](../docs/plan/16-traceability.md#every-research-question-in-detail).

| Output | Folder | Shows | Measure, Chapter 3 | Runs and settings | Command |
|---|---|---|---|---|---|
| `T-exp3-verdict` | `exp3/tables` | in which scenarios the mechanism outperforms the baseline | the outperform rule, 3.5, Experiment 3; tests, 3.5.5 | `runs/exp3/` and `runs/exp1/`, `configs/experiments/exp3.yaml` | `ambagai results report --experiment exp3` |
| `T-exp3` | `exp3/tables` | the difference in each measure and scenario, with its interval and its tests | all five measures, 3.5.1 to 3.5.4, Eq 3.17 to 3.20; tests, 3.5.5 | `runs/exp3/` and `runs/exp1/`, `configs/experiments/exp3.yaml` | `ambagai results report --experiment exp3` |
| `T-exp3-measures` | `exp3/tables` | all numbers of both approaches | all five measures, 3.5.1 to 3.5.4, Eq 3.17 to 3.20 | `runs/exp3/` and `runs/exp1/`, `configs/experiments/exp3.yaml` | `ambagai results report --experiment exp3` |
| `T-exp3-tiers` | `exp3/tables` | how well each tier is predicted under both approaches | balanced accuracy by station, 3.5.2, Eq 3.18 | `runs/exp3/` and `runs/exp1/`, `configs/experiments/exp3.yaml` | `ambagai results report --experiment exp3` |
| `F-1` | `exp3/figures` | how both approaches learn, round by round | overall validation BA, 3.5.2, Eq 3.18 | `runs/exp3/` and `runs/exp1/`, `configs/experiments/exp3.yaml` | `ambagai results report --experiment exp3` |
| `F-2` | `exp3/figures` | how often each station took part under both approaches | participation rate, 3.5.1, Eq 3.17 | `runs/exp3/` and `runs/exp1/`, `configs/experiments/exp3.yaml` | `ambagai results report --experiment exp3` |
| `F-3` | `exp3/figures` | how well each station is predicted under both approaches | balanced accuracy by station, 3.5.2, Eq 3.18 | `runs/exp3/` and `runs/exp1/`, `configs/experiments/exp3.yaml` | `ambagai results report --experiment exp3` |
| `F-5` | `exp3/figures` | what happens when the low tier is online less often | participation rate and balanced accuracy, 3.5.1 and 3.5.2, in scenario S4 of Table 3.2 | `runs/exp3/` and `runs/exp1/`, `configs/experiments/exp3.yaml` | `ambagai results report --experiment exp3` |
| `F-6` | `exp3/figures` | what the better participation costs in time | time to threshold, 3.5.3, Eq 3.19; round duration, 3.5.4, Eq 3.20 | `runs/exp3/` and `runs/exp1/`, `configs/experiments/exp3.yaml` | `ambagai results report --experiment exp3` |

## RQ5, does the answer hold: the sensitivity runs (SO4(c))

In chapter 16: [RQ5 when it outperforms, at what time cost](../docs/plan/16-traceability.md#every-research-question-in-detail).

| Output | Folder | Shows | Measure, Chapter 3 | Runs and settings | Command |
|---|---|---|---|---|---|
| `T-sens` | `sensitivity/tables` | every difference of Experiment 3 beside the seven variants: does its direction stay | all five measures, 3.5.1 to 3.5.4; robustness, 3.5.5 | `runs/exp1/`, `runs/exp3/` and the seven `runs/sensitivity_*/`; `configs/experiments/` has a file for each | `ambagai results all` |
| `T-sens-verdict` | `sensitivity/tables` | whether the outperform verdict stays | the outperform rule, 3.5; robustness, 3.5.5 | `runs/exp1/`, `runs/exp3/` and the seven `runs/sensitivity_*/`; `configs/experiments/` has a file for each | `ambagai results all` |
| `T-sens-flips` | `sensitivity/tables` | every finding that goes the other way in a variant, for the discussion | robustness, 3.5.5 | `runs/exp1/`, `runs/exp3/` and the seven `runs/sensitivity_*/`; `configs/experiments/` has a file for each | `ambagai results all` |
| `T-exp3-verdict` | `sensitivity_*/tables` | the verdict of Experiment 3 under one change | the outperform rule, 3.5; tests, 3.5.5 | `runs/sensitivity_*/`, `configs/experiments/` with the same name | `ambagai results all` |
| `T-exp3` | `sensitivity_*/tables` | the differences of Experiment 3 under one change | all five measures, 3.5.1 to 3.5.4, Eq 3.17 to 3.20; tests, 3.5.5 | `runs/sensitivity_*/`, `configs/experiments/` with the same name | `ambagai results all` |
| `T-exp3-measures` | `sensitivity_*/tables` | all numbers of both approaches under one change | all five measures, 3.5.1 to 3.5.4, Eq 3.17 to 3.20 | `runs/sensitivity_*/`, `configs/experiments/` with the same name | `ambagai results all` |
| `T-exp3-tiers` | `sensitivity_*/tables` | how well each tier is predicted under one change | balanced accuracy by station, 3.5.2, Eq 3.18 | `runs/sensitivity_*/`, `configs/experiments/` with the same name | `ambagai results all` |
| `T-late` | `sensitivity_round_noise_*/tables` | how often selected stations were too late or offline, in the two noise variants | round time and deadline, 3.4.9, Eq 3.15 and 3.16 | `runs/sensitivity_round_noise_*/`, `configs/experiments/` with the same name | `ambagai results all` |

## Names in the plan that are no file here

The plan calls the reports of the four validation checks T-val. They are `check1` to `check4` above, each below the question that it
supports.
