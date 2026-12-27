# What the tuning chose, and what it means for the text

**In short:** the tuning of section 3.4.10 is done. It picks the perceptron with 64 and 32 units, an input window of
6 months, 2 local epochs and a learning rate of 0.01. A single sentence in 3.4.7 does not fit the sizes of the two
models, and 3.4.9 still has a gap to fill.

**State:** run on December 27, 2026 on the real records. The validation months decided. No test month was read.

**Not decided by Yash yet:** the three LSTM sizes, which the thesis does not name.

## Where it touches the thesis

| Section | What it says now | What changed |
|---|---|---|
| 3.4.7 | The LSTM "is larger than the perceptron, so local training takes longer in each round" | It depends on the sizes. The chosen perceptron has 8,323 parameters and the best LSTM 6,259 |
| 3.4.9 | The medians of speed and bandwidth are "[values to be set]" | Time per sample 1, bandwidth 87.2, in arbitrary units |
| Table 3.3 | Window, hidden layers, E and learning rate are "tuned on validation months" | The chosen values are in the next section. The table names no sizes for the LSTM |
| Results chapter | Which model is used, and why | The numbers below, with how close the others are |

## What was run

Every combination ran three times (seeds 0, 1 and 2) with the baseline under S0, K = 10 and 150 rounds.

```
2 models x 3 sizes x 2 windows x 3 values of E x 3 learning rates = 108 combinations
108 x 3 seeds = 324 runs
```

The sizes were 32/16, 64/32 and 128/64 for the perceptron, and one layer of 16, 32 or 64 units for the LSTM
(assumed). The rule was fixed before the first run: the highest mean balanced accuracy on the validation months
after round 150.

## What came out

| Rank | Model | Window | E | Learning rate | Parameters | Mean score | Standard deviation |
|---|---|---|---|---|---|---|---|
| 1 | Perceptron 64/32 | 6 | 2 | 0.01 | 8,323 | 0.736 | 0.025 |
| 2 | Perceptron 128/64 | 6 | 2 | 0.01 | 20,739 | 0.733 | 0.016 |
| 3 | Perceptron 64/32 | 6 | 1 | 0.1 | 8,323 | 0.729 | 0.003 |
| 4 | Perceptron 32/16 | 6 | 2 | 0.01 | 3,651 | 0.728 | 0.005 |
| 9 | LSTM 32 (the best LSTM) | 3 | 5 | 0.01 | 6,259 | 0.723 | 0.027 |
| 10 | Perceptron 64/32 (the starting values) | 3 | 2 | 0.01 | 7,555 | 0.722 | 0.005 |

All 108 rows are in `results/tuning/tables/T-tune.md`.

### How sure the choice is

The validation months have only 23 below-usual records. The score is the average of three recalls, so one of those
records moves it by this much:

```
(1 / 23) / 3 = 0.014
```

In plain arithmetic: one record is 1/23 = 0.043 of its level, and a level is a third of the score, so 0.043 / 3 = 0.014.
A difference of about two such records, 0.03, is therefore read as noise.

- 21 other combinations are less than 0.03 behind the first. Two of them are LSTMs.
- The records cannot tell a window of 6 from one of 3, the three perceptron sizes from each other, or the best
  perceptron from the best LSTM.
- They do tell that a learning rate of 0.001 is too small for 150 rounds: the best such combination reached 0.664.
- With only the 32-unit LSTM in the list, the result is the same: it is the best LSTM either way.

The rule still decides, because it was fixed beforehand. The text should not say that the perceptron is better.

### The bandwidth

Yash decided on December 26 that training and upload take equal time at a typical station. That fixes the bandwidth:

```
bandwidth = model size / (training rows x E x time per sample)
```

In plain arithmetic, with 8,323 parameters of 4 bytes each and 191 training rows:

```
8,323 x 4       = 33,292 bytes
191 x 2 x 1     = 382 time units of training
33,292 / 382    = 87.2
33,292 / 87.2   = 382 time units of upload
```

### The number of rounds

Section 3.4.10 raises T when the validation score is still rising at round 150. Ten more runs with the chosen
settings gave a mean of 0.7254 over rounds 126 to 135 and 0.7257 over rounds 141 to 150. The rise is 0.0003, less than
the assumed limit of 0.005, so T stays 150.

### Does the model overfit?

A model overfits when it goes on getting better on the months it trains on while it gets no better, or worse, on
months it has not seen. Yash asked for this check on December 27; the original plan has none. The ten pilot runs
were played again up to round 300, and the model was scored on the pooled training months and the pooled validation
months after every round. The first 150 rounds end at the same models as the pilot. Each line averages ten rounds and ten seeds.
The loss counts every demand level the same.

| Rounds | Score, training | Score, validation | Training minus validation | Loss, training | Loss, validation |
|---|---|---|---|---|---|
| 41 to 50 | 0.625 | 0.640 | -0.015 | 0.753 | 0.723 |
| 91 to 100 | 0.709 | 0.719 | -0.010 | 0.679 | 0.681 |
| 116 to 125 | 0.721 | 0.726 | -0.005 | 0.648 | 0.663 |
| **141 to 150** | **0.725** | **0.726** | **-0.001** | **0.636** | **0.666** |
| 191 to 200 | 0.740 | 0.732 | 0.007 | 0.598 | 0.654 |
| 241 to 250 | 0.746 | 0.725 | 0.021 | 0.579 | 0.666 |
| 291 to 300 | 0.756 | 0.727 | 0.029 | 0.559 | 0.672 |

- **At round 150 there is no sign of it.** The model scores the same on both sets, and the validation score has not
  fallen before the end.
- **From about round 200 it starts.** The training score goes on rising and the validation score stays where it is, so
  the gap grows to 0.029 at round 300. The validation score is 0.732 around round 200 and 0.727 around round 300, which is
  within the noise, so more rounds would add overfitting and no clear gain.
- The loss shows it a little earlier: from round 100 on it falls faster on the training months than on the validation
  months.

The other settings were checked too, from the saved final models of all 324 tuning runs. Each line averages 18 runs, which
are three sizes, two windows and three seeds. These are the lines with the largest gaps, and the one the choice is from:

| Model | E | Learning rate | Score, training | Score, validation | Training minus validation |
|---|---|---|---|---|---|
| Perceptron | 5 | 0.1 | 0.629 | 0.550 | 0.078 |
| LSTM | 5 | 0.1 | 0.720 | 0.653 | 0.067 |
| LSTM | 2 | 0.1 | 0.743 | 0.678 | 0.065 |
| Perceptron | 2 | 0.1 | 0.713 | 0.656 | 0.057 |
| LSTM | 1 | 0.1 | 0.730 | 0.676 | 0.054 |
| Perceptron | 5 | 0.01 | 0.749 | 0.719 | 0.030 |
| **Perceptron** | **2** | **0.01** | **0.728** | **0.729** | **-0.001** |

So the settings that overfit are the ones that train hard in each round: a high learning rate with many local epochs. The
rule looks at the validation months, so it did not pick one of them.

There is a second kind: the choice itself can fit the validation months, because the best of 108 combinations is
partly the luckiest. The chosen settings had a mean of 0.736 with the three tuning seeds. The seven other seeds of the pilot gave
0.718, and all ten together 0.723. So 0.736 is too high as an estimate, and the text should give 0.723. The test months
were not used for any choice, so the results on them are not affected by this.

## How to repeat it

```bash
uv run ambagai data build
uv run ambagai exp tuning
uv run ambagai exp pilot
uv run python scripts/measure_overfitting.py --rounds 300
uv run python scripts/measure_overfitting.py --finished tuning
```

The tuning takes about an hour with four runs at a time. The tables go to `results/tuning/tables/` and
`results/pilot/tables/`.

## Limitations and assumptions

- Three seeds are few. The standard deviation of the first combination, 0.025, is larger than its lead.
- The LSTM sizes, the noise limit of 0.03 and the limit of the pilot are assumptions
  (`docs/plan/15-assumptions-and-open-questions.md`, 2026-12-27).
- The validation months serve the tuning, the pilot, tau and the choice in Experiment 2. Both approaches get the same
  treatment, but a validation score is never the performance to report. The test months are for that.
- The simulated time per sample is the same for both models. On the computer that ran the tuning, an LSTM with 32
  units took about three times as long as the perceptron, although it has fewer parameters.

## Draft text

> **Draft, for Yash to reword.**
>
> **3.4.7, in place of "It is larger than the perceptron, so local training takes longer in each round":** It works
> through the window month by month, so local training takes longer in each round even when it has fewer parameters
> than the perceptron.
>
> **3.4.9, for the medians:** The median time per sample is 1 and the median bandwidth is 87.2, both in arbitrary
> units. With these values a typical station with 191 training records spends as long on training as on uploading.
>
> **Results, on the choice of model:** The perceptron with 64 and 32 units, a window of six months, two local epochs and a
> learning rate of 0.01 had the highest mean balanced accuracy on the validation months (0.736 over three seeds). The best LSTM
> reached 0.723 with the same seeds. The difference is smaller than what two below-usual records can change, so we used the perceptron because of
> the rule we had set and not because it was clearly better. With ten seeds the perceptron reached 0.723.
>
> **Results, on overfitting:** After 150 rounds the model scored 0.725 on the training months and 0.726 on the validation months,
> so we saw no overfitting. When we let it train to round 300, the training score rose to 0.756 while the validation score
> stayed at 0.727.

## Sources

None. Every number comes from the runs of this project.
