# Dividing the class-weighted loss

**In short:** section 3.4.7 trains the model with a class-weighted cross-entropy loss. It does not say what the
weighted losses of a batch are divided by. The code divides by the number of rows in the batch, so that the
class weights keep their effect in every batch.

**State:** built, and compared with the other way on the validation months.

**Decided by Yash, Dec 26, 2026:** divide by the rows. The dated entry is in `docs/decisions.md`.

## Why this needs a sentence in the thesis

A program for training has to turn the losses of a batch into one number, and there are two common ways to do it.
They give different models and different scores. Someone who repeats the study from section 3.4.7 alone could pick
the other way and get other numbers.

## How the loss works

### The class weights

Section 3.4.7 computes the weights at each station from its own training labels.

```
weight(c) = n(s) / ( C(s) x n(s, c) )
```

- `n(s)` is the number of training rows of station s.
- `n(s, c)` is how many of them have demand level c.
- `C(s)` is how many of the three levels occur at the station.

In plain arithmetic: multiply the number of levels by the rows of this level, and divide all rows of the station by
the result. A rare level gets a large weight.

Example with 200 made-up rows, 10 below usual, 170 usual and 20 surge:

```
below usual:  200 / (3 x 10)  = 200 / 30  = 6.67
usual:        200 / (3 x 170) = 200 / 510 = 0.39
surge:        200 / (3 x 20)  = 200 / 60  = 3.33
```

### The loss of a batch

```
loss = ( w1 x l1 + w2 x l2 + ... + wm x lm ) / m
```

- `m` is the number of rows in the batch, 16 or fewer.
- `l` is the cross-entropy of one row. It is large when the model gave the true level a low chance.
- `w` is the weight of that row's level.

In plain arithmetic: multiply the loss of each row by its weight, add the results, and divide by the number of rows.

Example with two rows, one with weight 3 and loss 0.5, the other with weight 1 and loss 0.1:

```
3 x 0.5 + 1 x 0.1 = 1.5 + 0.1 = 1.6
1.6 / 2 rows = 0.8
```

### The other way

The other way divides the same sum by the weights instead of the rows. It is what PyTorch does when nothing else is
asked for.

```
loss = ( w1 x l1 + w2 x l2 + ... + wm x lm ) / ( w1 + w2 + ... + wm )
```

In the example that is 1.6 / (3 + 1) = 1.6 / 4 = 0.4.

## Why the rows

- **The weights keep their effect in every batch.** Take a batch with only usual rows, weight 0.39, and a loss of 0.5
  for each of its 16 rows:

  ```
  by rows:     16 x 0.39 x 0.5 / 16          = 0.39 x 0.5 = 0.195
  by weights:  16 x 0.39 x 0.5 / (16 x 0.39) = 0.5
  ```

  Divided by the weights, the 0.39 cancels, and these common rows count in full. This is not a rare case. About
  85 in 100 training rows are usual, so in a batch of 16 drawn from all of them the chance of only usual rows is
  0.85 multiplied by itself 16 times, about 0.07, or 7 in 100 batches.
- **The loss is not inflated.** At each station the weights add up to its number of rows. In the example above:
  10 x 6.67 + 170 x 0.39 + 20 x 3.33 = 200, apart from rounding. A row weighs 1 on average.
- **It was chosen on the validation months only.** The test months were not used.
- **It is the same for every approach.** The baseline and the three mechanisms use one loss, so the choice favours
  none of them.

The cost: a single rare row with a large weight makes a larger step than other rows. No training run in the
comparison below broke down because of it.

## The comparison

Balanced accuracy on the pooled validation records, averaged over the last 20 of 150 rounds and over 10 seeds:

| Learning rate | By rows | By weights | Difference (95% interval) |
|---|---|---|---|
| 0.1 | 0.670 | 0.648 | 0.021 +- 0.010 |
| 0.01 (the starting value) | 0.722 | 0.688 | 0.034 +- 0.013 |
| 0.001 | 0.554 | 0.520 | 0.034 +- 0.014 |

- The runs used the baseline under scenario S2 with K = 10, two local epochs and the perceptron. Both ways had the
  same seeds, stations and first weights.
- They came from a separate simulation, written to check this code, which is not in the repository.

## Limitations

- **Few below-usual months.** The validation months hold 23 below-usual rows, so one row more or less moves that
  recall by 1 / 23 = 0.04.
- **No clear gap in the last round alone.** The thesis reports the model of the last round. There the difference at
  0.01 is 0.014 +- 0.033, which can also be zero.
- **One approach and one scenario.** The comparison did not cover the other mechanisms or scenarios.
- **Not a general rule.** The numbers support the choice for this study. They do not show that dividing by the rows
  is always better.

## Draft text for the thesis

**DRAFT. For Yash to reword.**

### Section 3.4.7, after the sentence on the class-weighted cross-entropy loss

> In each batch, the loss of every record is multiplied by the weight of its demand level, and the sum is divided by
> the number of records in the batch. This keeps the weights working even in a batch where all records have the same
> level, and the choice was made on the validation months before any testing.

## Sources

| Claim | Source the thesis already cites for it |
|---|---|
| The model must train with class weights, because surge and below-usual months are rare | Ogier du Terrail et al. (2023), in section 3.4.7 |
| The formula of the class weights | **No source.** The thesis says only that they are computed at each station |
| Dividing by the number of rows | **No source.** A choice by the researchers, supported by the comparison above |

The draft text gives no citation for the last two.

## How to try the other way

The setting is one word. This shows the settings of a run that divides by the weights:

```bash
uv run ambagai config show --experiment exp1 --set train.loss_reduction=weights
```

The comparison can be repeated with this repository once the round loop of M3 is in.

## Where it is in the code

| Part | Place |
|---|---|
| The loss of a batch | `batch_loss` in `src/ambagai/training/sgd.py` |
| The two divisors | `src/ambagai/training/loss_divisors.py` |
| Class weights | `src/ambagai/training/class_weights.py` |
| Setting | `train.loss_reduction` in `configs/base.yaml` |
| Tests | `tests/test_local_training.py`, `tests/test_class_weights.py` |
| Plan | `docs/plan/08-models-and-training.md`, "Dividing the loss of a batch" |
