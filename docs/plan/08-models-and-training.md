# 08. Global Model and Local Training (modules `models`, `training`)

Source: Ch3 3.4.7, Table 3.3.

## What one station does with the global model

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    GLOBAL["Global model<br/>of this round"]
    ROWS["Its own records<br/>training/stations.py"]
    WEIGHTS["Rare levels count more<br/>training/class_weights.py"]
    EPOCHS["E passes over its records<br/>training/sgd.py"]
    LOSS["Loss divided by the rows<br/>training/loss_divisors.py"]
    BACK(["Sent back: the model, its<br/>number of rows, its losses"])

    GLOBAL --> EPOCHS
    ROWS --> EPOCHS
    ROWS --> WEIGHTS
    WEIGHTS --> LOSS
    LOSS --> EPOCHS
    EPOCHS --> BACK

    classDef later fill:#fff1c2,stroke:#9a6700,color:#24292f
    class LOSS later
```

Read it from the top. The records and the class weights never leave the station. The chosen model is the MLP with
layers of 64 and 32 (`models/mlp.py`); the LSTM is `models/lstm.py`. What the loss is divided by is yellow because Ch3
3.4.7 leaves it open: Yash chose the number of rows.

## Criteria the model must meet (Ch3 3.4.7)

1. Combinable by averaging parameters (Eq 3.6, 3.11).
2. Suits short input windows (3 or 6 months).
3. Handles intermittent records (steady months broken by months with none).
4. Trains with class weights (surge and below usual are rare).
5. Small enough to keep simulated rounds short.

Gradient boosted trees fail criterion 1, so they are not a federated option. `ASSUMPTION`: an optional
centralized gradient boosting run (scikit-learn `HistGradientBoostingClassifier`) may be added later as a
reference point in the discussion only; it is not part of any experiment.

## Options (registry `models.name`)

| Name | Architecture | Input view |
|---|---|---|
| `mlp` (default) | Linear(d_in, 64) -> ReLU -> Linear(64, 32) -> ReLU -> Linear(32, 3); softmax at inference | flat |
| `lstm` | LSTM(step_features, 32, 1 layer) over W steps -> concat(last hidden, static features) -> Linear(., 3) | sequence |

Hidden sizes come from config (`model.mlp.hidden`, tuned on validation; Table 3.3 starts at 64 and 32).
No batch normalization (running statistics complicate parameter averaging). Initialization uses the model
init stream so both approaches start from identical weights within a seed.

The input sizes come from the built features (`models/inputs.py`, `InputShape.from_feature_meta`), and
`models/build.py` builds the configured model. With the 83 flat inputs of a 3-month window the MLP has
83 x 64 + 64 = 5,376, then 64 x 32 + 32 = 2,080, then 32 x 3 + 3 = 99, together 7,555 parameters. The LSTM,
with 13 fields per month and 48 static features, has 6,259.

`models/params.py`: `get_params(model) -> list[np.ndarray]`, `set_params(model, params)`, arithmetic
helpers (`add`, `subtract`, `scale`) used by the aggregators, `is_finite` for checking a returned update,
`params_hash` for comparing two runs exactly, and `count_parameters` for the timing model's B.

## Local training (`training/local.py`)

- Optimizer: plain SGD, lr from config (0.01 start; tuned over 0.1, 0.01, 0.001).
- Local epochs E (2 start; tuned over 1, 2, 5); batch size 16; shuffle with the stream for (seed, station, round).
- Loss: cross-entropy with per-station class weights from that station's own training labels, divided as
  `train.loss_reduction` says (see below).
- A new optimizer each round (no optimizer state carried between rounds). `ASSUMPTION`.
- Returns the updated parameters, the number of training rows n(s) and the mean training loss.
- A station without training rows returns the global model unchanged with n(s) = 0. An update that ran away to
  NaN or infinity is returned as it is, so the round loop can see it and keep it out of the average;
  `set_params` refuses such values, so the global model never holds one.
- Records are checked when they are loaded (`training/examples.py`): a missing or infinite input, or a label
  that is not 0, 1 or 2, stops the run with the station and the row.

Class weights (balanced weighting, `training/class_weights.py`):

```
weight(c) = n(s) / ( C(s) * n(s, c) )     for each class c present at station s
```

n(s) is the station's training rows, n(s, c) the rows of class c, and C(s) the number of classes present
at that station. A station with 200 rows, 3 classes present and 20 surge rows gives surge a weight of
200 / (3 x 20) = 3.33, while 170 usual rows give usual 200 / (3 x 170) = 0.39. Classes absent at the
station get weight 0 (they never appear in its loss). `ASSUMPTION` on the exact formula; Ch3 only says
class weights computed per station from its own labels.

### Dividing the loss of a batch (`train.loss_reduction`)

Ch3 3.4.7 asks for a class-weighted loss and does not say what the weighted sum is divided by. Both ways are
built, and Yash chose `rows` on Dec 26, 2026. The reasons and draft text for the thesis are in
`docs/thesis-additions/class-weighted-loss.md`.

```
rows:     loss = ( w1 * l1 + w2 * l2 + ... ) / number of rows in the batch
weights:  loss = ( w1 * l1 + w2 * l2 + ... ) / ( w1 + w2 + ... )
```

Here l is a row's cross-entropy and w the weight of its class. Two rows with weights 3 and 1 and losses 0.5
and 0.1 add up to 1.5 + 0.1 = 1.6, which is 1.6 / 2 = 0.8 by rows and 1.6 / 4 = 0.4 by weights.

- By rows, a row counts the same whichever rows share its batch. A rare row with a large weight therefore
  makes a larger step than a normal one.
- By weights (PyTorch's own mean), steps stay even, but in a batch with a single class the weights cancel:
  such a batch counts as if it were not weighted.

Compared on Dec 26 with a separate simulation of the baseline under S2 (K = 10, 150 rounds, E = 2, 10 paired
seeds), pooled validation balanced accuracy averaged over the last 20 rounds:

| Learning rate | By rows | By weights | Difference (95% interval) |
|---|---|---|---|
| 0.1 | 0.670 | 0.648 | 0.021 +- 0.010 |
| 0.01 (default) | 0.722 | 0.688 | 0.034 +- 0.013 |
| 0.001 | 0.554 | 0.520 | 0.034 +- 0.014 |

No update ran away in these runs. The limits: one mechanism and one scenario, few below-usual validation
rows, and the score of the last round alone differs less clearly (0.014 +- 0.033 at 0.01).

## Centralized reference trainer (`training/centralized.py`)

Same model, same loss family (class weights from the pooled training labels), same optimizer, trained on
the pooled training rows of all 47 stations. Used for validation check 1. It trains for T x E epochs, so that every
record is used as often as in the federated run with K = 47: 150 rounds of 2 local epochs are 300. The loss and the
balanced accuracy on the training and on the validation records are kept after every epoch. After that many epochs the
model overfits, so check 1 judges an earlier point of the same training: the epoch after which it has taken as many
steps as the federated run (`validation.check1_judged`, decided by Yash on Dec 27; chapter 15, "How long the pooled model
of check 1 trains"). The batches are shuffled with `streams.local(47, 0)`, the position after the last station, which
no station uses.

## Tuning (Ch3 3.4.10)

Done once with the baseline under S0. Grid: E in {1, 2, 5}, lr in {0.1, 0.01, 0.001}, hidden layers
(`ASSUMPTION` grid `[[32,16],[64,32],[128,64]]` for the MLP and one layer of 16, 32 or 64 units for the
LSTM), input window in {3, 6}. Choose by mean overall
validation BA at round T over the tuning seeds. The chosen values are then fixed for both approaches and
all scenarios. Batch size 16 is fixed. The model choice (MLP or LSTM) is compared the same way, in the same
list, and recorded in `docs/decisions.md`; Ch3 leaves this choice to the results chapter.

- **Size:** 54 combinations for each model, 108 in all, with 3 seeds each: 324 runs.
- **Ties (`ASSUMPTION`):** the model with fewer parameters, then fewer local epochs, then the shorter window.
- **Same records:** both input windows have to be scored on the same validation rows. The plan compares the
  rows before the first run and stops when they differ. In the study's data they are the same 2,058 rows.
- **Test months:** the choice is made by a module that has no function for reading a test score, and no
  tuning table, log line or message shows one.
- **How sure the choice is:** one of the 23 below-usual validation rows is 1/23 of that level's recall, and
  the recall is a third of the score, so a single row moves it by 1/23/3 = 0.014. Read a difference below
  about 0.03 as noise. The rule still takes the highest mean, because it was fixed before the first run.

`ambagai exp tuning` runs it and `ambagai exp tuning --freeze` also writes the chosen values, with the median
bandwidth that follows from them (Q7 in chapter 15), into `configs/base.yaml` and the reason into
`docs/decisions.md`. The tuning overlay names the starting values itself, so freezing does not turn finished tuning runs into runs
of another condition.

## Tests

- Forward pass shapes for both views; parameter round trip; averaging two copies of the same model returns it.
- Class weights on hand examples, including a station missing a class.
- One local epoch reduces training loss on a tiny separable fixture.
- Determinism: same stream gives byte-identical parameters.
