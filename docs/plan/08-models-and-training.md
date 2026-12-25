# 08. Global Model and Local Training (modules `models`, `training`)

Source: Ch3 3.4.7, Table 3.3.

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

`models/params.py`: `get_params(model) -> list[np.ndarray]`, `set_params(model, params)`, arithmetic
helpers (add, subtract, scale) used by the aggregators, and `n_parameters` for the timing model's B.

## Local training (`training/local.py`)

- Optimizer: plain SGD, lr from config (0.01 start; tuned over 0.1, 0.01, 0.001).
- Local epochs E (2 start; tuned over 1, 2, 5); batch size 16; shuffle with the stream for (seed, station, round).
- Loss: cross-entropy with per-station class weights from that station's own training labels.
- A new optimizer each round (no optimizer state carried between rounds). `ASSUMPTION`.
- Returns the updated parameters, the number of training rows n(s) and the mean training loss.

Class weights (balanced weighting, `training/class_weights.py`):

```
weight(c) = n(s) / ( C(s) * n(s, c) )     for each class c present at station s
```

n(s) is the station's training rows, n(s, c) the rows of class c, and C(s) the number of classes present
at that station. A station with 200 rows, 3 classes present and 20 surge rows gives surge a weight of
200 / (3 x 20) = 3.33, while 170 usual rows give usual 200 / (3 x 170) = 0.39. Classes absent at the
station get weight 0 (they never appear in its loss). `ASSUMPTION` on the exact formula; Ch3 only says
class weights computed per station from its own labels.

## Centralized reference trainer (`training/centralized.py`)

Same model, same loss family (class weights from the pooled training labels), same optimizer, trained on
the pooled training rows of all 47 stations. Used for validation check 1. `ASSUMPTION`: epochs for the
centralized run are chosen so the number of gradient passes over the data is comparable to T x E of the
federated run with K = 47 (for example, the same number of epochs as T x E), with validation BA logged per epoch.

## Tuning (Ch3 3.4.10)

Done once with the baseline under S0. Grid: E in {1, 2, 5}, lr in {0.1, 0.01, 0.001}, hidden layers
(`ASSUMPTION` grid `[[32,16],[64,32],[128,64]]`), input window in {3, 6}. Choose by mean overall
validation BA at round T over the tuning seeds. The chosen values are then fixed for both approaches and
all scenarios. Batch size 16 is fixed. The model choice (MLP or LSTM) is compared the same way and
recorded in `docs/decisions.md`; Ch3 leaves this choice to the results chapter.

## Tests

- Forward pass shapes for both views; parameter round trip; averaging two copies of the same model returns it.
- Class weights on hand examples, including a station missing a class.
- One local epoch reduces training loss on a tiny separable fixture.
- Determinism: same stream gives byte-identical parameters.
