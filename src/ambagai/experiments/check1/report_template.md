# Validation check 1: federated against centralized training

**Result: {verdict}.** Seeds {seeds}, condition `{condition}`.
{trial}
{rules}

Chapter 3 (3.5.5) asks for the comparison and for large differences to be investigated. It sets no number and doesn't
say how long the pooled model trains. The limit of {tolerance:g} and the other rules are recorded in plan chapter 15.

## What is compared

Federated: scenario S0, all {n_stations} stations in every round, {rounds} rounds, {local_epochs} local passes, the score of
the last round. Pooled: the same model from the same first weights, trained on the records of all stations
together. Both are scored on the same validation months.

There are two ways to train both sides equally long. In this check **{judged}** decide. The other one is shown beside it.
In the study equal steps decide, so that the pooled model isn't judged after it has overfitted (Yash, December 27, 2026).

With **equal passes** every record is used equally often:

```
passes = rounds x local passes
```

That is {rounds} x {local_epochs} = {equal_passes} passes. With **equal steps** both models take the same number of
training steps. Stations train side by side and are averaged, so a round moves the model by the average of the
stations' steps, each weighted by its share of the records:

```
steps in a round = local passes x sum of [ n(s) / N x ceil( n(s) / 16 ) ]
```

Here that is {steps_per_round:.1f} steps in a round, and {rounds} x {steps_per_round:.1f} = {federated_steps:,.0f} in the whole run. The pooled model
takes {steps_per_pass} steps in one pass, so it gets there after {federated_steps:,.0f} / {steps_per_pass} = {exact_passes:.1f}, rounded {equal_steps} passes. With equal
passes it takes {equal_passes} x {steps_per_pass} = {pooled_steps:,} steps, {times:.0f} times as many.

## Both comparisons

{comparisons}

{seeds_table}

![Validation curves of both trainings]({figure})

## When the pooled model overfits

A model overfits when it keeps getting better at the months it trains on and worse at months it hasn't seen. So the
pooled model is scored on both after every pass. The scores are averages over the seeds. The validation trend is
the average over {neighbours} passes around each, because a single pass moves the score up and down.

{overfitting_table}

{overfitting}

![Pooled model in training and in validation]({training_figure})

The best pass is only shown. Using it would tune the pooled model on the validation months, which the federated
model isn't. No score of the test months is used in this check.

## The case that has to be exact

Stations differ from pooled training for good reasons: they take several steps before they are averaged, and
each weighs the demand levels by its own records. In this case both reasons are taken away. Every station takes
one step over all of its records, without class weights, and the average has to be the pooled step:

```
sum over s of [ n(s) / N x mean loss of s ] = mean loss of all N rows
```

After {exact_rounds} rounds played by the simulator the two models were {apart:.1e} apart, and they had moved by {moved:.3f}. That is
{share:.5f}% of the way, which is rounding. So choosing the stations, training them and averaging them is
done as it should be, and a gap above comes from how the training is spread, not from a mistake in these parts.

Would a mistake show? The same rounds were played with averages that are wrong on purpose:

{wrong}

## Settings and origin

{settings}
