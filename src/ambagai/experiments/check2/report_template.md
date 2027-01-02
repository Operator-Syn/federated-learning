# Validation check 2: observed against assigned availability

**Result: {verdict}.** Seed {seed}, {conditions} scenarios, {n_stations} stations.
{trial}
{rules}

The limits are an assumption (plan chapter 15) that Yash accepted on December 27, 2026.

## How it is judged

Every scenario is drawn by the simulator's own code, only for more rounds than a run has. The share of
rounds each station was online is compared with its chance in Table 3.2.

A station's share always differs a little from its chance, by luck. The usual size of that difference is
the standard error:

```
standard error = sqrt( p x (1 - p) / {rounds} )
```

For a station with p = 0.5 that is 0.5 x 0.5 = 0.25, divided by {rounds:,}, and the root of the result:
{example_error:.4f}. A station is accepted up to {station_limit:g} of these, here
{station_limit:g} x {example_error:.4f} = {example_limit:.4f}. The limit is this wide because {n_stations} stations are judged at once, and
one of them is always the unluckiest.

Under S3 an offline station tends to stay offline, so each round says little that is new. The number of
S3 rounds that tell as much as one independent round is:

```
(1 + lambda) / (1 - lambda)
```

{sticky_example}

An outage should last L rounds on average (Eq 3.5; with lambda = 0 for the scenarios without long outages):

```
L = 1 / [ (1 - lambda) x p ]
```

Only outages that ended are counted, over all stations of a tier together.

All of this can be right while stations go offline together, which the simulator should not do. That shows in
how much the number of stations online changes from round to round. When no station depends on another, the
usual distance from its average is:

```
spread = sqrt( sum over the stations of p x (1 - p) )
```

100 stations with p = 0.5 have 50 online, give or take the root of 100 x 0.25 = 25, which is 5. If they all shared
one draw it would be 50, give or take 50. The spread found has to be within {spread:g}% of this one.

## Every scenario

{scenarios}

"Original rule" is the wording of issue #94: every station inside its own 99% interval, tiers within
{tier_limit:g} and outages within {outage:g}% of L. It often rejects a correct simulator. With {n_stations} stations at 99% each,
all of them are inside in only 0.99 x 0.99 x ... ({n_stations} times) = {all_inside:.0f}% of tries, and under S3 the
interval is too narrow, because it counts every round as new information. "Online per round" is the average
number of stations online with its spread, and "Independent" the spread it should have.

## Every tier

{tiers}

One seed uses the same random numbers in every scenario, so tiers with the same chance have the same row.

## Can this check fail?

These generators are wrong on purpose. Each is judged like the scenario it imitates, and has to be rejected.

{wrong}

![Observed against assigned availability]({figure})
