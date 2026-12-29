# Validation check 3: is the participation floor kept?

**Result: {verdict}.** {mechanism} with a floor of {rho:g}, scenario {scenario}, K = {places}, {rounds} rounds, seeds {seeds}.
{trial}
{rules}

## How it is judged

The floor promises something in every round t. Let c be how often a station was selected before that round. An
online station is behind the floor when

```
c < rho x t
```

With rho = {rho:g} at round {example_t} that is {rho:g} x {example_t} = {example_due:g}, so an online station with fewer than {example_due:g} selections is
behind. With at most K = {places} stations behind, all of them have to be selected. With more than {places}, there is no place for
everyone, and the {places} with the fewest selections go first.

This check does not ask the floor what it did. It takes who was online from the simulator's own matrix
(`availability.npy`) and who was selected from the round table (`rounds.parquet`), counts c itself, and works out who was
behind in every round. Only after that is the result compared with what the floor wrote about itself.

## Every run

{runs}

- **Left out** and **Passed over:** rounds that break the rule, with room for everyone behind and without it.
- **More than K behind:** rounds in which somebody behind had to wait, because there were more of them than places. Chapter 3
  allows this, so it is reported and not judged. It happens at the start, when nearly every station still has to be
  selected for the first time, and when many stations reach the next whole selection together.
- **Order mattered:** those of them in which the waiting stations were not all equally far behind. Only there can a
  wrong order be seen in a real run. The planted mistakes below test the order in any case.
- **Places through the floor:** the share of all selections that went to stations behind the floor, whether or not the
  mechanism would have taken them too.
- **Ended below the floor:** stations with fewer than rho x T = {rho:g} x {rounds} = {due_at_end:g} selections at the end. The floor
  can only select who is online, so a station that is hardly ever online may end below it.

## Can this check fail?

These floors are wrong on purpose. Each selects again in the {replay_rounds} rounds of the first seed with K = {replay_places} and rho = {replay_rho:g}, and has
to be rejected. The last {cut_stations} stations are taken offline until round {cut_to}, {back_stations} of them are back for round {back_round} alone, and
everybody is online in the round after the outage. Some mistakes only show then, because more stations are behind than there are
places and some of them are further behind than others. The numbers are the rounds in which each rule was broken.

{wrong}

The same replay with the right floor is {right}.

![How many stations are behind, and what the floor gives them]({figure})
