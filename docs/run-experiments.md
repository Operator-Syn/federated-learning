# Running an experiment on your own computer

From `git pull` to the finished tables, with Experiment 1 as the example and [Experiment 2](#experiment-2) after it. To do all three
in one go, read steps 1 to 7 once and then follow [All three experiments](#all-three-experiments-one-after-the-other). [The
sensitivity runs](#the-sensitivity-runs) come after them, with the same code. Written for Linux; the package line in step 1
is for Garuda and other Arch systems. The experiments use the Flower engine, which has no Windows version for
Python 3.13, so on Windows run them inside WSL.

Run every command from the `federated-learning` folder.

## When the full runs start

The official full runs come after all milestones are done (Yash, January 2, 2027; [the list](plan/13-milestones-and-checkpoints.md#full-runs-still-owed)).
Nothing before that needs them, so there is no hurry to start one.

1. **When the last milestone is done, pull once.** That is the line below.
2. **Then don't pull again until all of them are done and checked:** Experiments 1, 2 and 3 and the seven sensitivity runs, also when they
   take several days. All of them then come from one version of the code ([why](#pull-only-before-the-first-experiment)).

To try something earlier, use a small version, as at the end of [All three experiments](#all-three-experiments-one-after-the-other). Its
tables are marked as a trial. A full run that was started too early is not lost, but it may have to be done again with the final code.

## In short

One line to get the newest code, [only before the first of the three experiments](#pull-only-before-the-first-experiment):

```bash
git switch main && git pull && uv sync --locked --extra dev
```

Then four commands, and the second one can be stopped and started as often as you like:

```bash
uv run ambagai data build
systemd-inhibit --what=sleep:handle-lid-switch uv run ambagai exp exp1
uv run ambagai results check exp1
uv run ambagai results report --experiment exp1
```

## 1. Get ready

With a clone and the dataset folder in place, get the newest code. Leave this out when you have already begun with another of
the three experiments ([why](#pull-only-before-the-first-experiment)):

```bash
git switch main
git pull
uv sync --locked --extra dev
```

Then build the data. When nothing has changed, this only takes a moment:

```bash
uv run ambagai data build
```

The build has to end with `checks: 48 passed, 0 failed`. It is needed again after the tuning, because the input window
of 6 months is part of the prepared data. A run that finds older data stops and says so.

Without a clone, first install the tools with `sudo pacman -S --needed git uv make` and follow "Working in this
repository" in the [README](../README.md).

Look at the plan before you start it. This line runs nothing:

```bash
uv run ambagai exp exp1 --dry-run
```

It ends with `8 conditions, 80 runs, 0 of them done`.

### Pull only before the first experiment

Experiments 1, 2 and 3 and the sensitivity runs are compared with each other, so all their runs have to come from one version of the code. `ambagai results verify`
looks at that at the end and doesn't pass otherwise. So, whichever experiment you begin with:

- **Before the first one,** and after the last milestone, pull as above. Runs from earlier tries don't count as begun.
- **From then on, don't pull** and don't switch to `main` until all three and the sensitivity runs are done and checked, also when that is days later.
- **Sending results in between is fine.** Step 7 puts them on a branch. Stay on that branch for the next experiment: on
  `main` the files it reads, `results/tau.json` and `results/exp2_choice.json`, would be gone again.

If it happened anyway: [When the runs come from different versions](#when-the-runs-come-from-different-versions).

## 2. Start it

```bash
systemd-inhibit --what=sleep:handle-lid-switch uv run ambagai exp exp1
```

The first part keeps the laptop awake while the command works, also with the lid closed. Leave the power cable in, and
give a closed laptop some air. Without `systemd-inhibit` the command works too: the laptop then sleeps when you close the lid, and
the runs go on when it wakes up.

**How many runs at once.** The command decides from the cores and the free memory, about 2 GB for each run. With 8
cores and 11 GB free it does 4 at a time. Close the browser first if you want more. To set the number
yourself, add `--workers 3`. It changes the time and no result.

**How long.** On the cloud computer where this was measured, with 4 cores, four runs of 150 rounds took about a minute
together. All 80 are then about 20 to 25 minutes. Your laptop can be faster or slower.

**Leave the code alone meanwhile.** Don't pull and don't edit files under `src/` or `configs/` before the runs of all three
experiments and the sensitivity runs are done. They would come from different versions of the code, and the command warns about that at the end.

## 3. See how far it is

The screen shows a line for every finished run:

```
ambagai: run 12 of 80: S2, seed 1: validation balanced accuracy 0.721
```

In a second terminal, the line from step 1 counts the finished runs of every scenario:

```bash
uv run ambagai exp exp1 --dry-run
```

## 4. Stop it, and go on

Press Ctrl+C once and wait a few seconds. To go on, give the same command as in step 2 again.

A finished run is never lost and never done twice. That also holds after a crash, an empty battery or a closed terminal.
A run that was in the middle goes on too. After Ctrl+C or a closed terminal it goes on with the round it was in. After a
crash or an empty battery, and after any stop on Windows, it goes on from its last saved point, so it does at most ten
rounds again, which takes a few seconds. The results are the same as without a stop. If you pull new code in between, the
finished runs still count, and a run that was in the middle starts from its first round. Its log says why. A picture of
all this is in [chapter 09](plan/09-fl-engine.md) of the plan, under "Saved points of a run".

After a crash or `kill -9` on Linux, up to 220 MB per run can stay in use by two helpers of Ray. When no experiment is
going, `uv run ray stop --force` removes them.

## 5. What the messages mean

| Message | Meaning | What to do |
|---|---|---|
| `... failed: ...` | A run stopped with an error. It gets a second try after all the others | Nothing yet |
| `runs are not finished` at the end | Some runs failed twice. No table is written | Give the same command again. If the same runs fail again, send the log (step 7) |
| `runs again, its folder is now damaged_seed_3_1` | A file of that run was cut off or changed. The message names the file | Nothing, the run is done again. The old folder is kept beside the new one |
| `runs again, its folder is now skipped_station_seed_3_1` | A station failed twice in a round and was left out. The run may not count | Nothing, the run is done again |
| `another plan is already running this experiment` | The command is already going in another terminal | Use that one |
| `only ... MB are free` | The disk is nearly full. 80 runs need about 35 MB, the rest is a reserve | Make room and give the same command again |
| `finished runs used another build of the prepared data` | The data was built again from other workbooks | Put the same dataset folder back and build again |
| `the runs come from 2 versions of the code` or `2 kinds of processor` | The runs may not be comparable | For processors read step 6, for the code [When the runs come from different versions](#when-the-runs-come-from-different-versions) |

When everything is done, the last lines give the threshold tau, the file it is in and the log. The exit status is 0.

## 6. One comparison, one computer

All runs that are compared with each other have to come from the same computer: all 8 scenarios with all 10 seeds. Processors add up numbers in
slightly different ways. The last digits of a model then differ, and after 150 rounds a prediction can differ too.
So don't split the seeds between two laptops, and don't add the runs from the cloud trial.

This also means that your model hashes need not be the ones in `docs/decisions.md`. Your scores should be close to
them: the baseline under S2 with seed 0 has 0.721 on the validation months there.

**Ten seeds, no more and no fewer.** The study plans ten (Ch3 3.4.10 and 3.5.5), and only those give results and tau. Any
other list, a longer one too, makes a trial. The tables now say what is significant, and seeds that are added after a
look can turn a "no" into a "yes" by luck.

If you already ran more than ten, nothing is lost. Use the commands without `--set`: they take the ten planned seeds, and
the log names the runs that are left out. To look at an eleventh seed anyway:

```bash
uv run ambagai exp exp1 --set "exp.seeds=[0,1,2,3,4,5,6,7,8,9,10]"
uv run ambagai results report --experiment exp1 --set "exp.seeds=[0,1,2,3,4,5,6,7,8,9,10]"
```

Only the runs of the new seed are done, and the tables go to `results/exp1/trial/`.

## 7. The check, the tables, and what to send back

First ask whether everything is there:

```bash
uv run ambagai results check exp1
```

It trains nothing and takes less than a minute for 80 runs. The last lines are the answer:

| It says | Meaning |
|---|---|
| `passed: the full set is complete` | Go on with the tables |
| `passed as a small version only` | All runs that you asked for are there, but the settings, such as the seeds, are not the experiment's own. The lines below name them. The tables are a trial |
| `the check did NOT pass` | The lines above name the runs and say what to do |

| Word | Meaning | What to do |
|---|---|---|
| `missing` | The run was not done, or stopped half way | Give the command of step 2 again |
| `damaged` | A file of the run is gone, cut off or changed, or the run is from an older version and lacks a measure. The line names it | The same. The run is done again and the old folder is kept |
| `incomplete` | A station failed twice and was left out | The same |
| `outdated` | The run read another build of the prepared data | Put the same dataset folder back and build again, or move those run folders away and give the command of step 2 again |
| `not comparable` | Runs with the same seed did not meet the same stations, speeds or first model, or some runs have other station tiers | Draw no conclusion and send the log |
| `unusable extra folder` | A run was copied or renamed inside `runs/` | Move that folder out of `runs/exp1` |
| `left out` | Finished runs with other seeds or settings | Nothing, they can stay |

If you gave `--set` for the runs, give the same values to the check. Then make the tables. This command makes the check once more by
itself, stops at damaged runs, and marks the tables as a trial when something is missing:

```bash
uv run ambagai results report --experiment exp1
```

### What you get for the report

That one command reads the finished runs and writes everything for the thesis report. It trains nothing, so you can give it
again at any time. For Experiment 1:

| File in `results/exp1/` | Shows, for each of the 8 scenarios | Answers |
|---|---|---|
| `tables/T-exp1` | the lowest participation, the stations below the target of 0.10, balanced accuracy (all stations, per tier, lowest 10%) and round duration | RQ3 |
| `tables/T-exp1-tiers` | how many stations of a tier lack a demand level, and how much of each level is found | RQ3, to read the tiers in T-exp1 rightly |
| `tables/T-exp1-paired` | each scenario against S0, seed by seed: difference, interval, p and result. Read its last column | RQ3: does losing stations matter |
| `figures/F-1` | validation balanced accuracy, round by round | RQ3: how it learns |
| `figures/F-2` | how often each station took part, by tier | RQ3: who is left out |
| `figures/F-3` | balanced accuracy of each station, by tier | RQ3: who is predicted less well |

- **Figures** come as a PDF for the paper and as a PNG at 300 dpi. All have the same style, and no title inside the
  picture, because the thesis puts a caption below it.
- **Tables** come as a `.md` file to read, with means and 95% intervals, and a `.csv` file with every digit.
- **Where a number comes from** is in the `.meta.json` file beside each of them.
- **A trial is marked.** When runs or seeds are missing, or a setting was changed, the files go to `results/exp1/trial/` and say
  `TRIAL, NOT A RESULT`. Those are not for the report.

In `T-exp1-paired`, the result is higher, lower or no significant difference. "Cannot decide" means that there are too few seeds, as in a trial. "Equal pairs" is the number of seeds with the same value on both sides. If it says "waits for runs" instead, the runs it names are missing.

For your own calculations there is also one table with a row for every run, its settings and all its numbers. It opens in pandas with
`pandas.read_parquet`, and [chapter 12](plan/12-logging-outputs-reporting.md#aggregation-and-reporting) of the plan explains its columns:

```bash
uv run ambagai results collect exp1
```

### What to send back

Keep two things:

1. **The results, on GitHub.** `results/tau.json` and `results/exp1/`. They hold no station names. Put them on a branch
   and open a pull request. The second command is one line. It commits every file by itself, because in this repository a
   commit holds one file:

   ```bash
   git switch -c exp1-results
   git ls-files --others --modified --exclude-standard results/tau.json results/exp1 | xargs -I FILE sh -c 'git add "$0" && git commit -q -m "$0: result of Experiment 1" -- "$0"' FILE
   git push -u origin exp1-results
   ```

2. **The runs, off GitHub.** Every later table is made from them. This line packs them into one file of about 14 MB:

   ```bash
   uv run python -m zipfile -c ~/exp1-runs.zip runs/exp1
   ```

   Send that file in the chat, or put it in the Drive folder with the dataset. Don't commit it: the runs name stations by
   their ids.

If something went wrong, the newest folder in `runs/exp1/logs/` has the story: `log.txt` to read and `events.jsonl` with the
details. A single run has the same two files in its own folder.

## The validation checks

They show that the simulation works before the experiments are compared. With the data built as in step 1:

```bash
uv run ambagai validate check1
uv run ambagai validate check2
uv run ambagai validate check3
uv run ambagai validate check4
```

Check 1 compares training over the stations with training on all records together. It does 10 runs on Flower and 10
trainings without stations, about 9 minutes on the cloud computer with four at a time. Add `--seed 0` for a small version
of about 3 minutes. It can be stopped and started again like an experiment. Check 2 only draws who is online and takes
about 10 seconds. Check 3 does 10 runs of the adapted mechanism with a participation floor, about 4 minutes, and counts
from their records whether an online station behind the floor was ever left out. It can be stopped and started again too.
Check 4 compares the three selection mechanisms with their papers on made-up stations, needs no data and takes about 40
seconds. Each ends with `passed` or `FAILED` and the path of its report in `results/validation/`.

## Experiment 2

It works like Experiment 1, with 390 runs: 13 combinations of K and the participation floor for each of the three mechanisms,
ten seeds each. It needs nothing from Experiment 1. Read steps 1 to 7 above first; only the differences are here.

**Only if this is your first of the three experiments**, get the newest code. After Experiment 1, leave this line out
([why](#pull-only-before-the-first-experiment)):

```bash
git switch main && git pull && uv sync --locked --extra dev
```

Then, in both cases:

```bash
uv run ambagai data build
uv run ambagai exp exp2 --dry-run
systemd-inhibit --what=sleep:handle-lid-switch uv run ambagai exp exp2
uv run ambagai results check exp2
uv run ambagai results report --experiment exp2
```

- **The plan.** The dry run ends with `39 conditions, 390 runs, 0 of them done`.
- **The time.** On the cloud computer with 4 cores, three runs at a time took a little over a minute together. All 390 are then
  about two and a half hours there, and up to 20 minutes more if some are added at the end. Your laptop can be faster or slower.
- **It comes in stages,** and the count on the screen starts again with each: first 30 runs, then 360, then perhaps some more.
  More are added when the best combination lies on the edge of the ones that were tried. You need to do nothing for that.
- **It chooses by itself.** The last lines name the combination for Experiment 3 and the best of each mechanism, and
  `results/exp2_choice.json` holds it. The rule was fixed before the runs ([chapter 11](plan/11-experiments.md#how-the-configuration-is-chosen)
  of the plan). Don't change that file: Experiment 3 checks it and refuses one that was changed.
- **You can look earlier.** The last command also works while runs are missing. The files are then in `results/exp2/trial/`,
  marked as a trial, and name no winner. Don't change the seeds or the settings because of what they show.
- **When no combination is good enough,** the last lines say so and nothing is chosen. Send the log then.

What to send back is as in step 7, with the other name. The runs take about 300 MB on the disk and the packed file about 120 MB.
That is too much for the chat, so put it in the Drive folder with the dataset.

```bash
git switch -c exp2-results
git ls-files --others --modified --exclude-standard results/exp2_choice.json results/exp2 | xargs -I FILE sh -c 'git add "$0" && git commit -q -m "$0: result of Experiment 2" -- "$0"' FILE
git push -u origin exp2-results
uv run python -m zipfile -c ~/exp2-runs.zip runs/exp2
```

## Experiment 3

It puts an adapted mechanism against the baseline in all 8 scenarios with all 10 seeds. Everything above about starting,
stopping, messages and the one computer holds here too. Use the computer of Experiments 1 and 2, because their runs count
again.

**First:** Experiment 1, for tau and the baseline runs, and Experiment 2, for the choice in `results/exp2_choice.json`. Go on with the
same code: no `git pull` and no switch to `main` since then ([why](#pull-only-before-the-first-experiment)).

```bash
uv run ambagai exp exp3 --dry-run
systemd-inhibit --what=sleep:handle-lid-switch uv run ambagai exp exp3
```

The first line runs nothing. It says which mechanism, K and floor are compared with the baseline, and how many of the 160
runs are done already. When Experiment 2 chose K = 10, the 80 baseline runs of Experiment 1 are among them.

**How long.** On the cloud computer, 16 runs took between 5 and 9 minutes, three at a time and with other work beside them. So
80 new runs are about 25 to 45 minutes there, and 160 about 50 to 90. A larger K takes longer. Your laptop can be faster
or slower.

The second line does the rest and ends with all tables and figures in `results/exp3/`. To check the runs, and to make the tables again from
them:

```bash
uv run ambagai results check exp3
uv run ambagai results report --experiment exp3
```

### Another method, K or floor

Without Experiment 2, or to try something else, give the three values by hand. One example for each method:

```bash
uv run ambagai exp exp3 --set exp3.adapted.mechanism=f3ast --set exp3.adapted.K=10 --set exp3.adapted.rho=0.10
uv run ambagai exp exp3 --set exp3.adapted.mechanism=rbcs_f --set exp3.adapted.K=10 --set exp3.adapted.rho=0.10
uv run ambagai exp exp3 --set exp3.adapted.mechanism=e3cs --set exp3.adapted.K=10 --set exp3.adapted.rho=0.10
```

A value given by hand wins over Experiment 2's choice. `--set fl.K=10`, `--set selection.mechanism=f3ast` and
`--set selection.floor.rho=0.10` mean the same as the three above. What you leave out is taken from the choice. For fewer runs, name the
scenarios and the seeds too:

```bash
uv run ambagai exp exp3 --set exp3.adapted.mechanism=rbcs_f --set exp3.adapted.K=5 --set exp3.adapted.rho=0.05 \
  --set "exp3.scenarios=[S0, S2, 'S4@0.1']" --set "exp.seeds=[0, 1]"
```

Such a comparison is a trial, and every table and figure of it says so. It gets a folder of its own, for example
`results/exp3/trial/rbcs_f_K5_rho0.05/`, so it never replaces the result. Give the same `--set` values to `results check`,
and to `results report` to make its tables again. The runs are kept, and a later full set does not do them twice.

### Reading the tables

| File | Answers |
|---|---|
| `T-exp3-verdict` | Does the mechanism outperform the baseline in each scenario? The last column says yes, no, or cannot decide |
| `T-exp3` | How large is each difference, with its interval, p and corrected p |
| `T-exp3-measures`, `T-exp3-tiers` | All numbers of both approaches, as in the two tables of Experiment 1 |
| `F-1`, `F-2`, `F-3` | Accuracy per round, participation per station and accuracy per station, both approaches in each panel |
| `F-5` | What happens when the low tier is online less and less often |
| `F-6` | Time to tau and round duration |

"Cannot decide" means that these seeds could not have shown a difference, not that the approaches are equal. "Not compared yet" names the runs that are missing. Without
`results/tau.json` the time to tau is left open and everything else is written.

| Message | Meaning | What to do |
|---|---|---|
| `results/exp2_choice.json does not exist yet`, or `is only a trial` | Nothing says yet what to compare | Finish Experiment 2, or give the three values by hand |
| `results/exp2_choice.json was changed by hand` | The file no longer follows from its own numbers | Run `ambagai exp exp2` again; its finished runs count. Give other values with `--set`, not in the file |
| `the time to tau stays open` | Experiment 1 is not complete, or had other settings | Finish it, then make the report again |
| `cannot be compared` | The two runs of a pair did not meet the same conditions. The message names what differs | Send the message and the log |

### What to send back

As in step 7, with the other name. Only the new runs are packed; those of Experiment 1 are already there.

```bash
git switch -c exp3-results
git ls-files --others --modified --exclude-standard results/exp3 | xargs -I FILE sh -c 'git add "$0" && git commit -q -m "$0: result of Experiment 3" -- "$0"' FILE
git push -u origin exp3-results
uv run python -m zipfile -c ~/exp3-runs.zip runs/exp3
```

80 runs take about 50 MB on the disk and 160 about 100 MB, so put the file in the Drive folder with the dataset.

## All three experiments, one after the other

This is the full run for the thesis (milestone M7): Experiments 1, 2 and 3 from one version of the code, then all tables
and figures with one command, then a check that every number matches its runs.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    READY["Get ready: pull once,<br/>build the data, look for changes"]
    ONE["Experiment 1, 80 runs<br/>gives tau"]
    TWO["Experiment 2, 390 runs or more<br/>gives mechanism, K and floor"]
    THREE["Experiment 3, 80 or 160 new runs"]
    STOPPED(["Stopped? Give the same<br/>command again"])
    ALL["All tables and figures<br/>ambagai results all"]
    VERIFY{"Do they match the runs?<br/>ambagai results verify"}
    SEND(["Commit the results,<br/>send the runs"])
    SENS["Sensitivity runs,<br/>with the same code"]
    LOG(["Send the log"])

    READY --> ONE
    ONE --> TWO
    TWO --> THREE
    ONE -.-> STOPPED
    TWO -.-> STOPPED
    THREE -.-> STOPPED
    STOPPED -.-> ONE
    THREE --> ALL
    ALL --> VERIFY
    VERIFY -->|"yes"| SEND
    VERIFY -->|"no"| LOG
    SEND --> SENS
```

**1. Get ready.** Pull once, before Experiment 1, and **not again until step 3 has passed and [the sensitivity runs](#the-sensitivity-runs) are done too**, also when that is days later. Don't
switch to another branch in between either. Then all runs come from the same code, which the check in step 3 looks at:

```bash
git switch main && git pull && uv sync --locked --extra dev
git status --short
uv run ambagai data build
```

The second line should print nothing. Names that begin with `docs/`, `notebooks/`, `presentation/`, `results/` or `thesis/` don't
matter, because no run reads those folders. Anything else would be written into every run as a change that is in no commit, and
the check at the end would not pass. Commit such files on a branch or put them elsewhere first. `ambagai exp` warns of it too.

**2. Do the runs.** One line for all three. Each experiment starts when the one before is complete:

```bash
systemd-inhibit --what=sleep:handle-lid-switch sh -c "uv run ambagai exp exp1 && uv run ambagai exp exp2 && uv run ambagai exp exp3"
```

**It can be stopped at any time**, as in [step 4](#4-stop-it-and-go-on) above, and the same line goes on. Experiments that are
complete are only looked at again, which takes a minute or two. On the cloud computer all three together are about three and a half to five hours:
about 25 minutes, then two and a half to three hours, then half an hour to an hour and a half. You can spread them over several days.

**3. Make all tables and figures**, and **check them**:

```bash
uv run ambagai results all
uv run ambagai results verify
```

The first line ends with a line that the sensitivity runs are not started, which is right at this point, and then with
`every table and figure of Experiments 1 to 3 was made again from the full sets`. Only the place of its log comes after that. The second ends with `passed: the results of Experiments 1 to 3
match their runs`. Each takes a few minutes and trains nothing, so you can give them as often as you like.

| It says | Meaning | What to do |
|---|---|---|
| `exp2: not made`, or `made from the ... runs there are, as a trial` | Runs are missing. The lines below name what stays open and the command that goes on | Give the line of step 2 again, then this step |
| `NOT made, its runs cannot be used` | Runs are damaged, or compared runs did not meet the same conditions | `ambagai results check` with the experiment's name says which ones. Then as above |
| `... differences:` | A file in `results/` does not say what the runs say, for example because it was edited or is from before. The lines name the file, the row and the column | `ambagai results all` again. If they come back, send the log |
| `counted again: ...` | The mean worked out straight from the runs is another one than in the table. That is a mistake in the code | Send the log, and use no number |
| `looked at the origin ...: not in order` | Some runs were made while code or settings were changed, or the settings are not the frozen ones | Send the log. The numbers are not for the thesis before that is settled |
| `the runs come from 2 versions of the code` | You pulled or switched branches between the experiments, and files that can change a run are not the same. The lines below name the versions, their experiments and the files | [When the runs come from different versions](#when-the-runs-come-from-different-versions) |
| `to know: the runs come from 2 commits` | Something was committed in between, such as results or documents, and no file that can change a run differs | Nothing |
| `NOT looked at, because these are files of full sets` | You checked a small version, and files of a full set are stored too | Nothing. To check those, leave out the `--set` values |
| `NOT checked` | Runs of that experiment are missing | As in the first row |

#### When the runs come from different versions

The check then ends with `the check did NOT pass`, also when every number matches its runs. Nothing is lost, and **no run has to be
repeated yet**:

1. Send what `ambagai results verify` printed, or its log in `results/logs/`. It names each version with its experiments, and
   the files that differ.
2. Whether those files change a number can be tried in minutes: one run with both versions, which have to end with the same
   model. That needs no laptop.
3. When it is the same model, the runs can stay, and the reason goes into `docs/decisions.md`. The check goes on saying what it found.
4. When it is not, one experiment is repeated with the version of the others. Take the one with the fewest runs, here Experiment 3, with
   the version that ran Experiments 1 and 2 in place of `VERSION`:

```bash
mv runs/exp3 ~/exp3-other-version
git switch --detach VERSION && uv sync --locked --extra dev
uv run ambagai exp exp3
git switch main && uv sync --locked --extra dev
```

Then step 3 again. When it says that `this clone does not have all of them`, give `git fetch --all` and check again: the runs were made
from a commit that Git doesn't know here.

**4. Send it back.** The results of all three go on one branch, one file per commit, and the runs into three packed files for
the Drive folder:

```bash
git switch -c full-results
git ls-files --others --modified --exclude-standard results/tau.json results/exp2_choice.json results/exp1 results/exp2 results/exp3 | xargs -I FILE sh -c 'git add "$0" && git commit -q -m "$0: result of Experiments 1 to 3" -- "$0"' FILE
git push -u origin full-results
uv run python -m zipfile -c ~/exp1-runs.zip runs/exp1
uv run python -m zipfile -c ~/exp2-runs.zip runs/exp2
uv run python -m zipfile -c ~/exp3-runs.zip runs/exp3
```

To try the whole way in small first, with two seeds and nothing that counts as a result, give the same `--set` values to
every command:

```bash
uv run ambagai exp exp1 --set "exp.seeds=[0,1]" --set exp3.adapted.mechanism=rbcs_f --set exp3.adapted.K=10 --set exp3.adapted.rho=0.10
uv run ambagai exp exp2 --set "exp.seeds=[0,1]" --set exp3.adapted.mechanism=rbcs_f --set exp3.adapted.K=10 --set exp3.adapted.rho=0.10
uv run ambagai exp exp3 --set "exp.seeds=[0,1]" --set exp3.adapted.mechanism=rbcs_f --set exp3.adapted.K=10 --set exp3.adapted.rho=0.10
uv run ambagai results all --set "exp.seeds=[0,1]" --set exp3.adapted.mechanism=rbcs_f --set exp3.adapted.K=10 --set exp3.adapted.rho=0.10
uv run ambagai results verify --set "exp.seeds=[0,1]" --set exp3.adapted.mechanism=rbcs_f --set exp3.adapted.K=10 --set exp3.adapted.rho=0.10
```

These are about 120 runs, 40 minutes or so on the cloud computer. The full set does not do them again later.

Two things stay open in a small version, and both are as they should be:

- **The time to tau.** A trial writes no `results/tau.json`, because tau needs all ten seeds. The command says `the time to tau stays open`.
- **The verdicts.** With two seeds no test can be significant, so each of them says `cannot decide`.

## The sensitivity runs

Does the answer of Experiment 3 hold when one thing is different? These runs repeat it seven times, each time with one change
(milestone M8). They are 1,120 runs, or 1,140 when Experiment 2 did not choose K = 10.

| Command | What is different from Experiment 3 |
|---|---|
| `ambagai exp sensitivity_surge13` | a month counts as a surge from 1.3 times the usual, not 1.5 |
| `ambagai exp sensitivity_surge20` | a month counts as a surge from 2 times the usual |
| `ambagai exp sensitivity_random_tiers` | the stations are put into the high, medium and low tier by lot, again for every seed |
| `ambagai exp sensitivity_deadline_short` | the deadline of a round is half as long |
| `ambagai exp sensitivity_deadline_long` | the deadline is one and a half times as long |
| `ambagai exp sensitivity_round_noise_low` | every station is a little faster or slower in every round, and updates that come too late are left out |
| `ambagai exp sensitivity_round_noise_high` | the same with larger changes |

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    PULL["Pull once, build the data"]
    THREE["Experiments 1, 2 and 3<br/>give tau and the best K and floor"]
    FIRST["ambagai results all<br/>ambagai results verify"]
    SEVEN["The seven sensitivity runs,<br/>in any order"]
    STOPPED(["Stopped? Give the same<br/>line again"])
    LAST["ambagai results all<br/>ambagai results verify<br/>now with all ten"]
    SEND(["Commit the results,<br/>send the runs"])
    AGAIN["Only now pull again"]

    PULL --> THREE
    THREE --> FIRST
    FIRST --> SEVEN
    SEVEN -.-> STOPPED
    STOPPED -.-> SEVEN
    SEVEN --> LAST
    LAST --> SEND
    SEND --> AGAIN
```

**1. First finish Experiments 1 to 3.** These runs take the mechanism, K and floor from `results/exp2_choice.json` and the
threshold tau from `results/tau.json`. **Don't pull in between, and stay on the branch** that you made for the results
([why](#pull-only-before-the-first-experiment)). A look at the plan, which runs nothing:

```bash
uv run ambagai exp sensitivity_surge13 --dry-run
```

It ends with `16 conditions, 160 runs, 0 of them done`, or with 17 and 170 when K is not 10. No run of Experiment 1 or 3 counts here,
because each of these has another setting.

**2. Do the runs.** One line for all seven:

```bash
systemd-inhibit --what=sleep:handle-lid-switch sh -c 'for v in surge13 surge20 random_tiers deadline_short deadline_long round_noise_low round_noise_high; do uv run ambagai exp sensitivity_$v || exit 1; done'
```

It can be stopped with Ctrl+C and goes on with the same line, as in [step 4](#4-stop-it-and-go-on). You can also give the seven
commands of the table one by one, on different days. The first two label the data again before they start, which takes
about a minute, in a folder of their own in `data/variants/`. The data of the other experiments is not touched.

**How long.** On the cloud computer with 4 cores, 32 runs took 8 to 12 minutes, three at a time and partly with other work beside them, which is 16 to 21
seconds for each. All 1,120 are then about five to seven hours there, so 45 minutes to an hour for one variant. Your laptop can be
faster or slower. The runs take about 750 MB on the disk.

**3. Check them and make the tables.** Each variant writes its tables when it ends. For one of them by itself:

```bash
uv run ambagai results check sensitivity_surge13
uv run ambagai results report --experiment sensitivity_surge13
```

And everything together, with Experiments 1 to 3:

```bash
uv run ambagai results all
uv run ambagai results verify
```

Once one variant is begun, these two ask for all seven. Until all are done, the first ends with `not everything was made again`, and both
name what is missing and the command that goes on. That is no error.

| File in `results/sensitivity_<name>/tables/` | Answers |
|---|---|
| `T-exp3-verdict` | Does the mechanism outperform the baseline in each scenario, under this change? |
| `T-exp3`, `T-exp3-measures`, `T-exp3-tiers` | The same numbers as in [Experiment 3](#reading-the-tables), under this change |
| `T-late`, only for the two `round_noise` runs | How often a selected station was too late, and how often it was offline |

There are no figures. What decides is whether each difference points the same way as in Experiment 3. That is in three more tables,
which `ambagai results all` makes as its last step:

| File in `results/sensitivity/tables/` | Answers |
|---|---|
| `T-sens` | Every measure in every scenario, with Experiment 3 and the seven variants side by side: does the difference point the same way everywhere? |
| `T-sens-verdict` | Does the mechanism outperform the baseline in all of them, or in none? |
| `T-sens-flips` | Which findings go the other way in a variant. The discussion has to mention each of them |

How to read a cell of `T-sens`, for example `+0.050 ± 0.010, significant`:

- **The sign** says who is higher: plus is the adapted mechanism, minus is the baseline. For the time to tau and the round duration,
  minus is the better one.
- **The interval** follows after `±`. `zero inside` means that the sign itself is not sure.
- **`significant`, `not significant` or `cannot decide`** stands only in the rows of the lowest participation rate and the test balanced accuracy. The
  other measures are not tested, so call none of their differences significant.
- **`Robust`: `yes`** means the same sign in all eight, and nothing more. It does not say that a difference is large or real.
- **`Same numbers in`** names the variants that could not disagree, because their change does not reach this measure. The deadline, for example, changes
  no model. Their agreement says nothing, so a finding holds only as far as the others agree.
- **`not finished` or `cannot be used`** in a column means that there are no numbers yet. The title then says `NOT COMPLETE`, and nothing is
  called robust before every column is filled.

| Message | Meaning | What to do |
|---|---|---|
| `results/exp2_choice.json does not exist yet`, or `is only a trial` | Nothing says yet what to compare | Finish Experiment 2, or go back to the branch with its results |
| `the time to tau stays open` | `results/tau.json` is missing or from a trial. The two surge runs make their own, so there it means that their baseline runs under S0 are not complete | Finish Experiment 1, or the variant, then make the report again |
| `robustness: 5 of 8 sets of runs have numbers, so the tables are NOT complete` | The lines below it name the variants without numbers, and why | Finish those variants, then `ambagai results all` again |
| `is not the main run with one change` | A variant was made with another setting than Experiment 3, besides its own change. The line names it | Repeat that variant with the settings of Experiment 3 |
| `the sensitivity runs (M8) are not started` | No variant has a run yet | Nothing, if you are still at Experiments 1 to 3 |
| `the runs come from 2 versions of the code` | The code changed between the experiments | [When the runs come from different versions](#when-the-runs-come-from-different-versions) |

All other messages are those of [step 5](#5-what-the-messages-mean).

**4. Send it back.** As before: the results on a branch, one file per commit, and the runs in packed files for the Drive folder.

```bash
git switch -c sensitivity-results
git ls-files --others --modified --exclude-standard results | grep '^results/sensitivity' | xargs -I FILE sh -c 'git add "$0" && git commit -q -m "$0: result of a sensitivity run" -- "$0"' FILE
git push -u origin sensitivity-results
git diff --quiet -I '"commit":' -- results/exp1 results/exp2 results/exp3 && git restore results/exp1 results/exp2 results/exp3
sh -c 'for v in surge13 surge20 random_tiers deadline_short deadline_long round_noise_low round_noise_high; do uv run python -m zipfile -c ~/sensitivity_$v-runs.zip runs/sensitivity_$v; done'
```

The line with `git restore` is there because `ambagai results all` made the files of Experiments 1 to 3 again too. `git status` then shows their
`.meta.json` files as changed, also when only the commit in them is different. The line looks at that first. When nothing but the commit
is different, it puts the files back. When anything else is, it changes nothing and prints nothing.

So give `git status` after it. **If it still lists files of Experiments 1 to 3, more than the commit changed**, such as a number or a picture, for example because a run was repeated
after its results were sent. Don't put those back. Commit them with the `git ls-files` line of step 4 under
[All three experiments](#all-three-experiments-one-after-the-other), and then push again. Use a Linux terminal for these lines, which on Windows is the one of WSL.

**To try them in small first**, with two seeds and values given by hand, which makes a trial and no result. One of them:

```bash
uv run ambagai exp sensitivity_surge13 --set "exp.seeds=[0,1]" --set exp3.adapted.mechanism=rbcs_f --set exp3.adapted.K=10 --set exp3.adapted.rho=0.10
```

Or all seven, about 9 minutes for each on the cloud computer:

```bash
sh -c 'for v in surge13 surge20 random_tiers deadline_short deadline_long round_noise_low round_noise_high; do uv run ambagai exp sensitivity_$v --set "exp.seeds=[0,1]" --set exp3.adapted.mechanism=rbcs_f --set exp3.adapted.K=10 --set exp3.adapted.rho=0.10 || exit 1; done'
```

**Every command after that needs the same four `--set` values**, for all seven: `results check`, `results collect`, `results report`, `results all` and
`results verify`. Without them a command looks for the full set, and says that runs or the choice of Experiment 2 are missing. For T-sens the small versions of Experiments 1 and 3 have to be
there as well, with the same values ([their lines](#all-three-experiments-one-after-the-other)). Without the small version of Experiment 2, T-sens is complete too,
but `results all` ends with `not everything was made again: exp2` and `results verify` says that the check did not pass. Both are as expected then:

```bash
sh -c 'for v in surge13 surge20 random_tiers deadline_short deadline_long round_noise_low round_noise_high; do uv run ambagai results check sensitivity_$v --set "exp.seeds=[0,1]" --set exp3.adapted.mechanism=rbcs_f --set exp3.adapted.K=10 --set exp3.adapted.rho=0.10 || exit 1; done'
uv run ambagai results all --set "exp.seeds=[0,1]" --set exp3.adapted.mechanism=rbcs_f --set exp3.adapted.K=10 --set exp3.adapted.rho=0.10
uv run ambagai results verify --set "exp.seeds=[0,1]" --set exp3.adapted.mechanism=rbcs_f --set exp3.adapted.K=10 --set exp3.adapted.rho=0.10
```

In such a small version the time to tau has numbers only in `surge13` and `surge20`, which make a tau of their own. Its rows in T-sens then say
`no tau` in the other columns and `cannot tell` under `Robust`. All verdicts say `cannot decide`. Both change with the full sets only.

The full set does not do those runs again later, if the choice turns out the same. But they count as the first run of a
variant, so `results all` then asks for all seven.

## The last step: freeze the results

When all full runs are done and both result branches are merged, the results are frozen (milestone M9). That is the last step of the whole plan. Nothing
here trains a model of an experiment. Checks 1 and 3 train a few of their own, if they haven't been done on this computer.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    REST["The data tables and the four checks<br/>ambagai data report<br/>ambagai validate"]
    ALL["Every table and figure once more<br/>ambagai results all<br/>ambagai results verify"]
    KEEP["Keep the summaries of all runs<br/>ambagai results archive"]
    TRACE{"Does everything lead<br/>back to its runs?<br/>ambagai results trace"}
    GAP(["It names what is missing<br/>and the command for it"])
    PAGE["One page to copy the tables from<br/>ambagai results export"]
    MERGE(["Branch, pull request, merge"])
    TAG(["The tag v1.0-results"])

    REST --> ALL
    ALL --> KEEP
    KEEP --> TRACE
    TRACE -->|"no"| GAP
    GAP --> REST
    TRACE -->|"yes"| PAGE
    PAGE --> MERGE
    MERGE --> TAG

    classDef later fill:#fff1c2,stroke:#9a6700,color:#24292f
    class TRACE,GAP later
```

Read it from the top. Yellow was not in the original plan.

**1. Get everything onto this computer.** The run folders have to be here, so take the laptop that made them.

```bash
git switch main && git pull && uv sync --locked --extra dev
uv run ambagai data report
sh -c 'for n in 1 2 3 4; do uv run ambagai validate check$n || exit 1; done'
uv run ambagai results all
uv run ambagai results verify
```

The last line has to end with `passed`. What to do otherwise is under [step 3 of the three experiments](#all-three-experiments-one-after-the-other).

**2. Archive and trace.**

```bash
uv run ambagai results archive
uv run ambagai results trace
```

The first writes two kinds of files into `results/run-summaries/`: a list of every run for GitHub, and for each experiment a `.zip` with the
summary, the settings and the code version of each run, which Git leaves out. The second ends with `passed: every table and figure
leads back to its runs`.

| It says | Meaning | What to do |
|---|---|---|
| `... runs that the results name could NOT be archived` | Those runs are not on this computer | Put their folders back into `runs/`, from the packed files in the Drive folder |
| `the archive from before stays` | The list has runs that are not here. Nothing was lost | As above, when the archive has to be made again |
| `... outputs of the guide are not there` | A table or figure is missing. Beside it stands its command | Give that command |
| `was changed after it was written` | A number or a picture in that file is not the one the command wrote | Make it again with its command, which `results/README.md` has. Don't correct a number by hand |
| `... outputs are from before the files had hashes` | They were made before January 2, 2027. Nothing says that a number is wrong | Give the commands that the line names, such as `uv run ambagai results all` |
| `... summaries are not the ones that were listed`, or `is not the archive that its list was made with` | Runs were made again after the archive | Give `uv run ambagai results archive` again |
| `the trace check did NOT pass` | The lines above it name the file and the run | Send the log from `results/logs/` |

The tuning and the pilot were run before the others. Their lists are in the repository already, so their runs need not be here.

**3. Tables and figures for the thesis.**

```bash
uv run ambagai results export
```

Open `results/thesis-tables.html` in a browser. It has every table in the look of the thesis, by research question: Times New Roman, black lines,
bold headings, and the caption above with a gap for its number. Mark a table, copy it, and paste it into the document. For a figure,
take the PDF or the PNG that is named above it.

**4. Check the numbers of the chapter.** In Google Docs: File, Download, Plain text. Then, with the name of that file:

```bash
uv run ambagai results trace --chapter ~/Downloads/results-chapter.txt
```

It names the places that have each number, and says which numbers are in no result. Nearly every number with up to three decimals is in some
table, so this alone rarely notices a typing mistake. It is much sharper for one section at a time: save its text as a file, and name the tables
it is about, here T-exp3 and its verdict:

```bash
uv run ambagai results trace --chapter ~/Downloads/section-5-3.txt --table T-exp3-verdict --table exp3/tables/T-exp3
```

Then compare each place with its sentence yourself. Give this again after every change of the chapter.

**5. Put it on GitHub, and set the tag.** One file per commit, as always:

```bash
git switch -c results-freeze
git ls-files --others --modified --exclude-standard results | xargs -I FILE sh -c 'git add "$0" && git commit -q -m "$0: final results" -- "$0"' FILE
git push -u origin results-freeze
```

Put the `.zip` files of `results/run-summaries/` into the Drive folder with the dataset. After the pull request is merged:

```bash
git switch main && git pull
git tag -a v1.0-results -m "Results of the thesis"
git push origin v1.0-results
```

To try steps 2 and 3 with a small version first, add `--trial` to the three commands. They then read the trials and say so everywhere.

## What each experiment gives for the report

Every experiment ends with its tables and figures, made by one command from its finished runs:

| Experiment | For the report | Answers | State |
|---|---|---|---|
| Tuning, `ambagai exp tuning` | T-tune, in `results/tuning/tables/` | which model and settings, before any question | done |
| Pilot, `ambagai exp pilot` | T-pilot, in `results/pilot/tables/` | whether 150 rounds are enough | done |
| [Experiment 1](#7-the-check-the-tables-and-what-to-send-back) | T-exp1, T-exp1-tiers, T-exp1-paired, F-1, F-2, F-3 | RQ3 | ready to run in full |
| [Experiment 2](#experiment-2) | T-exp2, T-exp2-best, F-4 | RQ4 | ready to run in full |
| [Experiment 3](#experiment-3) | T-exp3-verdict, T-exp3, T-exp3-measures, T-exp3-tiers, F-1, F-2, F-3, F-5, F-6 | RQ5 | ready, after the two before it |
| [Sensitivity runs](#the-sensitivity-runs), seven of them | the four tables of Experiment 3 for each, and T-late for two | RQ5: does the answer hold? | ready, after Experiment 3 |
| All sensitivity runs together, `ambagai results all` | T-sens, T-sens-verdict, T-sens-flips | RQ5: which findings are robust | ready, after all seven |

[`results/README.md`](../results/README.md) says for each of them what it shows, which measure of Chapter 3 that is, and which runs are behind it. Tuning and pilot write their table by themselves when they end. Every table and figure is explained in
[`plan/11-experiments.md`](plan/11-experiments.md#result-tables-and-figures-ch3-355-comparative-tables-participation-plots-station-level-ba-distributions-validation-ba-curves).
