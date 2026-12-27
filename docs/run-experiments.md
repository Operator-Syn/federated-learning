# Running an experiment on your own computer

From `git pull` to the finished tables, with Experiment 1 as the example. Written for Linux; the package line in step 1
is for Garuda and other Arch systems. The experiments use the Flower engine, which has no Windows version for
Python 3.13, so on Windows run them inside WSL.

Run every command from the `federated-learning` folder.

**In short:** four commands, and the third one can be stopped and started as often as you like.

```bash
git switch main && git pull && uv sync --locked --extra dev
uv run ambagai data build
systemd-inhibit --what=sleep:handle-lid-switch uv run ambagai exp exp1
uv run ambagai results report --experiment exp1
```

## 1. Get ready

With a clone and the dataset folder in place, update both the code and the data:

```bash
git switch main
git pull
uv sync --locked --extra dev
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

**Leave the code alone meanwhile.** Don't pull and don't edit files under `src/` or `configs/` before all runs are done. The runs
would come from different versions of the code, and the command warns about that at the end.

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
A run that was in the middle starts again from its first round, which costs at most a minute or two for each run
that was going.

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
| `the runs come from 2 versions of the code` or `2 kinds of processor` | The runs may not be comparable | Read step 6 |

When everything is done, the last lines give the threshold tau, the file it is in and the log. The exit status is 0.

## 6. One comparison, one computer

All runs that are compared with each other have to come from the same computer: all 8 scenarios with all 10 seeds. Processors add up numbers in
slightly different ways. The last digits of a model then differ, and after 150 rounds a prediction can differ too.
So don't split the seeds between two laptops, and don't add the runs from the cloud trial.

This also means that your model hashes need not be the ones in `docs/decisions.md`. Your scores should be close to
them: the baseline under S2 with seed 0 has 0.721 on the validation months there.

More seeds can follow later on the same computer. The study plans ten (Ch3 3.4.10), so decide on more before you look at
the results, and not because of them. Add the longer list to the command of step 2 and to the last command, the one for
the tables. Only the runs of the new seed are done:

```bash
uv run ambagai exp exp1 --set "exp.seeds=[0,1,2,3,4,5,6,7,8,9,10]"
uv run ambagai results report --experiment exp1 --set "exp.seeds=[0,1,2,3,4,5,6,7,8,9,10]"
```

A list with all ten planned seeds and more still counts as the full set. If one of the ten is missing, it is a trial and
gives no tau. More seeds change tau a little, and all later experiments have to use the same tau, so settle the number
before those start.

## 7. The tables, and what to send back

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
| `figures/F-1` | validation balanced accuracy, round by round | RQ3: how it learns |
| `figures/F-2` | how often each station took part, by tier | RQ3: who is left out |
| `figures/F-3` | balanced accuracy of each station, by tier | RQ3: who is predicted less well |

- **Figures** come as a PDF for the paper and as a PNG at 300 dpi. All have the same style, and no title inside the
  picture, because the thesis puts a caption below it.
- **Tables** come as a `.md` file to read, with means and 95% intervals, and a `.csv` file with every digit.
- **Where a number comes from** is in the `.meta.json` file beside each of them.
- **A trial is marked.** When runs or seeds are missing, or a setting was changed, the files go to `results/exp1/trial/` and say
  `TRIAL, NOT A RESULT`. Those are not for the report.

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

## The other experiments

`exp1` is the first that is ready. The later ones will use the same commands with their own names, and each will end with its
tables and figures in the same way:

| Experiment | For the report | Answers | State |
|---|---|---|---|
| Tuning, `ambagai exp tuning` | T-tune, in `results/tuning/tables/` | which model and settings, before any question | done |
| Pilot, `ambagai exp pilot` | T-pilot, in `results/pilot/tables/` | whether 150 rounds are enough | done |
| Experiment 1 | T-exp1, T-exp1-tiers, F-1, F-2, F-3 | RQ3 | ready to run |
| Experiment 2 | T-exp2, F-4 | RQ4 | planned (M6) |
| Experiment 3 | T-exp3, F-1 and F-2 with both approaches, F-5, F-6 | RQ5 | planned (M6) |
| Sensitivity runs | T-sens | RQ5: does the answer hold? | planned (M8) |

Tuning and pilot write their table by themselves when they end. The names are explained in
[`plan/11-experiments.md`](plan/11-experiments.md#result-tables-and-figures-ch3-355-comparative-tables-participation-plots-station-level-ba-distributions-validation-ba-curves).
