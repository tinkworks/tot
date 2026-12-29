# The log of runs

`tot train` and `tot eval` can record each run, so a number in a document can be traced to the run that
made it. Nothing is sent anywhere: the log is a file on your machine.

```bash
export RUNZ_LOG=runs.jsonl
tot train models/recipes/secret.json datasets/secret-vs-not --out model.json
tot eval model.json datasets/secret-vs-not --positive secret
tot runs                 # every run, as a Markdown table
tot runs --tool "tot eval" --last 5
tot runs 2 4             # what differs between two, and the change of every metric
```

`--run-log FILE` does the same as `RUNZ_LOG` for one command. With neither, or an empty one (`RUNZ_LOG=`), nothing is recorded.

## What a run holds

| Field | `tot train` | `tot eval` |
| --- | --- | --- |
| `dataset` | the dataset's version id | the same |
| `recipe` | the recipe's file name | |
| `params` | the recipe's settings, and tot's version | the positive label, the threshold, and tot's version |
| `code` | the commit the recipe file is checked out from, and whether the file differs from it | the same for the model file, or the commit named with `--commit` |
| `metrics` | how many examples it was fitted on, and how many of them it gets right | how many positives and negatives, precision, recall, F1, false-positive rate, ROC AUC |
| `model` | the id of the model it wrote | the id of the model it scored |

There is no seed: `tot train` uses no random numbers. A run never holds a path or an
example's text, a real dataset's included; `positive` is one of the dataset's labels. An eval that fails its targets is recorded too.

The log's format, and what happens when a run is stopped while it writes, are
[runz](https://github.com/tinkworks/runz#the-log)'s. `runz list` and `runz compare` read the same file. A log
that can't be read or written to stops `tot train` and `tot eval` before they start; an empty one is made if
there is none. The log is local: `runs.jsonl` is in
`.gitignore`.
