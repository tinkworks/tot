# Recipe: which shell-command questions are worth asking

A hook that checks an agent's shell commands asks its owner about the risky ones. When nearly every
answer is yes, the questions stop being read, and the one that matters goes through with the rest. This
model scores how likely the owner is to say **no**, from past answers, so that the hook can ask fewer.

It classifies a question. It never allows what a rule forbids: that is the hook's to hold, and waaagh's does.

## Train it on your own answers

```bash
waaagh lane alerts export --out ~/shell-alerts
tot holdout ~/shell-alerts --by time --recipe models/recipes/shell-alert.json --slice rule --allow-real
tot train models/recipes/shell-alert.json ~/shell-alerts --out ~/shell-alerts/model.json --allow-real
```

The export reads the session logs on the machine they are on. A short question whose command then
ran was answered yes: `false_alarm`. One the owner refused is `real`. `waaagh lane alerts mark` corrects a label where the yes was a
mistake. The dataset stays outside every repository; the schema has no text of a command, so
a model holds only weights of named, general features.

## Read the result with care

- **Agreement is the wrong bar.** If the owner says yes 99 times in 100, "always quiet" agrees 99%. What counts
  is how many `real` ones would have been quieted: the recall on `real`, which must be read beside the
  number of `real` examples held out. With none held out, nothing was measured.
- **A yes is a weak label.** It says the owner let it run, not that the question was useless, and a long question
  is often approved unread. waaagh's export takes only answers to questions of one short sentence.
- **Silence teaches nothing.** A question the model quiets gets no answer, so keep asking a share of them, or
  mark the misses.

The example dataset is [`datasets/shell-alert-example`](../../datasets/shell-alert-example/DATASHEET.md), made up.
