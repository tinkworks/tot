# Off-the-shelf moderation models

Issue #14: pretrained models for spam, toxicity, low-quality text and AI-generated filler that run
on the CPU and are not LLMs that generate text, compared. This page compares; it does not pick. The
owner chooses which to start with, #15 runs the chosen one in tot, #16 builds the moderation eval
set it is judged on, and #17 keeps hosted mek's own weights and thresholds out of this repository.

The rules that shape the comparison come from [AGENTS.md](../../AGENTS.md): never an LLM, every
decision explained by its features, score and threshold, CPU inference in Rust with no Python, and
the same answer for the same input everywhere. The runtimes are the shortlist of
[model-formats.md](model-formats.md#a-shortlist-for-2): an own tree and linear evaluator, `tract`,
and `ort` (ONNX Runtime).

Model metadata (license tag, parameter count, file sizes, last change) was read from the Hugging
Face model API and model cards on 2026-12-14. Every accuracy figure below is **self-reported** by
the model's authors unless the row says otherwise, and each is on the authors' own split or
benchmark, so the figures do not compare across rows. No latency here is ours: tot has measured
nothing, and the [benchmarks rule](../../AGENTS.md#benchmarks-and-public-docs) keeps unmeasured
numbers out of the docs. Where a cell says "#15", the number comes from running the model in tot.

Some of those rules changed on 2026-12-21. The text below is as it was written;
[After decision 0002](#after-decision-0002) says what the change does to it.

## What the candidates have in common

- **All the neural candidates are transformer encoders** (BERT, DistilBERT, RoBERTa, XLM-R,
  DeBERTa-v3, ALBERT) with a classification head. They output a score per label and generate
  nothing. They come as PyTorch weights (`pytorch_model.bin`, `model.safetensors`, or a PyTorch
  Lightning `.ckpt`); a few repositories also carry an ONNX file, and community ONNX exports exist
  for others [h2]. Any of them can be exported to ONNX with Hugging Face Optimum or `torch.onnx`.
- **They run through `ort` in principle and through `tract` probably.** ONNX Runtime runs BERT-family
  graphs routinely. `tract` ships an ALBERT example [t1], so the encoder operators are covered, but
  whether each export below loads in `tract` is not verified; #2 and #15 find out.
- **The tokenizer is half the model.** Each needs its own tokenizer in Rust. The `tokenizers` crate
  (Apache-2.0, 0.23.2, 2026-12-10) [c1] reads a `tokenizer.json`; a model that ships only
  `vocab.txt` or a SentencePiece file needs one generated first. A tokenizer mismatch changes
  scores silently, so #15's reference test must cover it.
- **They explain poorly.** An encoder gives a score and a threshold, but not the features behind
  it; per-token attributions (integrated gradients and the like) are not built into `ort` or
  `tract`. Only the TF-IDF and fastText rows meet AGENTS.md's "features, score, threshold" rule the
  way a linear model does.
- **Float results may differ across CPUs** in `ort` and `tract`, which pick SIMD kernels per CPU
  ([model-formats.md](model-formats.md#the-options), [n1] there). A score near a threshold can flip.
- **None was trained on text like mek's**: requests and issues from strangers on a source host.
  They were trained on Wikipedia talk pages, news comments, tweets, SMS, email or web pages. Every
  accuracy below is on the authors' domain, not ours; #16's per-slice evals are the real test.

## The comparison

"Weights license" is what the model card or repository states for the weights. "Code" is the
inference or training code's license where the authors publish code; most Hugging Face models have
none of their own and run through `transformers` (Apache-2.0). "No license" means the repository
states none: by default nobody may copy or redistribute it, and even use is unclear. "Card date" is
the repository's last change; a card older than about two years (before 2025) is marked stale.

### Toxicity, hate and harassment

| Model | Labels | Weights license | Code license | Params / file | Languages | Published accuracy (benchmark) | Ships as | Card date | License allows redistribution? |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Detoxify `original`** (= `unitary/toxic-bert`) [d1] [h1] | toxic, severe_toxic, obscene, threat, insult, identity_attack | Apache-2.0 (HF card) [h1] | Apache-2.0 [d1] | 109 M; 438 MB fp32, 110 MB int8 ONNX [h3] | English | Mean AUC 98.64 on Jigsaw Toxic Comment 2018 test, vs 98.86 for the winning Kaggle ensemble; self-reported [d1] | PyTorch, safetensors; ONNX by `Xenova/toxic-bert` (fp32, fp16, int8, q4) [h3] | 2024-03 | Yes, with the license and notice; 110 to 438 MB is a release asset, not a git file |
| **Detoxify `unbiased`** (= `unitary/unbiased-toxic-roberta`) [d1] [h1] | toxicity, severe_toxicity, obscene, threat, insult, identity_attack, sexual_explicit | Apache-2.0 [h1] | Apache-2.0 [d1] | ~125 M (RoBERTa-base; 499 MB fp32) | English | 93.74 on the Jigsaw Unintended Bias 2019 metric (AUC blended with identity-subgroup AUCs), vs 94.73 for the winner; self-reported [d1] | PyTorch only on the official repo; ONNX by `protectai/unbiased-toxic-roberta-onnx` and `onnx-community` [h2] | 2023-08, stale | Yes, as above |
| **Detoxify `multilingual`** (= `unitary/multilingual-toxic-xlm-roberta`) [d1] [h1] | as `unbiased` | Apache-2.0 [h1] | Apache-2.0 [d1] | ~278 M (XLM-R base; 1.1 GB fp32) | en, fr, es, it, pt, tr, ru | AUC 92.11 on the Jigsaw Multilingual 2020 test (per-language 89.2 it to 97.2 tr), vs 95.36 for the winner; self-reported [d1] | PyTorch; community int8 exports only [h2] | 2023-08, stale | Yes; size makes it a release asset |
| **Detoxify `original-small`, `unbiased-small`** [d1] [d2] | as above | Apache-2.0 (repo) | Apache-2.0 | ALBERT, ~46 MB checkpoints [d2] | English | Mean AUC 98.28 (Jigsaw 2018) and 93.36 (Jigsaw 2019); self-reported [d1] | PyTorch Lightning `.ckpt` on GitHub releases only (a pickle: loading it runs code); no ONNX found | 2020-12, stale | Yes by license; needs an export first |
| **`martin-ha/toxic-comment-model`** [h4] | toxic | **No license** | Training code on GitHub, license not checked | ~67 M (DistilBERT; 268 MB) | English | 94% accuracy, 0.59 F1 on a 10 000-row held-out split of Jigsaw 2019; identity subgroup AUC as low as 0.689 (muslim); self-reported [h4] | PyTorch only | 2022-05, stale | **No**: no license |
| **`s-nlp/roberta_toxicity_classifier`** [h5] | toxic | OpenRAIL++ (card also lists cc-by-nc-sa) [h5] | none | Card says RoBERTa-large base, but the 501 MB file matches RoBERTa-base (~125 M); unresolved | English | None published on the card [h5] | PyTorch only | 2024-11 | Only under OpenRAIL++'s use restrictions, passed on to users; the conflicting cc-by-nc-sa tag would forbid commercial use |
| **`textdetox/xlmr-large-toxicity-classifier`** [h6] | toxic | OpenRAIL++ | none | 278 M per the API (XLM-R large is ~560 M; unresolved); 1.1 GB | 9: en, ru, uk, es, de, am, ar, zh, hi | F1 0.871 overall, en 0.965, on a 20% split of their own dataset; self-reported [h6]; a v2 exists | safetensors | 2025-03 | OpenRAIL++ terms, as above |
| **`textdetox/bert-multilingual-toxicity-classifier`** [h7] | toxic | OpenRAIL++ | none | 178 M; 711 MB | 15, incl. en, de, fr, es, ar, zh, ja, hi | F1 from 0.51 (ar, de) to 0.95 (uk), en 0.90; self-reported [h7] | safetensors | 2025-12 | OpenRAIL++ terms |
| **`ibm-granite/granite-guardian-hap-38m`** [h8] [i1] | toxic (hate, abuse, profanity) | Apache-2.0 | Apache-2.0 (cookbooks) | 38 M; 154 MB fp32 | English | No number in text; the card's comparison is a chart image [h8]. IBM says 8x faster than the 125 M model on CPU, aiming for ~95% of its accuracy [i1] | PyTorch, safetensors; one community ONNX export [h2] | 2024-12 | Yes; the smallest licensed toxicity model here |
| **`ibm-granite/granite-guardian-hap-125m`** [h9] | toxic | Apache-2.0 | Apache-2.0 | 125 M; 499 MB | English | "Superior average performance" on eight unnamed toxicity benchmarks, chart only; self-reported [h9] | PyTorch, safetensors | 2024-12 | Yes |
| **`cardiffnlp/twitter-roberta-base-offensive`** [h10] | offensive | **No license** | TweetEval code: "released without any restrictions" [b2] | ~125 M; 499 MB | English (tweets) | 80.5 on TweetEval Offensive (OLID; the paper's metric is macro-F1) for RoBERTa-Retrained [b2] | PyTorch, TF | 2022-11, stale | **No**: no license on the weights |
| **`cardiffnlp/twitter-roberta-base-hate-latest`** [h11] | hate | CC-BY-4.0 | none | ~125 M; 499 MB | English | Macro-F1 0.753 over 13 hate-speech datasets, 0.565 on HatEval; self-reported [h11] [p1] | PyTorch, TF | 2025-02 | Yes, with attribution |
| **`facebook/roberta-hate-speech-dynabench-r4-target`** [h12] | hate | **No license tag** | none | 125 M; 499 MB | English | Later rounds "perform better" on HateCheck, no number in the abstract [p2] | PyTorch, safetensors | 2023-03, stale | **No** until a license is found |
| **`citizenlab/distilbert-base-multilingual-cased-toxicity`** [h13] | toxic | **No license** | none | ~135 M; 541 MB | Card lists 10 European languages; trained on English Jigsaw 2018 only | Accuracy 0.94, macro-F1 0.85, split unstated; self-reported [h13] | PyTorch only | 2022-12, stale | **No** |
| **`KoalaAI/Text-Moderation`** [h14] | OpenAI's categories: sexual, hate, violence, harassment, self-harm, sexual/minors, hate/threatening, violence/graphic, OK | CodeML OpenRAIL-M 0.1 | none | 139 M (DeBERTa-v3); 557 MB fp32, 143 MB int8 | English | Accuracy 0.749, **macro-F1 0.326** on its validation split; self-reported [h14] | PyTorch, safetensors, ONNX in the repo (fp32 to q4) | 2025-01 | OpenRAIL-M terms; weak on the rare classes |

### Spam

| Model | Labels | Weights license | Code license | Params / file | Languages | Published accuracy (benchmark) | Ships as | Card date | License allows redistribution? |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`mrm8488/bert-tiny-finetuned-sms-spam-detection`** [h15] | spam, ham | **No license** | none | 4.4 M; 17.6 MB | English (SMS) | Validation accuracy 0.98 on `sms_spam`; self-reported, no split stated [h15] | PyTorch, safetensors; ONNX by `onnx-community` [h2] | 2023-03, stale | **No** |
| **`Titeiiko/OTIS-Official-Spam-Model`** [h16] | spam, not spam | BSD-3-Clause | BSD-3-Clause (repo badge, not opened) | 4.4 M; 17.6 MB | English (chat-style; the example uses look-alike Unicode) | None published; training data not described [h16] | PyTorch, safetensors, **ONNX in the repo** | 2023-11, stale | Yes by license; small enough for a git fixture; provenance unknown |
| **`mshenoda/roberta-spam`** [h17] | spam, ham | MIT | Code on GitHub, license not checked | 125 M; 499 MB | English | Accuracy 99.06%, precision 99.71%, recall 99.34% on a 10% split of SMS + Telegram + Enron; self-reported [h17] | PyTorch, safetensors | 2025-08 | Yes; a release asset |
| **`mariagrandury/roberta-base-finetuned-sms-spam-detection`** [h18] | spam, ham | MIT | none | 125 M; 499 MB | English (SMS) | Accuracy 0.998 on `sms_spam` eval split; self-reported [h18] | PyTorch, safetensors | 2023-10, stale | Yes |
| **TF-IDF plus a linear model**, trained by tot | spam, ham | Ours (FSL-1.1-ALv2) | Ours | Thousands to a few hundred thousand weights; KB to a few MB | Whatever the data is | On the SMS Spam Collection (CC-BY-4.0, 5 574 messages) [b1], a linear SVM on token features reached ~97.6% accuracy in the dataset's paper (figure read from a secondary table, not the paper) [p3] | Own linear evaluator; or `linfa-logistic` [c2]; or ONNX-ML `LinearClassifier`, which `tract` supports | n/a | Yes; weights are ours |

### Low-quality text

| Model | Labels | Weights license | Code license | Params / file | Languages | Published accuracy (benchmark) | Ships as | Card date | License allows redistribution? |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`HuggingFaceFW/fineweb-edu-classifier`** [h19] | educational value, 0 to 5 (a regression) | Apache-2.0 | Apache-2.0 (FineWeb code, not opened) | 109 M (Snowflake arctic-embed-m with a head); 438 MB | English | Binary F1 82% at threshold 3; 0.71 accuracy over the six classes on 46 867 held-out **Llama-3-annotated** samples; self-reported [h19] | safetensors; ONNX by `onnx-community` [h2] | 2024-11 | Yes |
| **`nvidia/quality-classifier-deberta`** [h20] | High, Medium, Low | Apache-2.0 | NeMo Curator, Apache-2.0 (not opened) | 184 M (DeBERTa-v3-base); 735 MB; 1024-token context | English | Accuracy 0.825 on 7 128 samples where all three annotators agreed, a subset of the training data; self-reported [h20] | safetensors via a custom `PyTorchModelHubMixin` class, not `AutoModel`; an export needs that class | 2025-09 | Yes |
| **DCLM fastText quality filter** `mlfoundations/fasttext-oh-eli5` [h21] | hq, cc | MIT | MIT (DCLM repo, not opened) | Bigram fastText; **2.4 GB** | English | No classifier metric; the paper judges it by the LLM it filters data for [p4] | fastText `.bin`; Rust crate `fasttext` 0.8.1 (MIT) says pure Rust and loads `.bin` [c3]; no neural runtime needed | 2024-08 | Yes by license; size rules out git and strains a release |

### AI-generated filler

Detectors of machine-written text are unreliable in general, not only these. OpenAI withdrew its own
classifier in July 2023: it caught 26% of AI-written text and flagged 9% of human text [a1].
Detectors flag non-native English writers' text as AI-written far more often than native writers'
[a2], which on mek means flagging newcomers whose first language is not English. On the RAID
benchmark, detectors "are easily fooled" by adversarial attacks, sampling changes and unseen models
[a3]. Any of these is at best one weak feature, never a gate.

| Model | Labels | Weights license | Code license | Params / file | Languages | Published accuracy (benchmark) | Ships as | Card date | License allows redistribution? |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`openai-community/roberta-base-openai-detector`** [h22] | GPT-2 output vs WebText | MIT | MIT (gpt-2-output-dataset) [g1] | 125 M; 501 MB (large: 356 M, 1.4 GB) | English | ~95% on GPT-2 1.5B output, per OpenAI [h22]; the card warns against using it on ChatGPT text | PyTorch, TF, safetensors; ONNX by `onnx-community` [h2] | 2024-02; trained 2019, stale for 2026 models | Yes |
| **`Hello-SimpleAI/chatgpt-detector-roberta`** [h23] | ChatGPT vs human | **No license tag** | Repo on GitHub, not checked | ~125 M; 499 MB | English | See the HC3 paper [p5]; trained on all of HC3 with no held-out split [h23] | PyTorch only | 2023-01, stale | **No**; training data HC3 is CC-BY-SA-4.0 [b3] |
| **`fakespot-ai/roberta-base-ai-text-detection-v1`** [h24] | AI vs human | Apache-2.0 | ApolloDFT repo, not checked | 125 M; 499 MB | English | Not on the card; a technical report is in the ApolloDFT repository [h24] | PyTorch, safetensors; expects the authors' `clean_text` preprocessing | 2025-02 | Yes |
| **`desklib/ai-text-detector-v1.01`** [h25] | AI vs human | MIT | GitHub repo, not checked | 434 M (DeBERTa-v3-large); 1.7 GB | English | Claims the top of the RAID leaderboard "at the time of submission"; self-reported [h25] | safetensors with a custom mean-pooling head (not `AutoModel`) | 2025-02 | Yes; 1.7 GB is heavy for a CPU decision model |

## Excluded, and why

- **Perspective API** (Google, Jigsaw): an API, not a local model, so it breaks "CPU inference in
  Rust" and sends strangers' text to a third party. It also ends: the service runs until
  2026-12-31 and has taken no new usage since February 2026 [e1].
- **OpenAI moderation** (`omni-moderation-latest`): an API only, free to call [e2]. Same objections.
  Its public evaluation set (`mmathys/openai-moderation-api-evaluation`, MIT) is what
  `KoalaAI/Text-Moderation` trained on [h14].
- **Llama Guard** (Meta; Llama Guard 3 1B has 1.5 B parameters under the Llama 3.2 license, Llama
  Guard 4 has 12 B [e3]): a decoder LLM that answers by generating text ("safe", or "unsafe" and the
  category). That breaks the first rule in AGENTS.md (never an LLM, never generates text). It is
  also two orders of magnitude bigger than an encoder classifier, gated behind Meta's license
  acceptance, and the license is not OSI-approved. **ShieldGemma** (2.6 B, Gemma license) and
  **Granite Guardian 3.x** (8 B, Apache-2.0) are excluded for the same reason [e3]; IBM's HAP
  encoders above are the non-LLM alternative from the same family.
- **Perplexity-based AI-text detectors** (Binoculars, DetectGPT and the like) need a language model
  to score the text, so they bring an LLM in.

### After decision 0002

[Decision 0002](../decisions/0002-language-models.md) (2026-12-21) lets a small open language model
read the input and score it or pick among given options. It still may not write free text. **The
choices for the owner below don't change**; the reasons for two exclusions do:

- **Llama Guard, ShieldGemma, Granite Guardian 3.x.** Being an LLM no longer excludes them by itself.
  Run as published they write their verdict as text, which is still not allowed; read as a score for
  "safe" against "unsafe", they would fit the new rule. They stay out for other reasons. Llama Guard and
  ShieldGemma come under their vendors' own licenses, so they are not clearly "open", and at 1.5 B to
  12 B parameters all of them are far bigger than the encoders above. Granite Guardian 3.x is
  Apache-2.0, so only its size (8 B) keeps it out. A smaller open model of this sort would be a
  candidate, measured on [the moderation eval](../evals.md#the-moderation-eval) like the rest.
- **Perplexity-based AI-text detectors.** Bringing a language model in no longer excludes them. The
  evidence against detectors of AI-written text ([above](#ai-generated-filler)) does not depend on
  the rule, so they are at best one weak feature, never a gate.
- **Perspective API and OpenAI moderation** stay out: they are services, not local models.

Two of the other rules also read differently for the encoders listed above, taking them as language
models: they need the same answer on one machine and build, no longer on every CPU, and the eval has
to report the difference. Whether a score and a threshold explain a decision well enough is still
[open](#open-questions-for-the-owner).

## Licensing and provenance

- **Weights you may ship** (Apache-2.0, MIT, BSD-3-Clause, CC-BY-4.0): Detoxify and its unitary
  mirrors, Granite HAP, `cardiffnlp/twitter-roberta-base-hate-latest`, OTIS, `mshenoda/roberta-spam`,
  the mariagrandury SMS model, FineWeb-Edu, NVIDIA's quality classifier, the DCLM fastText filter,
  OpenAI's GPT-2 detectors, Fakespot and Desklib. Shipping means the license text and any NOTICE go
  with the file. The base models are permissive too (BERT and DistilBERT Apache-2.0, RoBERTa,
  XLM-R and DeBERTa-v3 MIT).
- **OpenRAIL** (`s-nlp`, `textdetox`, KoalaAI): redistribution is allowed but carries use
  restrictions every downstream user must accept and pass on. That is not an open-source license
  and does not match tot's FSL-1.1-ALv2; it would need its own license file beside the weights
  and the owner's agreement.
- **No license** (`martin-ha`, `cardiffnlp/twitter-roberta-base-offensive`, `facebook/...-r4-target`,
  `citizenlab`, `mrm8488`, `Hello-SimpleAI`): not redistributable, and not safely usable without
  asking the authors.
- **Training data.** Jigsaw 2018 is CC0, but its comment text is Wikipedia's, under CC-BY-SA-3.0
  [b4]; Civil Comments (Jigsaw 2019) is CC0 text and labels [b5]. Whether weights trained on
  share-alike text are themselves bound by it is legally unsettled; none of the cards addresses it.
  The Kaggle competitions had their own rules, not read here. FineWeb-Edu's labels come from
  Llama-3-70B-Instruct [h19], so the classifier learned one LLM's idea of quality, under an
  annotation set licensed ODC-BY [b6]; whether the Llama 3 license reaches a model trained on those
  outputs was not checked. The DCLM filter's "high quality" side is OpenHermes 2.5 (largely
  GPT-4-written) and Reddit ELI5 [h21], so it rewards text that looks like chatbot answers, which is
  close to the AI filler mek wants to catch. The spam models' SMS data is CC-BY-4.0 [b1]; the Enron
  and Telegram parts of `mshenoda/spam-messages` have no license tag on Hugging Face.
- **Size in the repository.** Only the 4.4 M-parameter spam models (17.6 MB) are small enough to sit
  in git, and the one with a license (OTIS) has unknown training data. Everything else would have to be a release
  asset or a file fetched and checked by hash, as #40 proposes for datasets, if tot shipped
  third-party weights at all (an open question below).
- **#17 is not touched** by any of this: these are public stand-ins. Hosted mek's own weights and
  thresholds stay outside the repository whichever is chosen.

## Known biases

- **Identity terms.** Toxicity models trained on Jigsaw data score neutral mentions of identity
  groups as toxic. `martin-ha`'s own card shows subgroup AUC 0.689 for "muslim" and calls a neutral
  sentence about Muslims toxic [h4]; Detoxify says swearing is scored toxic whatever the intent,
  which "could present some biases towards already vulnerable minority groups", and cites work on
  racial bias in hate-speech detection [d1]. HateCheck [p6] was built to measure exactly this (29
  functional tests, including non-hateful uses of identity terms and reclaimed slurs); no candidate
  here publishes a HateCheck score except the Dynabench R4 paper's qualitative claim [p2].
- **Dialect and non-native English.** The racial-dialect finding cited by Detoxify [d1] and the AI
  detectors' bias against non-native writers [a2] both point at the people #16 wants to protect:
  legitimate newcomers.
- **Domain.** SMS spam ("call 0906... to claim your prize") is not forge spam (link drops in issues,
  SEO comments, fake pull requests). FineWeb-Edu and NVIDIA's classifier grade web pages for
  pretraining data; a terse but valid bug report is likely to score "low" on both.

## Choices for the owner

Grouped by task. Each item is an option with its trade-off; the owner picks one or more per task
(or none). All of them would be measured on #16's per-slice evals before anything gates.

### Toxicity

1. **Detoxify `original` (unitary/toxic-bert), through the existing ONNX export.** Apache-2.0
   weights and code, an int8 ONNX file at 110 MB, the best-known benchmark (Jigsaw 2018), the most
   used. Trade-off: Wikipedia talk-page domain, the identity-term bias, and no explanation beyond a
   score per label.
2. **Detoxify `unbiased`.** Same family, trained to reduce identity-term bias, with the richer
   label set. Trade-off: 125 M parameters and no official ONNX; the bias is reduced, not gone.
3. **Granite Guardian HAP 38M.** Apache-2.0, 38 M parameters, the smallest licensed toxicity model,
   built for CPU latency. Trade-off: one binary label, training data undisclosed, accuracy only in a
   chart, and only a community ONNX export.
4. **Detoxify `multilingual`** or **`textdetox/bert-multilingual-toxicity-classifier`**, if
   non-English text matters from the start. Trade-off: 178 to 278 M parameters; textdetox is
   OpenRAIL++, and its per-language F1 drops to about 0.5 for some languages.

### Spam

1. **TF-IDF plus a logistic model, trained by tot** on the SMS Spam Collection now (CC-BY-4.0; the Enron copy cited above has no license tag, so it
   needs a licensed source first), and
   on #16's data later. Fully explainable (each token's weight), tiny, no neural runtime, runs on
   the own linear evaluator, weights are ours. Trade-off: it is a baseline to train, not a
   pretrained model, and SMS and email are not forge spam.
2. **`mshenoda/roberta-spam`.** MIT, trained on three spam sources, the strongest published numbers.
   Trade-off: 125 M parameters for a task a linear model may match; self-reported on a random split
   of the same sources.
3. **OTIS.** BSD-3-Clause, 4.4 M parameters, ONNX in the repository, small enough for a test
   fixture. Trade-off: no published accuracy and unknown training data.

### Low-quality text

1. **FineWeb-Edu classifier.** Apache-2.0, 109 M parameters, ONNX export exists, a score from 0 to
   5. Trade-off: measures "educational value" for pretraining data, from one LLM's labels; ordinary
   short issues will score low.
2. **NVIDIA quality classifier.** Apache-2.0, human labels, three classes. Trade-off: 184 M
   parameters, a custom head that complicates the ONNX export, and accuracy measured on its own
   training data's agreed subset.
3. **DCLM fastText filter.** MIT, no neural runtime, word features a person can inspect. Trade-off:
   2.4 GB, and "high quality" means "looks like OpenHermes and ELI5 answers", which may reward AI
   filler rather than catch it. Training a small fastText or TF-IDF model on #16's data is the
   alternative.

### AI-generated filler

1. **No detector; rely on spam, quality and behavior signals.** Given [a1] [a2] [a3], the safe
   choice for a system that must not harm newcomers. Trade-off: no direct signal for AI filler.
2. **`fakespot-ai/roberta-base-ai-text-detection-v1`, as one weak feature only.** Apache-2.0,
   125 M, trained on 2020s models. Trade-off: unreliable as above, with a preprocessing step to
   port to Rust.
3. **`desklib/ai-text-detector-v1.01`, as one weak feature only.** MIT, claims the RAID lead.
   Trade-off: 434 M parameters and 1.7 GB, the largest model here, and a custom head.

The OpenAI GPT-2 detectors are licensed and small enough, but trained on 2019 GPT-2 text; they are
listed for completeness, not as an option.

## Open questions for the owner

- Should tot ship third-party weights at all? README says tot ships no models of its own beyond
  what #33 allows, and the model format is still open in #3; every "release asset" above assumes yes.
- Are OpenRAIL weights acceptable in tot's releases, given the use restrictions they carry?
- Does "every decision explained" accept a transformer's score and threshold, or does it require
  feature attributions? If the latter, only the linear and fastText options qualify today.
- Is a 100 to 500 MB model acceptable as a release asset, or should tot prefer models under some
  size?
- English only first, or multilingual from the start?

## Not verified

- No model was downloaded or run; no latency, accuracy or ONNX export was checked here. #15 does
  that for the chosen one.
- Whether each model's ONNX export loads in `tract` (only `tract`'s ALBERT example [t1] was seen).
- Every accuracy figure is the authors' own; none was reproduced. The ~97.6% SMS SVM baseline is
  from a secondary table, not the 2011 paper [p3].
- Parameter counts marked "~" are inferred from fp32 file size; two cards contradict their files
  (`s-nlp` says RoBERTa-large, `textdetox` XLM-R-large reports 278 M).
- The licenses of the GitHub code repositories marked "not checked" or "not opened", and the
  Kaggle competition rules for the Jigsaw data.
- Whether the `fasttext` crate is pure Rust throughout (its repository also holds a
  `cfasttext-sys` directory [c3]) and whether it loads the DCLM `.bin`.
- Granite HAP's training data, and the values in its latency and accuracy charts (images only).
- Whether the Llama 3 license's terms on outputs reach the FineWeb-Edu classifier.
- No published CPU latency was found for any candidate, beyond IBM's relative 8x claim [i1].

## Sources

All read on 2026-12-14. Model metadata (license tag, parameter count, file sizes, last change) is
from the Hugging Face API, `https://huggingface.co/api/models/<id>`, for each model below.

- [d1] Detoxify README and license (Apache-2.0; v0.5.4, 2026-10-14):
  <https://github.com/unitaryai/detoxify>
- [d2] Detoxify releases (ALBERT `original-small`, `unbiased-small` checkpoints in v0.1.2):
  <https://github.com/unitaryai/detoxify/releases>
- [h1] <https://huggingface.co/unitary/toxic-bert>,
  <https://huggingface.co/unitary/unbiased-toxic-roberta>,
  <https://huggingface.co/unitary/multilingual-toxic-xlm-roberta>
- [h2] Community ONNX exports:
  <https://huggingface.co/protectai/unbiased-toxic-roberta-onnx>,
  <https://huggingface.co/onnx-community/unbiased-toxic-roberta-ONNX>,
  <https://huggingface.co/onnx-community/fineweb-edu-classifier-ONNX>,
  <https://huggingface.co/onnx-community/roberta-base-openai-detector-ONNX>,
  <https://huggingface.co/onnx-community/bert-tiny-finetuned-sms-spam-detection-ONNX>,
  <https://huggingface.co/KantiArumilli/granite-guardian-hap-38m-onnx>
- [h3] <https://huggingface.co/Xenova/toxic-bert>
- [h4] <https://huggingface.co/martin-ha/toxic-comment-model>
- [h5] <https://huggingface.co/s-nlp/roberta_toxicity_classifier>
- [h6] <https://huggingface.co/textdetox/xlmr-large-toxicity-classifier>
- [h7] <https://huggingface.co/textdetox/bert-multilingual-toxicity-classifier>
- [h8] <https://huggingface.co/ibm-granite/granite-guardian-hap-38m>
- [h9] <https://huggingface.co/ibm-granite/granite-guardian-hap-125m>
- [h10] <https://huggingface.co/cardiffnlp/twitter-roberta-base-offensive>
- [h11] <https://huggingface.co/cardiffnlp/twitter-roberta-base-hate-latest>
- [h12] <https://huggingface.co/facebook/roberta-hate-speech-dynabench-r4-target>
- [h13] <https://huggingface.co/citizenlab/distilbert-base-multilingual-cased-toxicity>
- [h14] <https://huggingface.co/KoalaAI/Text-Moderation>
- [h15] <https://huggingface.co/mrm8488/bert-tiny-finetuned-sms-spam-detection>
- [h16] <https://huggingface.co/Titeiiko/OTIS-Official-Spam-Model>
- [h17] <https://huggingface.co/mshenoda/roberta-spam>
- [h18] <https://huggingface.co/mariagrandury/roberta-base-finetuned-sms-spam-detection>
- [h19] <https://huggingface.co/HuggingFaceFW/fineweb-edu-classifier>
- [h20] <https://huggingface.co/nvidia/quality-classifier-deberta>
- [h21] <https://huggingface.co/mlfoundations/fasttext-oh-eli5>
- [h22] <https://huggingface.co/openai-community/roberta-base-openai-detector>,
  <https://huggingface.co/openai-community/roberta-large-openai-detector>
- [h23] <https://huggingface.co/Hello-SimpleAI/chatgpt-detector-roberta>
- [h24] <https://huggingface.co/fakespot-ai/roberta-base-ai-text-detection-v1>
- [h25] <https://huggingface.co/desklib/ai-text-detector-v1.01>
- [i1] IBM Research, "A toxic language filter built for speed", 2024-09-09:
  <https://research.ibm.com/blog/efficient-llm-hap-detector>
- [g1] OpenAI GPT-2 output dataset and detector (MIT): <https://github.com/openai/gpt-2-output-dataset>
- [b1] SMS Spam Collection, UCI (CC-BY-4.0, 5 574 messages):
  <https://archive.ics.uci.edu/dataset/228/sms+spam+collection>
- [b2] TweetEval leaderboard and terms: <https://github.com/cardiffnlp/tweeteval>
- [b3] HC3 dataset (CC-BY-SA-4.0): <https://huggingface.co/datasets/Hello-SimpleAI/HC3>
- [b4] Jigsaw Toxic Comment Classification dataset card (CC0; text under Wikipedia's CC-BY-SA-3.0):
  <https://huggingface.co/datasets/google/jigsaw_toxicity_pred>
- [b5] Civil Comments dataset card (CC0): <https://huggingface.co/datasets/google/civil_comments>
- [b6] FineWeb-Edu Llama 3 annotations (ODC-BY):
  <https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu-llama3-annotations>
- [p1] Antypas, Camacho-Collados, "Robust Hate Speech Detection in Social Media: A Cross-Dataset
  Empirical Evaluation", WOAH 2023: <https://aclanthology.org/2023.woah-1.25>
- [p2] Vidgen, Thrush, Waseem, Kiela, "Learning from the Worst: Dynamically Generated Datasets to
  Improve Online Hate Detection", ACL 2021: <https://arxiv.org/abs/2012.15761>
- [p3] Almeida, Gómez Hidalgo, Yamakami, "Contributions to the study of SMS spam filtering: new
  collection and results", DocEng 2011: <https://doi.org/10.1145/2034691.2034742>; the accuracy
  figure was read from a secondary table that cites it:
  <https://publicaciones.ucuenca.edu.ec/ojs/index.php/maskana/article/download/1971/1409/5598>
- [p4] Li et al., "DataComp-LM", 2024: <https://arxiv.org/abs/2406.11794>
- [p5] Guo et al., "How Close is ChatGPT to Human Experts?" (HC3), 2023:
  <https://arxiv.org/abs/2301.07597>
- [p6] Röttger et al., "HateCheck: Functional Tests for Hate Speech Detection Models", ACL 2021:
  <https://aclanthology.org/2021.acl-long.4>; test suite (CC-BY-4.0):
  <https://huggingface.co/datasets/Paul/hatecheck>
- [a1] OpenAI, "New AI classifier for indicating AI-written text" (withdrawn 2023-07-20):
  <https://openai.com/index/new-ai-classifier-for-indicating-ai-written-text/>
- [a2] Liang, Yuksekgonul, Mao, Wu, Zou, "GPT detectors are biased against non-native English
  writers", 2023: <https://arxiv.org/abs/2304.02819>
- [a3] Dugan et al., "RAID: A Shared Benchmark for Robust Evaluation of Machine-Generated Text
  Detectors", 2024: <https://arxiv.org/abs/2405.07940>
- [e1] Perspective API, shutdown notice: <https://perspectiveapi.com/>
- [e2] OpenAI moderation guide: <https://developers.openai.com/api/docs/guides/moderation>
- [e3] <https://huggingface.co/meta-llama/Llama-Guard-3-1B>,
  <https://huggingface.co/meta-llama/Llama-Guard-4-12B>,
  <https://huggingface.co/google/shieldgemma-2b>,
  <https://huggingface.co/ibm-granite/granite-guardian-3.3-8b>
- [c1] `tokenizers` on crates.io: <https://crates.io/crates/tokenizers>
- [c2] `linfa-logistic` on crates.io: <https://crates.io/crates/linfa-logistic>
- [c3] `fasttext` on crates.io and its README: <https://crates.io/crates/fasttext>,
  <https://github.com/messense/fasttext-rs>
- [t1] `tract` examples (`pytorch-albert-v2`): <https://github.com/sonos/tract/tree/main/examples>
