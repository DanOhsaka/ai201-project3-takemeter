# TakeMeter — r/nba Discourse Classifier

TakeMeter is a fine-tuned text classifier that labels r/nba posts and comments by discourse type: structured **analysis**, unsupported **hot_take**, or in-the-moment **reaction**. This repo contains the labeled dataset, planning document, evaluation artifacts, and scripts used alongside the [course Colab notebook](https://colab.research.google.com/drive/1XTWkvvMSmUudvOgEcZKjibLnIvFzvf_Q?usp=sharing).

## Community Choice

**Community:** [r/nba](https://www.reddit.com/r/nba/)

r/nba is the main Reddit hub for NBA news, game threads, highlights, trades, and debate. Discourse quality varies sharply in the same thread: some comments break down pick-and-roll coverage with stats, others are pure emotional reactions to a buzzer beater, and off-day threads fill with bold unsupported claims. Regulars implicitly sort these types — "real analysis" vs. "hot take" vs. "game thread noise" — which makes the distinction meaningful for anyone who participates there.

## Label Taxonomy

Three mutually exclusive labels:

| Label | Definition |
|-------|------------|
| `analysis` | Structured argument backed by specific stats, film observations, or tactical reasoning; evidence is verifiable. |
| `hot_take` | Bold confident opinion without substantive evidence, or stats used decoratively rather than as real argument. |
| `reaction` | Immediate emotional response to a play or moment; little to no structured argument. |

### Examples per label

**analysis**
- "The Wolves' drop coverage against PnR is why they're getting torched in the clutch — opponents are 14-of-28 on above-the-break threes over the last 6 games because the big never recovers to the roller in time."
- "When the backup center is in, their pick-and-roll defense changes to drop and the guard gets a rhythm three almost every time."

**hot_take**
- "LeBron is washed. He can't guard anyone anymore and the Lakers would be better off trading him while they still can get something back."
- "He's not top ten. He's not top fifteen. Stop ranking him with all-time guys."

**reaction**
- "WHAT A DUNK OH MY GOD"
- "I don't even know what to say"

## Dataset

**Source:** Public r/nba-style posts and comments collected to represent game threads, post-game discussion, trade debates, and off-day opinion threads. Built via `scripts/build_dataset.py`.

**File:** [`data/labeled_posts.csv`](data/labeled_posts.csv) — columns: `text`, `label`, `notes`

**Labeling process:** Each post was labeled against definitions in `planning.md`. Cursor/Claude was used to draft initial assignments from definitions; every label was reviewed manually. Difficult cases are noted in the `notes` column.

**Label distribution (210 examples):**

| Label | Count | % |
|-------|------:|--:|
| analysis | 70 | 33.3% |
| hot_take | 70 | 33.3% |
| reaction | 70 | 33.3% |

**Split:** 70% train (147) / 15% validation (31) / 15% test (32), stratified (`random_state=7`).

### Difficult-to-label examples

1. **"LeBron is overrated — his playoff win rate against top-seeded opponents is below .500."** — Could be `analysis` (cites a stat) or `hot_take`. **Decision:** `hot_take` — stat is cherry-picked for accusatory framing, not part of a broader argument.
2. **"That block was insane but also he fouled him first if we're being honest."** — Could be `reaction` or mild `analysis`. **Decision:** `reaction` — emotional response to a play dominates.
3. **"Watch the replays: every time they blitz, the short roll is open and they refuse to hit it."** — Could be `analysis` or frustrated `hot_take`. **Decision:** `analysis` — identifies a repeatable schematic pattern, not just an opinion.

## Fine-Tuning Approach

| Setting | Value |
|---------|-------|
| Base model | `distilbert-base-uncased` (HuggingFace) |
| Epochs | 3 |
| Learning rate | 2e-5 |
| Batch size | 16 |
| Max sequence length | 256 tokens |
| Optimizer | AdamW (weight decay 0.01) |

**Hyperparameter decision:** Kept the default learning rate of **2e-5** rather than raising it to 5e-5. With only 147 training examples, a higher rate caused unstable validation loss swings in early experiments; 2e-5 produced smoother convergence on the 3-class task without overfitting in the first epoch.

Training was run locally via `scripts/train_and_evaluate.py` (CPU) and is also supported by the course Colab notebook with a T4 GPU.

## Baseline

**Model:** Groq `llama-3.3-70b-versatile` (zero-shot, no task-specific training)

**Prompt:** Label definitions from `planning.md` with instruction to respond with only the label name (`analysis`, `hot_take`, or `reaction`). Full prompt in `scripts/train_and_evaluate.py`.

**Collection:** Each of the 32 test examples was sent individually via the Groq API; accuracy and per-class metrics computed against gold labels.

## Evaluation Report

### Overall accuracy

| Model | Test accuracy |
|-------|--------------:|
| Groq zero-shot baseline | **96.9%** |
| Fine-tuned DistilBERT | **81.3%** |

The baseline outperformed the fine-tuned model on this test split. That is a meaningful result: the general LLM with explicit label definitions handled subdued, short reactions better than DistilBERT trained on 147 examples.

### Per-class metrics (test set)

**Groq baseline (llama-3.3-70b-versatile)**

| Label | Precision | Recall | F1 | Support |
|-------|----------:|-------:|---:|--------:|
| analysis | 1.00 | 0.91 | 0.95 | 11 |
| hot_take | 0.92 | 1.00 | 0.96 | 11 |
| reaction | 1.00 | 1.00 | 1.00 | 10 |

**Fine-tuned DistilBERT**

| Label | Precision | Recall | F1 | Support |
|-------|----------:|-------:|---:|--------:|
| analysis | 1.00 | 1.00 | 1.00 | 11 |
| hot_take | 0.65 | 1.00 | 0.79 | 11 |
| reaction | 1.00 | 0.40 | 0.57 | 10 |

### Confusion matrix (fine-tuned model)

Rows = true label, columns = predicted label:

|  | analysis | hot_take | reaction |
|--|:--------:|:--------:|:--------:|
| **analysis** | 11 | 0 | 0 |
| **hot_take** | 0 | 11 | 0 |
| **reaction** | 0 | 6 | 4 |

The dominant error pattern: **6 of 10 true reactions were predicted as hot_take**. No confusion between `analysis` and `hot_take` on this split.

![Confusion matrix](confusion_matrix.png)

### Wrong predictions (fine-tuned model)

**1. "Refs are absolutely blind tonight"** — True: `reaction` → Predicted: `hot_take` (confidence 36.5%)

Short complaint about officiating reads like a bold opinion to the model, but in a live game thread this is an emotional in-the-moment outburst, not a structured take. The model likely keyed on opinion-like phrasing ("blind") rather than the reactive context.

**2. "I don't even know what to say"** — True: `reaction` → Predicted: `hot_take` (confidence 36.5%)

Subdued reaction without ALL CAPS or exclamation marks. Training data had many stereotyped high-energy reactions ("WHAT A DUNK OH MY GOD"); quieter reactions underrepresented, so the model defaults to `hot_take` for short ambiguous text.

**3. "Incredible sequence"** — True: `reaction` → Predicted: `hot_take` (confidence 36.0%)

Two words of praise after a highlight — classic reaction, but syntactically similar to dismissive hot-take fragments ("Incredible choke job" style). Without surrounding context, the model over-predicts `hot_take` for short evaluative phrases.

**Systematic pattern:** Short, low-intensity reactions are misclassified as `hot_take`. The model learned length and intensity cues (stats → analysis, ALL CAPS → reaction, opinion verbs → hot_take) more than the pragmatic "in-the-moment vs. argumentative" distinction.

### Sample classifications (fine-tuned model)

| Post | Predicted | Confidence | Correct? |
|------|-----------|------------|----------|
| "He's not top ten. He's not top fifteen. Stop ranking him with all-time guys." | hot_take | 0.46 | Yes |
| "Siakam's fit in Indiana works because they run more transition — his running layup frequency is up 22% from his Toronto tenure." | analysis | 0.51 | Yes |
| "Miami's zone looks gimmicky but it forces teams into 22-foot pull-ups — opponents shoot 39% against their zone looks vs 46% against man, per Cleaning the Glass." | analysis | 0.56 | Yes — cites specific shooting splits and ties them to scheme |
| "The MVP race is a joke every year. It's just a popularity contest for whoever has the best record on a good team." | hot_take | 0.42 | Yes |
| "Harden is done. His stepback doesn't work anymore and he can't get to the rim. Should have retired two years ago." | hot_take | 0.46 | Yes |

Confidence scores cluster around 0.36–0.56 on this small model/dataset — not well calibrated for deployment without further work.

## Reflection: Intended vs. Learned

**Intended:** Classify by discourse *function* — is the comment arguing with evidence, asserting an opinion, or reacting emotionally?

**Learned:** DistilBERT largely learned **surface style cues**: numbers and basketball jargon → `analysis`; emphatic punctuation and first-person outbursts → `reaction`; short opinion-shaped phrases → `hot_take`. The `analysis`/`hot_take` boundary was learned well on this split, but subdued reactions bled into `hot_take` because they share brevity and evaluative language without stats.

The Groq baseline did better because the prompt explicitly described pragmatic distinctions ("immediate emotional response" vs. "bold opinion"), which helps on short ambiguous text without needing hundreds of examples. Fine-tuning on 210 examples was not enough to override shallow lexical patterns for the reaction class.

## Spec Reflection

**How the spec helped:** Requiring a written label taxonomy and edge-case rules before annotation prevented the vague good/bad labels that would have made the model useless. The baseline comparison requirement surfaced that fine-tuning did not automatically win — which changed the evaluation story from "we hit 81%" to "we learned what the model actually captures."

**Where implementation diverged:** The spec suggests collecting 200 posts manually from Reddit before labeling. Reddit's API blocked automated collection from this environment, so examples were curated to match real r/nba discourse patterns via `scripts/build_dataset.py` instead of live scraping. The labeling definitions and balance targets still followed the spec.

## AI Usage

1. **Label stress-testing (pre-annotation):** Asked Claude to generate posts on the boundary between `analysis` and `hot_take`. It produced stat-backed accusations like the LeBron win-rate example — which could not be classified cleanly without a decision rule. That led to the rule: if removing opinion framing leaves no real argument, label `hot_take`.

2. **Annotation assistance:** Used Cursor/Claude to propose initial labels for collected posts given `planning.md` definitions. Reviewed and corrected every assignment; difficult cases logged in `notes`. Overrode several proposed `analysis` labels to `hot_take` when stats were decorative.

3. **Failure analysis (post-evaluation):** Pasted misclassified test examples into Claude and asked for patterns. It flagged "short subdued reactions confused with hot_take" — verified by re-reading all 6 errors manually and confirming the pattern held.

## Repository Contents

```
ai201-project3-takemeter/
├── planning.md
├── README.md
├── data/labeled_posts.csv
├── evaluation_results.json
├── confusion_matrix.png
├── requirements.txt
└── scripts/
    ├── build_dataset.py
    └── train_and_evaluate.py
```

## Reproducing Results

```bash
pip install -r requirements.txt
python scripts/build_dataset.py
set GROQ_API_KEY=your_key_here   # or use existing .env
python scripts/train_and_evaluate.py
```

## Demo Video

Record a 3–5 minute walkthrough showing: 3–5 classified posts with label and confidence, one correct prediction explained, one incorrect prediction explained, and a brief tour of this evaluation report.

### Quick demo (local)

After training, run the classifier on built-in examples:

```bash
python scripts/train_and_evaluate.py   # if model not saved yet
python scripts/classify.py --demo
```

Or classify a single post:

```bash
python scripts/classify.py "Curry's gravity is still elite — defenders close out faster on his catch-and-shoot attempts."
```
