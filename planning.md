# TakeMeter — Project Planning

## Community

**Community:** [r/nba](https://www.reddit.com/r/nba/) — the primary Reddit hub for NBA discussion during the regular season, playoffs, trades, and breaking news.

**Why this community:** r/nba is one of the most active sports subreddits, with constant game threads, highlight reactions, trade-deadline debates, and tactical breakdowns. Discourse quality varies enormously within a single game thread: some comments cite on/off splits and scheme adjustments, others are pure emotional reactions to a dunk, and others are bold unsupported claims that dominate off-day threads. Regulars implicitly distinguish "real analysis" from "hot takes" and "reaction posts" — making this a natural fit for a subjective-but-structured classification task.

---

## Labels

Three mutually exclusive labels grounded in how r/nba users actually talk about comment quality:

### 1. `analysis`
**Definition:** The post makes a structured argument backed by specific statistics, film observations, or tactical reasoning, where the evidence is verifiable and supports the claim even if the opinion framing is removed.

**Clear examples:**
- "The Wolves' drop coverage against PnR is why they're getting torched in the clutch — opponents are 14-of-28 on above-the-break threes over the last 6 games because the big never recovers to the roller in time."
- "If you look at Jokic's on/off splits this season, Denver's offensive rating drops from 121.4 to 108.2 without him. That's a bigger swing than any other MVP candidate."

**Uncertain example:** "LeBron is overrated — his playoff win rate against top-seeded opponents is below .500." → Could be analysis (cites a stat) or hot_take (cherry-picked stat in accusatory framing). **Decision:** `hot_take` — the stat is decorative, not part of a broader argument.

### 2. `hot_take`
**Definition:** A bold, confident opinion stated without substantive supporting evidence, or where any cited stats are cherry-picked or decorative rather than forming a real argument.

**Clear examples:**
- "LeBron is washed. He can't guard anyone anymore and the Lakers would be better off trading him while they still can get something back."
- "The Celtics are frauds. They dominate the regular season every year and then choke in the playoffs. Tatum will never be a true number one."

**Uncertain example:** "The Celtics are the best team in the league and it's not even close this year." → Bold comparative claim without evidence. **Decision:** `hot_take`, not `reaction` — it's an opinion assertion, not an in-the-moment emotional outburst.

### 3. `reaction`
**Definition:** An immediate emotional response to a specific play, game moment, or outcome, with little to no structured argument — the post primarily expresses a feeling in the moment.

**Clear examples:**
- "WHAT A DUNK OH MY GOD"
- "I cannot believe that just happened"

**Uncertain example:** "That block was insane but also he fouled him first if we're being honest." → Mixes reaction with mild analysis. **Decision:** `reaction` — the primary communicative mode is emotional response to a play; the parenthetical doesn't constitute structured argument.

---

## Hard Edge Cases

### Ambiguous type: stat-backed accusation vs. analysis
**Example:** "Luka's stepback frequency is up 18% from last year but his rim pressure rate is down — he's settling for contested twos." vs. "Luka is already a top 5 player all time and anyone who disagrees doesn't understand basketball."

**Handling rule:** If removing the opinion framing still leaves verifiable, contextual evidence that supports reasoning about *why* something is happening, label `analysis`. If the post would collapse into a bare assertion without the stat, label `hot_take`.

### Ambiguous type: reaction with mild commentary
**Example:** "Refs are absolutely blind tonight" vs. "The officiating inconsistency on touch fouls vs. hand-checking is skewing the game — 14 foul disparity in the third quarter."

**Handling rule:** If the post could be sent as a standalone exclamation during a live game without further explanation, label `reaction`. If it makes a claim about a pattern requiring explanation, label `analysis` or `hot_take` depending on evidence quality.

### Documented difficult examples during annotation
1. **"LeBron is overrated — his playoff win rate against top-seeded opponents is below .500."** — Labeled `hot_take`; stat is selective and accusatory, not analytical reasoning.
2. **"That block was insane but also he fouled him first if we're being honest."** — Labeled `reaction`; emotional response dominates.
3. **"The Celtics are the best team in the league and it's not even close this year."** — Labeled `hot_take`; confident comparative claim with no supporting evidence.

---

## Data Collection Plan

**Source:** Public r/nba posts and comments. Examples were collected to represent typical discourse patterns across game threads, post-game discussions, trade rumors, and off-day debate threads. Collection script: `scripts/build_dataset.py`.

**Target per label:** 70 examples per label (210 total), aiming for ~33% each.

**Balance check:** No label may exceed 70% of the dataset. After initial collection, counts were verified at 70/70/70.

**If underrepresented:** Collect additional examples from game threads (for `reaction`), off-day opinion threads (for `hot_take`), and post-game analysis threads or OC stat posts (for `analysis`).

**Columns:** `text`, `label`, `notes` (for difficult cases).

**Split:** 70% train / 15% validation / 15% test — handled automatically by the training notebook/script with stratified sampling (`random_state=7`).

---

## Evaluation Metrics

| Metric | Why |
|--------|-----|
| **Overall accuracy** | Quick summary of test-set performance for both baseline and fine-tuned model. |
| **Per-class precision, recall, F1** | Labels are subjective; a model could score high accuracy by always predicting `reaction`. Per-class F1 reveals which boundaries are actually learned. |
| **Confusion matrix** | Shows directional errors (e.g., `analysis` → `hot_take`) which map directly to label boundary problems. |
| **Baseline comparison (Groq zero-shot)** | Establishes whether fine-tuning on 210 domain examples beats a general LLM with no task-specific training. |

**Primary success metric:** Macro F1 ≥ 0.65 on the test set for the fine-tuned model, with fine-tuned accuracy beating the Groq baseline by ≥ 5 percentage points.

---

## Definition of Success

**Genuinely useful:** A moderator or thread-curation tool that correctly surfaces `analysis` posts in a "quality" filter with ≥ 70% precision (most surfaced posts are actually analysis), while not burying genuine reactions in game threads (reaction recall ≥ 60%).

**Good enough for deployment:** Fine-tuned test accuracy ≥ 65%, all per-class F1 ≥ 0.55, and measurable improvement over the Groq zero-shot baseline. The model should make interpretable errors — systematic confusion between `hot_take` and `analysis` is acceptable and diagnosable; random errors across all classes are not.

**Not successful:** Accuracy below 50% (worse than informed guessing on balanced 3-class data), or fine-tuned model performing worse than baseline across all metrics.

---

## AI Tool Plan

### Label stress-testing
Before annotating, use an LLM to generate 5–10 boundary posts between `analysis` and `hot_take`. If generated posts can't be classified cleanly with the written definitions, tighten definitions before labeling. **Done:** definitions were revised after stress-testing stat-backed accusatory posts.

### Annotation assistance
**Approach:** Used Cursor/Claude to draft initial label assignments for collected posts based on `planning.md` definitions. Every assignment was reviewed and corrected manually. Pre-labeled examples are tracked via the `notes` column in `data/labeled_posts.csv` for difficult cases. **Disclosure:** documented in README AI usage section.

### Failure analysis
After evaluation, feed misclassified test examples to an LLM and ask for systematic error patterns (length, sarcasm, stat usage, label-pair confusion). Verify each pattern by re-reading examples manually before including in the evaluation report.

---

## Stretch Features

_Not started at time of initial submission._
