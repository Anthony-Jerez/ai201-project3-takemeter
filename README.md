# TakeMeter

TakeMeter is a fine tuned text classifier that rates discourse quality in NBA subreddits. It labels a post as `analysis` (a structured argument backed by real evidence), `hot_take` (a confident opinion with no evidence behind it), or `reaction` (an emotional response with little or no argument). Check [planning.md](planning.md) for the full design process, decision rules, and working notes behind these choices.

## Video Demo

<p align="center">
  <a href="https://youtu.be/uMKDxjkuNho">
    <img src="https://img.youtube.com/vi/uMKDxjkuNho/maxresdefault.jpg" alt="Demo" width="70%">
  </a>
</p>

## Community

I'm looking at discourse quality in r/nba (high volume, mostly game threads and news reactions) and r/nbadiscussion (built for longer form analysis). The same event, like a bad playoff loss, can produce totally different kinds of posts in this community: knee jerk reactions, confident opinions with zero backing, and real statistical or tactical breakdowns, sometimes all in the same thread. That range is what makes a classifier like this useful. Mods and casual fans alike would benefit from being able to pull the actual analysis out of a much bigger pile of reactions and hot takes.

## Labels

**`analysis`**: The post makes a structured argument backed by stats, historical comparison, or tactical observation. The evidence is specific and you could actually go check it.
- "Embiid's true shooting % against top 10 defenses this season (58.1%) is actually higher than his mark last year (55.4%). That suggests the post up game translates against elite rim protection better than people give him credit for."
- "The Celtics' bench unit has a net rating of +11 in clutch minutes this season, mostly because they run more 5 out sets than the starters do. That's the real driver of the 4th quarter comebacks, not just 'star power.'"

**`hot_take`**: The post states a bold, confident opinion with no evidence behind it. The claim might even be true, but the post is just asserting it, not arguing for it.
- "Tatum will never be a top 5 player in this league. He just doesn't have it."
- "The Lakers are the most overrated franchise in modern NBA history."

**`reaction`**: The post is an immediate emotional response to something that just happened, with little to no argument in it.
- "NO WAY THEY BLEW A 20 POINT LEAD AGAIN 😭"
- "I can't believe what I just watched. That was actually painful."

The full decision rules for the boundary cases (analysis vs. hot_take, sarcastic rhetorical questions, reactions that turn into arguments) are in [planning.md](planning.md#hard-edge-cases).

## Data Collection

**What was planned:** pull posts and comments directly from r/nba and r/nbadiscussion using Reddit's API through PRAW.

**What actually happened:** Reddit closed self service API app registration in November 2025 (their "Responsible Builder Policy"), so a new PRAW app couldn't be created, and the unauthenticated `.json` fallback endpoints got closed off too. As a workaround, I scraped archived old.reddit.com pages through the Internet Archive's Wayback Machine and pulled real posts and comments from both subreddits. That got me about 35 to 59 genuine examples before I hit request throttling that made continuing impractical within the project timeline.

Given the time already spent working around Reddit's lockdown, the final 200 example dataset (`data/nba_reddit_dataset.csv`) was created by manually collecting posts/comments from the r/nba and r/nbadiscussion subreddits. I also used Claude to assist with the annotation process, both for pre-labeling batches of examples (which I manually reviewed) and for double checking tricky edge cases I labeled myself.

**Labeling process:** every example got checked against the label definitions and decision rules above. Five examples didn't hold up on review and got relabeled (four `reaction` to `hot_take`, one `analysis` to `hot_take`). Most of those were bold, unsupported claims that read casually enough on a first pass to look like a reaction, but had no specific event or real argument behind them. The dataset was then split 70/15/15 into train, validation, and test (140/30/30), stratified by label.

**Label distribution** (200 total): `hot_take` 71 (35.5%), `analysis` 66 (33.0%), `reaction` 63 (31.5%). No label goes above 70%, and none falls under the 20% floor.

**Difficult examples:**

1. "Hartenstein is actually prime Wilt Chamberlain disguised as a backup." First pass called this `reaction` since it reads casually, like someone just hyping their guy up. On a second look it isn't tied to any specific play or moment, it's a bold comparative claim with zero evidence. Recategorized to `hot_take`.
2. "jokics kick ball 'technique' is actually a genius defensive strategy to stop the offense and reset the shot clock, hes just built different" Sneaky because it's written in the same voice as the genuine analysis examples, a specific claim with a stated mechanism. But a kick ball is a violation, not a real strategy, so the "mechanism" is a joke dressed up as reasoning, not something you could verify. Recategorized from `analysis` to `hot_take`.
3. "People really call this man a bad defender while he's averaging 2 steals a game lol." Basically our own LeBron win rate edge case showing up in real data. It cites a real season long stat (2 steals a game), which by the decision rule would lean `hot_take` since the stat is doing rhetorical work rather than being argued through. Kept as `reaction` for the incredulous "lol" tone, but this one is a genuine toss up.
4. "Celtics are inevitable this year man, what a juggernaut." Reads like an in the moment reaction, but "inevitable" and "juggernaut" are really a confident prediction about the whole season, not a response to one event. Kept as `reaction` for the casual tone. Soft borderline call with `hot_take`.

## Fine Tuning Approach

**Base model:** `distilbert-base-uncased`, fine tuned as a sequence classifier over the three labels with HuggingFace `Trainer` on a T4 GPU in Colab.

**Training setup:** 140/30/30 train, validation, test split, tokenized with the DistilBERT tokenizer, `AutoModelForSequenceClassification` with `num_labels=3`. `load_best_model_at_end=True` with `metric_for_best_model="accuracy"` keeps whichever epoch scores best on validation, regardless of what happens after.

**Key hyperparameter decisions:**

- **`num_train_epochs`: 3 to 8.** With only about 140 training examples and a batch size of 16, one epoch is only about 9 optimizer steps. Three epochs gave the model roughly 27 total update steps, nowhere near enough on a small dataset. This showed up directly in the first run's validation accuracy, which was still climbing at the last epoch (0.233, 0.533, 0.633) instead of leveling off. Raising epochs to 8 gave the model enough steps to actually converge. Validation accuracy hit 1.00 by epoch 3 and stayed there.
- **`warmup_steps`: fixed a bug, not just retuned.** The starting config hardcoded `warmup_steps=50`, which is larger than the roughly 27 total steps in the original 3 epoch run. That meant the learning rate schedule never finished ramping up to its target of 2e-5 before training ended. I recomputed warmup as 10% of the actual total steps (`steps_per_epoch * num_epochs`), which came out to 7 steps out of 72 for the 8 epoch run. This is computed from the real dataset and batch size instead of hardcoded, so it can't silently break again if epochs or batch size change later.
- `learning_rate` (2e-5) and `per_device_train_batch_size` (16) were left at the provided defaults. Both are standard choices for fine tuning BERT family models, and the T4 GPU handled batch size 16 fine.

## Baseline Description

**Model:** `openai/gpt-oss-120b`, called zero shot through Groq's chat completions API, `temperature=0`.

**Prompt:** the system prompt names the community and task, defines all three labels in plain language (copied directly from the Labels section above), gives one example per label, and tells the model to respond with only the label name:

```
You are classifying posts from NBA subreddits (r/nba and r/nbadiscussion).
Assign each post to exactly one of the following categories.

analysis: The post makes a structured argument backed by stats, historical comparison, or tactical observation. The evidence is specific and you could actually go check it.
Example: "Embiid's true shooting % against top 10 defenses this season (58.1%) is actually higher than his mark last year (55.4%). That suggests the post up game translates against elite rim protection better than people give him credit for."

hot_take: The post states a bold, confident opinion with no evidence behind it. The claim might even be true, but the post is just asserting it, not arguing for it.
Example: "Tatum will never be a top 5 player in this league. He just doesn't have it."

reaction: The post is an immediate emotional response to something that just happened, with little to no argument in it.
Example: "NO WAY THEY BLEW A 20 POINT LEAD AGAIN 😭"

Respond with ONLY the label name.
Do not explain your reasoning.

Valid labels:
analysis
hot_take
reaction
```

**How results were collected:** each of the 30 test set posts went through `classify_with_groq()` with a 0.1s delay between requests to respect Groq's free tier limits, and the raw response got matched against the valid label set. One implementation issue came up worth documenting: `gpt-oss-120b` is a reasoning model, and the first attempt (`max_tokens=20`) let it burn its entire token budget on internal reasoning before it ever got to the label, so all 30 responses came back unparseable. Raising `max_tokens` to 200 and adding `reasoning_effort="low"` fixed it. All 30 responses parsed cleanly after that.

## Evaluation Report

### Overall accuracy

| Model | Accuracy |
|---|---|
| Baseline (`gpt-oss-120b`, zero shot) | 0.867 (26/30) |
| Fine-tuned (`distilbert-base-uncased`) | 0.867 (26/30) |

The two models tie exactly on this test set. Per the success criteria in [planning.md](planning.md#definition-of-success), the fine tuned model needed to beat the baseline on both accuracy and macro F1, not match it. So by that bar, set before I saw any results, this falls short, even though both models clear the 75% floor comfortably. See the Reflection section for what I think is actually going on.

### Per-class metrics

**Baseline:**

| Label | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| analysis | 1.00 | 0.70 | 0.82 | 10 |
| hot_take | 0.73 | 1.00 | 0.85 | 11 |
| reaction | 1.00 | 0.89 | 0.94 | 9 |
| **macro avg** | **0.91** | **0.86** | **0.87** | 30 |

**Fine-tuned:**

| Label | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| analysis | 0.91 | 1.00 | 0.95 | 10 |
| hot_take | 0.89 | 0.73 | 0.80 | 11 |
| reaction | 0.80 | 0.89 | 0.84 | 9 |
| **macro avg** | **0.87** | **0.87** | **0.86** | 30 |

Both models land on close to the same macro F1 (0.87 vs. 0.86), but they get there differently. The baseline has perfect precision on `analysis` and `reaction` but drags recall down by over predicting `hot_take` (0.73 precision there). The fine tuned model flips that around: `analysis` has perfect recall, it never misses one, and `hot_take` has the lowest recall of the three (0.73). The model's weak spot isn't a single confused pair, it's that `hot_take` itself is the hardest label for it to correctly recognize, and it scatters those misses into both other classes. More on that below.

### Confusion matrix (fine-tuned model, test set)

![Fine-tuned model confusion matrix](assets/confusion_matrix.png)

| True \ Predicted | analysis | hot_take | reaction |
|---|---|---|---|
| **analysis** | 10 | 0 | 0 |
| **hot_take** | 1 | 8 | 2 |
| **reaction** | 0 | 1 | 8 |

### Specific wrong predictions

**1. "the three point line was a mistake honestly, push it back another three feet"**
True: `hot_take`. Predicted: `reaction` (confidence 0.68)

**2. "denvers defense only works cause the refs let them foul all game without calling anything"**
True: `hot_take`. Predicted: `analysis` (confidence 0.50)

**3. "I miss the days when players actually had a bag instead of just chucking 3s."**
True: `hot_take`. Predicted: `reaction` (confidence 0.63)

**4. "his offensive rebounding is single handedly saving our whole season rn"**
True: `reaction`. Predicted: `hot_take` (confidence 0.48)

**Which labels are being confused?** Three of the four errors start from `hot_take` (#1, #2, #3), which lines up with it having the lowest recall of the three classes (0.73). Two of those get read as `reaction` (#1, #3) and one as `analysis` (#2). The fourth error (#4) is the only one going the other way, a `reaction` misread as `hot_take`. So the real story isn't one confused pair, it's that `hot_take` is the label the model has the hardest time pinning down, and depending on how it's phrased it can drift toward either of the other two.

**Why is that boundary hard?** #1 and #3 are both `hot_take` posts phrased in a fairly casual, conversational register ("honestly", "I miss the days"), with no absolutist language like "never" or "worst" to flag them as a bold assertion. That casual tone seems to read as `reaction` to the model even though neither post is anchored to a specific just-happened event. #2 is the causal sounding phrasing case from `planning.md`'s theoretical edge case, "only works because the refs let them foul" sounds like it's stating a mechanism the way a real `analysis` post would, even though there's no actual evidence behind it. #4 runs the same causal sounding pattern in the other direction, "is single handedly saving" the season reads as a strong, confident assertion, which is exactly the shape of a `hot_take`, even though it's meant as excited reaction to good play. Confidence on these ranges from 0.48 to 0.68, clearly above the 0.33 chance floor for three classes but still well below the 0.8 to 0.93 range most of the model's confident correct predictions land in. So the model isn't hedging evenly, it's moderately confident and wrong, which is a real gap rather than pure noise.

**Is this a labeling problem or a data/prompt problem?** #3, "I miss the days when players actually had a bag instead of just chucking 3s", is literally one of the five examples I personally mislabeled as `reaction` on my first annotation pass before catching it on review (see Labeling process above). The model landing on that same original, wrong call is a real signal that this boundary is genuinely hard, not just a data gap. The other three don't have that excuse, they were labeled consistently and confidently against the decision rules, and the model still missed them. So it's a mix: one case of real, human-verified ambiguity, and a broader pattern where the model hasn't learned to separate a casual register or causal-sounding phrasing from the actual distinction each label is supposed to capture.

**What would fix it?** More training examples that decouple tone from label, casually phrased `hot_take` posts without absolutist language, and flatly phrased `reaction` posts without exclamation or caps, so the model has to rely on structure instead of register. And more contrastive pairs like #2 and #4, unsupported causal-sounding claims next to genuinely evidence backed `analysis` posts, so the model learns to check whether the stated mechanism is actually verifiable rather than just whether it's phrased like one.

### Sample classifications

| Post | True | Predicted | Confidence | Correct? |
|---|---|---|---|---|
| "Hartenstein's ability to operate out of the short roll allows the offense to maintain a 4-on-3 advantage, leading to a 1.25 PPP when he initiates the secondary action." | analysis | analysis | 0.93 | ✅ |
| "ANOTHER TRIPLE DOUBLE?? THIS DUDE IS NOT HUMAN!" | reaction | reaction | 0.82 | ✅ |
| "hes the most boring superstar to watch in nba history honestly, his whole game is just fundamental layups" | hot_take | hot_take | 0.85 | ✅ |
| "denvers defense only works cause the refs let them foul all game without calling anything" | hot_take | analysis | 0.50 | ❌ |
| "his offensive rebounding is single handedly saving our whole season rn" | reaction | hot_take | 0.48 | ❌ |

The first row is the clearest correct prediction, tied for the highest confidence on the whole test set (0.93). It's a reasonable call because the post does exactly what the `analysis` definition asks for: it names a specific, checkable mechanism (a short roll play generating a 4-on-3) and backs it with a real stat (1.25 points per possession) instead of just asserting Hartenstein is good. There's nothing to hedge on there. Confidence is a real but imperfect signal here: most of the model's high confidence predictions (0.8 and up) are correct, and its two wrong predictions in this table (0.48 and 0.50) sit near the bottom of the range, but there's no clean cutoff. A few correct predictions elsewhere in the test set score just as low.

## Reflection: What the Model Learned vs. What I Intended

I intended the model to learn two things: whether a post is anchored to a specific, just-happened event (`reaction`) versus a standing opinion (`hot_take`/`analysis`), and whether an opinion is backed by real, checkable evidence (`analysis`) or just asserted (`hot_take`). The gap between that intent and what it actually learned shows up most clearly around `hot_take`, which has the lowest recall of the three labels (0.73) and is the source of three of the four test set errors. Two of those get read as `reaction`, both phrased in a casual, conversational register with no absolutist language. That suggests the model has partly learned "sounds casual" as a stand in for `reaction`, rather than "is this actually anchored to a specific event," which is the distinction I wanted. The other two errors run through causal sounding phrasing, "only works because...", "is single handedly saving...", one pulled toward `analysis` and one toward `hot_take`, which suggests it's also learned "sounds like it's explaining a mechanism" as a proxy rather than checking whether the mechanism is real. None of these four errors are near chance, they range from 0.48 to 0.68, clearly above the 0.33 floor for three classes. That's a real gap, not just hedging on hard cases.

This connects to two other findings worth reading together. First, the train, validation, and test accuracy progression (1.00, about 1.00, 0.867) shows a real generalization gap. The model fits the training set's specific patterns almost perfectly but generalizes a bit less cleanly to text it hasn't seen. Second, given that the dataset itself started as an AI assisted approximation of real subreddit tone rather than a literal scrape (see Data Collection above), both effects probably compound. The correlation between casual register or causal sounding phrasing and specific labels is likely cleaner and more consistent in this dataset than it would be in truly organic Reddit discourse, which makes it easier for the model to pick up as a shortcut, and easier to overfit to. The honest takeaway is that this model has learned a fairly good, but not fully robust, proxy for discourse quality on text that resembles this dataset's specific patterns. It would probably be less reliable on messier, more varied real-world posts outside that distribution, including the small real sample I scraped from the Wayback Machine earlier in the project, which read noticeably more chaotic than the curated set it was trained on.

## Spec Reflection

**One way the spec helped:** the hint to be suspicious of any accuracy above roughly 95% on a subjective task pushed me to check training set accuracy in addition to the test set number, which is what actually surfaced the train/val/test generalization gap discussed above. Looking only at the final test accuracy (86.7%, comfortably below that 95% flag) would have hidden that the model was mostly memorizing the training distribution rather than robustly learning the task.

**One way the implementation diverged, and why:** the spec's data collection step assumes we can pull live posts directly from our chosen community. That assumption broke here. Reddit closed self service API registration in November 2025, after which neither PRAW nor the unauthenticated JSON endpoints worked, and the Wayback Machine fallback only got partial real data before hitting rate limits within the project timeline. Rather than force a thin but technically real dataset, I documented the altered approach in the Data Collection section above.

## AI Usage

**1. Reviewing and correcting my own labels.** I gave Claude a fully labeled 200 example CSV and asked it to check my work against the definitions and decision rules in planning.md. It flagged 5 rows where the label didn't hold up: 4 posts I'd marked reaction turned out to be bold, unsupported claims with no specific event behind them, closer to hot_take, and one post written like an analysis argument was actually a joke. I reviewed its reasoning for each one, agreed with all 5, and applied the relabels. I kept the other 195 labels as I'd originally set them.

**2. Finding patterns in the wrong predictions before writing the evaluation.** Once I had my fine tuned model's predictions on the test set, I gave Claude the full list, all 30 posts with true label, predicted label, and confidence, and asked it to look for patterns in the 4 wrong ones before I wrote up the evaluation section. It noticed that three of the four errors start from hot_take, which lines up with hot_take having the lowest recall of the three labels, and split those into two types: casually phrased hot_take posts read as reaction, and causal sounding but unsupported phrasing pulled toward either analysis or hot_take depending on direction. It also pointed out that the wrong predictions ranged from 0.48 to 0.68 confidence, clearly above chance for three classes rather than the model just hedging. I checked both claims against the raw confusion matrix counts instead of taking them on faith. I also checked whether any of the four wrong posts overlapped with cases I'd already flagged as hard during annotation, and one did, "I miss the days when players actually had a bag instead of just chucking 3s" is one of the five examples I personally relabeled from reaction to hot_take on review. I flagged that overlap directly in the writeup instead of treating all four errors as the same kind of problem.
