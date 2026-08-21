# TakeMeter Planning

## Community

I'm examining discourse quality in NBA subreddits, specifically r/nba (high volume, mostly hot takes and news reactions) and r/nbadiscussion (used for longer form analysis). This is a good fit for classification because the same event, like a bad playoff loss, can produce totally different kinds of posts. You get knee jerk reactions, confident opinions with zero backing, and real statistical or tactical breakdowns, sometimes all in the same thread. That range is what makes the classifier useful. Mods, power users, and even casual fans would benefit from being able to pull the actual analysis out of a much bigger pile of reactions and hot takes.

## Labels

**`analysis`**: The post makes a structured argument backed by stats or historical facts. The evidence is specific and verifiable.
- Example 1: "Embiid's true shooting % against top 10 defenses this season (58.1%) is actually higher than his mark last year (55.4%). That suggests the post up game translates against elite rim protection better than people give him credit for."
- Example 2: "The Celtics' bench unit has a net rating of +11 in clutch minutes this season, mostly because they run more 5 out sets than the starters do. That's the real driver of the 4th quarter comebacks, not just 'star power.'"

**`hot_take`**: The post states a bold, confident opinion with no evidence behind it. The claim might even be true, but the post is just asserting it, not arguing for it.
- Example 1: "Tatum will never be a top 5 player in this league. He just doesn't have it."
- Example 2: "The Lakers are the most overrated franchise in modern NBA history."

**`reaction`**: The post is an immediate emotional response to something that just happened, with little to no argument in it.
- Example 1: "NO WAY THEY BLEW A 20 POINT LEAD AGAIN 😭"
- Example 2: "I can't believe what I just watched. That was actually painful."

## Hard edge cases

The main ambiguity is between `analysis` and `hot_take`: a post that throws in one real stat but only as decoration, not as actual reasoning.

Decision rule: if the post gives specific, checkable evidence that would still support the claim even with the opinion stripped out, call it `analysis`. If the evidence is vague, cherry picked, or just there to sound credible without actually reasoning through the claim, call it `hot_take`.

Worked example: "LeBron is overrated, his playoff win rate against top seeded opponents is below .500." This one is borderline. It cites a real, checkable stat. But the framing is accusatory ("overrated") and the stat is picked for effect rather than part of a real argument. No context on sample size, teammates, or counter evidence. I'm calling this `hot_take`.

Second edge case: a post that starts as a `reaction` ("I can't believe this happened") but turns into an actual argument partway through. Decision rule: go with whatever makes up most of the post. If more than half of it is argument or evidence, label it `analysis` (or `hot_take` if that "argument" is unsupported assertion). If the reaction is most of the post and any argument is just a throwaway line, label it `reaction`.

Third case: sarcastic hot takes phrased as questions, like "Oh sure, because LeBron definitely deserves another ring handed to him, right?" These are opinions dressed up as rhetorical questions, not reactions or arguments. I'm labeling these `hot_take`.

### Examples from annotation

A few real cases from labeling the 200-example dataset that took real thought to resolve:

1. "Hartenstein is actually prime Wilt Chamberlain disguised as a backup." - my first pass called this `reaction` since it reads casually, like someone just hyping their guy up. On a second look it's not tied to any specific play or moment, it's a bold comparative claim with zero evidence behind it. Recategorized to `hot_take`.

2. "jokics kick ball 'technique' is actually a genius defensive strategy to stop the offense and reset the shot clock, hes just built different" - this one is sneaky because it's written in the same voice as the genuine analysis examples (specific claim, a stated mechanism). But a kick ball is a violation, not a real strategy, so the "mechanism" is a joke dressed up as reasoning rather than something you could actually verify. Recategorized from `analysis` to `hot_take`.

3. "People really call this man a bad defender while he's averaging 2 steals a game lol." - this is basically our own LeBron win-rate edge case showing up in real data. It cites a real season-long stat (2 steals/game), which by the decision rule above would lean `hot_take` since the stat is doing rhetorical work rather than being argued through. I kept it as `reaction` because of the incredulous "lol" tone, but I'm not fully confident in that call, it's a genuine toss-up between the tone and the rule.

4. "Celtics are inevitable this year man, what a juggernaut." - reads like an in-the-moment reaction, but "inevitable" and "juggernaut" are really a confident prediction about the whole season, not a response to one specific event. Kept as `reaction` for the casual tone, but this is a soft borderline call with `hot_take`, similar in spirit to case 1 above but not clear-cut enough to flip.

## Data collection plan

Source: Reddit posts/comments located in r/nba and r/nbadiscussion subreddits. r/nba game threads and reaction heavy posts should naturally give me more `reaction` and `hot_take` examples. r/nbadiscussion should give me more `analysis` since that's the point of the subreddit.

Target volume: 200+ examples total, split roughly 70/15/15 into train, validation, and test (about 140/30/30), stratified by label so each split keeps the overall distribution. To keep no label under 20%, I'm aiming for around 65 to 70 examples per label, with at least 40 per label.

If a label ends up underrepresented after the first pull, `analysis` is the one most at risk since it's rarer than the other two in casual NBA discussion. If that happens after hitting 200 examples:
1. Pull more specifically from r/nbadiscussion and from stats heavy threads (like weekly stats dump posts) instead of just grabbing more random r/nba posts.
2. If it's still short, add more examples of just that label rather than diluting the other labels or making up synthetic examples. I want the dataset to stay real.

Labeling process: I'm hand labeling everything myself using the definitions and decision rules above. I'll keep a running note of the genuinely hard cases and my reasoning so I can pull at least 3 of them for the README later.

## Evaluation metrics

- Accuracy: overall correctness, reported for both the fine-tuned model and the zero-shot `openai/gpt-oss-120b` baseline on the same test set.
- Macro F1: the main metric beyond accuracy. Since the labels won't be perfectly balanced, accuracy alone would let a model that just predicts the majority label look good. Macro F1 (the unweighted average of per-class F1) makes sure `analysis`, probably the smallest and most valuable class, doesn't get ignored.
- Per-class precision, recall, and F1: reported for each label, since the failure modes matter differently. Missing `analysis` (low recall there) is worse for a "surface the good discourse" tool than mixing up `reaction` and `hot_take`.
- Confusion matrix: to see if errors cluster on the `analysis` vs `hot_take` boundary (the edge case above) or somewhere else. That tells me if the taxonomy needs work or if the model just needs more training data.

## Definition of success

I'd call this genuinely useful if it beats the zero-shot baseline on both accuracy and macro F1, and hits roughly 75% on both over the test set. I'm not aiming for near 100%. Discourse quality is subjective even for humans at the boundaries (see the edge cases above), so a model that nails the clear cut cases while still mixing up some borderline `analysis`/`hot_take` posts counts as a win, not a failure.

"Good enough for deployment" in a real community tool (say, a mod facing filter that surfaces good discussion) would mean at least 65% recall on `analysis` specifically, since that's the class most worth catching and most likely to get missed, on top of hitting the 75% bar overall. If the model is only good at telling `reaction` apart from the other two but is basically guessing between `hot_take` and `analysis`, it's not deployment ready even if overall accuracy looks fine. The confusion matrix is the actual check for that, not accuracy by itself.

If test performance comes in suspiciously above 95%, that's a red flag. I'll check for train/test leakage or overly easy labels before calling the model done.

## AI Tool Plan

I plan to use Claude in two specific places during this project, both with a check built in so I'm not just taking its output at face value.

**Annotation assistance.** I'll have Claude review my labels against the definitions and decision rules above, since a second pass tends to catch cases where a label reads fine on a casual read but doesn't actually hold up, like the LeBron win-rate edge case above. What I'll look for: does the proposed relabel point to a specific decision rule it's violating, or is it just a vibe based disagreement with no rule behind it. How I'll verify: I won't accept a relabel unless I can name the exact rule it breaks. If I can't, I keep my original label and log it as a genuine toss up instead, the same way I handled the other borderline cases in this section.

**Failure pattern analysis.** Once I have the fine-tuned model's predictions on the test set, I'll give Claude the full list, true label, predicted label, and confidence for every example, and ask it to look for patterns in what it gets wrong before I write up the evaluation. What I'll look for: whether the errors cluster on one label pair, which would point to a real boundary problem, or spread out across pairs, which would point to noise or small sample size. I'll also look at whether the model's confidence on wrong answers is high, a real blind spot, or low, genuine uncertainty. How I'll verify: I'll check any proposed pattern against the raw confusion matrix counts myself, and cross check whether the flagged examples overlap with cases I already logged as genuinely ambiguous during annotation. If they don't overlap, that points to a training data gap rather than my own labeling being inconsistent.