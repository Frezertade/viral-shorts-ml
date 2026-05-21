# ViralShortsML: A Lightweight Predictive Generator for YouTube Shorts Concepts Across Niches

**Status:** Working prototype paper + implementation v0.1  
**Target venue framing:** COLM/ACL workshop or applied ML systems paper  
**Code:** `/root/viral-shorts-ml/src/viral_shorts_model.py`

## Abstract

We introduce **ViralShortsML**, a lightweight, inspectable machine-learning pipeline for generating and ranking YouTube Shorts concepts across niches. The practical problem is hard because short-form performance depends on a tight interaction between hook strength, curiosity gap, emotional intensity, niche fit, visual density, and retention structure rather than topic choice alone. ViralShortsML extracts interpretable creative features from a proposed title and script, trains a ridge-regression scorer, and uses the scorer to rank generated Shorts packages containing a hook, title, 35--45 second script, shot list, retention pattern, and call-to-action. In a v0 experiment using weak synthetic labels, the model fits the heuristic target with MAE 0.0276 and RMSE 0.0351, and ranks high-retention concepts for Ethiopian mezmur gospel, AI business automation, and Bible stories for kids. The main contribution is a reproducible baseline that turns viral Shorts ideation into a measurable, trainable loop ready to be upgraded with real YouTube Analytics outcomes.

## 1. One-sentence contribution

**ViralShortsML turns niche-specific YouTube Shorts ideation into an inspectable predictive generation loop: generate many candidate scripts, score them with interpretable retention/virality features, publish the best candidates, and retrain on real channel analytics.**

## 2. Motivation

Most YouTube Shorts pipelines rely on intuition: pick a niche, write a hook, post, and hope. That approach is slow, expensive, and hard to improve because the creative decision process is not logged as training data. A production content studio needs an optimization loop: every idea should expose features, every published Short should produce outcome labels, and future scripts should be ranked before production spend is committed.

Prior work shows that large-scale video platforms use deep recommendation models to rank videos for users, including YouTube's candidate-generation and ranking stack (Covington et al., 2016). Marketing research also finds that emotional activation and practical value influence content sharing (Berger and Milkman, 2012). ViralShortsML operates on the creator side of the marketplace: instead of recommending existing videos to viewers, it ranks new creative concepts before production.

## 3. Method

### 3.1 Pipeline

1. **Generate candidates:** For a niche, produce multiple Shorts packages with title, hook, script, shot list, retention pattern, and CTA.
2. **Extract features:** Convert each concept into interpretable creative features.
3. **Score viral potential:** Predict a normalized score in [0, 1].
4. **Select top concepts:** Produce the highest-ranked ideas first.
5. **Retrain with real analytics:** Replace weak labels with channel outcomes such as 24-hour views, viewed-vs-swiped, average view duration, likes per view, and subscriber conversion.

### 3.2 Feature set

| Feature | What it captures |
|---|---|
| hook_power | Power words and strong first-line framing |
| curiosity_gap | Open loops, questions, unresolved mystery |
| emotional_intensity | Hope, fear, joy, awe, pain, faith, ambition |
| specificity | Concrete numbers, before/after, time bounds |
| novelty | Lexical variety and non-generic phrasing |
| niche_match | Match between niche words and script/title |
| brevity | Fit to Shorts-length script envelope |
| cta_strength | Clear save/comment/share/follow action |
| visual_density | Presence of cut/overlay/reveal/show language |
| shareability | Explicit reasons to save/send/share |
| retention_loops | Wait/but/then/reveal/part style loop markers |
| authority_signal | Data, study, proof, expert, framework cues |
| title_length_fit | Title length near short-form sweet spot |
| script_length_fit | Script length near 35--45 second target |

### 3.3 Model

The current implementation uses ridge regression trained from scratch with NumPy. This is deliberately simple and inspectable. For production, the same interface can be upgraded to gradient-boosted trees, contextual bandits, or a learning-to-rank model after real analytics labels are collected.

## 4. Experiments

### 4.1 Setup

Because real channel analytics labels were not yet connected in this build, the v0 experiment trains on weak synthetic labels generated from short-form creative heuristics. This is not presented as final evidence of real-world virality; it is a pipeline validation step.

- Training examples: 900 synthetic concepts
- Model: ridge regression with intercept
- Output label: normalized viral-potential heuristic in [0, 1]
- Metrics: MAE and RMSE against weak label target

### 4.2 Results

| Metric | Value |
|---|---:|
| Synthetic MAE | 0.0276 |
| Synthetic RMSE | 0.0351 |

Generated top-candidate scores by niche:

| Niche | Top score | Mean of top 5 | Example top title |
|---|---:|---:|---|
| Ethiopian mezmur gospel | 0.8364 | 0.793 | The Hidden Ethiopian Mezmur Gospel Mistake Nobody Tells You |
| AI business automation | 0.8607 | 0.817 | The Hidden AI Business Automation Mistake Nobody Tells You |
| Bible stories for kids | 0.8356 | 0.792 | The Hidden Bible Stories For Kids Mistake Nobody Tells You |

### 4.3 Interpretation

The model successfully learns the weak-label scoring function and produces ranked candidates with explicit feature explanations. The highest weighted learned features are hook power, curiosity gap, specificity, retention loops, niche match, brevity, and shareability. This matches the intended creative theory and makes the scorer auditable.

## 5. Product implementation

The prototype is implemented as a CLI:

```bash
cd /root/viral-shorts-ml
python3 src/viral_shorts_model.py train --out results/model.json
python3 src/viral_shorts_model.py generate --model results/model.json --niche "Ethiopian mezmur gospel" --count 5
python3 src/viral_shorts_model.py generate --model results/model.json --niche "AI business automation" --count 5 --json results/ai_business_ideas.json
```

Each generated concept includes:

- niche
- title
- hook
- full short script
- shot list
- retention pattern
- CTA
- predicted score
- feature breakdown

## 6. Limitations

1. **Weak labels are not real virality labels.** The current model validates the pipeline but must be retrained on actual analytics before revenue decisions depend on it.
2. **Virality is platform-distribution dependent.** Even a strong concept can underperform if timing, channel history, packaging, or audience mismatch is poor.
3. **The generator is template-based.** This makes it reliable and controllable, but less creative than an LLM-driven candidate generator.
4. **No human preference evaluation yet.** Scripts should be reviewed by niche experts before publishing, especially for faith and health content.
5. **Ethical risk:** Over-optimization can incentivize clickbait. The scorer should reward fulfilled curiosity gaps and penalize misleading hooks in the next version.

## 7. Next experiments

| Priority | Experiment | Claim tested |
|---|---|---|
| P0 | Connect YouTube Analytics export and retrain | Real outcomes improve ranking reliability |
| P0 | A/B publish 10 Shorts per niche | Score correlates with viewed-vs-swiped and retention |
| P1 | Add LLM generator with scorer reranking | Diverse candidates outperform templates |
| P1 | Add niche-specific models | Niche adaptation beats one global scorer |
| P2 | Add contextual bandit publishing schedule | Time/channel context improves outcomes |

## 8. Citations verified programmatically

- Covington, Adams, and Sargin. 2016. *Deep Neural Networks for YouTube Recommendations.* ACM RecSys. DOI: 10.1145/2959100.2959190.
- Berger and Milkman. 2012. *What Makes Online Content Viral?* Journal of Marketing Research. DOI: 10.1509/jmr.10.0353.
- Chen et al. 2019. *Fairness Under Unawareness: Assessing Disparity When Protected Class Is Unobserved.* ACM FAT*. DOI: 10.1145/3287560.3287594. Included as a caution for fairness/disparity measurement when audience attributes are unavailable.

## 9. Conclusion

ViralShortsML is a concrete first step toward an AI content studio that treats creative production as a measurable optimization loop. The current build already trains a scorer, generates ranked Shorts concepts for multiple niches, explains the scoring features, and exports results. The next step is to close the loop with real YouTube Analytics and run small, disciplined publishing experiments.
