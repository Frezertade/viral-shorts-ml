# ViralShortsML

ViralShortsML is a first working research prototype for generating and ranking YouTube Shorts concepts across niches.

It implements a lightweight, inspectable ML model that predicts a "viral potential" score from title/script metadata and then generates niche-specific Shorts packages:
- hook
- title
- 35-45s script
- shot list
- retention pattern
- CTA
- predicted score and feature breakdown

This is not a claim that virality is solved. It is a reproducible baseline and product scaffold for fast iteration with real channel analytics.

## Quick start

**Live demo:** https://viral-shorts-ml.vercel.app

```bash
cd /root/viral-shorts-ml
python3 src/viral_shorts_model.py train --out results/model.json
python3 src/viral_shorts_model.py generate --model results/model.json --niche "Ethiopian mezmur gospel" --count 5
python3 src/viral_shorts_model.py generate --model results/model.json --niche "AI business automation" --count 5 --json results/ai_business_ideas.json
```

## Local dashboard

```bash
cd /root/viral-shorts-ml
python3 -m pip install --break-system-packages -r requirements.txt
python3 -m uvicorn dashboard_app:app --host 127.0.0.1 --port 8095
```

Open `http://127.0.0.1:8095`.

## Project structure

- `src/viral_shorts_model.py` — trainable baseline model + concept generator CLI
- `paper/viralshortsml_paper.md` — research paper draft
- `paper/viralshortsml_paper.html` — polished HTML paper/email version
- `results/model.json` — trained baseline model
- `examples/sample_outputs.json` — sample generated concepts

## Next data step

Connect YouTube Analytics export for published Shorts, then retrain with true outcomes:
`views_24h`, `viewed_vs_swiped`, `average_view_duration`, `retention_30s`, `likes_per_view`, `subs_per_view`.
