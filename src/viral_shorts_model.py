#!/usr/bin/env python3
"""ViralShortsML: a lightweight, inspectable baseline model for YouTube Shorts ideation.

The model is intentionally simple for v0:
1. hand-built features from title/script/metadata
2. synthetic weak-label training set based on known short-form creative heuristics
3. ridge regression trained from scratch with NumPy
4. generator that creates candidates per niche and ranks them by predicted viral potential

Replace the synthetic training data with real YouTube Analytics rows as soon as available.
"""
from __future__ import annotations
import argparse, json, math, random, re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Tuple

try:
    import numpy as np
except ImportError as e:
    raise SystemExit("NumPy is required. Install with: pip install numpy") from e

FEATURES = [
    "hook_power", "curiosity_gap", "emotional_intensity", "specificity", "novelty",
    "niche_match", "brevity", "cta_strength", "visual_density", "shareability",
    "retention_loops", "authority_signal", "title_length_fit", "script_length_fit",
]

POWER_WORDS = set("secret hidden mistake shocking unbelievable before after nobody truth warning stop proven simple fastest best worst viral free".split())
EMOTION_WORDS = set("love fear hope miracle pain joy tears amazing dangerous beautiful broke saved failed win faith business money".split())
CTA_WORDS = set("subscribe comment share save follow try duet stitch watch learn download".split())
AUTHORITY_WORDS = set("study data expert research tested proof analytics framework benchmark case".split())
VISUAL_WORDS = set("show zoom cut overlay text before after chart broll screen reveal closeup".split())

NICHE_TEMPLATES = {
    "faith": {
        "angles": ["a one-line scripture insight", "a testimony-style before/after", "a worship lyric explanation", "a prayer for a painful moment"],
        "emotion": ["hope", "awe", "comfort", "tears"],
        "cta": "Comment AMEN if this spoke to you.",
    },
    "business": {
        "angles": ["a costly mistake founders make", "a 30-second automation teardown", "a pricing truth", "a customer acquisition shortcut"],
        "emotion": ["urgency", "surprise", "ambition", "relief"],
        "cta": "Save this before your next launch.",
    },
    "education": {
        "angles": ["a concept explained with one analogy", "a myth students believe", "a tiny quiz", "a visual step-by-step"],
        "emotion": ["curiosity", "clarity", "surprise", "confidence"],
        "cta": "Send this to someone learning this.",
    },
    "health": {
        "angles": ["a safe habit correction", "a surprising body signal", "a morning routine fix", "a myth versus fact"],
        "emotion": ["concern", "relief", "curiosity", "motivation"],
        "cta": "Save this as a reminder.",
    },
    "general": {
        "angles": ["a hidden mistake", "a before/after reveal", "a counterintuitive lesson", "a tiny challenge"],
        "emotion": ["curiosity", "surprise", "hope", "urgency"],
        "cta": "Follow for the next part.",
    },
}

@dataclass
class Concept:
    niche: str
    title: str
    hook: str
    script: str
    shot_list: List[str]
    retention_pattern: List[str]
    cta: str
    score: float
    features: Dict[str, float]


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9']+", text.lower())

def clamp(x: float, lo=0.0, hi=1.0) -> float:
    return max(lo, min(hi, x))

def feature_vector(title: str, script: str, niche: str = "") -> Dict[str, float]:
    text = f"{title} {script}"
    toks = tokenize(text)
    unique = set(toks)
    n = max(1, len(toks))
    title_len = len(tokenize(title))
    script_len = len(tokenize(script))
    questions = text.count("?")
    numbers = len(re.findall(r"\b\d+\b", text))
    niche_words = set(tokenize(niche))
    first_12 = " ".join(toks[:12])
    features = {
        "hook_power": clamp(sum(w in POWER_WORDS for w in tokenize(title + ' ' + first_12)) / 4),
        "curiosity_gap": clamp((questions + sum(p in text.lower() for p in ["nobody tells", "what if", "the reason", "why", "hidden"])) / 4),
        "emotional_intensity": clamp(sum(w in EMOTION_WORDS for w in unique) / 5),
        "specificity": clamp((numbers + sum(bool(re.search(r"\b(today|24h|30s|3-step|one-line|before|after)\b", text.lower())) for _ in [0])) / 3),
        "novelty": clamp(len(unique) / n * 1.7),
        "niche_match": clamp(len(unique & niche_words) / max(1, len(niche_words)) + (0.15 if niche else 0)),
        "brevity": clamp(1 - abs(script_len - 95) / 130),
        "cta_strength": clamp(sum(w in CTA_WORDS for w in unique) / 3),
        "visual_density": clamp(sum(w in VISUAL_WORDS for w in unique) / 5),
        "shareability": clamp(sum(w in unique for w in ["share", "send", "save", "friend", "someone", "family"]) / 3),
        "retention_loops": clamp(sum(p in text.lower() for p in ["wait", "but", "then", "watch", "part", "reveal"]) / 4),
        "authority_signal": clamp(sum(w in AUTHORITY_WORDS for w in unique) / 4),
        "title_length_fit": clamp(1 - abs(title_len - 8) / 14),
        "script_length_fit": clamp(1 - abs(script_len - 85) / 120),
    }
    return features

def weak_label(features: Dict[str, float]) -> float:
    weights = {
        "hook_power": 0.13, "curiosity_gap": 0.12, "emotional_intensity": 0.11,
        "specificity": 0.09, "novelty": 0.05, "niche_match": 0.09, "brevity": 0.07,
        "cta_strength": 0.05, "visual_density": 0.08, "shareability": 0.07,
        "retention_loops": 0.09, "authority_signal": 0.03, "title_length_fit": 0.01,
        "script_length_fit": 0.01,
    }
    return clamp(sum(features[k] * weights[k] for k in FEATURES) / sum(weights.values()))

def synthesize_training_data(seed: int = 7, n: int = 900) -> Tuple[np.ndarray, np.ndarray]:
    rnd = random.Random(seed)
    niches = ["Ethiopian mezmur gospel", "AI business automation", "fitness", "education", "coffee business", "Bible stories"]
    rows, y = [], []
    for _ in range(n):
        niche = rnd.choice(niches)
        title_bits = rnd.sample(list(POWER_WORDS | EMOTION_WORDS | AUTHORITY_WORDS), rnd.randint(1, 5))
        if rnd.random() < 0.5:
            title_bits.insert(0, str(rnd.choice([3,5,7,30,60])))
        if rnd.random() < 0.35:
            title_bits.append("?")
        script_bits = []
        for __ in range(rnd.randint(45, 135)):
            pool = list(POWER_WORDS | EMOTION_WORDS | CTA_WORDS | VISUAL_WORDS | set(tokenize(niche)) | {"story","lesson","watch","but","then","because","today"})
            script_bits.append(rnd.choice(pool))
        title = " ".join(title_bits).title()
        script = " ".join(script_bits)
        f = feature_vector(title, script, niche)
        noise = rnd.gauss(0, 0.035)
        rows.append([f[k] for k in FEATURES])
        y.append(clamp(weak_label(f) + noise))
    return np.array(rows, dtype=float), np.array(y, dtype=float)

def train_model(out: Path, seed: int = 7, ridge: float = 0.08) -> Dict:
    X, y = synthesize_training_data(seed=seed)
    Xb = np.column_stack([np.ones(len(X)), X])
    I = np.eye(Xb.shape[1]); I[0,0] = 0
    coef = np.linalg.solve(Xb.T @ Xb + ridge * I, Xb.T @ y)
    pred = Xb @ coef
    mae = float(np.mean(np.abs(pred - y)))
    rmse = float(np.sqrt(np.mean((pred-y)**2)))
    model = {"version":"0.1.0", "features": FEATURES, "intercept": float(coef[0]), "weights": {k: float(v) for k,v in zip(FEATURES, coef[1:])}, "metrics":{"synthetic_mae":mae,"synthetic_rmse":rmse}, "note":"Trained on weak synthetic labels; replace with real YouTube Analytics outcomes."}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(model, indent=2))
    return model

def load_model(path: Path) -> Dict:
    return json.loads(path.read_text())

def predict(model: Dict, features: Dict[str, float]) -> float:
    return clamp(model["intercept"] + sum(model["weights"][k] * features[k] for k in model["features"]))

def infer_template(niche: str) -> Dict:
    n = niche.lower()
    if any(w in n for w in ["mezmur", "gospel", "bible", "faith", "prayer", "church"]): return NICHE_TEMPLATES["faith"]
    if any(w in n for w in ["business", "ai", "automation", "startup", "marketing"]): return NICHE_TEMPLATES["business"]
    if any(w in n for w in ["school", "learn", "education"]): return NICHE_TEMPLATES["education"]
    if any(w in n for w in ["health", "fitness", "diet"]): return NICHE_TEMPLATES["health"]
    return NICHE_TEMPLATES["general"]

def make_candidate(niche: str, rnd: random.Random, idx: int) -> Tuple[str,str,str,List[str],List[str],str]:
    t = infer_template(niche)
    angle = rnd.choice(t["angles"])
    emotion = rnd.choice(t["emotion"])
    number = rnd.choice([3, 5, 7, 30, 45, 60])
    title_forms = [
        f"The Hidden {niche.title()} Mistake Nobody Tells You",
        f"{number} Seconds That Change How You See {niche.title()}",
        f"Stop Scrolling: This {niche.title()} Truth Hits Different",
        f"Before You Try {niche.title()}, Watch This",
        f"Why {niche.title()} Feels Hard — And The Simple Fix",
    ]
    title = rnd.choice(title_forms)
    hook = rnd.choice([
        f"Wait — the reason most {niche} videos fail is not what you think.",
        f"If you only remember one {niche} lesson today, make it this.",
        f"This looks simple, but it creates the retention loop everyone misses.",
        f"Nobody tells beginners this about {niche}, but it changes everything.",
    ])
    script = (
        f"{hook} Show a fast before/after visual in the first two seconds. "
        f"Then explain {angle} with one concrete example. Add an overlay with the number {number} so viewers know there is a payoff. "
        f"But do not resolve the full idea immediately; reveal the key point after a quick cut. "
        f"The emotional target is {emotion}: make the viewer feel that this was made for their exact situation. "
        f"End with a simple repeatable action they can try today. {t['cta']}"
    )
    shot_list = [
        "0-2s: Pattern interrupt text overlay + close-up motion",
        "2-8s: State the pain/mystery visually",
        "8-22s: Three rapid proof/example cuts",
        "22-35s: Payoff reveal with before/after or lyric/key phrase",
        "35-45s: CTA and loop back to opening phrase",
    ]
    retention = ["pattern interrupt", "open loop", "mid-video reveal", "specific takeaway", "looped ending"]
    return title, hook, script, shot_list, retention, t["cta"]

def generate(model: Dict, niche: str, count: int = 5, seed: int = 11) -> List[Concept]:
    rnd = random.Random(seed)
    concepts = []
    for i in range(count * 4):
        title, hook, script, shots, retention, cta = make_candidate(niche, rnd, i)
        f = feature_vector(title, script, niche)
        s = predict(model, f)
        concepts.append(Concept(niche, title, hook, script, shots, retention, cta, round(s, 4), {k: round(v, 3) for k,v in f.items()}))
    concepts.sort(key=lambda c: c.score, reverse=True)
    return concepts[:count]

def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    tr = sub.add_parser('train')
    tr.add_argument('--out', default='results/model.json')
    tr.add_argument('--seed', type=int, default=7)
    gen = sub.add_parser('generate')
    gen.add_argument('--model', default='results/model.json')
    gen.add_argument('--niche', required=True)
    gen.add_argument('--count', type=int, default=5)
    gen.add_argument('--seed', type=int, default=11)
    gen.add_argument('--json', default='')
    args = ap.parse_args()
    if args.cmd == 'train':
        model = train_model(Path(args.out), seed=args.seed)
        print(json.dumps(model, indent=2))
    else:
        model = load_model(Path(args.model))
        concepts = [asdict(c) for c in generate(model, args.niche, args.count, args.seed)]
        if args.json:
            Path(args.json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json).write_text(json.dumps(concepts, indent=2, ensure_ascii=False))
        print(json.dumps(concepts, indent=2, ensure_ascii=False))

if __name__ == '__main__':
    main()
