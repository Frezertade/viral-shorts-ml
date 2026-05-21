#!/usr/bin/env python3
"""ViralShortsML AI Content Studio dashboard.

FastAPI dashboard with:
- concept generation from the existing ViralShortsML model
- settings for ComfyUI/API providers/reuse policy
- SQLite asset library with reuse-first search
- ComfyUI health/job submission connector scaffold
"""
from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import shutil
import sqlite3
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional

import requests
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from src.viral_shorts_model import generate, load_model

ROOT = Path(__file__).resolve().parent
# Vercel/serverless filesystems are effectively read-only except /tmp.
# Keep persistent local data in the repo during development, but use /tmp for the live demo.
DATA = Path(os.environ.get("VIRALSHORTSML_DATA_DIR") or ("/tmp/viralshortsml-data" if os.environ.get("VERCEL") else ROOT / "data"))
ASSETS = DATA / "assets"
WORKFLOWS = DATA / "workflows"
DB_PATH = DATA / "studio.db"
SETTINGS_PATH = DATA / "settings.json"
MODEL_PATH = ROOT / "results" / "model.json"
STATIC_DIR = ROOT / "static"

for p in [DATA, ASSETS, WORKFLOWS, STATIC_DIR]:
    p.mkdir(parents=True, exist_ok=True)

DEFAULT_SETTINGS: dict[str, Any] = {
    "app": {
        "name": "ViralShortsML AI Content Studio",
        "default_niche": "Ethiopian mezmur gospel",
        "default_format": "shorts_9_16",
        "dashboard_port": 8095,
    },
    "comfyui": {
        "mode": os.environ.get("COMFYUI_MODE", "local"),
        "host": os.environ.get("COMFYUI_BASE_URL", "http://127.0.0.1:8188"),
        "enabled": True,
        "default_image_workflow": "",
        "default_video_workflow": "",
        "timeout_seconds": 900,
        "max_batch_size": 4,
    },
    "reuse_policy": {
        "enabled": True,
        "min_similarity": 0.72,
        "reuse_exact_prompt": True,
        "ask_before_paid_api_call": True,
        "prefer_local_comfyui": True,
        "allow_fresh_when_requested": True,
    },
    "providers": {
        "voice": ["edge_tts", "elevenlabs", "openai_tts", "deepgram"],
        "broll": ["local", "pexels", "pixabay", "comfyui"],
        "sfx": ["local", "freesound", "pixabay", "elevenlabs"],
        "image": ["local", "comfyui", "pexels", "pixabay", "unsplash"],
    },
    "brand": {
        "primary_color": "#8B5CF6",
        "accent_color": "#F59E0B",
        "font_family": "Inter, Noto Sans Ethiopic, system-ui",
    },
}


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def load_settings() -> dict[str, Any]:
    if not SETTINGS_PATH.exists():
        SETTINGS_PATH.write_text(json.dumps(DEFAULT_SETTINGS, indent=2))
    existing = json.loads(SETTINGS_PATH.read_text())
    # shallow/deep merge defaults so new keys appear after upgrades
    def merge(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
        out = dict(a)
        for k, v in b.items():
            if isinstance(v, dict) and isinstance(out.get(k), dict):
                out[k] = merge(out[k], v)
            else:
                out.setdefault(k, v)
        return out
    merged = merge(existing, DEFAULT_SETTINGS)
    # Environment variables win in serverless/prod so the deployed app can be
    # wired to an external ComfyUI host even if /tmp has an older settings.json.
    if os.environ.get("COMFYUI_BASE_URL"):
        merged.setdefault("comfyui", {})["host"] = os.environ["COMFYUI_BASE_URL"].rstrip("/")
    if os.environ.get("COMFYUI_MODE"):
        merged.setdefault("comfyui", {})["mode"] = os.environ["COMFYUI_MODE"]
    if merged != existing:
        SETTINGS_PATH.write_text(json.dumps(merged, indent=2))
    return merged


def save_settings(settings: dict[str, Any]) -> None:
    SETTINGS_PATH.write_text(json.dumps(settings, indent=2, ensure_ascii=False))


def comfy_auth() -> tuple[str, str] | None:
    user = os.environ.get("COMFYUI_AUTH_USER")
    password = os.environ.get("COMFYUI_AUTH_PASSWORD")
    if user and password:
        return (user, password)
    return None


def db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with db() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS assets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                type TEXT NOT NULL,
                source TEXT NOT NULL,
                provider_asset_id TEXT,
                title TEXT,
                description TEXT,
                prompt TEXT,
                negative_prompt TEXT,
                file_path TEXT NOT NULL,
                preview_path TEXT,
                hash_sha256 TEXT NOT NULL,
                prompt_hash TEXT,
                duration_seconds REAL,
                width INTEGER,
                height INTEGER,
                fps REAL,
                format TEXT,
                language TEXT,
                voice_id TEXT,
                mood TEXT,
                niche TEXT,
                style TEXT,
                tags_json TEXT DEFAULT '[]',
                license TEXT,
                attribution TEXT,
                cost_estimate REAL DEFAULT 0,
                created_at TEXT NOT NULL,
                last_used_at TEXT,
                usage_count INTEGER DEFAULT 0,
                quality_score REAL DEFAULT 0,
                approved INTEGER DEFAULT 1,
                parent_asset_id INTEGER,
                metadata_json TEXT DEFAULT '{}'
            );
            CREATE INDEX IF NOT EXISTS idx_assets_type ON assets(type);
            CREATE INDEX IF NOT EXISTS idx_assets_hash ON assets(hash_sha256);
            CREATE INDEX IF NOT EXISTS idx_assets_prompt_hash ON assets(prompt_hash);
            CREATE TABLE IF NOT EXISTS projects (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                niche TEXT,
                status TEXT DEFAULT 'generated',
                concept_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS jobs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                kind TEXT NOT NULL,
                status TEXT NOT NULL,
                provider TEXT,
                prompt_id TEXT,
                request_json TEXT,
                response_json TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            """
        )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def prompt_hash(prompt: str = "", style: str = "", asset_type: str = "", extra: str = "") -> str:
    raw = json.dumps({"prompt": prompt.strip().lower(), "style": style.strip().lower(), "type": asset_type, "extra": extra}, sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()


def rowdict(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    for key in ["tags_json", "metadata_json"]:
        try:
            d[key.replace("_json", "")] = json.loads(d.get(key) or "[]" if key == "tags_json" else d.get(key) or "{}")
        except Exception:
            d[key.replace("_json", "")] = [] if key == "tags_json" else {}
    return d


def register_asset(
    *,
    source_path: Path,
    asset_type: str,
    source: str,
    title: str = "",
    description: str = "",
    prompt: str = "",
    style: str = "",
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    copy_into_library: bool = True,
) -> dict[str, Any]:
    if not source_path.exists():
        raise HTTPException(400, f"File does not exist: {source_path}")
    ext = source_path.suffix.lower() or mimetypes.guess_extension(mimetypes.guess_type(str(source_path))[0] or "") or ".bin"
    digest = sha256_file(source_path)
    with db() as conn:
        existing = conn.execute("SELECT * FROM assets WHERE hash_sha256=?", (digest,)).fetchone()
        if existing:
            conn.execute("UPDATE assets SET usage_count=usage_count+1,last_used_at=? WHERE id=?", (now(), existing["id"]))
            return rowdict(conn.execute("SELECT * FROM assets WHERE id=?", (existing["id"],)).fetchone())

    dest_dir = ASSETS / asset_type
    dest_dir.mkdir(parents=True, exist_ok=True)
    safe_name = f"{asset_type}_{int(time.time())}_{digest[:10]}{ext}"
    dest = dest_dir / safe_name
    if copy_into_library:
        shutil.copy2(source_path, dest)
    else:
        dest = source_path

    ph = prompt_hash(prompt, style, asset_type)
    with db() as conn:
        cur = conn.execute(
            """
            INSERT INTO assets
            (type, source, title, description, prompt, file_path, preview_path, hash_sha256, prompt_hash,
             style, tags_json, created_at, last_used_at, usage_count, metadata_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                asset_type,
                source,
                title,
                description,
                prompt,
                str(dest),
                str(dest),
                digest,
                ph,
                style,
                json.dumps(tags or []),
                now(),
                now(),
                1,
                json.dumps(metadata or {}),
            ),
        )
        return rowdict(conn.execute("SELECT * FROM assets WHERE id=?", (cur.lastrowid,)).fetchone())


def search_assets(asset_type: str = "", q: str = "", tags: list[str] | None = None, prompt: str = "", style: str = "", limit: int = 24) -> list[dict[str, Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if asset_type:
        clauses.append("type=?")
        params.append(asset_type)
    if prompt:
        clauses.append("prompt_hash=?")
        params.append(prompt_hash(prompt, style, asset_type))
    if q:
        clauses.append("(title LIKE ? OR description LIKE ? OR prompt LIKE ? OR tags_json LIKE ? OR niche LIKE ? OR mood LIKE ?)")
        like = f"%{q}%"
        params.extend([like, like, like, like, like, like])
    for tag in tags or []:
        clauses.append("tags_json LIKE ?")
        params.append(f"%{tag}%")
    sql = "SELECT * FROM assets"
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY usage_count DESC, created_at DESC LIMIT ?"
    params.append(limit)
    with db() as conn:
        return [rowdict(r) for r in conn.execute(sql, params).fetchall()]


init_db()
app = FastAPI(title="ViralShortsML AI Content Studio")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


CSS = """
:root{--bg:#09090f;--panel:#12121c;--panel2:#191927;--text:#f8fafc;--muted:#9ca3af;--brand:#8b5cf6;--accent:#f59e0b;--ok:#22c55e;--bad:#ef4444;--line:#27273a}*{box-sizing:border-box}body{margin:0;background:radial-gradient(circle at 20% 0,#23153e 0,#09090f 32%),#09090f;color:var(--text);font-family:Inter,Noto Sans Ethiopic,system-ui,sans-serif}.wrap{max-width:1280px;margin:0 auto;padding:28px}.top{display:flex;justify-content:space-between;gap:18px;align-items:center}.brand h1{margin:0;font-size:28px}.brand p{margin:6px 0;color:var(--muted)}.nav{display:flex;gap:10px;flex-wrap:wrap}.nav a,.btn{border:1px solid var(--line);background:#171728;color:var(--text);border-radius:12px;padding:10px 14px;text-decoration:none;cursor:pointer;display:inline-block}.btn.primary{background:linear-gradient(135deg,var(--brand),#ec4899);border:0}.grid{display:grid;grid-template-columns:repeat(12,1fr);gap:16px;margin-top:22px}.card{grid-column:span 12;background:linear-gradient(180deg,rgba(255,255,255,.045),rgba(255,255,255,.02));border:1px solid var(--line);border-radius:18px;padding:18px;box-shadow:0 20px 70px rgba(0,0,0,.28)}.half{grid-column:span 6}.third{grid-column:span 4}.two{grid-column:span 8}input,select,textarea{width:100%;background:#0d0d16;border:1px solid var(--line);color:var(--text);border-radius:12px;padding:12px;margin:6px 0 12px}textarea{min-height:110px}.muted{color:var(--muted)}.pill{display:inline-flex;align-items:center;gap:6px;padding:5px 9px;border-radius:999px;background:#222239;border:1px solid var(--line);font-size:12px;color:#d1d5db}.ok{color:var(--ok)}.bad{color:var(--bad)}.concept{border:1px solid var(--line);border-radius:16px;padding:14px;margin:12px 0;background:#10101a}.score{font-size:32px;font-weight:800;color:#a78bfa}.bars{display:grid;gap:7px}.bar{height:9px;background:#27273a;border-radius:99px;overflow:hidden}.bar span{display:block;height:100%;background:linear-gradient(90deg,#8b5cf6,#f59e0b)}.assets{display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:14px}.asset{background:#10101a;border:1px solid var(--line);border-radius:14px;padding:10px}.thumb{height:120px;border-radius:10px;background:#050508;display:flex;align-items:center;justify-content:center;overflow:hidden}.thumb img,.thumb video{width:100%;height:100%;object-fit:cover}.small{font-size:12px}.steps{counter-reset:s}.step{display:flex;gap:12px;margin:12px 0}.step:before{counter-increment:s;content:counter(s);background:var(--brand);height:28px;width:28px;border-radius:999px;display:grid;place-items:center;font-weight:700;flex:0 0 28px}@media(max-width:800px){.half,.third,.two{grid-column:span 12}.top{align-items:flex-start;flex-direction:column}}
"""
try:
    css_path = STATIC_DIR / "style.css"
    if not css_path.exists() or not os.environ.get("VERCEL"):
        css_path.write_text(CSS)
except OSError:
    # Serverless deployments may have a read-only application directory.
    pass


def page(title: str, body: str) -> HTMLResponse:
    return HTMLResponse(f"""<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>{title}</title><style>{CSS}</style></head><body><div class='wrap'><div class='top'><div class='brand'><h1>🎬 ViralShortsML AI Content Studio</h1><p>Reuse-first content production: ideas → assets → edit → upload → analytics → retrain.</p></div><nav class='nav'><a href='/'>Overview</a><a href='/generate'>Ideas</a><a href='/assets'>Asset DB</a><a href='/production'>Production</a><a href='/settings'>Settings</a></nav></div>{body}</div></body></html>""")


@app.get("/api/health")
def health() -> dict[str, Any]:
    settings = load_settings()
    comfy_host = settings["comfyui"]["host"].rstrip("/")
    comfy = {"reachable": False, "host": comfy_host}
    try:
        r = requests.get(f"{comfy_host}/system_stats", timeout=2, auth=comfy_auth())
        comfy = {"reachable": r.ok, "host": comfy_host, "status_code": r.status_code, "stats": r.json() if r.ok else None}
    except Exception as e:
        comfy["error"] = str(e)
    with db() as conn:
        counts = {r["type"]: r["n"] for r in conn.execute("SELECT type, COUNT(*) n FROM assets GROUP BY type")}
    return {"ok": True, "time": now(), "model_exists": MODEL_PATH.exists(), "asset_counts": counts, "comfyui": comfy}


@app.get("/", response_class=HTMLResponse)
def overview() -> HTMLResponse:
    h = health()
    counts = h["asset_counts"]
    comfy = h["comfyui"]
    body = f"""
    <div class='grid'>
      <section class='card two'><h2>Implementation started ✅</h2><p class='muted'>This dashboard now has the foundation for settings, ComfyUI integration, asset reuse, API retrieval libraries, and production workflow.</p>
        <div class='steps'>
          <div class='step'><div><b>Generate concept</b><br><span class='muted'>Use the existing ViralShortsML model.</span></div></div>
          <div class='step'><div><b>Search asset DB first</b><br><span class='muted'>Never call paid APIs if reusable assets exist.</span></div></div>
          <div class='step'><div><b>Use ComfyUI/API only when needed</b><br><span class='muted'>Fresh, new angle, variation, upscale, inpaint, voice/SFX/B-roll retrieval.</span></div></div>
          <div class='step'><div><b>Register everything</b><br><span class='muted'>Hash, tags, prompt, provider, cost, license, usage count.</span></div></div>
        </div>
      </section>
      <section class='card third'><h2>ComfyUI</h2><p class='{ 'ok' if comfy.get('reachable') else 'bad' }'>{ 'Reachable' if comfy.get('reachable') else 'Not reachable yet' }</p><p class='muted small'>{comfy.get('host')}</p><a class='btn' href='/settings'>Configure</a></section>
      <section class='card third'><h2>Asset Library</h2><div class='score'>{sum(counts.values()) if counts else 0}</div><p class='muted'>registered assets</p><p>{' '.join(f"<span class='pill'>{k}: {v}</span>" for k,v in counts.items()) or '<span class=\'pill\'>empty</span>'}</p><a class='btn' href='/assets'>Open library</a></section>
      <section class='card'><h2>Next production modules</h2><p><span class='pill'>Settings</span> <span class='pill'>Asset DB</span> <span class='pill'>ComfyUI connector</span> <span class='pill'>Voice retrieval</span> <span class='pill'>B-roll retrieval</span> <span class='pill'>SFX retrieval</span> <span class='pill'>CapCut-style editor</span> <span class='pill'>YouTube analytics</span></p></section>
    </div>"""
    return page("ViralShortsML Studio", body)


@app.get("/generate", response_class=HTMLResponse)
def generate_page(niche: str = "Ethiopian mezmur gospel", count: int = 5, seed: int = 11) -> HTMLResponse:
    model = load_model(MODEL_PATH)
    concepts = [asdict(c) for c in generate(model, niche, count, seed)]
    cards = []
    for i, c in enumerate(concepts, 1):
        bars = "".join(f"<div><span class='small'>{k}: {v}</span><div class='bar'><span style='width:{float(v)*100:.0f}%'></span></div></div>" for k, v in c["features"].items())
        cards.append(f"""
        <div class='concept'><div class='top'><h3>#{i} {c['title']}</h3><div class='score'>{c['score']}</div></div><p><b>Hook:</b> {c['hook']}</p><p class='muted'>{c['script']}</p><p><b>Shots:</b> {'; '.join(c['shot_list'])}</p><form method='post' action='/projects'><input type='hidden' name='concept_json' value='{json.dumps(c).replace("'", "&#39;")}'><button class='btn primary'>Save as production project</button></form><details><summary>Feature breakdown</summary><div class='bars'>{bars}</div></details></div>
        """)
    body = f"""
    <div class='grid'><section class='card'><h2>Idea Generator</h2><form><label>Niche</label><input name='niche' value='{niche}'><label>Count</label><input type='number' name='count' value='{count}' min='1' max='20'><label>Seed</label><input type='number' name='seed' value='{seed}'><button class='btn primary'>Generate</button></form></section><section class='card'>{''.join(cards)}</section></div>
    """
    return page("Generate Ideas", body)


@app.post("/projects")
def save_project(concept_json: str = Form(...)) -> RedirectResponse:
    c = json.loads(concept_json)
    with db() as conn:
        conn.execute("INSERT INTO projects(title,niche,status,concept_json,created_at,updated_at) VALUES(?,?,?,?,?,?)", (c.get("title", "Untitled"), c.get("niche", ""), "selected", json.dumps(c), now(), now()))
    return RedirectResponse("/production", status_code=303)


@app.get("/production", response_class=HTMLResponse)
def production() -> HTMLResponse:
    with db() as conn:
        projects = conn.execute("SELECT * FROM projects ORDER BY id DESC LIMIT 25").fetchall()
    rows = []
    for p in projects:
        c = json.loads(p["concept_json"])
        rows.append(f"<div class='concept'><div class='top'><h3>{p['title']}</h3><span class='pill'>{p['status']}</span></div><p class='muted'>{c.get('hook','')}</p><p><b>Scene asset mapping:</b> next step will show each shot → existing/reused/generated asset.</p></div>")
    body = f"<div class='grid'><section class='card'><h2>Production Projects</h2><p class='muted'>Workflow: Generated → Selected → Script Approved → Produced → Uploaded → Analytics Imported → Training Data.</p>{''.join(rows) or '<p>No projects yet. Generate ideas and save one.</p>'}</section></div>"
    return page("Production", body)


@app.get("/assets", response_class=HTMLResponse)
def assets_page(q: str = "", asset_type: str = "") -> HTMLResponse:
    assets = search_assets(asset_type=asset_type, q=q, limit=80)
    cards = []
    for a in assets:
        url = f"/asset-file/{a['id']}"
        is_img = (a.get("format") or a["file_path"].lower()).endswith((".png", ".jpg", ".jpeg", ".webp", ".gif"))
        thumb = f"<img src='{url}'>" if is_img else f"<span class='muted'>{a['type']}</span>"
        cards.append(f"<div class='asset'><div class='thumb'>{thumb}</div><b>{a.get('title') or Path(a['file_path']).name}</b><p class='small muted'>{a['type']} · {a['source']} · used {a['usage_count']}x</p><p>{' '.join(f'<span class=\'pill\'>{t}</span>' for t in a.get('tags', [])[:4])}</p></div>")
    body = f"""
    <div class='grid'><section class='card'><h2>Asset Database</h2><form><input name='q' placeholder='Search: worship sunrise, whoosh, Amharic voice...' value='{q}'><select name='asset_type'><option value=''>All types</option>{''.join(f"<option {'selected' if asset_type==t else ''}>{t}</option>" for t in ['image','video','broll','voice','sfx','music','thumbnail'])}</select><button class='btn'>Search before API call</button></form><form method='post' action='/assets/upload' enctype='multipart/form-data'><h3>Register local asset</h3><input type='file' name='file' required><select name='asset_type'>{''.join(f'<option>{t}</option>' for t in ['image','video','broll','voice','sfx','music','thumbnail'])}</select><input name='tags' placeholder='comma tags: worship, sunrise, amharic'><input name='title' placeholder='Title'><button class='btn primary'>Upload + register</button></form></section><section class='card'><div class='assets'>{''.join(cards) or '<p class=\'muted\'>No assets found yet.</p>'}</div></section></div>"""
    return page("Assets", body)


@app.post("/assets/upload")
async def upload_asset(file: UploadFile = File(...), asset_type: str = Form(...), tags: str = Form(""), title: str = Form("")) -> RedirectResponse:
    tmp = DATA / "uploads"
    tmp.mkdir(exist_ok=True)
    dest = tmp / f"{int(time.time())}_{Path(file.filename or 'asset.bin').name}"
    dest.write_bytes(await file.read())
    register_asset(source_path=dest, asset_type=asset_type, source="upload", title=title, tags=[t.strip() for t in tags.split(",") if t.strip()])
    return RedirectResponse("/assets", status_code=303)


@app.get("/asset-file/{asset_id}")
def asset_file(asset_id: int) -> FileResponse:
    with db() as conn:
        row = conn.execute("SELECT * FROM assets WHERE id=?", (asset_id,)).fetchone()
    if not row:
        raise HTTPException(404)
    path = Path(row["file_path"])
    if not path.exists():
        raise HTTPException(404)
    return FileResponse(str(path), headers={"Cache-Control": "no-store"})


@app.get("/settings", response_class=HTMLResponse)
def settings_page() -> HTMLResponse:
    settings = load_settings()
    body = f"""
    <div class='grid'><section class='card half'><h2>Settings</h2><form method='post' action='/settings'>
      <h3>ComfyUI</h3><label>Host</label><input name='comfy_host' value='{settings['comfyui']['host']}'><label>Mode</label><select name='comfy_mode'><option {'selected' if settings['comfyui']['mode']=='local' else ''}>local</option><option {'selected' if settings['comfyui']['mode']=='cloud' else ''}>cloud</option></select><label>Default image workflow</label><input name='default_image_workflow' value='{settings['comfyui'].get('default_image_workflow','')}'><label>Default video workflow</label><input name='default_video_workflow' value='{settings['comfyui'].get('default_video_workflow','')}'>
      <h3>Reuse Policy</h3><label>Minimum similarity</label><input name='min_similarity' value='{settings['reuse_policy']['min_similarity']}'><label><input type='checkbox' name='reuse_enabled' {'checked' if settings['reuse_policy']['enabled'] else ''} style='width:auto'> Reuse before API/generation</label><label><input type='checkbox' name='ask_paid' {'checked' if settings['reuse_policy']['ask_before_paid_api_call'] else ''} style='width:auto'> Ask before paid API call</label><button class='btn primary'>Save settings</button></form></section>
      <section class='card half'><h2>Provider plan</h2><p class='muted'>API keys stay in environment variables/.env later. This screen stores provider preferences and policy only.</p><p><span class='pill'>Voice: Edge TTS / ElevenLabs / OpenAI / Deepgram</span></p><p><span class='pill'>B-roll: Local / Pexels / Pixabay / ComfyUI</span></p><p><span class='pill'>SFX: Local / Freesound / Pixabay / ElevenLabs</span></p><p><span class='pill'>Images/videos: Local / ComfyUI / stock APIs</span></p><a class='btn' href='/api/health'>View JSON health</a></section></div>"""
    return page("Settings", body)


@app.post("/settings")
def save_settings_form(
    comfy_host: str = Form(...), comfy_mode: str = Form(...), default_image_workflow: str = Form(""), default_video_workflow: str = Form(""),
    min_similarity: float = Form(...), reuse_enabled: Optional[str] = Form(None), ask_paid: Optional[str] = Form(None)
) -> RedirectResponse:
    settings = load_settings()
    settings["comfyui"].update({"host": comfy_host.rstrip("/"), "mode": comfy_mode, "default_image_workflow": default_image_workflow, "default_video_workflow": default_video_workflow})
    settings["reuse_policy"].update({"min_similarity": min_similarity, "enabled": bool(reuse_enabled), "ask_before_paid_api_call": bool(ask_paid)})
    save_settings(settings)
    return RedirectResponse("/settings", status_code=303)


@app.get("/api/assets")
def api_assets(asset_type: str = "", q: str = "", prompt: str = "", style: str = "", limit: int = 24) -> dict[str, Any]:
    return {"assets": search_assets(asset_type=asset_type, q=q, prompt=prompt, style=style, limit=limit)}


@app.get("/api/comfy/health")
def comfy_health() -> dict[str, Any]:
    return health()["comfyui"]


@app.post("/api/comfy/jobs")
def comfy_job(payload: dict[str, Any]) -> dict[str, Any]:
    """Submit an approved API-format Comfy workflow.

    Payload: {workflow: {...}, params: {...}, reuse: true, asset_type: image, prompt: ..., style: ...}
    Minimal v0: exact prompt reuse check + pass workflow directly to Comfy /prompt.
    """
    settings = load_settings()
    prompt_text = payload.get("prompt", "")
    style = payload.get("style", "")
    asset_type = payload.get("asset_type", "image")
    if payload.get("reuse", True) and settings["reuse_policy"]["enabled"]:
        matches = search_assets(asset_type=asset_type, prompt=prompt_text, style=style, limit=5)
        if matches:
            return {"status": "reused", "assets": matches}
    workflow = payload.get("workflow")
    if not isinstance(workflow, dict):
        raise HTTPException(400, "workflow must be API-format JSON object")
    host = settings["comfyui"]["host"].rstrip("/")
    try:
        r = requests.post(f"{host}/prompt", json={"prompt": workflow}, timeout=10, auth=comfy_auth())
        r.raise_for_status()
        data = r.json()
    except Exception as e:
        raise HTTPException(502, f"ComfyUI submit failed: {e}")
    with db() as conn:
        conn.execute("INSERT INTO jobs(kind,status,provider,prompt_id,request_json,response_json,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?)", ("comfyui", "submitted", "comfyui", data.get("prompt_id"), json.dumps(payload), json.dumps(data), now(), now()))
    return {"status": "submitted", "comfyui": data}


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", "8095"))
    uvicorn.run(app, host="127.0.0.1", port=port)
