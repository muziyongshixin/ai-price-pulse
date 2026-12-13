"""Live LLM API & Cloud GPU Pricing Collector + Static Programmatic Site Generator."""
from __future__ import annotations

import datetime as dt
import html
import json
import re
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:80] or "model"


def parse_openrouter_models(raw_models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize raw OpenRouter /api/v1/models records into clean per-1M-token USD entries."""
    cleaned: list[dict[str, Any]] = []
    for m in raw_models:
        mid = str(m.get("id") or "").strip()
        if not mid or "/" not in mid:
            continue
        pricing = m.get("pricing") or {}
        try:
            prompt_per_tok = float(pricing.get("prompt") or 0.0)
            completion_per_tok = float(pricing.get("completion") or 0.0)
        except (TypeError, ValueError):
            continue
        if prompt_per_tok < 0 or completion_per_tok < 0:
            continue

        prompt_1m = round(prompt_per_tok * 1_000_000, 4)
        completion_1m = round(completion_per_tok * 1_000_000, 4)
        # Industry-standard 3:1 input-to-output blended cost per 1M tokens
        blended_1m = round((3.0 * prompt_1m + 1.0 * completion_1m) / 4.0, 4)
        provider = mid.split("/", 1)[0]
        arch = m.get("architecture") or {}
        modalities = arch.get("input_modalities") or ["text"]
        context_length = int(m.get("context_length") or 0)
        is_free = prompt_1m == 0.0 and completion_1m == 0.0

        cleaned.append(
            {
                "id": mid,
                "slug": slugify(mid),
                "provider": provider,
                "name": str(m.get("name") or mid),
                "description": str(m.get("description") or "")[:280],
                "contextLength": context_length,
                "promptPer1M": prompt_1m,
                "completionPer1M": completion_1m,
                "blendedPer1M": blended_1m,
                "isFree": is_free,
                "isOpenWeight": bool(m.get("is_open_weight", False)),
                "modalities": modalities,
                "created": int(m.get("created") or 0),
            }
        )

    # Sort newest flagship / active models first while keeping deterministic ordering
    cleaned.sort(key=lambda x: (-x["created"], x["blendedPer1M"], x["id"]))
    return cleaned


def estimate_vram_gb(params_b: float, quant_bits: float, context_k: float) -> float:
    """Estimate inference VRAM in GB (weights + KV cache + 15% runtime overhead)."""
    weights_gb = params_b * (quant_bits / 8.0)
    # Approximate KV cache scaling for modern GQA models (~0.18 GB per 1k ctx per 70B)
    kv_gb = (params_b / 70.0) * context_k * 0.22
    return round((weights_gb + kv_gb) * 1.15, 2)


def fetch_live_openrouter_models(timeout_s: float = 20.0) -> list[dict[str, Any]]:
    resp = httpx.get(
        OPENROUTER_MODELS_URL,
        headers={"User-Agent": "AIPricePulseBot/1.0"},
        timeout=timeout_s,
    )
    resp.raise_for_status()
    data = resp.json().get("data") or []
    return parse_openrouter_models(data)


def render_model_page(
    model: dict[str, Any],
    cfg: dict[str, Any],
    updated_iso: str,
) -> str:
    aff = cfg["affiliates"]
    site_url = cfg["siteUrl"].rstrip("/")
    title = f"{model['name']} API Pricing & Cost Calculator (Live {updated_iso[:10]})"
    desc = (
        f"Live API pricing for {model['name']}: ${model['promptPer1M']}/1M input tokens, "
        f"${model['completionPer1M']}/1M output tokens, {model['contextLength']:,} token context."
    )
    monthly_10m = round(model["blendedPer1M"] * 10, 2)
    monthly_100m = round(model["blendedPer1M"] * 100, 2)
    ld_json = json.dumps(
        {
            "@context": "https://schema.org",
            "@type": "SoftwareApplication",
            "name": model["name"],
            "applicationCategory": "DeveloperApplication",
            "operatingSystem": "Cloud API",
            "offers": {
                "@type": "Offer",
                "priceCurrency": "USD",
                "price": model["blendedPer1M"],
                "description": "Blended USD per 1M tokens (3:1 input/output ratio)",
            },
        }
    )

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>{html.escape(title)}</title>
  <meta name="description" content="{html.escape(desc)}" />
  <link rel="canonical" href="{site_url}/models/{model['slug']}.html" />
  <script type="application/ld+json">{ld_json}</script>
  <style>
    body{{margin:0;background:#0b1020;color:#e6ecff;font-family:system-ui,-apple-system,sans-serif;line-height:1.6}}
    .wrap{{max-width:860px;margin:0 auto;padding:32px 20px}}
    a{{color:#7aa2ff}}
    .card{{background:#131b33;border:1px solid #26335c;border-radius:12px;padding:20px;margin:16px 0}}
    .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px}}
    .metric{{background:#0f162a;border:1px solid #223055;border-radius:10px;padding:14px}}
    .metric b{{display:block;font-size:1.35rem;color:#7ef2c8}}
    .btn{{display:inline-block;background:#3b82f6;color:#fff;padding:10px 16px;border-radius:8px;text-decoration:none;font-weight:600;margin-right:10px;margin-top:8px}}
    .btn.alt{{background:#1f2b4d;border:1px solid #3b4f82}}
    .muted{{color:#9aa8cc;font-size:0.9rem}}
  </style>
</head>
<body>
  <div class="wrap">
    <p><a href="../index.html">&larr; Back to Live AI Price Pulse</a></p>
    <h1>{html.escape(model['name'])} — Live API Pricing</h1>
    <p class="muted">Model ID: <code>{html.escape(model['id'])}</code> &middot; Provider: <strong>{html.escape(model['provider'])}</strong> &middot; Updated: {updated_iso}</p>
    <div class="grid">
      <div class="metric"><span class="muted">Input / 1M Tokens</span><b>${model['promptPer1M']:.4f}</b></div>
      <div class="metric"><span class="muted">Output / 1M Tokens</span><b>${model['completionPer1M']:.4f}</b></div>
      <div class="metric"><span class="muted">Blended 3:1 / 1M</span><b>${model['blendedPer1M']:.4f}</b></div>
      <div class="metric"><span class="muted">Context Window</span><b>{model['contextLength']:,}</b></div>
    </div>
    <div class="card">
      <h2>Estimated Monthly Spend Scenarios (3:1 Input:Output)</h2>
      <ul>
        <li><strong>Indie Agent (10M tokens/mo):</strong> ${monthly_10m:.2f} / month</li>
        <li><strong>Production SaaS (100M tokens/mo):</strong> ${monthly_100m:.2f} / month</li>
      </ul>
      <p>{html.escape(model['description'])}</p>
      <a class="btn" href="{html.escape(aff['openrouter']['url'])}" target="_blank" rel="noopener sponsored">{html.escape(aff['openrouter']['label'])}</a>
      <a class="btn alt" href="{html.escape(aff['runpod']['url'])}" target="_blank" rel="noopener sponsored">{html.escape(aff['runpod']['label'])}</a>
      <a class="btn alt" href="{html.escape(aff['n8n']['url'])}" target="_blank" rel="noopener sponsored">{html.escape(aff['n8n']['label'])}</a>
    </div>
    <p class="muted">{html.escape(cfg['disclosure'])}</p>
  </div>
</body>
</html>"""


def render_index_html(
    models: list[dict[str, Any]],
    gpus: list[dict[str, Any]],
    cfg: dict[str, Any],
    updated_iso: str,
) -> str:
    aff = cfg["affiliates"]
    site_url = cfg["siteUrl"].rstrip("/")
    providers = sorted({m["provider"] for m in models})
    paid_models = [m for m in models if not m["isFree"]]
    cheapest_paid = min(paid_models, key=lambda m: m["blendedPer1M"]) if paid_models else None
    cheapest_gpu = min(gpus, key=lambda g: g["hourlyUsd"]) if gpus else None

    models_json = json.dumps(models[:250], ensure_ascii=False)
    gpus_json = json.dumps(gpus, ensure_ascii=False)
    aff_json = json.dumps(aff, ensure_ascii=False)

    ld_json = json.dumps(
        {
            "@context": "https://schema.org",
            "@type": "Dataset",
            "name": cfg["siteName"],
            "description": "Live auto-updated LLM API token pricing and Cloud GPU hourly rental cost benchmarks.",
            "url": site_url,
            "dateModified": updated_iso,
        }
    )

    provider_options = "".join(
        f'<option value="{html.escape(p)}">{html.escape(p)}</option>' for p in providers
    )
    gpu_rows = "".join(
        f"""<tr>
          <td><strong>{html.escape(g['gpu'])}</strong><div class="muted">{html.escape(g['bestFor'])}</div></td>
          <td>{g['vramGb']} GB</td>
          <td>{g['bandwidthTbs']} TB/s</td>
          <td>{html.escape(g['provider'])}</td>
          <td><strong>${g['hourlyUsd']:.2f}/hr</strong></td>
          <td>${g['spotUsd']:.2f}/hr</td>
          <td><a class="btn sm" href="{html.escape(aff[g['affiliateKey']]['url'])}" target="_blank" rel="noopener sponsored">Deploy</a></td>
        </tr>"""
        for g in gpus
    )
    top_model_links = "".join(
        f'<a class="pill" href="models/{m["slug"]}.html">{html.escape(m["name"])} (${m["blendedPer1M"]:.2f}/1M)</a>'
        for m in models[:24]
    )

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>{html.escape(cfg['siteName'])}</title>
  <meta name="description" content="Auto-updated live comparison of {len(models)}+ LLM API token prices, cloud GPU H200/H100/5090/4090 hourly costs, monthly token calculator, and VRAM estimator." />
  <link rel="canonical" href="{site_url}/" />
  <script type="application/ld+json">{ld_json}</script>
  <style>
    :root{{--bg:#090d1a;--card:#11182c;--border:#233054;--text:#e8eeff;--muted:#93a4cc;--accent:#4f8cff;--mint:#5eead4}}
    *{{box-sizing:border-box}}
    body{{margin:0;background:var(--bg);color:var(--text);font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;line-height:1.5}}
    .wrap{{max-width:1180px;margin:0 auto;padding:28px 18px 64px}}
    h1{{margin:0 0 8px;font-size:clamp(1.6rem,3vw,2.3rem)}}
    h2{{margin:28px 0 12px;font-size:1.3rem}}
    .muted{{color:var(--muted);font-size:.9rem}}
    .stats{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin:20px 0}}
    .stat{{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:14px 16px}}
    .stat b{{display:block;font-size:1.35rem;color:var(--mint);margin-top:4px}}
    .panel{{background:var(--card);border:1px solid var(--border);border-radius:14px;padding:18px;margin:18px 0}}
    .controls{{display:flex;flex-wrap:wrap;gap:10px;margin-bottom:14px}}
    input,select{{background:#0b1122;color:var(--text);border:1px solid var(--border);border-radius:8px;padding:8px 10px;font-size:.92rem}}
    table{{width:100%;border-collapse:collapse;font-size:.9rem}}
    th,td{{text-align:left;padding:10px 8px;border-bottom:1px solid #1c2745;vertical-align:top}}
    th{{color:var(--muted);font-weight:600;cursor:pointer}}
    .table-wrap{{overflow-x:auto}}
    .btn{{display:inline-block;background:var(--accent);color:#fff;padding:8px 14px;border-radius:8px;text-decoration:none;font-weight:600;font-size:.88rem}}
    .btn.sm{{padding:5px 10px;font-size:.8rem}}
    .btn.alt{{background:#1b2646;border:1px solid #354a7d}}
    .grid2{{display:grid;grid-template-columns:repeat(auto-fit,minmax(310px,1fr));gap:16px}}
    .pill{{display:inline-block;background:#16203b;border:1px solid #293963;color:#cfe0ff;padding:5px 10px;border-radius:999px;font-size:.82rem;margin:4px 4px 0 0;text-decoration:none}}
    .badge{{display:inline-block;padding:2px 7px;border-radius:6px;font-size:.75rem;background:#1a2b4c;color:var(--mint)}}
    a{{color:#82b1ff}}
  </style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>AI Price Pulse — Live LLM API &amp; Cloud GPU Tracker</h1>
    <p class="muted">Auto-synced every 6 hours &middot; Last updated: <strong>{updated_iso}</strong> &middot; <a href="data/models.json">Live JSON</a> &middot; <a href="llms.txt">llms.txt</a></p>
  </header>

  <section class="stats">
    <div class="stat"><span class="muted">Live LLM Models Tracked</span><b>{len(models)}</b></div>
    <div class="stat"><span class="muted">Lowest Paid Blended / 1M</span><b>${cheapest_paid['blendedPer1M']:.4f}</b><span class="muted">{html.escape(cheapest_paid['id']) if cheapest_paid else ''}</span></div>
    <div class="stat"><span class="muted">Lowest Cloud GPU / hr</span><b>${cheapest_gpu['hourlyUsd']:.2f}/hr</b><span class="muted">{html.escape(cheapest_gpu['gpu']) if cheapest_gpu else ''}</span></div>
    <div class="stat"><span class="muted">Automation Stack Partners</span><div style="margin-top:6px"><a class="btn sm" href="{html.escape(aff['n8n']['url'])}" target="_blank" rel="noopener sponsored">n8n</a> <a class="btn sm alt" href="{html.escape(aff['apify']['url'])}" target="_blank" rel="noopener sponsored">Apify</a> <a class="btn sm alt" href="{html.escape(aff['make']['url'])}" target="_blank" rel="noopener sponsored">Make</a></div></div>
  </section>

  <section class="grid2">
    <div class="panel">
      <h2 style="margin-top:0">Monthly LLM Token Budget Calculator</h2>
      <div class="controls">
        <label class="muted">Daily Requests<br><input id="reqDay" type="number" value="500" min="1" /></label>
        <label class="muted">Input Tokens/Req<br><input id="inTok" type="number" value="2500" min="10" /></label>
        <label class="muted">Output Tokens/Req<br><input id="outTok" type="number" value="800" min="10" /></label>
      </div>
      <div id="budgetOut" class="muted"></div>
    </div>

    <div class="panel">
      <h2 style="margin-top:0">Local / Cloud GPU VRAM Estimator</h2>
      <div class="controls">
        <label class="muted">Model Size (B params)<br><input id="paramsB" type="number" value="70" min="1" step="1" /></label>
        <label class="muted">Quantization<br>
          <select id="quantBits">
            <option value="4.5">Q4_K_M (~4.5 bit)</option>
            <option value="8">FP8 / INT8 (8 bit)</option>
            <option value="16">FP16 / BF16 (16 bit)</option>
          </select>
        </label>
        <label class="muted">Context (k tokens)<br><input id="ctxK" type="number" value="16" min="2" step="2" /></label>
      </div>
      <div id="vramOut" class="muted"></div>
    </div>
  </section>

  <section class="panel">
    <h2 style="margin-top:0">Live LLM API Pricing Table (USD per 1M Tokens)</h2>
    <div class="controls">
      <input id="searchBox" type="search" placeholder="Filter model (e.g. claude, gpt, gemini, deepseek, qwen)..." style="min-width:280px" />
      <select id="providerSel"><option value="">All Providers</option>{provider_options}</select>
      <select id="sortSel">
        <option value="blended">Sort: Cheapest Blended $/1M</option>
        <option value="newest">Sort: Newest Models First</option>
        <option value="context">Sort: Largest Context Window</option>
      </select>
      <label class="muted" style="display:flex;align-items:center;gap:6px"><input id="openOnly" type="checkbox" /> Open-Weight Only</label>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr><th>Model</th><th>Provider</th><th>Context</th><th>Input $/1M</th><th>Output $/1M</th><th>Blended 3:1</th><th>Action</th></tr>
        </thead>
        <tbody id="modelRows"></tbody>
      </table>
    </div>
  </section>

  <section class="panel">
    <h2 style="margin-top:0">Cloud GPU Hourly &amp; Spot Benchmarks</h2>
    <div class="table-wrap">
      <table>
        <thead><tr><th>GPU &amp; Best Use Case</th><th>VRAM</th><th>Bandwidth</th><th>Provider</th><th>On-Demand</th><th>Spot</th><th>Launch</th></tr></thead>
        <tbody>{gpu_rows}</tbody>
      </table>
    </div>
  </section>

  <section class="panel">
    <h2 style="margin-top:0">Dedicated Model Cost Pages</h2>
    <div>{top_model_links}</div>
  </section>

  <footer class="muted" style="margin-top:28px">
    <p>{html.escape(cfg['disclosure'])}</p>
    <p>Build autonomous workflows with <a href="{html.escape(aff['digitalocean']['url'])}" target="_blank" rel="noopener sponsored">DigitalOcean</a> &middot; <a href="{html.escape(aff['apify']['url'])}" target="_blank" rel="noopener sponsored">Apify MCP</a> &middot; <a href="{html.escape(aff['elevenlabs']['url'])}" target="_blank" rel="noopener sponsored">ElevenLabs</a>.</p>
  </footer>
</div>

<script>
const MODELS = {models_json};
const GPUS = {gpus_json};
const AFF = {aff_json};

function escHtml(s) {{
  return String(s ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}}

function renderModels() {{
  const q = document.getElementById('searchBox').value.trim().toLowerCase();
  const prov = document.getElementById('providerSel').value;
  const sort = document.getElementById('sortSel').value;
  const openOnly = document.getElementById('openOnly').checked;

  let list = MODELS.filter(m => {{
    if (prov && m.provider !== prov) return false;
    if (openOnly && !m.isOpenWeight) return false;
    if (q && !m.id.toLowerCase().includes(q) && !m.name.toLowerCase().includes(q)) return false;
    return true;
  }});

  if (sort === 'blended') list.sort((a, b) => a.blendedPer1M - b.blendedPer1M);
  else if (sort === 'context') list.sort((a, b) => b.contextLength - a.contextLength);
  else list.sort((a, b) => b.created - a.created);

  const tbody = document.getElementById('modelRows');
  tbody.innerHTML = list.slice(0, 80).map(m => `
    <tr>
      <td><a href="models/${{encodeURIComponent(m.slug)}}.html"><strong>${{escHtml(m.name)}}</strong></a><div class="muted">${{escHtml(m.id)}} ${{m.isOpenWeight ? '<span class="badge">Open Weight</span>' : ''}}</div></td>
      <td>${{escHtml(m.provider)}}</td>
      <td>${{m.contextLength.toLocaleString()}}</td>
      <td>$${{m.promptPer1M.toFixed(4)}}</td>
      <td>$${{m.completionPer1M.toFixed(4)}}</td>
      <td><strong>$${{m.blendedPer1M.toFixed(4)}}</strong></td>
      <td><a class="btn sm" href="${{escHtml(AFF.openrouter.url)}}" target="_blank" rel="noopener sponsored">Use API</a></td>
    </tr>`).join('');
}}

function renderBudget() {{
  const r = Math.max(1, Number(document.getElementById('reqDay').value) || 0);
  const inT = Math.max(1, Number(document.getElementById('inTok').value) || 0);
  const outT = Math.max(1, Number(document.getElementById('outTok').value) || 0);
  const monthlyInM = (r * 30 * inT) / 1e6;
  const monthlyOutM = (r * 30 * outT) / 1e6;
  const paid = MODELS.filter(m => !m.isFree && m.blendedPer1M > 0).slice(0, 120);
  const ranked = paid.map(m => ({{
    m,
    cost: monthlyInM * m.promptPer1M + monthlyOutM * m.completionPer1M
  }})).sort((a, b) => a.cost - b.cost).slice(0, 4);

  document.getElementById('budgetOut').innerHTML =
    `<p>Monthly volume: <strong>${{monthlyInM.toFixed(2)}}M</strong> input + <strong>${{monthlyOutM.toFixed(2)}}M</strong> output tokens.</p>` +
    `<ul>` + ranked.map(x => `<li><strong>${{escHtml(x.m.name)}}</strong>: $${{x.cost.toFixed(2)}}/mo</li>`).join('') + `</ul>` +
    `<a class="btn sm" href="${{escHtml(AFF.openrouter.url)}}" target="_blank" rel="noopener sponsored">Route All Models via OpenRouter</a>`;
}}

function renderVram() {{
  const p = Math.max(1, Number(document.getElementById('paramsB').value) || 7);
  const bits = Number(document.getElementById('quantBits').value) || 4.5;
  const ctxK = Math.max(1, Number(document.getElementById('ctxK').value) || 8);
  const vram = ((p * (bits / 8)) + ((p / 70) * ctxK * 0.22)) * 1.15;
  const fits = GPUS.filter(g => g.vramGb >= vram).sort((a, b) => a.hourlyUsd - b.hourlyUsd);
  const best = fits[0];
  document.getElementById('vramOut').innerHTML = best
    ? `<p>Estimated VRAM needed: <strong style="color:#5eead4">${{vram.toFixed(1)}} GB</strong></p>
       <p>Best single-GPU fit: <strong>${{best.gpu}} (${{best.vramGb}} GB)</strong> on ${{best.provider}} at <strong>$${{best.hourlyUsd.toFixed(2)}}/hr</strong> (~$${{(best.hourlyUsd*730).toFixed(0)}}/mo 24/7).</p>
       <a class="btn sm" href="${{AFF[best.affiliateKey].url}}" target="_blank" rel="noopener sponsored">${{AFF[best.affiliateKey].label}}</a>`
    : `<p>Estimated VRAM needed: <strong style="color:#5eead4">${{vram.toFixed(1)}} GB</strong> — requires multi-GPU tensor parallel (e.g., 2x H200 / 4x H100).</p>
       <a class="btn sm" href="${{AFF.runpod.url}}" target="_blank" rel="noopener sponsored">Deploy Multi-GPU Cluster on RunPod</a>`;
}}

['searchBox','providerSel','sortSel','openOnly'].forEach(id => document.getElementById(id).addEventListener('input', renderModels));
['reqDay','inTok','outTok'].forEach(id => document.getElementById(id).addEventListener('input', renderBudget));
['paramsB','quantBits','ctxK'].forEach(id => document.getElementById(id).addEventListener('input', renderVram));
renderModels();
renderBudget();
renderVram();
</script>
</body>
</html>"""


def build_site(
    models: list[dict[str, Any]],
    gpus: list[dict[str, Any]],
    cfg: dict[str, Any],
    out_dir: Path,
    updated_iso: str | None = None,
) -> dict[str, Any]:
    updated_iso = updated_iso or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "models").mkdir(exist_ok=True)
    (out_dir / "data").mkdir(exist_ok=True)

    # Write JSON data snapshots
    (out_dir / "data" / "models.json").write_text(
        json.dumps({"updatedAt": updated_iso, "count": len(models), "models": models}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Write index page
    (out_dir / "index.html").write_text(
        render_index_html(models, gpus, cfg, updated_iso),
        encoding="utf-8",
    )

    # Write dedicated pSEO model pages matching every model rendered in index.html (zero 404s)
    top_models = models[:250]
    sitemap_urls = [f"{cfg['siteUrl'].rstrip('/')}/"]
    for m in top_models:
        page_path = out_dir / "models" / f"{m['slug']}.html"
        page_path.write_text(render_model_page(m, cfg, updated_iso), encoding="utf-8")
        sitemap_urls.append(f"{cfg['siteUrl'].rstrip('/')}/models/{m['slug']}.html")

    # sitemap.xml
    sitemap_entries = "\n".join(
        f"  <url><loc>{html.escape(u)}</loc><lastmod>{updated_iso[:10]}</lastmod></url>"
        for u in sitemap_urls
    )
    (out_dir / "sitemap.xml").write_text(
        f'<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n{sitemap_entries}\n</urlset>\n',
        encoding="utf-8",
    )

    # robots.txt (explicitly allow AI search crawlers for GEO visibility)
    (out_dir / "robots.txt").write_text(
        f"User-agent: *\nAllow: /\n\nSitemap: {cfg['siteUrl'].rstrip('/')}/sitemap.xml\n",
        encoding="utf-8",
    )

    # llms.txt for Generative Engine Optimization (GEO)
    top_lines = "\n".join(
        f"- {m['name']} ({m['id']}): input ${m['promptPer1M']}/1M, output ${m['completionPer1M']}/1M, context {m['contextLength']:,}"
        for m in top_models[:15]
    )
    (out_dir / "llms.txt").write_text(
        f"# {cfg['siteName']}\n\n"
        f"> Live auto-updated LLM API token prices and Cloud GPU hourly costs (updated {updated_iso}).\n\n"
        f"## Machine-Readable Endpoints\n"
        f"- Live JSON catalog: {cfg['siteUrl'].rstrip('/')}/data/models.json\n\n"
        f"## Latest Featured Model Prices (USD per 1M tokens)\n{top_lines}\n",
        encoding="utf-8",
    )

    # Static Chrome Web Store compliant Privacy Policy page for PagePulse Pro extension
    (out_dir / "privacy-pagepulse.html").write_text(
        """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>Privacy Policy — PagePulse Pro Chrome Extension</title>
  <style>
    body{margin:0;background:#0b1020;color:#e6ecff;font-family:system-ui,-apple-system,sans-serif;line-height:1.65}
    .wrap{max-width:760px;margin:40px auto;padding:0 20px}
    .card{background:#131b33;border:1px solid #26335c;border-radius:12px;padding:24px}
    a{color:#7aa2ff}
  </style>
</head>
<body>
  <div class="wrap"><div class="card">
    <h1>Privacy Policy — PagePulse Pro</h1>
    <p><em>Effective Date: December 2026</em></p>
    <p>PagePulse Pro does <strong>not</strong> collect, transmit, store, or sell your browsing history, webpage contents, or exported table data.</p>
    <ol>
      <li><strong>Local-Only Page Processing:</strong> All HTML table extraction, JSON-LD Schema.org inspection, same-origin <code>/robots.txt</code> and <code>/llms.txt</code> checks, and WCAG accessibility audits execute 100% locally inside your browser only when you click the extension icon.</li>
      <li><strong>Optional Pro License Validation:</strong> If you activate an optional Pro license key, only your license key and a randomly generated browser instance UUID are sent over HTTPS to validate license status. Zero browsing or page content is transmitted.</li>
      <li><strong>No Analytics or Trackers:</strong> PagePulse Pro embeds zero advertising scripts, telemetry SDKs, or third-party trackers.</li>
    </ol>
    <p><a href="./">Back to AI Price Pulse</a></p>
  </div></div>
</body>
</html>
""",
        encoding="utf-8",
    )

    return {
        "updatedAt": updated_iso,
        "modelsTracked": len(models),
        "modelPagesGenerated": len(top_models),
        "gpusTracked": len(gpus),
        "outputDir": str(out_dir),
    }


def main() -> None:
    cfg = json.loads((ROOT / "config" / "affiliates.json").read_text(encoding="utf-8"))
    gpus = json.loads((ROOT / "data" / "gpu_catalog.json").read_text(encoding="utf-8"))
    models = fetch_live_openrouter_models()
    summary = build_site(models, gpus, cfg, ROOT / "dist")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
