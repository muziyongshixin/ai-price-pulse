# Project 4: AI Price Pulse — Cron-Automated Live LLM & Cloud GPU Tracker

96% autonomous live-data comparison & calculator web app hosted for **$0/mo on Cloudflare Pages**, monetized via **10%–35% recurring developer & cloud affiliates** (RunPod, Vast.ai, DigitalOcean, Vultr, Make 35%, n8n 30%, Apify 20–30%, ElevenLabs 22% — payable via **PayPal** or LianLian).

## What Runs Automatically Every 6 Hours
- Pulls live pricing for 300+ LLM models from OpenRouter's public `/api/v1/models` endpoint
- Generates `dist/index.html` (live sortable table, monthly LLM token budget calculator, GPU VRAM estimator), 30 dedicated per-model pSEO pages (`dist/models/*.html`), `sitemap.xml`, `robots.txt`, `llms.txt` (GEO), and `data/models.json`
- Auto-deploys to Cloudflare Pages via `.github/workflows/update_and_deploy.yml`

## 5-Minute Morning Launch
1. Edit `config/affiliates.json` and paste your affiliate URLs + your domain/Pages URL.
2. Add `CLOUDFLARE_API_TOKEN` & `CLOUDFLARE_ACCOUNT_ID` in GitHub Repository Secrets (or run `npx wrangler pages deploy dist --project-name=ai-price-pulse`).
3. Submit `sitemap.xml` to Google Search Console & Bing Webmaster Tools.
