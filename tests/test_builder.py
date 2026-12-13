from __future__ import annotations

import json
from pathlib import Path

from scripts.fetch_and_build import build_site, estimate_vram_gb, parse_openrouter_models

ROOT = Path(__file__).resolve().parents[1]


def test_parse_openrouter_models_pricing_math() -> None:
    raw = [
        {
            "id": "openai/gpt-test",
            "name": "OpenAI: GPT Test",
            "description": "Fast frontier test model",
            "context_length": 200000,
            "is_open_weight": False,
            "created": 1796000000,
            "pricing": {"prompt": "0.000002", "completion": "0.000008"},
        },
        {
            "id": "meta/llama-free",
            "name": "Meta: Llama Free",
            "context_length": 128000,
            "is_open_weight": True,
            "created": 1795000000,
            "pricing": {"prompt": "0", "completion": "0"},
        },
    ]
    parsed = parse_openrouter_models(raw)
    assert len(parsed) == 2
    assert parsed[0]["promptPer1M"] == 2.0
    assert parsed[0]["completionPer1M"] == 8.0
    assert parsed[0]["blendedPer1M"] == 3.5
    assert parsed[1]["isFree"] is True


def test_estimate_vram_gb_sanity() -> None:
    # 70B @ Q4 (~4.5 bit) + 16k ctx should fit comfortably in 80GB GPU (~45-55 GB)
    vram = estimate_vram_gb(70, 4.5, 16)
    assert 40.0 < vram < 65.0


def test_build_site_generates_complete_seo_and_geo_artifacts(tmp_path: Path) -> None:
    cfg = json.loads((ROOT / "config" / "affiliates.json").read_text(encoding="utf-8"))
    gpus = json.loads((ROOT / "data" / "gpu_catalog.json").read_text(encoding="utf-8"))
    models = parse_openrouter_models(
        [
            {
                "id": "anthropic/claude-demo",
                "name": "Anthropic: Claude Demo",
                "context_length": 200000,
                "created": 1796000000,
                "pricing": {"prompt": "0.000003", "completion": "0.000015"},
            }
        ]
    )
    summary = build_site(models, gpus, cfg, tmp_path / "dist", updated_iso="2026-12-14T00:00:00Z")
    assert summary["modelsTracked"] == 1
    assert (tmp_path / "dist" / "index.html").exists()
    assert (tmp_path / "dist" / "models" / "anthropic-claude-demo.html").exists()
    assert (tmp_path / "dist" / "sitemap.xml").exists()
    assert (tmp_path / "dist" / "robots.txt").exists()
    assert (tmp_path / "dist" / "llms.txt").exists()
    assert (tmp_path / "dist" / "data" / "models.json").exists()
    idx_html = (tmp_path / "dist" / "index.html").read_text(encoding="utf-8")
    assert "application/ld+json" in idx_html
    assert "Anthropic: Claude Demo" in idx_html
