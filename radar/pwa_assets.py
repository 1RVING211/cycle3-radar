#!/usr/bin/env python3
"""Generate PWA manifest, pass-through service worker, and dark-theme icons for mobile app install."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt


def _make_icon(out_png: Path, px: int) -> None:
    dpi = 100
    fig = plt.figure(figsize=(px / dpi, px / dpi), dpi=dpi, facecolor="#0b1120")
    ax = fig.add_axes([0, 0, 1, 1], facecolor="#0b1120")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # Outer radar rings
    for r, alpha in ((42, 0.30), (30, 0.45), (18, 0.65)):
        ax.add_patch(patches.Circle((50, 50), r, fill=False, edgecolor="#38bdf8", linewidth=2.2, alpha=alpha))

    # Crosshair
    ax.plot([12, 88], [50, 50], color="#1e3a5f", linewidth=1.6)
    ax.plot([50, 50], [12, 88], color="#1e3a5f", linewidth=1.6)

    # Radar sweep wedge
    ax.add_patch(patches.Wedge((50, 50), 42, 25, 78, facecolor="#38bdf8", alpha=0.22, edgecolor="none"))
    ax.plot([50, 74], [50, 84], color="#38bdf8", linewidth=2.8)

    # Center "C3" badge
    ax.add_patch(patches.Circle((50, 50), 15, facecolor="#0f172a", edgecolor="#38bdf8", linewidth=2.4))
    ax.text(50, 49.5, "C3", color="#f8fafc", fontsize=max(14, int(px * 0.14)), fontweight="bold", ha="center", va="center")

    # Signal blip dot
    ax.add_patch(patches.Circle((69, 69), 4.5, facecolor="#22c55e", edgecolor="#bbf7d0", linewidth=1.5))

    fig.savefig(out_png, dpi=dpi, facecolor="#0b1120")
    plt.close(fig)


def build_pwa_assets(site_dir: Path) -> None:
    site_dir.mkdir(parents=True, exist_ok=True)
    _make_icon(site_dir / "icon-192.png", 192)
    _make_icon(site_dir / "icon-512.png", 512)

    manifest = {
        "name": "Cycle 3 盤口共鳴雷達",
        "short_name": "Cycle 3 雷達",
        "description": "Alvin Cycle 3 H1 + M15 盤口＋市況共鳴雷達戰情室",
        "start_url": "./",
        "scope": "./",
        "display": "standalone",
        "background_color": "#0b1120",
        "theme_color": "#0b1120",
        "icons": [
            {"src": "icon-192.png", "sizes": "192x192", "type": "image/png", "purpose": "any maskable"},
            {"src": "icon-512.png", "sizes": "512x512", "type": "image/png", "purpose": "any maskable"},
        ],
    }
    (site_dir / "manifest.webmanifest").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    sw_js = (
        "self.addEventListener('install', () => self.skipWaiting());\n"
        "self.addEventListener('activate', e => e.waitUntil(self.clients.claim()));\n"
        "self.addEventListener('fetch', e => e.respondWith(fetch(e.request)));\n"
    )
    (site_dir / "sw.js").write_text(sw_js, encoding="utf-8")


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("_site")
    build_pwa_assets(target)
    print(f"[PWA] Built manifest, sw.js, and icons in {target}")
