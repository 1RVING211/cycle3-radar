#!/usr/bin/env python3
"""Generate PWA manifest, pass-through service worker, and aimenzone-styled dark+orange icons."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np


def _make_icon(out_png: Path, px: int) -> None:
    dpi = 100
    fig = plt.figure(figsize=(px / dpi, px / dpi), dpi=dpi, facecolor="#14100e")
    ax = fig.add_axes([0, 0, 1, 1], facecolor="#14100e")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # Subtle tilted geometric square frame (aimenzone motif)
    sq = patches.Rectangle((19, 19), 62, 62, fill=False, edgecolor="#ffffff", linewidth=max(2.0, px * 0.015), alpha=0.25)
    t_rot = matplotlib.transforms.Affine2D().rotate_deg_around(50, 50, -11) + ax.transData
    sq.set_transform(t_rot)
    ax.add_patch(sq)

    # White brush-stroke ring
    theta = np.linspace(0.25, 2 * np.pi - 0.15, 260)
    r_outer = 39 + 0.8 * np.sin(5 * theta)
    ax.plot(50 + r_outer * np.cos(theta), 50 + r_outer * np.sin(theta), color="#ffffff", linewidth=max(3.5, px * 0.032), solid_capstyle="round", alpha=0.92)
    r_inner = 35.5 + 0.6 * np.cos(7 * theta)
    ax.plot(50 + r_inner * np.cos(theta + 0.5), 50 + r_inner * np.sin(theta + 0.5), color="#ffffff", linewidth=max(1.2, px * 0.011), alpha=0.40)

    # Geometric twin chevrons (white) + signature orange central diamond
    lw = max(3.0, px * 0.028)
    ax.plot([28, 41], [66, 34], color="#ffffff", linewidth=lw, solid_capstyle="round")
    ax.plot([41, 28], [66, 34], color="#ffffff", linewidth=lw, solid_capstyle="round")
    ax.plot([59, 72], [66, 34], color="#ffffff", linewidth=lw, solid_capstyle="round")
    ax.plot([72, 59], [66, 34], color="#ffffff", linewidth=lw, solid_capstyle="round")
    ax.plot([36, 50, 64], [66, 38, 66], color="#ffffff", linewidth=lw * 0.82, solid_capstyle="round", solid_joinstyle="round", alpha=0.92)

    diamond = patches.Polygon([[50, 65], [60, 50], [50, 35], [40, 50]], closed=True, facecolor="#f59332", edgecolor="none", zorder=6)
    ax.add_patch(diamond)

    fig.savefig(out_png, dpi=dpi, facecolor="#14100e")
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
        "background_color": "#1a1311",
        "theme_color": "#0a0a0a",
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
    print(f"[PWA] Built aimenzone-styled manifest, sw.js, and icons in {target}")
