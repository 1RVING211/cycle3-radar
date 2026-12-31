#!/usr/bin/env python3
"""Generate cache-busted PWA manifest, service worker, and aimenzone-styled maskable icons."""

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
    fig = plt.figure(figsize=(px / dpi, px / dpi), dpi=dpi, facecolor="#140f0d")
    ax = fig.add_axes([0, 0, 1, 1], facecolor="#140f0d")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # Subtle warm ambient glow behind emblem
    ax.add_patch(patches.Circle((50, 50), 34, facecolor="#f59332", alpha=0.08, edgecolor="none"))

    # Tilted geometric square frame inside Android/iOS maskable safe zone (inner 74%)
    sq = patches.Rectangle((24, 24), 52, 52, fill=False, edgecolor="#ffffff", linewidth=max(1.8, px * 0.013), alpha=0.28)
    t_rot = matplotlib.transforms.Affine2D().rotate_deg_around(50, 50, -11) + ax.transData
    sq.set_transform(t_rot)
    ax.add_patch(sq)

    # Organic white brush-stroke ring inside safe zone
    theta = np.linspace(0.28, 2 * np.pi - 0.16, 260)
    r_outer = 33.5 + 0.75 * np.sin(5 * theta)
    ax.plot(50 + r_outer * np.cos(theta), 50 + r_outer * np.sin(theta), color="#ffffff", linewidth=max(3.2, px * 0.028), solid_capstyle="round", alpha=0.94)
    r_inner = 30.2 + 0.55 * np.cos(7 * theta)
    ax.plot(50 + r_inner * np.cos(theta + 0.5), 50 + r_inner * np.sin(theta + 0.5), color="#ffffff", linewidth=max(1.1, px * 0.010), alpha=0.42)

    # Crisp geometric twin-chevron mark (white) + signature orange central diamond
    lw = max(2.8, px * 0.024)
    ax.plot([31.5, 42.5], [63, 37], color="#ffffff", linewidth=lw, solid_capstyle="round")
    ax.plot([42.5, 31.5], [63, 37], color="#ffffff", linewidth=lw, solid_capstyle="round")
    ax.plot([57.5, 68.5], [63, 37], color="#ffffff", linewidth=lw, solid_capstyle="round")
    ax.plot([68.5, 57.5], [63, 37], color="#ffffff", linewidth=lw, solid_capstyle="round")
    ax.plot([38, 50, 62], [63, 40, 63], color="#ffffff", linewidth=lw * 0.82, solid_capstyle="round", solid_joinstyle="round", alpha=0.94)

    diamond = patches.Polygon([[50, 62.5], [58.5, 50], [50, 37.5], [41.5, 50]], closed=True, facecolor="#f59332", edgecolor="none", zorder=6)
    ax.add_patch(diamond)

    fig.savefig(out_png, dpi=dpi, facecolor="#140f0d")
    plt.close(fig)


def build_pwa_assets(site_dir: Path) -> None:
    site_dir.mkdir(parents=True, exist_ok=True)
    # Write both versioned (cache-busting) and standard filenames
    for name, sz in (
        ("icon-aimen-192.png", 192),
        ("icon-aimen-512.png", 512),
        ("icon-192.png", 192),
        ("icon-512.png", 512),
    ):
        _make_icon(site_dir / name, sz)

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
            {"src": "icon-aimen-192.png", "sizes": "192x192", "type": "image/png", "purpose": "any maskable"},
            {"src": "icon-aimen-512.png", "sizes": "512x512", "type": "image/png", "purpose": "any maskable"},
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
    print(f"[PWA] Built aimenzone-styled maskable icons, manifest, and sw.js in {target}")
