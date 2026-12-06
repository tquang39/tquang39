#!/usr/bin/env python3
"""
Generate a seamless 3D point-cloud dot-matrix animated GIF of Santa's sleigh
hovering over scrolling mountains beneath a glowing moon and starry night sky.

Uses pure Python 3 stdlib + Pillow (no numpy required).
"""

import argparse
import math
import os
import random
from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter

# Canvas & animation settings
WIDTH = 900
HEIGHT = 280
SS = 2  # 2x supersampling for crisp circular dots
BG_COLOR = (13, 17, 23)  # GitHub dark mode #0D1117

CELL = 4  # Dot-matrix cell size at 1x (pixels)
N_FRAMES = 40
FRAME_DURATION_MS = 65  # ~15.4 fps -> 2.6s seamless loop
TAU = 2.0 * math.pi


def clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if v < lo else (hi if v > hi else v)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def lerp_rgb(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = clamp(t)
    return (
        int(c1[0] + (c2[0] - c1[0]) * t),
        int(c1[1] + (c2[1] - c1[1]) * t),
        int(c1[2] + (c2[2] - c1[2]) * t),
    )


def scale_rgb(c: tuple[int, int, int], f: float) -> tuple[int, int, int]:
    return (
        min(255, max(0, int(c[0] * f))),
        min(255, max(0, int(c[1] * f))),
        min(255, max(0, int(c[2] * f))),
    )


def norm3(x: float, y: float, z: float) -> tuple[float, float, float]:
    m = math.sqrt(x * x + y * y + z * z)
    if m < 1e-9:
        return (0.0, 1.0, 0.0)
    return (x / m, y / m, z / m)


def frange(start: float, stop: float, step: float) -> list[float]:
    vals = []
    v = start
    while v <= stop + 1e-9:
        vals.append(v)
        v += step
    return vals


# ---------------------------------------------------------------------------
# 3D Point Cloud Model: Santa + Gift Sack + Sleigh
# Model coordinates: +X forward (right), +Y up, +Z toward viewer
# Point tuple: (x, y, z, nx, ny, nz, rgb, emissive, rscale, cull_backface)
# ---------------------------------------------------------------------------

def sleigh_top_y(x: float) -> float:
    """Top curved silhouette of sleigh side panel for x in [-0.36, 0.36]."""
    if x < -0.10:
        u = (x - (-0.36)) / 0.26
        return 0.32 - 0.16 * (3 * u * u - 2 * u * u * u)
    elif x < 0.16:
        u = (x - (-0.10)) / 0.26
        return 0.16 - 0.015 * math.sin(math.pi * u) + 0.025 * u
    else:
        u = (x - 0.16) / 0.20
        return 0.185 + 0.08 * (u * u * (1.4 - 0.4 * u))


def sleigh_nose_x(y: float) -> float:
    """Front rounded prow x-limit as a function of y in [0.0, 0.27]."""
    u = clamp(y / 0.265)
    return 0.31 + 0.065 * math.sin(math.pi * (0.2 + 0.75 * u))


def build_santa_sleigh_model() -> list[tuple]:
    pts: list[tuple] = []

    RED = (255, 45, 36)
    RED_DARK = (178, 22, 24)
    INNER_RED = (108, 18, 26)
    GOLD = (255, 226, 68)
    GOLD_BRIGHT = (255, 240, 108)
    WHITE = (248, 250, 255)
    BEARD_SHADOW = (205, 218, 238)
    PEACH = (255, 198, 168)
    BELT = (38, 44, 62)
    SACK_TAN = (212, 140, 64)
    GIFT_GREEN = (68, 228, 122)
    GIFT_BLUE = (84, 192, 255)
    GIFT_GOLD = (255, 224, 88)

    def add_pt(x, y, z, nx, ny, nz, rgb, emissive=0.48, rscale=1.0, cull_back=False):
        nnx, nny, nnz = norm3(nx, ny, nz)
        pts.append((x, y, z, nnx, nny, nnz, rgb, emissive, rscale, cull_back))

    def add_ellipsoid_grid(cx, cy, cz, rx, ry, rz, rgb, step_m=0.015,
                           emissive=0.52, rscale=1.0, filter_fn=None, color_fn=None,
                           cull_back=True):
        """Sample ellipsoid surface with uniform arc-length dot spacing ~step_m."""
        r_avg = (rx + ry + rz) / 3.0
        n_lat = max(6, int(round(math.pi * r_avg / step_m)))
        for i in range(n_lat + 1):
            phi = math.pi * i / n_lat
            sp = math.sin(phi)
            cp = math.cos(phi)
            ring_r = max(rx, rz) * sp
            n_lon = max(1, int(round(TAU * ring_r / step_m)))
            for j in range(n_lon):
                theta = TAU * j / n_lon
                ct = math.cos(theta)
                st = math.sin(theta)
                lx, ly, lz = sp * ct, cp, sp * st
                px = cx + rx * lx
                py = cy + ry * ly
                pz = cz + rz * lz
                if filter_fn and not filter_fn(px, py, pz, lx, ly, lz):
                    continue
                col = color_fn(px, py, pz, lx, ly, lz) if color_fn else rgb
                add_pt(px, py, pz, lx / max(rx, 1e-4), ly / max(ry, 1e-4), lz / max(rz, 1e-4),
                       col, emissive=emissive, rscale=rscale, cull_back=cull_back)

    def add_tube_curve(curve_pts, radius, rgb, n_ring=8, emissive=0.62, rscale=0.92, cull_back=False):
        n = len(curve_pts)
        for idx, (px, py, pz) in enumerate(curve_pts):
            if idx < n - 1:
                tx = curve_pts[idx + 1][0] - px
                ty = curve_pts[idx + 1][1] - py
                tz = curve_pts[idx + 1][2] - pz
            else:
                tx = px - curve_pts[idx - 1][0]
                ty = py - curve_pts[idx - 1][1]
                tz = pz - curve_pts[idx - 1][2]
            tx, ty, tz = norm3(tx, ty, tz)
            up = (0.0, 0.0, 1.0) if abs(tz) < 0.9 else (0.0, 1.0, 0.0)
            bx = ty * up[2] - tz * up[1]
            by = tz * up[0] - tx * up[2]
            bz = tx * up[1] - ty * up[0]
            bx, by, bz = norm3(bx, by, bz)
            cx_b = ty * bz - tz * by
            cy_b = tz * bx - tx * bz
            cz_b = tx * by - ty * bx
            if radius <= 0.004:
                add_pt(px, py, pz, 0.0, 0.6, 0.8, rgb, emissive=emissive, rscale=rscale, cull_back=False)
            else:
                for k in range(n_ring):
                    ang = TAU * k / n_ring
                    ca, sa = math.cos(ang), math.sin(ang)
                    nx = bx * ca + cx_b * sa
                    ny = by * ca + cy_b * sa
                    nz = bz * ca + cz_b * sa
                    add_pt(px + radius * nx, py + radius * ny, pz + radius * nz,
                           nx, ny, nz, rgb, emissive=emissive, rscale=rscale, cull_back=cull_back)

    # 1. SLEIGH SIDE PANELS (outer z = +-0.19, inner z = +-0.172)
    dx_sleigh = 0.0155
    dy_sleigh = 0.0155
    for x in frange(-0.36, 0.37, dx_sleigh):
        top_y = sleigh_top_y(x)
        for y in frange(0.0, 0.33, dy_sleigh):
            if y > top_y or x > sleigh_nose_x(y):
                continue
            is_top_trim = (y > top_y - 0.025)
            is_bot_trim = (y < 0.022)
            is_front_trim = (x > sleigh_nose_x(y) - 0.022)
            is_back_trim = (x < -0.342 and y > 0.02)
            is_trim = is_top_trim or is_bot_trim or is_front_trim

            col_outer = GOLD if is_trim else (RED_DARK if is_back_trim else RED)
            em_outer = 0.74 if is_trim else 0.50

            for side in (1.0, -1.0):
                # Outer wall (face outward)
                add_pt(x, y, 0.19 * side, 0.0, 0.15, side, col_outer,
                       emissive=em_outer, rscale=0.98, cull_back=True)
                # Inner wall (face inward toward cockpit)
                col_inner = GOLD if is_top_trim else INNER_RED
                add_pt(x, y, 0.172 * side, 0.0, 0.25, -side, col_inner,
                       emissive=0.40, rscale=0.95, cull_back=True)

    # Floor, seat, back panel, front prow panel
    for z in frange(-0.156, 0.156, 0.017):
        for x in frange(-0.34, 0.32, 0.017):
            add_pt(x, 0.014, z, 0.0, 1.0, 0.0, INNER_RED, emissive=0.35, rscale=0.92)
        for x in frange(-0.18, 0.03, 0.016):
            add_pt(x, 0.115, z, 0.0, 1.0, 0.0, INNER_RED, emissive=0.38, rscale=0.92)
        # Back panel
        for y in frange(0.025, 0.315, 0.016):
            col = GOLD if y > 0.295 else RED_DARK
            add_pt(-0.355, y, z, -1.0, 0.2, 0.0, col, emissive=0.48, rscale=0.94)
        # Front prow panel
        for y in frange(0.025, 0.265, 0.016):
            fx = sleigh_nose_x(y)
            col = GOLD if y > 0.242 else RED
            add_pt(fx, y, z, 0.9, 0.3, 0.0, col, emissive=0.52, rscale=0.94)

    # 2. FRONT GOLD CURLING SCROLLS ON BOTH SIDES
    for side in (1.0, -1.0):
        for i in range(36):
            th = (1.85 * TAU) * i / 35.0
            rr = 0.056 * (1.0 - th / (2.25 * TAU))
            sx = 0.305 + rr * math.cos(th)
            sy = 0.245 + rr * math.sin(th)
            add_pt(sx, sy, 0.194 * side, 0.2, 0.2, side, GOLD_BRIGHT,
                   emissive=0.82, rscale=0.96, cull_back=False)

    # 3. GOLDEN RUNNERS & UNDERCARRIAGE SKIDS (two parallel 3D runners)
    for side in (1.0, -1.0):
        z_r = 0.175 * side
        runner_pts = []
        for x in frange(-0.40, 0.33, 0.016):
            runner_pts.append((x, -0.118, z_r))
        for i in range(1, 24):
            u = i / 23.0
            if u <= 0.62:
                k = u / 0.62
                ang = -math.pi * 0.5 + k * math.pi * 0.72
                rx = 0.33 + 0.17 * math.cos(ang)
                ry = 0.015 + 0.133 * math.sin(ang)
            else:
                k = (u - 0.62) / 0.38
                ang = math.pi * 0.22 + k * math.pi * 1.15
                rad = 0.052 * (1.0 - 0.45 * k)
                rx = 0.425 + rad * math.cos(ang)
                ry = 0.068 + rad * math.sin(ang)
            runner_pts.append((rx, ry, z_r))

        add_tube_curve(runner_pts, 0.007, GOLD_BRIGHT, n_ring=5, emissive=0.82, rscale=0.92, cull_back=False)

        strut_pairs = [
            ((-0.30, -0.115, z_r), (-0.26, 0.005, z_r)),
            ((-0.11, -0.115, z_r), (-0.07, 0.005, z_r)),
            ((0.08, -0.115, z_r), (0.12, 0.005, z_r)),
            ((0.26, -0.115, z_r), (0.28, 0.005, z_r)),
        ]
        for p0, p1 in strut_pairs:
            s_line = [
                (lerp(p0[0], p1[0], u), lerp(p0[1], p1[1], u), lerp(p0[2], p1[2], u))
                for u in [k / 8.0 for k in range(9)]
            ]
            add_tube_curve(s_line, 0.005, GOLD, n_ring=4, emissive=0.74, rscale=0.88, cull_back=False)

    for cx_bar in (-0.28, -0.09, 0.10, 0.27):
        bar = [(cx_bar, -0.115, lerp(-0.175, 0.175, k / 16.0)) for k in range(17)]
        add_tube_curve(bar, 0.003, GOLD, n_ring=3, emissive=0.65, rscale=0.82, cull_back=False)

    # 4. OVERFLOWING GIFT SACK & PRESENTS (behind Santa)
    add_ellipsoid_grid(
        cx=-0.255, cy=0.245, cz=0.0,
        rx=0.105, ry=0.115, rz=0.135,
        rgb=SACK_TAN, step_m=0.0155, emissive=0.52, rscale=0.96,
        filter_fn=lambda px, py, pz, lx, ly, lz: py > 0.11,
        cull_back=True,
    )

    def add_gift_box(bx, by, bz, sx, sy, sz, box_rgb, ribbon_rgb):
        step = 0.015
        for x in frange(bx - sx, bx + sx, step):
            for y in frange(by - sy, by + sy, step):
                for z in frange(bz - sz, bz + sz, step):
                    on_x = abs(abs(x - bx) - sx) < step * 0.68
                    on_y = abs(abs(y - by) - sy) < step * 0.68
                    on_z = abs(abs(z - bz) - sz) < step * 0.68
                    if not (on_x or on_y or on_z):
                        continue
                    is_rib = abs(x - bx) < 0.010 or abs(z - bz) < 0.010
                    col = ribbon_rgb if is_rib else box_rgb
                    nx = (1.0 if x > bx else -1.0) if on_x else 0.0
                    ny = (1.0 if y > by else -1.0) if on_y else 0.0
                    nz = (1.0 if z > bz else -1.0) if on_z else 0.0
                    add_pt(x, y, z, nx, ny, nz, col, emissive=0.66, rscale=0.92, cull_back=True)

    add_gift_box(-0.27, 0.365, 0.055, 0.042, 0.042, 0.042, GIFT_GREEN, GOLD_BRIGHT)
    add_gift_box(-0.22, 0.385, -0.035, 0.040, 0.045, 0.040, GIFT_BLUE, WHITE)
    add_gift_box(-0.29, 0.345, -0.055, 0.036, 0.036, 0.036, GIFT_GOLD, RED)

    # 5. SANTA CLAUS (centered around x = -0.06, seated facing +X)
    def torso_color(px, py, pz, lx, ly, lz):
        if 0.192 <= py <= 0.232:
            if px > 0.015 and abs(pz) < 0.032:
                return GOLD_BRIGHT
            return BELT
        if py > 0.335:
            return WHITE
        if abs(pz) < 0.018 and px > 0.025:
            return WHITE
        return RED

    add_ellipsoid_grid(
        cx=-0.065, cy=0.245, cz=0.0,
        rx=0.115, ry=0.128, rz=0.115,
        rgb=RED, step_m=0.0145, emissive=0.58, rscale=0.98,
        filter_fn=lambda px, py, pz, lx, ly, lz: py > 0.125,
        color_fn=torso_color,
        cull_back=True,
    )

    # Arms & mittens reaching forward
    for side in (1.0, -1.0):
        arm_curve = [
            (
                lerp(-0.04, 0.14, u),
                0.30 - 0.055 * u + 0.016 * math.sin(math.pi * u),
                lerp(0.105 * side, 0.082 * side, u) + 0.014 * side * math.sin(math.pi * u),
            )
            for u in [k / 12.0 for k in range(13)]
        ]
        add_tube_curve(arm_curve, 0.026, RED, n_ring=11, emissive=0.58, rscale=0.94, cull_back=True)
        add_ellipsoid_grid(
            cx=0.152, cy=0.262, cz=0.078 * side,
            rx=0.022, ry=0.020, rz=0.020,
            rgb=WHITE, step_m=0.013, emissive=0.70, rscale=0.90,
            cull_back=True,
        )
        rein = [
            (lerp(0.162, 0.312, u), 0.262 - 0.040 * math.sin(math.pi * u) - 0.014 * u, lerp(0.078 * side, 0.165 * side, u))
            for u in [k / 10.0 for k in range(11)]
        ]
        add_tube_curve(rein, 0.002, GOLD_BRIGHT, n_ring=1, emissive=0.78, rscale=0.70, cull_back=False)

    # Head (warm face on front +X, white beard/hair on sides/back)
    def head_color(px, py, pz, lx, ly, lz):
        if lx > 0.10 and -0.35 < ly < 0.58:
            return PEACH
        return WHITE

    add_ellipsoid_grid(
        cx=-0.055, cy=0.425, cz=0.0,
        rx=0.088, ry=0.088, rz=0.088,
        rgb=PEACH, step_m=0.014, emissive=0.64, rscale=0.96,
        color_fn=head_color,
        cull_back=True,
    )
    add_ellipsoid_grid(
        cx=0.040, cy=0.422, cz=0.0,
        rx=0.018, ry=0.016, rz=0.016,
        rgb=(255, 148, 138), step_m=0.012, emissive=0.62, rscale=0.84,
        cull_back=True,
    )

    # Sculpted fluffy white beard
    beard_puffs = [
        (0.020, 0.382, 0.000, 0.054, 0.048, 0.066),
        (0.030, 0.338, 0.000, 0.056, 0.052, 0.064),
        (0.022, 0.295, 0.000, 0.046, 0.044, 0.050),
        (0.000, 0.365, 0.056, 0.038, 0.040, 0.034),
        (0.000, 0.365, -0.056, 0.038, 0.040, 0.034),
    ]
    for cx_b, cy_b, cz_b, rx_b, ry_b, rz_b in beard_puffs:
        add_ellipsoid_grid(
            cx=cx_b, cy=cy_b, cz=cz_b,
            rx=rx_b, ry=ry_b, rz=rz_b,
            rgb=WHITE, step_m=0.0145, emissive=0.68, rscale=0.94,
            color_fn=lambda px, py, pz, lx, ly, lz: BEARD_SHADOW if ly < -0.52 else WHITE,
            cull_back=True,
        )

    # Santa Hat: white fur brim torus + tapered red cone + white pom-pom
    for j in range(36):
        ang = TAU * j / 36.0
        ca, sa = math.cos(ang), math.sin(ang)
        for k in range(11):
            ring_a = TAU * k / 11.0
            rr = 0.095 + 0.023 * math.cos(ring_a)
            bx = -0.058 + rr * ca
            by = 0.478 + 0.023 * math.sin(ring_a)
            bz = rr * sa
            add_pt(bx, by, bz, ca, math.sin(ring_a), sa, WHITE,
                   emissive=0.76, rscale=0.94, cull_back=True)

    hat_spine = [
        (-0.062, 0.502, 0.0, 0.088),
        (-0.075, 0.538, 0.0, 0.072),
        (-0.105, 0.575, 0.0, 0.055),
        (-0.145, 0.602, 0.0, 0.038),
        (-0.188, 0.596, 0.0, 0.024),
        (-0.215, 0.568, 0.0, 0.015),
    ]
    for s_idx in range(len(hat_spine) - 1):
        x0, y0, z0, r0 = hat_spine[s_idx]
        x1, y1, z1, r1 = hat_spine[s_idx + 1]
        for sub in range(4):
            u = sub / 4.0
            hx = lerp(x0, x1, u)
            hy = lerp(y0, y1, u)
            hz = lerp(z0, z1, u)
            hr = lerp(r0, r1, u)
            n_ring = max(10, int(round(32 * hr / 0.088)))
            for k in range(n_ring):
                ang = TAU * k / n_ring
                ca, sa = math.cos(ang), math.sin(ang)
                add_pt(hx + hr * ca, hy + 0.25 * hr * ca, hz + hr * sa,
                       ca, 0.45, sa, RED, emissive=0.56, rscale=0.94, cull_back=True)

    add_ellipsoid_grid(
        cx=-0.222, cy=0.555, cz=0.0,
        rx=0.026, ry=0.026, rz=0.026,
        rgb=WHITE, step_m=0.014, emissive=0.76, rscale=0.94,
        cull_back=True,
    )

    return pts


# ---------------------------------------------------------------------------
# Background Lattice Elements (Moon, Cross Stars, Stars, Snow, Mountains)
# ---------------------------------------------------------------------------

def build_static_sky(rng: random.Random):
    """Create sky stars (mostly steady + some twinkling), snow, and runner sparkles."""
    steady_stars = []
    twinkle_stars = []
    for i in range(42):
        col = rng.randint(2, WIDTH // CELL - 3)
        row = rng.randint(2, 46)
        if math.hypot(col - 166, row - 13) < 12:
            continue
        if math.hypot(col - 198, row - 30) < 10:
            continue
        if math.hypot(col - 34, row - 17) < 7:
            continue
        tint = rng.choice([(245, 248, 255), (200, 222, 255), (255, 240, 205)])
        rad = rng.uniform(0.75, 1.15)
        sx = col * CELL + CELL * 0.5
        sy = row * CELL + CELL * 0.5
        if i % 3 == 0:
            phase = rng.random() * TAU
            base_b = rng.uniform(0.40, 0.82)
            twinkle_stars.append((sx, sy, phase, base_b, tint, rad))
        else:
            base_b = rng.uniform(0.28, 0.72)
            steady_stars.append((sx, sy, scale_rgb(tint, base_b), rad))

    snow = []
    for _ in range(30):
        x0 = rng.uniform(0, WIDTH)
        y0 = rng.uniform(0, HEIGHT)
        vx_wraps = rng.choice([1, 1, 2])
        vy_wraps = rng.choice([0, 1])
        rad = rng.uniform(0.75, 1.20)
        bright = rng.uniform(0.35, 0.80)
        snow.append((x0, y0, vx_wraps, vy_wraps, rad, bright))

    sparkles = []
    for i in range(26):
        phase_off = i / 26.0
        y_off = rng.uniform(-14.0, 14.0)
        wave_amp = rng.uniform(3.0, 8.0)
        wave_freq = rng.uniform(1.0, 2.0)
        col_choice = (255, 230, 88) if i % 3 != 0 else (255, 250, 215)
        sparkles.append((phase_off, y_off, wave_amp, wave_freq, col_choice))

    return steady_stars, twinkle_stars, snow, sparkles


def mountain_height_bg(x_px: float) -> float:
    """Periodic mountain profile (period = 300px) returning ridge Y in pixels."""
    p = 300.0
    u = TAU * (x_px % p) / p
    h = (
        13.0 * math.sin(u + 0.4)
        + 8.5 * abs(math.sin(2.0 * u - 0.7))
        + 4.5 * math.sin(3.0 * u + 1.1)
    )
    return 234.0 - h


def mountain_height_fg(x_px: float) -> float:
    """Periodic foreground jagged mountain profile (period = 450px) returning ridge Y in pixels."""
    p = 450.0
    u = TAU * (x_px % p) / p
    h = (
        12.5 * abs(math.sin(u + 0.3))
        + 9.5 * abs(math.sin(2.0 * u + 1.25))
        + 5.5 * math.sin(3.0 * u - 0.5)
        + 3.5 * math.sin(5.0 * u + 0.9)
    )
    return 256.0 - h


def draw_dot(draw: ImageDraw.ImageDraw, x1x: float, y1x: float, r1x: float, rgb: tuple[int, int, int]):
    if rgb[0] < 8 and rgb[1] < 8 and rgb[2] < 8:
        return
    cx = x1x * SS
    cy = y1x * SS
    r = r1x * SS
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=rgb)


def render_frame(
    t: float,
    model_pts: list[tuple],
    steady_stars: list[tuple],
    twinkle_stars: list[tuple],
    snow: list[tuple],
    sparkles: list[tuple],
) -> Image.Image:
    canvas_ss = Image.new("RGB", (WIDTH * SS, HEIGHT * SS), (0, 0, 0))
    draw = ImageDraw.Draw(canvas_ss)

    cols = WIDTH // CELL
    rows = HEIGHT // CELL

    # --- A. Sky Stars ---
    for sx, sy, col, rad in steady_stars:
        draw_dot(draw, sx, sy, rad, col)

    for sx, sy, phase, base_b, tint, rad in twinkle_stars:
        tw = 0.50 + 0.50 * math.sin(TAU * t + phase)
        draw_dot(draw, sx, sy, rad, scale_rgb(tint, base_b * tw))

    # --- B. Drifting Snowflakes (seamless wrap) ---
    for x0, y0, vx_w, vy_w, rad, bright in snow:
        sx = (x0 - vx_w * 180.0 * t) % WIDTH
        sy = (y0 + vy_w * 70.0 * t) % (HEIGHT - 16)
        fade = clamp((240.0 - sy) / 60.0, 0.25, 1.0)
        draw_dot(draw, sx, sy, rad, scale_rgb((210, 228, 255), bright * fade))

    # --- C. Dot-Matrix Full Moon (crisp dots + visible lunar craters) ---
    moon_cx, moon_cy = 166, 13
    moon_r = 6.9
    breath = 0.95 + 0.05 * math.sin(TAU * t)
    for r in range(moon_cy - 8, moon_cy + 9):
        for c in range(moon_cx - 8, moon_cx + 9):
            dx = c - moon_cx
            dy = r - moon_cy
            d = math.hypot(dx, dy)
            if d <= moon_r:
                edge = clamp((moon_r - d) / 1.4, 0.35, 1.0)
                crater1 = math.hypot(dx + 1.8, dy + 1.2)
                crater2 = math.hypot(dx - 2.3, dy - 1.9)
                crater3 = math.hypot(dx - 0.5, dy + 2.8)
                shade = 1.0
                if crater1 < 2.4:
                    shade -= 0.36 * (1.0 - crater1 / 2.4)
                if crater2 < 2.0:
                    shade -= 0.34 * (1.0 - crater2 / 2.0)
                if crater3 < 1.7:
                    shade -= 0.28 * (1.0 - crater3 / 1.7)
                base_col = lerp_rgb((156, 166, 152), (248, 242, 206), clamp(shade))
                dot_r = 1.32 if d < moon_r - 0.8 else 1.15
                draw_dot(draw, c * CELL + CELL * 0.5, r * CELL + CELL * 0.5,
                         dot_r, scale_rgb(base_col, edge * breath))

    # --- D. Pulsing 4-Point Cross Stars ---
    def draw_cross_star(sc: int, sr: int, max_ray: int, phase_off: float, base_col=(250, 250, 242)):
        pulse = 0.5 + 0.5 * math.sin(TAU * t + phase_off)
        ray_len = int(round(max_ray * (0.65 + 0.35 * pulse)))
        for dr in range(-2, 3):
            for dc in range(-2, 3):
                dist_m = abs(dc) + abs(dr)
                if dist_m <= 2:
                    b = 0.96 if dist_m <= 1 else (0.50 + 0.35 * pulse)
                    rad = 1.38 if dist_m == 0 else (1.24 if dist_m == 1 else 0.96)
                    draw_dot(draw, (sc + dc) * CELL + CELL * 0.5, (sr + dr) * CELL + CELL * 0.5,
                             rad, scale_rgb(base_col, b))
        for k in range(2, ray_len + 1):
            falloff = clamp(1.0 - (k - 1.5) / (max_ray + 0.5), 0.15, 0.92) * (0.62 + 0.38 * pulse)
            rad = lerp(1.18, 0.64, k / (max_ray + 1.0))
            col = scale_rgb((205, 226, 255), falloff)
            for ox, oy in ((k, 0), (-k, 0), (0, k), (0, -k)):
                draw_dot(draw, (sc + ox) * CELL + CELL * 0.5, (sr + oy) * CELL + CELL * 0.5, rad, col)

    draw_cross_star(198, 30, max_ray=8, phase_off=0.0)
    draw_cross_star(34, 17, max_ray=5, phase_off=math.pi, base_col=(215, 236, 255))

    # --- E. Dual-Layer Scrolling Dot-Matrix Mountains ---
    scroll_bg = t * 300.0
    scroll_fg = t * 450.0

    for c in range(cols):
        x_px = c * CELL + CELL * 0.5
        ridge_bg = mountain_height_bg(x_px + scroll_bg)
        ridge_fg = mountain_height_fg(x_px + scroll_fg)

        for r in range(49, rows):
            y_px = r * CELL + CELL * 0.5
            if y_px >= ridge_fg - 1.5:
                depth_from_crest = y_px - ridge_fg
                crest_aa = clamp((depth_from_crest + 2.0) / 3.5, 0.0, 1.0)
                if depth_from_crest < 4.5:
                    col = lerp_rgb((150, 180, 218), (78, 102, 138), clamp(depth_from_crest / 4.5))
                    dot_r = 1.24
                else:
                    fade_dn = clamp((depth_from_crest - 4.5) / 42.0, 0.0, 1.0)
                    col = lerp_rgb((78, 102, 138), (24, 34, 52), fade_dn)
                    dot_r = lerp(1.20, 1.02, fade_dn)
                draw_dot(draw, x_px, y_px, dot_r, scale_rgb(col, crest_aa))
            elif y_px >= ridge_bg - 1.5:
                depth_from_crest = y_px - ridge_bg
                crest_aa = clamp((depth_from_crest + 2.0) / 3.5, 0.0, 1.0)
                fade_dn = clamp(depth_from_crest / 34.0, 0.0, 1.0)
                col = lerp_rgb((74, 96, 130), (28, 38, 56), fade_dn)
                draw_dot(draw, x_px, y_px, 1.06, scale_rgb(col, crest_aa * 0.85))

    # --- F. Golden Sparkle Trail Behind Sleigh Runners ---
    bob_y = -6.0 * math.sin(TAU * t)
    sleigh_cx = 408.0
    sleigh_cy = 136.0 + bob_y

    for phase_off, y_off, wave_amp, wave_freq, sp_col in sparkles:
        u = (t + phase_off) % 1.0
        sx = (sleigh_cx - 74.0) - u * 235.0
        sy = (sleigh_cy + 36.0) + y_off + wave_amp * math.sin(TAU * wave_freq * u) + 10.0 * u * u
        life = math.sin(math.pi * u) ** 0.75
        rad = lerp(1.35, 0.60, u)
        draw_dot(draw, sx, sy, rad, scale_rgb(sp_col, life * 0.90))

    # --- G. 3D Projected Point Cloud: Santa & Sleigh ---
    yaw = math.radians(-23.0 + 3.8 * math.sin(TAU * t))
    pitch = math.radians(10.0 - 2.8 * math.cos(TAU * t))
    roll = math.radians(4.5 + 1.8 * math.sin(TAU * t))

    cy_w, sy_w = math.cos(yaw), math.sin(yaw)
    cp_x, sp_x = math.cos(pitch), math.sin(pitch)
    cr_z, sr_z = math.cos(roll), math.sin(roll)

    lx_d, ly_d, lz_d = norm3(0.55, 0.68, 0.48)
    scale = 246.0
    cam_dist = 4.2

    projected = []
    for x, y, z, nx, ny, nz, rgb, emissive, rscale, cull_back in model_pts:
        px = x + 0.02
        py = y - 0.16
        pz = z

        # Rotate normal first so we can backface-cull closed surfaces cheaply
        nx1 = nx * cy_w + nz * sy_w
        ny1 = ny
        nz1 = -nx * sy_w + nz * cy_w

        nx2 = nx1
        ny2 = ny1 * cp_x - nz1 * sp_x
        nz2 = ny1 * sp_x + nz1 * cp_x

        nx3 = nx2 * cr_z - ny2 * sr_z
        ny3 = nx2 * sr_z + ny2 * cr_z
        nz3 = nz2

        if cull_back and nz3 < -0.06:
            continue

        x1 = px * cy_w + pz * sy_w
        y1 = py
        z1 = -px * sy_w + pz * cy_w

        x2 = x1
        y2 = y1 * cp_x - z1 * sp_x
        z2 = y1 * sp_x + z1 * cp_x

        x3 = x2 * cr_z - y2 * sr_z
        y3 = x2 * sr_z + y2 * cr_z
        z3 = z2

        depth = cam_dist - z3
        persp = cam_dist / depth
        sx = sleigh_cx + x3 * scale * persp
        sy = sleigh_cy - y3 * scale * persp

        ndotl = max(0.0, nx3 * lx_d + ny3 * ly_d + nz3 * lz_d)
        depth_shade = clamp(0.86 + 0.18 * z3, 0.74, 1.05)
        lit = clamp((emissive + (1.0 - emissive) * (0.30 + 0.82 * ndotl)) * depth_shade, 0.25, 1.08)

        shaded_rgb = scale_rgb(rgb, lit)
        dot_r = 1.24 * rscale * (0.94 + 0.08 * persp)
        projected.append((z3, sx, sy, dot_r, shaded_rgb))

    # Front-to-back spatial occlusion to eliminate back points poking through front surfaces
    projected.sort(key=lambda item: item[0], reverse=True)
    bucket_size = 2.4
    occ: dict[tuple[int, int], list[tuple[float, float, float]]] = {}
    accepted = []

    for z3, sx, sy, dot_r, shaded_rgb in projected:
        bx = int(sx // bucket_size)
        by = int(sy // bucket_size)
        occluded = False
        for ox in range(bx - 1, bx + 2):
            for oy in range(by - 1, by + 2):
                cell_pts = occ.get((ox, oy))
                if not cell_pts:
                    continue
                for pz3, psx, psy in cell_pts:
                    if pz3 - z3 > 0.022:
                        dx = sx - psx
                        dy = sy - psy
                        if dx * dx + dy * dy < 5.4:
                            occluded = True
                            break
                if occluded:
                    break
            if occluded:
                break

        if not occluded:
            occ.setdefault((bx, by), []).append((z3, sx, sy))
            accepted.append((z3, sx, sy, dot_r, shaded_rgb))

    accepted.sort(key=lambda item: item[0])
    for _, sx, sy, dot_r, shaded_rgb in accepted:
        draw_dot(draw, sx, sy, dot_r, shaded_rgb)

    # 2. Downsample 2x -> 1x with LANCZOS for crisp circular dots
    dots_img = canvas_ss.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)

    # 3. Clean multi-pass bloom + threshold faint noise to pure #0D1117 for crisp GIF compression
    glow_tight = ImageEnhance.Brightness(dots_img.filter(ImageFilter.GaussianBlur(1.7))).enhance(0.46)
    glow_wide = ImageEnhance.Brightness(dots_img.filter(ImageFilter.GaussianBlur(4.6))).enhance(0.28)

    glow_total = ImageChops.add(dots_img, glow_tight)
    glow_total = ImageChops.add(glow_total, glow_wide)
    glow_total = glow_total.point(lambda p: 0 if p < 9 else p)

    bg_img = Image.new("RGB", (WIDTH, HEIGHT), BG_COLOR)
    return ImageChops.add(bg_img, glow_total)


def quantize_frames_global(rgb_frames: list[Image.Image], n_colors: int = 84) -> list[Image.Image]:
    """Build one shared global palette across representative frames to eliminate GIF flicker."""
    step = max(1, len(rgb_frames) // 6)
    sample_indices = list(range(0, len(rgb_frames), step))[:6]
    montage = Image.new("RGB", (WIDTH, HEIGHT * len(sample_indices)))
    for i, idx in enumerate(sample_indices):
        montage.paste(rgb_frames[idx], (0, i * HEIGHT))
    palette_img = montage.quantize(colors=n_colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    return [frame.quantize(palette=palette_img, dither=Image.Dither.NONE) for frame in rgb_frames]


def main():
    parser = argparse.ArgumentParser(description="Generate 3D dot-matrix Santa sleigh GIF.")
    parser.add_argument("--output", default="assets/santa-sleigh.gif", help="Output GIF path")
    parser.add_argument("--debug-frames", default="", help="Optional directory to save debug PNG keyframes")
    args = parser.parse_args()

    model_pts = build_santa_sleigh_model()
    print(f"Built 3D Santa+Sleigh point cloud: {len(model_pts)} points")

    rng = random.Random(20261225)
    steady_stars, twinkle_stars, snow, sparkles = build_static_sky(rng)

    rgb_frames = []
    for f in range(N_FRAMES):
        t = f / N_FRAMES
        rgb_frames.append(render_frame(t, model_pts, steady_stars, twinkle_stars, snow, sparkles))

    if args.debug_frames:
        os.makedirs(args.debug_frames, exist_ok=True)
        for idx in (0, 10, 20, 30):
            out_png = os.path.join(args.debug_frames, f"frame_{idx:02d}.png")
            rgb_frames[idx].save(out_png)
        crop = rgb_frames[0].crop((260, 15, 555, 225)).resize((590, 420), Image.Resampling.NEAREST)
        crop.save(os.path.join(args.debug_frames, "closeup_santa.png"))
        print(f"Saved debug frames to {args.debug_frames}")

    q_frames = quantize_frames_global(rgb_frames, n_colors=84)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    q_frames[0].save(
        args.output,
        save_all=True,
        append_images=q_frames[1:],
        optimize=True,
        duration=FRAME_DURATION_MS,
        loop=0,
    )
    size_kb = os.path.getsize(args.output) / 1024.0
    print(f"Saved {args.output}: {WIDTH}x{HEIGHT}, {len(q_frames)} frames, {size_kb:.1f} KB")


if __name__ == "__main__":
    main()
