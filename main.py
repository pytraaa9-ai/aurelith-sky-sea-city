#!/usr/bin/env python3
"""Aurelith, the City That Sails the Sky-Sea.

A program-painted picture of a place that could not exist: a terraced
floating island crowned with a domed lantern-city, drifting above a sea
of clouds under a giant ringed planet. Waterfalls pour off the island's
rim and dissolve into mist; a lantern bridge arcs to a smaller isle;
foreground cliffs and blossom branches frame the view.

Everything is procedural and deterministic (fixed seed, no network, no
assets, Python standard library only). The base scene is evaluated per
pixel from signed-distance shapes and precomputed value-noise fields;
windows, lanterns, trees, birds and stars are splatted on top with
additive glow. Writes one 1024x1024 PNG to /output/entry.png
(override with ENTRY_OUT for local runs).
"""

import math
import os
import struct
import zlib
from array import array

W = H = 1024
SEED = 20261216


# ---------------------------------------------------------------- noise
def _hash(ix, iy):
    """Deterministic integer hash -> [0, 1)."""
    n = (ix * 374761393 + iy * 668265263 + SEED * 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFFFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFFFF) / 16777216.0


def _vnoise(x, y):
    ix, iy = math.floor(x), math.floor(y)
    fx, fy = x - ix, y - iy
    sx = fx * fx * (3.0 - 2.0 * fx)
    sy = fy * fy * (3.0 - 2.0 * fy)
    a = _hash(ix, iy)
    b = _hash(ix + 1, iy)
    c = _hash(ix, iy + 1)
    d = _hash(ix + 1, iy + 1)
    return a + (b - a) * sx + (c - a) * sy + (a - b - c + d) * sx * sy


def _fbm(x, y, octaves=4):
    total, amp, norm = 0.0, 0.5, 0.0
    for _ in range(octaves):
        total += amp * _vnoise(x, y)
        norm += amp
        x = x * 2.03 + 11.7
        y = y * 2.03 + 7.3
        amp *= 0.5
    return total / norm


class Field:
    """A precomputed fbm field sampled bilinearly (fast per-pixel)."""

    def __init__(self, size, scale, ox, oy, octaves=4):
        self.size = size
        self.data = array("f", bytes(4 * size * size))
        for j in range(size):
            row = j * size
            for i in range(size):
                self.data[row + i] = _fbm(ox + i / size * scale,
                                          oy + j / size * scale, octaves)

    def sample(self, u, v):
        s = self.size - 1
        x = min(max(u, 0.0), 1.0) * s
        y = min(max(v, 0.0), 1.0) * s
        ix, iy = int(x), int(y)
        fx, fy = x - ix, y - iy
        ix1 = ix + 1 if ix < s else ix
        iy1 = iy + 1 if iy < s else iy
        d, n = self.data, self.size
        a = d[iy * n + ix]
        b = d[iy * n + ix1]
        c = d[iy1 * n + ix]
        e = d[iy1 * n + ix1]
        return a + (b - a) * fx + (c - a) * fy + (a - b - c + e) * fx * fy


# ---------------------------------------------------------------- helpers
def clamp(x, lo=0.0, hi=1.0):
    return lo if x < lo else hi if x > hi else x


def smooth(a, b, x):
    t = clamp((x - a) / (b - a))
    return t * t * (3.0 - 2.0 * t)


def mix3(c1, c2, t):
    return (c1[0] + (c2[0] - c1[0]) * t,
            c1[1] + (c2[1] - c1[1]) * t,
            c1[2] + (c2[2] - c1[2]) * t)


class Rng:
    """Small deterministic PRNG (splitmix64) for splat placement."""

    def __init__(self, seed):
        self.state = seed & 0xFFFFFFFFFFFFFFFF

    def next(self):
        self.state = (self.state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return ((z ^ (z >> 31)) & 0xFFFFFF) / 16777216.0

    def range(self, lo, hi):
        return lo + (hi - lo) * self.next()


# Palette: indigo night -> teal -> peach horizon; gold lantern light.
SKY_TOP = (0.030, 0.038, 0.13)
SKY_MID = (0.075, 0.13, 0.32)
SKY_LOW = (0.16, 0.34, 0.42)
HORIZON = (0.98, 0.62, 0.38)
PLANET_LIT = (1.0, 0.82, 0.55)
PLANET_SHADE = (0.42, 0.26, 0.44)
RING_COL = (0.96, 0.80, 0.58)
ISLE_FAR = (0.24, 0.22, 0.42)
ISLE_MID = (0.16, 0.17, 0.34)
ROCK_LIT = (0.38, 0.30, 0.40)
ROCK_SHADE = (0.10, 0.10, 0.22)
GRASS = (0.16, 0.42, 0.34)
CLOUD_LIT = (0.99, 0.78, 0.60)
CLOUD_SHADE = (0.30, 0.36, 0.55)
CLIFF = (0.03, 0.05, 0.10)
GOLD = (1.0, 0.72, 0.32)


def island_sdf(x, y, cx, top_y, rx, depth, wobble):
    """Floating-island shape: flat-ish plateau, tapering rocky underside.

    Returns a signed distance-ish value (negative inside)."""
    dx = (x - cx) / rx
    if y <= top_y:
        # plateau cap: shallow dome
        return math.hypot(dx, (y - top_y) / (rx * 0.16)) - 1.0
    t = (y - top_y) / depth            # 0 at rim, 1 at tip
    if t > 1.15:
        return t
    half = rx * max(0.0, 1.0 - t) ** 0.72 * (1.0 + wobble * math.sin(t * 9.0 + cx))
    return (abs(x - cx) - half) / rx + max(0.0, t - 1.0)


# Distant / mid islands: (cx, top_y, rx, depth, colour, haze)
FAR_ISLES = [
    (138, 470, 86, 118, ISLE_FAR, 0.62),
    (892, 500, 72, 102, ISLE_FAR, 0.66),
    (252, 330, 48, 68, ISLE_FAR, 0.74),
    (104, 636, 46, 72, ISLE_MID, 0.52),
    (944, 664, 44, 68, ISLE_MID, 0.55),
]
MAIN = (428, 596, 302, 292)     # cx, top_y, rx, depth
SMALL = (798, 648, 128, 168)
PLANET = (612, 298, 192)        # cx, cy, r


def base_pixel(x, y, nebula, clouds, rock):
    u, v = x / W, y / H

    # --- sky gradient with a warm horizon glow behind the planet
    if v < 0.42:
        col = mix3(SKY_TOP, SKY_MID, smooth(0.0, 0.42, v))
    elif v < 0.72:
        col = mix3(SKY_MID, SKY_LOW, smooth(0.42, 0.72, v))
    else:
        col = mix3(SKY_LOW, (0.22, 0.30, 0.42), smooth(0.72, 1.0, v))
    glow = 1.0 / (1.0 + ((x - 560) / 520.0) ** 2 + ((y - 470) / 380.0) ** 2)
    col = mix3(col, HORIZON, glow * 0.42 * smooth(0.05, 0.55, v))

    # --- nebula + aurora ribbons
    neb = nebula.sample(u, v)
    cn = clouds.sample(u, v)
    rock_n = rock.sample(u, v)
    col = mix3(col, (0.36, 0.20, 0.55), smooth(0.48, 0.85, neb) * 0.45 * (1.0 - v))
    col = mix3(col, (0.08, 0.48, 0.48), smooth(0.55, 0.9, 1.0 - neb) * 0.28 * (1.0 - v))
    aur = math.sin(u * 9.0 + neb * 7.0 + v * 3.0)
    aurora = smooth(0.55, 0.98, aur) * smooth(0.42, 0.10, v) * smooth(0.0, 0.10, v)
    col = mix3(col, (0.25, 0.95, 0.72), aurora * 0.16)

    # --- the ringed planet
    pcx, pcy, pr = PLANET
    pdx, pdy = x - pcx, y - pcy
    pd = math.hypot(pdx, pdy)
    halo = 1.0 / (1.0 + max(0.0, pd - pr) / 110.0)
    col = mix3(col, (1.0, 0.78, 0.52), halo * 0.20)
    # ring (tilted ellipse), drawn behind then in front of the disc
    ca, sa = math.cos(-0.30), math.sin(-0.30)
    ex = (pdx * ca - pdy * sa) / (pr * 1.72)
    ey = (pdx * sa + pdy * ca) / (pr * 0.40)
    ring_d = math.hypot(ex, ey)
    ring_band = smooth(1.04, 0.97, ring_d) * smooth(0.68, 0.78, ring_d)
    ring_stripe = 0.55 + 0.45 * abs(math.sin(ring_d * 34.0))
    front = 1.0 if (pdx * sa + pdy * ca) > 0 else 0.0
    if pd < pr:
        # banded disc, lit from upper-left, terminator to lower-right
        shade = clamp(0.66 - (pdx * 0.55 + pdy * 0.75) / pr * 0.62)
        bands = 0.5 + 0.5 * math.sin(pdy / pr * 9.0 + neb * 5.0)
        disc = mix3(PLANET_SHADE, PLANET_LIT, shade)
        disc = mix3(disc, (0.94, 0.52, 0.46), bands * 0.38)
        disc = mix3(disc, (0.98, 0.68, 0.62), smooth(0.6, 0.95, neb) * 0.30)
        storm = math.hypot((x - 668) / 62.0, (y - 392) / 26.0)
        disc = mix3(disc, (0.96, 0.48, 0.38), smooth(1.0, 0.45, storm) * 0.55)
        disc = mix3(disc, (1.0, 0.78, 0.58), smooth(0.55, 0.15, storm) * 0.5)
        disc = mix3(disc, (0.30, 0.20, 0.42), smooth(0.82, 1.0, pd / pr) * 0.45)
        disc = mix3(disc, (1.0, 0.94, 0.78),
                    smooth(0.92, 1.0, pd / pr) * clamp(0.5 - pdx / pr) * 0.8)
        col = disc
        if front:
            col = mix3(col, RING_COL, ring_band * 0.62 * ring_stripe)
    else:
        col = mix3(col, RING_COL, ring_band * (0.42 + 0.40 * front) * ring_stripe)

    # --- small crescent moon, upper left
    md = math.hypot(x - 168, y - 150)
    if md < 34:
        bite = math.hypot(x - 186, y - 138)
        col = mix3(col, (0.95, 0.93, 0.85), smooth(34, 32, md) * smooth(26, 30, bite))
    col = mix3(col, (0.9, 0.9, 0.8), 0.10 / (1.0 + max(0.0, md - 34) / 40.0))

    # --- distant floating islands (hazed silhouettes)
    for (cx, top_y, rx, depth, colour, haze) in FAR_ISLES:
        d = island_sdf(x, y, cx, top_y, rx, depth, 0.05)
        if d < 0.02:
            lit = clamp(0.5 - (x - cx) / rx * 0.4)
            c = mix3(colour, mix3(colour, HORIZON, 0.45), lit * 0.5)
            c = mix3(c, SKY_LOW, haze * 0.45)
            col = mix3(col, c, smooth(0.02, -0.02, d))

    # --- main + small islands: rocky underside, grassy rim
    for (cx, top_y, rx, depth) in (SMALL, MAIN):
        d = island_sdf(x, y, cx, top_y, rx, depth, 0.045)
        if d < 0.03:
            t = clamp((y - top_y) / depth)
            strata = 0.5 + 0.5 * math.sin(y * 0.055 + rock_n * 6.0)
            lit = clamp(0.72 - (x - cx) / rx * 0.45 - t * 0.35)
            facet = 0.72 + 0.28 * math.sin(math.floor(rock_n * 7.0) * 2.39)
            c = mix3(ROCK_SHADE, ROCK_LIT, lit * (0.55 + 0.45 * strata) * facet)
            c = mix3(c, (0.58, 0.40, 0.34), smooth(0.75, 0.95, strata) * 0.40 * lit)
            c = mix3(c, (0.05, 0.06, 0.14), smooth(0.62, 0.85, rock_n) * 0.45)
            c = mix3(c, (0.95, 0.62, 0.42), smooth(0.05, 0.0, abs(d)) * 0.35)
            if y < top_y + 20:
                terr = clamp(0.65 - (x - cx) / rx * 0.4 + (rock_n - 0.5) * 0.35)
                c = mix3((0.08, 0.24, 0.22), (0.30, 0.54, 0.36), terr)
                if y > top_y + 11:
                    c = mix3(c, (0.36, 0.28, 0.30), 0.55)
            col = mix3(col, c, smooth(0.03, -0.015, d))

    # --- waterfalls pouring off the rim into the cloud sea
    for (wx, wy, wlen, wwid) in ((648, 612, 238, 15), (238, 606, 196, 10), (858, 660, 150, 9)):
        if wy <= y <= wy + wlen:
            t = (y - wy) / wlen
            sway = math.sin(t * 5.0 + wx) * 6.0 * t
            half = wwid * (0.55 + 0.75 * t)
            fall = smooth(half, half * 0.25, abs(x - wx - sway))
            streak = 0.6 + 0.4 * math.sin(x * 1.7 + y * 0.22)
            alpha = fall * (1.0 - t * 0.55) * streak * 0.75
            col = mix3(col, (0.72, 0.95, 1.0), alpha)

    # --- cloud sea
    sea_top = 0.795 - cn * 0.085 - 0.02 * math.sin(u * 6.0)
    if v > sea_top - 0.06:
        depth_c = smooth(sea_top - 0.02, sea_top + 0.16, v)
        puff = clamp(cn * 1.35 - 0.12 + 0.18 * math.sin(u * 22.0 + cn * 9.0))
        lit = clamp(0.08 + puff * 1.15 - (v - sea_top) * 1.7
                    + glow * 0.45)
        c = mix3(CLOUD_SHADE, CLOUD_LIT, lit)
        c = mix3(c, (0.98, 0.66, 0.55), smooth(0.65, 0.95, puff) * glow * 0.5)
        col = mix3(col, c, depth_c * 0.97)

    # --- drifting mist bands between the layers
    for (my, mamp) in ((560, 0.10), (700, 0.13), (788, 0.16)):
        band = 1.0 / (1.0 + ((y - my - (cn - 0.5) * 60.0) / 30.0) ** 2)
        col = mix3(col, (0.82, 0.80, 0.88), band * mamp)

    # --- foreground cliffs framing the lower corners
    for (cx, cy, rx, ry) in ((-120, 1120, 430, 360), (1160, 1140, 400, 330)):
        d = math.hypot((x - cx) / rx, (y - cy) / ry) - 1.0
        d += (rock_n - 0.5) * 0.10
        if d < 0.02:
            rim = smooth(0.02, -0.05, d) * smooth(-0.16, -0.02, d)
            c = mix3(CLIFF, (0.16, 0.22, 0.30), rim * 0.8)
            col = mix3(col, c, smooth(0.02, -0.02, d))

    return col


# ---------------------------------------------------------------- splats
class Canvas:
    def __init__(self):
        self.px = array("f", bytes(4 * 3 * W * H))

    def set(self, x, y, col):
        i = (y * W + x) * 3
        self.px[i], self.px[i + 1], self.px[i + 2] = col

    def blend(self, x, y, col, alpha):
        if 0 <= x < W and 0 <= y < H and alpha > 0.0:
            i = (y * W + x) * 3
            a = min(alpha, 1.0)
            self.px[i] += (col[0] - self.px[i]) * a
            self.px[i + 1] += (col[1] - self.px[i + 1]) * a
            self.px[i + 2] += (col[2] - self.px[i + 2]) * a

    def add(self, x, y, col, amount):
        if 0 <= x < W and 0 <= y < H:
            i = (y * W + x) * 3
            self.px[i] += col[0] * amount
            self.px[i + 1] += col[1] * amount
            self.px[i + 2] += col[2] * amount

    def glow_dot(self, cx, cy, radius, col, strength):
        r = int(radius)
        for y in range(int(cy) - r, int(cy) + r + 1):
            for x in range(int(cx) - r, int(cx) + r + 1):
                d = math.hypot(x - cx, y - cy) / radius
                if d < 1.0:
                    self.add(x, y, col, strength * (1.0 - d) ** 2)

    def disc(self, cx, cy, radius, col, alpha=1.0):
        r = int(radius + 1)
        for y in range(int(cy) - r, int(cy) + r + 1):
            for x in range(int(cx) - r, int(cx) + r + 1):
                d = math.hypot(x - cx, y - cy)
                self.blend(x, y, col, alpha * smooth(radius, radius - 1.5, d))

    def rect(self, x0, y0, x1, y1, col, alpha=1.0):
        for y in range(int(y0), int(y1)):
            for x in range(int(x0), int(x1)):
                self.blend(x, y, col, alpha)

    def line(self, x0, y0, x1, y1, col, alpha=1.0, width=1.6):
        steps = max(2, int(math.hypot(x1 - x0, y1 - y0) * 1.5))
        for s in range(steps + 1):
            t = s / steps
            self.disc(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, width, col, alpha)


TOWER_BODY = (0.13, 0.12, 0.28)
TOWER_LIT = (0.30, 0.24, 0.42)
DOME = (0.85, 0.55, 0.30)
DOME_LIT = (1.0, 0.76, 0.42)


def draw_tower(cv, rng, cx, base_y, width, height, dome=True):
    """One lantern-city tower: tapered body, arched lit windows, dome/spire."""
    top_y = base_y - height
    for y in range(int(top_y), int(base_y)):
        t = (y - top_y) / height
        half = width * (0.36 + 0.14 * t)
        for x in range(int(cx - half), int(cx + half)):
            lit = clamp(0.85 - (x - cx) / width * 1.15)
            stone = 0.88 + 0.12 * _hash(x // 7, y // 11)
            if y % 22 == 0:
                stone *= 0.82
            body = mix3(TOWER_BODY, TOWER_LIT, lit)
            cv.blend(x, y, (body[0] * stone, body[1] * stone, body[2] * stone), 1.0)
    # warm rim light down the left edge
    cv.line(cx - width * 0.38, top_y + 4, cx - width * 0.48, base_y - 2,
            (1.0, 0.70, 0.42), 0.55, 1.4)
    if dome:
        cv.rect(cx - width * 0.40, top_y - 7, cx + width * 0.40, top_y + 2,
                mix3(TOWER_LIT, DOME_LIT, 0.45), 1.0)
        r = width * 0.45
        for y in range(int(top_y - r), int(top_y) + 2):
            for x in range(int(cx - r), int(cx + r)):
                d = math.hypot((x - cx) / r, (y - top_y) / (r * 1.18))
                if d < 1.0:
                    lit = clamp(0.85 - (x - cx) / r * 0.6 - (top_y - y) / r * 0.12)
                    rib = 0.82 + 0.18 * abs(math.sin((x - cx) / r * 6.0))
                    dome_c = mix3(DOME, DOME_LIT, lit)
                    cv.blend(x, y, (dome_c[0] * rib, dome_c[1] * rib,
                                    dome_c[2] * rib), smooth(1.0, 0.96, d))
        cv.line(cx, top_y - r * 1.18, cx, top_y - r * 1.18 - 16, DOME_LIT, 0.9, 1.5)
        cv.glow_dot(cx, top_y - r * 1.18 - 18, 9, GOLD, 0.55)
        cv.disc(cx, top_y - r * 1.18 - 18, 2.4, (1.0, 0.88, 0.55))
    else:
        spire_h = height * 0.34
        for yy in range(int(top_y - spire_h), int(top_y) + 1):
            t = (yy - (top_y - spire_h)) / spire_h
            half = width * 0.44 * t
            for x in range(int(cx - half), int(cx + half)):
                lit = clamp(0.8 - (x - cx) / width * 1.1)
                cv.blend(x, y if False else yy,
                         mix3((0.16, 0.14, 0.34), (0.38, 0.30, 0.52), lit), 1.0)
        cv.glow_dot(cx, top_y - height * 0.34 - 4, 8, GOLD, 0.5)
        cv.disc(cx, top_y - height * 0.34 - 4, 2.2, (1.0, 0.88, 0.55))
    # arched windows in staggered columns
    cols = max(1, int(width / 17))
    rows = max(2, int(height / 30))
    for ci in range(cols):
        wx = cx + (ci - (cols - 1) / 2.0) * 16
        for ri in range(rows):
            if rng.next() < 0.30:
                continue
            wy = top_y + 18 + ri * (height - 34) / max(1, rows - 1)
            warm = rng.range(0.75, 1.0)
            cv.glow_dot(wx, wy, 7.5, GOLD, 0.30 * warm)
            cv.rect(wx - 2.2, wy - 4.5, wx + 2.2, wy + 4.5,
                    (1.0, 0.80 * warm + 0.12, 0.42), 0.95)
            cv.disc(wx, wy - 4.5, 2.2, (1.0, 0.84, 0.48), 0.95)


def draw_tree(cv, rng, cx, base_y, size, blossom):
    cv.line(cx, base_y, cx + rng.range(-4, 4), base_y - size * 0.55,
            (0.10, 0.08, 0.14), 1.0, max(1.6, size * 0.07))
    for _ in range(9):
        bx = cx + rng.range(-size * 0.55, size * 0.55)
        by = base_y - size * rng.range(0.45, 1.05)
        r = size * rng.range(0.24, 0.42)
        lit = clamp(0.55 - (bx - cx) / size * 0.5)
        cv.disc(bx, by, r, mix3((0.07, 0.22, 0.20), (0.20, 0.48, 0.36), lit), 0.92)
    if blossom:
        for _ in range(26):
            bx = cx + rng.range(-size * 0.7, size * 0.7)
            by = base_y - size * rng.range(0.4, 1.15)
            cv.disc(bx, by, rng.range(1.6, 3.2), (0.98, 0.62, 0.72), 0.85)
            cv.glow_dot(bx, by, 5, (1.0, 0.55, 0.65), 0.10)


def splats(cv):
    rng = Rng(SEED)

    # stars (denser and brighter toward the top)
    for _ in range(900):
        x, y = rng.range(0, W), rng.range(0, H * 0.72)
        bright = rng.next() ** 2.2 * (1.0 - y / H) * 0.9
        if bright < 0.03:
            continue
        cv.add(int(x), int(y), (0.9, 0.93, 1.0), bright)
        if bright > 0.42:
            cv.glow_dot(x, y, 6, (0.85, 0.9, 1.0), bright * 0.35)
    # one shooting star
    for s in range(46):
        t = s / 46.0
        cv.glow_dot(240 + t * 150, 96 + t * 58, 5.5 * (1 - t) + 1.5,
                    (0.9, 0.95, 1.0), 0.5 * (1 - t))

    # tiny lit windows on the far islands: the place is inhabited
    for (cx, top_y, rx, depth, _c, _h) in FAR_ISLES:
        for _ in range(14):
            wx = cx + rng.range(-rx * 0.7, rx * 0.7)
            wy = top_y - rng.range(2, 26)
            cv.glow_dot(wx, wy, 5, GOLD, rng.range(0.18, 0.4))
            cv.disc(wx, wy, 1.4, (1.0, 0.85, 0.55), 0.9)

    # the lantern-city on the main plateau (back row, then front row)
    back = [(252, 600, 40, 108), (318, 598, 48, 150), (560, 598, 44, 128),
            (624, 602, 36, 92), (196, 604, 32, 76)]
    for (cx, by, w, h) in back:
        draw_tower(cv, rng, cx, by, w, h, dome=rng.next() < 0.7)
    draw_tower(cv, rng, 428, 600, 86, 238, dome=True)      # grand central dome
    front = [(300, 612, 54, 128), (520, 612, 58, 142), (364, 614, 40, 84),
             (478, 614, 38, 78), (652, 610, 34, 70)]
    for (cx, by, w, h) in front:
        draw_tower(cv, rng, cx, by, w, h, dome=rng.next() < 0.75)
    # small isle: a lighthouse shrine
    draw_tower(cv, rng, 798, 652, 46, 148, dome=False)
    draw_tower(cv, rng, 742, 656, 30, 72, dome=True)
    draw_tower(cv, rng, 852, 656, 28, 62, dome=True)
    cv.glow_dot(798, 492, 34, GOLD, 0.35)

    # little pitched-roof houses tucked between the towers
    for (hx, hw, hh) in [(238, 34, 40), (342, 30, 34), (452, 36, 44),
                         (548, 32, 38), (606, 30, 32), (716, 28, 34),
                         (820, 30, 36)]:
        base = 612 if hx < 700 else 656
        cv.rect(hx - hw / 2, base - hh, hx + hw / 2, base,
                mix3(TOWER_BODY, TOWER_LIT, 0.45), 1.0)
        for yy in range(int(base - hh - hw * 0.42), int(base - hh) + 1):
            t = (yy - (base - hh - hw * 0.42)) / (hw * 0.42)
            half = hw * 0.58 * t
            for xx in range(int(hx - half), int(hx + half)):
                cv.blend(xx, yy, mix3((0.55, 0.26, 0.30), (0.85, 0.45, 0.36),
                                      clamp(0.8 - (xx - hx) / hw)), 1.0)
        cv.glow_dot(hx, base - hh * 0.45, 9, GOLD, 0.4)
        cv.rect(hx - 3, base - hh * 0.45 - 5, hx + 3, base - hh * 0.45 + 6,
                (1.0, 0.84, 0.50), 0.95)

    # festival string-lights sagging between the tower tops
    anchors = [(196, 520), (252, 486), (318, 442), (428, 356), (520, 464),
               (560, 466), (624, 506), (700, 560), (798, 500)]
    for (ax, ay), (bx2, by2) in zip(anchors, anchors[1:]):
        for s_i in range(25):
            t = s_i / 24.0
            lx = ax + (bx2 - ax) * t
            ly = ay + (by2 - ay) * t + math.sin(t * math.pi) * 20
            if s_i % 3 == 0:
                cv.glow_dot(lx, ly + 4, 8, GOLD, 0.38)
                cv.disc(lx, ly + 4, 2.2, (1.0, 0.87, 0.55), 0.95)
            cv.disc(lx, ly, 1.1, (0.08, 0.07, 0.14), 0.8)

    # blossom trees along both rims
    for tx in (168, 222, 586, 676, 700):
        draw_tree(cv, rng, tx, 606, rng.range(34, 52), blossom=True)
    for tx in (706, 888):
        draw_tree(cv, rng, tx, 656, rng.range(28, 40), blossom=True)
    for tx in (262, 612):
        draw_tree(cv, rng, tx, 612, rng.range(30, 44), blossom=False)

    # arched lantern bridge from the main island to the small isle
    x0, y0, x1, y1 = 668, 600, 726, 640
    prev = None
    for s in range(61):
        t = s / 60.0
        bx = x0 + (x1 - x0) * t
        by = y0 + (y1 - y0) * t - math.sin(t * math.pi) * 26
        if prev:
            cv.line(prev[0], prev[1], bx, by, (0.10, 0.09, 0.20), 1.0, 3.2)
            cv.line(prev[0], prev[1] - 13, bx, by - 13, (0.10, 0.09, 0.20), 0.9, 1.6)
        if s % 6 == 0:
            cv.line(bx, by - 13, bx, by, (0.10, 0.09, 0.20), 0.9, 1.4)
            cv.glow_dot(bx, by - 16, 14, GOLD, 0.55)
            cv.disc(bx, by - 16, 3.0, (1.0, 0.86, 0.52))
        prev = (bx, by)

    # a striped lantern-balloon drifting in from the right
    bx, by, br = 852, 238, 34
    for yy in range(int(by - br), int(by + br)):
        for xx in range(int(bx - br), int(bx + br)):
            d = math.hypot((xx - bx) / br, (yy - by) / (br * 1.12))
            if d < 1.0:
                stripe = 0.5 + 0.5 * math.sin((xx - bx) / br * 7.0)
                lit = clamp(0.85 - (xx - bx) / br * 0.5)
                col_b = mix3((0.72, 0.30, 0.34), (0.98, 0.66, 0.38),
                             stripe * lit)
                cv.blend(xx, yy, col_b, smooth(1.0, 0.95, d))
    cv.glow_dot(bx, by + br + 16, 20, GOLD, 0.45)
    cv.line(bx - 14, by + br - 4, bx - 7, by + br + 14, (0.10, 0.08, 0.12), 0.95, 1.5)
    cv.line(bx + 14, by + br - 4, bx + 7, by + br + 14, (0.10, 0.08, 0.12), 0.95, 1.5)
    cv.rect(bx - 9, by + br + 14, bx + 9, by + br + 28, (0.16, 0.10, 0.10), 1.0)
    cv.disc(bx, by + br + 12, 3.4, (1.0, 0.87, 0.54))

    # birds: small dark chevrons drifting left of the planet
    for (bx, by, s) in [(300, 250, 9), (348, 222, 7), (262, 292, 6),
                        (392, 268, 5), (712, 196, 6), (756, 224, 5)]:
        for t_i in range(13):
            t = t_i / 12.0
            wing = math.sin(t * math.pi) * s * 0.45
            cv.disc(bx - s + t * s, by - wing, 1.7, (0.06, 0.06, 0.14), 0.9)
            cv.disc(bx + t * s, by - wing, 1.7, (0.06, 0.06, 0.14), 0.9)

    # foreground blossom branches framing the top corners
    for (ox, oy, flip) in ((0, 0, 1), (W, 0, -1)):
        for branch in range(3):
            px, py = ox, oy + branch * 26
            for s in range(46):
                t = s / 45.0
                nx = ox + flip * (t * (300 - branch * 70))
                ny = oy + branch * 26 + t * t * (150 - branch * 30) \
                    + math.sin(t * 5.0 + branch) * 12
                cv.line(px, py, nx, ny, (0.04, 0.04, 0.09), 0.96,
                        5.5 * (1 - t) + 1.2)
                px, py = nx, ny
                if rng.next() < 0.55:
                    bx = nx + rng.range(-16, 16)
                    by = ny + rng.range(-8, 20)
                    cv.disc(bx, by, rng.range(3.5, 7.5), (0.96, 0.60, 0.70), 0.9)
                    cv.disc(bx, by, rng.range(1.4, 2.6), (1.0, 0.85, 0.80), 0.9)
                    cv.glow_dot(bx, by, 8, (1.0, 0.55, 0.65), 0.10)

    # street lanterns along the plateau edge + warm pools of light
    for lx in range(168, 700, 44):
        ly = 604 + (lx % 3) * 3
        cv.line(lx, ly, lx, ly - 20, (0.08, 0.07, 0.14), 0.95, 1.6)
        cv.glow_dot(lx, ly - 24, 15, GOLD, 0.42)
        cv.disc(lx, ly - 24, 3.4, (1.0, 0.87, 0.54))
        cv.glow_dot(lx, ly + 2, 22, GOLD, 0.10)
    for lx in range(712, 892, 45):
        cv.glow_dot(lx, 634, 13, GOLD, 0.38)
        cv.disc(lx, 634, 3.0, (1.0, 0.87, 0.54))

    # glowing crystals + root strands hanging beneath the main island
    for _ in range(46):
        t = rng.next()
        cx_ = 428 + rng.range(-1, 1) * 270 * (1 - t) ** 0.7
        cy_ = 610 + t * 250
        cv.glow_dot(cx_, cy_, rng.range(5, 11), (0.45, 0.9, 1.0),
                    rng.range(0.10, 0.30))
        cv.disc(cx_, cy_, rng.range(1.2, 2.4), (0.75, 0.97, 1.0), 0.9)

    # silhouetted pines + a lone lantern on the foreground cliffs
    for (px_, py_, ps) in [(96, 872, 64), (158, 900, 48), (52, 916, 52),
                           (928, 892, 58), (986, 920, 46), (872, 922, 40)]:
        cv.line(px_, py_, px_, py_ - ps * 0.3, (0.02, 0.03, 0.06), 1.0, 3.0)
        for tier in range(4):
            ty = py_ - ps * (0.22 + tier * 0.20)
            tw = ps * (0.40 - tier * 0.085)
            th = ps * 0.30
            for yy in range(int(ty - th), int(ty) + 1):
                t = (yy - (ty - th)) / th
                half = tw * t
                for xx in range(int(px_ - half), int(px_ + half)):
                    cv.blend(xx, yy, (0.03, 0.07, 0.09), 0.97)
    cv.glow_dot(120, 838, 20, GOLD, 0.5)
    cv.disc(120, 838, 4.0, (1.0, 0.87, 0.54))
    cv.glow_dot(904, 862, 18, GOLD, 0.45)
    cv.disc(904, 862, 3.6, (1.0, 0.87, 0.54))

    # fireflies / drifting spores over the cloud sea
    for _ in range(150):
        x, y = rng.range(30, W - 30), rng.range(600, 980)
        cv.glow_dot(x, y, rng.range(4, 9), (1.0, 0.80, 0.45),
                    rng.range(0.08, 0.30))


# ---------------------------------------------------------------- output
def write_png(path, cv):
    """Encode RGB PNG with per-row filter choice; colours are quantised
    to even values, which keeps the file comfortably under the 1 MiB cap
    with no visible banding at this size."""
    rows = []
    px = cv.px
    for y in range(H):
        row = bytearray(W * 3)
        vy = (y / H - 0.5) * 2.0
        for x in range(W):
            i = (y * W + x) * 3
            vx = (x / W - 0.5) * 2.0
            vig = 1.0 - 0.34 * smooth(0.55, 1.45, math.hypot(vx, vy))
            grain = (_hash(x, y) - 0.5) * 0.006
            for ch in range(3):
                val = int(clamp(px[i + ch] * vig + grain) ** 0.92 * 255.0 + 0.5)
                row[x * 3 + ch] = val & 0xFE
        rows.append(row)

    def paeth(a, b, c):
        p = a + b - c
        pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
        return a if (pa <= pb and pa <= pc) else b if pb <= pc else c

    raw = bytearray()
    prev = bytearray(W * 3)
    for row in rows:
        best, best_score, best_type = None, None, 0
        for ftype in (4,):
            out = bytearray(W * 3)
            score = 0
            for i in range(W * 3):
                left = row[i - 3] if i >= 3 else 0
                up = prev[i]
                up_left = prev[i - 3] if i >= 3 else 0
                if ftype == 1:
                    pred = left
                elif ftype == 2:
                    pred = up
                else:
                    pred = paeth(left, up, up_left)
                diff = (row[i] - pred) & 0xFF
                out[i] = diff
                score += diff if diff < 128 else 256 - diff
            if best_score is None or score < best_score:
                best, best_score, best_type = out, score, ftype
        raw.append(best_type)
        raw += best
        prev = row

    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
           + chunk(b"IEND", b""))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(png)
    return len(png)


def main():
    nebula = Field(256, 5.0, 3.1, 8.4)
    clouds = Field(384, 6.5, 17.2, 2.9)
    rock = Field(256, 9.0, 5.5, 12.1)
    cv = Canvas()
    for y in range(H):
        for x in range(W):
            cv.set(x, y, base_pixel(x, y, nebula, clouds, rock))
    splats(cv)
    out = os.environ.get("ENTRY_OUT", "/output/entry.png")
    size = write_png(out, cv)
    print(f"wrote {out}: {W}x{H}, {size} bytes")


if __name__ == "__main__":
    main()
