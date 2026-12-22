# -*- coding: utf-8 -*-
"""M1-3: 竹简单字合成退化生成器。

每种退化都对应真实竹简的一种物理损伤：
- stains  潮湿污渍/水渍（大块软斑）
- noise   颗粒噪声
- speckle 椒盐噪点
- fade    脱墨/墨迹变淡 + 局部墨迹剥蚀
- remove  笔画/材质缺损（用背景填补的缺损区）
- cracks  竹面裂纹（深色细线）
- mold    霉斑（成簇黑点）
- light   光照不均（渐变）
- blur    模糊（拍摄失焦/水浸晕散）

degrade(img, seed) 由 seed 决定随机退化组合与强度，可复现。
"""
from __future__ import annotations

import numpy as np
import cv2


def _bg(img: np.ndarray) -> float:
    return float(np.median(img))


def add_gaussian_noise(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    sigma = float(rng.uniform(3, 14))
    noise = rng.normal(0, sigma, img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def add_speckle(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    p = float(rng.uniform(0.002, 0.02))
    mask = rng.random(img.shape) < p
    out = img.copy()
    out[mask] = rng.integers(0, 256, img.shape).astype(np.uint8)[mask]
    return out


def add_stains(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w = img.shape
    bg = _bg(img)
    out = img.astype(np.float32)
    for _ in range(int(rng.integers(1, 4))):
        cy, cx = int(rng.integers(0, h)), int(rng.integers(0, w))
        r1, r2 = float(rng.uniform(20, 90)), float(rng.uniform(15, 70))
        ang = float(rng.uniform(0, 180))
        val = float(rng.uniform(bg - 40, bg + 25))
        alpha = float(rng.uniform(0.06, 0.22))
        mask = np.zeros((h, w), np.float32)
        cv2.ellipse(mask, (cx, cy), (int(r1), int(r2)), ang, 0, 360, 1.0, -1)
        mask = cv2.GaussianBlur(mask, (0, 0), 12)
        out = out * (1 - alpha * mask) + val * alpha * mask
    return np.clip(out, 0, 255).astype(np.uint8)


def fade_ink(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = img.copy()
    bg = _bg(img)
    ink = img < bg - 12
    if ink.any():
        ys, xs = np.where(ink)
        n = int(len(ys) * float(rng.uniform(0.05, 0.45)))
        idx = rng.choice(len(ys), size=n, replace=False)
        vals = np.clip(bg + rng.normal(0, 6, n), 0, 255).astype(np.uint8)
        out[ys[idx], xs[idx]] = vals
    alpha = float(rng.uniform(0.45, 0.9))
    out = np.clip((out.astype(np.float32) - 127) * alpha + 127 + float(rng.uniform(-25, 15)),
                  0, 255).astype(np.uint8)
    return out


def remove_regions(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w = img.shape
    bg = _bg(img)
    out = img.copy()
    for _ in range(int(rng.integers(1, 4))):
        cy, cx = int(rng.integers(0, h)), int(rng.integers(0, w))
        r1, r2 = float(rng.uniform(8, 45)), float(rng.uniform(6, 38))
        ang = float(rng.uniform(0, 180))
        mask = np.zeros((h, w), np.uint8)
        cv2.ellipse(mask, (cx, cy), (int(r1), int(r2)), ang, 0, 360, 255, -1)
        fill = np.clip(bg + rng.normal(0, 5, (h, w)), 0, 255).astype(np.uint8)
        out[mask > 0] = fill[mask > 0]
    return out


def add_cracks(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w = img.shape
    bg = _bg(img)
    out = img.copy()
    for _ in range(int(rng.integers(1, 3))):
        pts = []
        x, y = float(rng.integers(0, w)), float(rng.integers(0, h))
        for _ in range(int(rng.integers(2, 6))):
            pts.append((int(x), int(y)))
            x += float(rng.uniform(-60, 60))
            y += float(rng.uniform(-60, 60))
        val = int(rng.uniform(bg - 90, bg - 30))
        cv2.polylines(out, [np.array(pts, np.int32)], False, val, int(rng.integers(1, 3)))
    return out


def add_mold(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w = img.shape
    bg = _bg(img)
    out = img.copy()
    for _ in range(int(rng.integers(2, 6))):
        cy, cx = int(rng.integers(0, h)), int(rng.integers(0, w))
        for _ in range(int(rng.integers(5, 20))):
            y = int(np.clip(cy + rng.normal(0, 8), 0, h - 1))
            x = int(np.clip(cx + rng.normal(0, 8), 0, w - 1))
            cv2.circle(out, (x, y), int(rng.integers(1, 3)), int(rng.uniform(bg - 70, bg - 20)), -1)
    return out


def uneven_lighting(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w = img.shape
    gx, gy = float(rng.uniform(-0.5, 0.5)), float(rng.uniform(-0.5, 0.5))
    xx, yy = np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h))
    gain = 1 + 0.35 * (gx * (xx - 0.5) + gy * (yy - 0.5))
    return np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8)


def blur(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    k = int(rng.integers(1, 4))
    sigma = float(rng.uniform(0.5, 1.8))
    return cv2.GaussianBlur(img, (2 * k + 1, 2 * k + 1), sigma)


_OPS = {
    "stains": add_stains,
    "noise": add_gaussian_noise,
    "speckle": add_speckle,
    "fade": fade_ink,
    "remove": remove_regions,
    "cracks": add_cracks,
    "mold": add_mold,
    "light": uneven_lighting,
    "blur": blur,
}


def degrade(img: np.ndarray, seed: int, n_ops: int | None = None) -> np.ndarray:
    """对干净字形施加 2~5 种随机退化（组合与强度由 seed 决定）。"""
    rng = np.random.default_rng(seed)
    out = img.copy()
    names = list(_OPS.keys())
    rng.shuffle(names)
    k = n_ops if n_ops is not None else int(rng.integers(2, 6))
    for name in names[:k]:
        out = _OPS[name](out, rng)
    return out
