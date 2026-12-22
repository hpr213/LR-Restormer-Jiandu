import cv2,numpy as np
from skimage.morphology import skeletonize
CONTRASTS = [0.0, 0.4, 0.7, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.4, 1.8, 2.5]
MORPH = [-0.5, -0.25, -0.1, -0.05, 0.0, 0.05, 0.1, 0.25, 0.5, 1.0]
OFFSET = 35


# ---------------------------------------------------------------- transforms
def dark_contrast(image, factor):
    if factor == 1:
        return image.copy()
    bg = float(np.median(image))
    z = image.astype(np.float64)
    return np.where(z < bg, bg - factor * (bg - z), z).clip(0, 255).astype(np.uint8)


def thicken(image, amount):
    if amount == 0:
        return image.copy()
    kernel = np.ones((3, 3), np.uint8)
    morph = cv2.erode(image, kernel) if amount > 0 else cv2.dilate(image, kernel)
    a = abs(amount)
    return ((1 - a) * image.astype(np.float64) + a * morph.astype(np.float64)).clip(0, 255).astype(np.uint8)


def apply_family(image, family, amount):
    return dark_contrast(image, amount) if family == "contrast" else thicken(image, amount)


def apply_blend(image, family, a, b, w):
    left = apply_family(image, family, a).astype(np.float64)
    right = apply_family(image, family, b).astype(np.float64)
    return np.rint((1 - w) * left + w * right).clip(0, 255).astype(np.uint8)


# ------------------------------------------------------------------- metrics
def mask(image, offset=OFFSET):
    return image < np.median(image) - offset


def hm(gt, pr, radius):
    kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    gd = cv2.dilate(gt.astype(np.uint8), kernel) > 0
    pdil = cv2.dilate(pr.astype(np.uint8), kernel) > 0
    den = max(int(gt.sum()), 1)
    return float((pr & ~gd).sum() / den), float((gt & ~pdil).sum() / den)


class Ctx:
    __slots__ = ("gt", "sg", "lost_sk", "den", "target")

    def __init__(self, target, original):
        self.target = target
        self.gt = mask(target)
        inp = mask(original)
        self.sg = skeletonize(self.gt)
        self.lost_sk = self.sg & ~inp
        self.den = max(int(self.gt.sum()), 1)

    def h0(self, pred):
        pr = mask(pred)
        return float((pr & ~self.gt).sum() / self.den)

    def h2(self, pred):
        pr = mask(pred)
        return hm(self.gt, pr, 2)[0]

    def coverage(self, pred):
        if not self.lost_sk.any():
            return float("nan")
        pr = mask(pred)
        return float((pr & self.lost_sk).sum() / self.lost_sk.sum())

    def full(self, pred):
        gt = self.gt
        pr = mask(pred)
        h0 = float((pr & ~gt).sum() / self.den)
        m0 = float((gt & ~pr).sum() / self.den)
        h2, m2 = hm(gt, pr, 2)
        sp = skeletonize(pr)
        prec = (sp & gt).sum() / max(int(sp.sum()), 1)
        sens = (self.sg & pr).sum() / max(int(self.sg.sum()), 1)
        cld = 0.0 if prec + sens == 0 else float(2 * prec * sens / (prec + sens))
        cov = float("nan") if not self.lost_sk.any() else float((pr & self.lost_sk).sum() / self.lost_sk.sum())
        mse = float(np.mean((self.target.astype(np.float64) - pred.astype(np.float64)) ** 2))
        psnr = 99.0 if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))
        return dict(cov=cov, h0=h0, m0=m0, h2=h2, m2=m2, cldice=cld, psnr=psnr)


# ---------------------------------------------------------------------- data
def mean_ignoring_nan(values):
    v = np.asarray(values, dtype=np.float64)
    return float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")


def _grid_values(ctxs, naf_native, family, grid, metric_fn):
    values = []
    for amount in grid:
        preds = [apply_family(naf_native[i], family, amount) for i in range(len(ctxs))]
        values.append(mean_ignoring_nan([metric_fn(ctx, p) for ctx, p in zip(ctxs, preds)]))
    return np.asarray(values)


def _match_family(ctxs, naf_native, metric_fn, target_value, family, grid):
    grid_values = _grid_values(ctxs, naf_native, family, grid, metric_fn)
    order = np.argsort(grid_values)
    values_sorted = grid_values[order]
    if target_value <= values_sorted[0] or target_value >= values_sorted[-1]:
        index = 0 if target_value <= values_sorted[0] else len(grid_values) - 1
        a = float(grid[index])
        return dict(family=family, a=a, b=a, w=0.0,
                    residual=float(grid_values[index] - target_value), reachable=False)
    k = int(np.searchsorted(values_sorted, target_value))
    low, high = int(order[k - 1]), int(order[k])
    a, b = float(grid[low]), float(grid[high])
    lo, hi = 0.0, 1.0
    for _ in range(24):
        w = 0.5 * (lo + hi)
        blended = [apply_blend(naf_native[i], family, a, b, w) for i in range(len(ctxs))]
        value = mean_ignoring_nan([metric_fn(ctx, p) for ctx, p in zip(ctxs, blended)])
        if (value - target_value) * (grid_values[low] - target_value) > 0:
            lo = w
        else:
            hi = w
    w = 0.5 * (lo + hi)
    blended = [apply_blend(naf_native[i], family, a, b, w) for i in range(len(ctxs))]
    value = mean_ignoring_nan([metric_fn(ctx, p) for ctx, p in zip(ctxs, blended)])
    return dict(family=family, a=a, b=b, w=float(w),
                residual=float(value - target_value), reachable=True)


def match_on_validation(ctxs, naf_native, metric_fn, target_value):
    """Pick the transform family and blend that reproduce the target value."""
    best = None
    for family, grid in (("contrast", CONTRASTS), ("morph", MORPH)):
        candidate = _match_family(ctxs, naf_native, metric_fn, target_value, family, grid)
        key = (abs(candidate["residual"]), 0 if family == "contrast" else 1)
        if best is None or key < best[0]:
            best = (key, candidate)
    return best[1]


