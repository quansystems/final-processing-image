"""Independent implementation of the Li, Tan and Brown ICCV 2015 model."""

import cv2
import numpy as np
from scipy.fft import irfft2, rfft2


def _balance_and_clip(layer, upper):
    """Project the channel sums to a common brightness using bounded offsets."""
    layer = np.clip(layer, 0, upper)
    channel_means = np.asarray(cv2.mean(layer)[:3])
    target = channel_means.min()
    low = np.zeros(3, dtype=np.float32)
    high = np.ones(3, dtype=np.float32)
    for _ in range(12):
        offset = (low + high) * 0.5
        candidate = np.maximum(layer - offset, 0)
        above_target = np.asarray(cv2.mean(candidate)[:3]) > target
        low = np.where(above_target, offset, low)
        high = np.where(above_target, high, offset)
    offset = np.where(channel_means > target, (low + high) * 0.5, 0).astype(np.float32)
    return np.maximum(layer - offset, 0)


def _separate_glow(image, regularization, threshold, workers):
    """Solve the truncated gradient / quadratic Laplacian objective in Eq. 4."""
    # Reflect-pad before solving so opposite edges do not create a visible seam.
    border = 16
    source = cv2.copyMakeBorder(image, border, border, border, border, cv2.BORDER_REFLECT_101)
    height, width = source.shape[:2]
    axes = (0, 1)
    x = 2 * np.pi * np.arange(width // 2 + 1, dtype=np.float32) / width
    y = 2 * np.pi * np.arange(height, dtype=np.float32) / height
    laplacian = (4 - 2 * np.cos(x)[None, :] - 2 * np.cos(y)[:, None])[..., None]
    bending = 2 * regularization * np.square(laplacian)
    source_term = bending * rfft2(source, axes=axes, workers=workers)
    layer = source.copy()
    bounded = source.copy()
    dual = np.zeros_like(source)
    box_penalty = 4.0
    for beta in (1, 2, 4, 8, 16, 32, 64, 128):
        cutoff = threshold * (beta + 2) / beta
        shrink = beta / (beta + 2)
        for _ in range(2):
            dx = np.roll(layer, -1, axis=1) - layer
            dy = np.roll(layer, -1, axis=0) - layer
            dx = np.where(dx * dx <= cutoff, dx * shrink, dx)
            dy = np.where(dy * dy <= cutoff, dy * shrink, dy)
            divergence = np.roll(dx, 1, axis=1) - dx + np.roll(dy, 1, axis=0) - dy
            right = beta * divergence + box_penalty * (bounded - dual)
            frequency = (rfft2(right, axes=axes, workers=workers) + source_term) / (
                beta * laplacian + bending + box_penalty
            )
            layer = irfft2(frequency, s=(height, width), axes=axes, workers=workers)
            bounded = _balance_and_clip(layer + dual, source)
            dual += layer - bounded
    return bounded[border:-border, border:-border]


def _guided_filter(guide, values, radius, epsilon):
    window = (2 * radius + 1, 2 * radius + 1)

    def mean(value):
        return cv2.boxFilter(value, -1, window, borderType=cv2.BORDER_REFLECT_101)

    guide_mean = mean(guide)
    value_mean = mean(values)
    variance = mean(guide * guide) - guide_mean ** 2
    covariance = mean(values * guide) - value_mean * guide_mean
    slope = covariance / (variance + epsilon)
    return mean(slope) * guide + mean(value_mean - slope * guide_mean)


def _atmospheric_light(hazy, guide, block=15):
    height, width = guide.shape
    rows = (height + block - 1) // block
    cols = (width + block - 1) // block
    pads = (0, rows * block - height, 0, cols * block - width, cv2.BORDER_REPLICATE)
    brightness = cv2.copyMakeBorder(guide, *pads).reshape(rows, block, cols, block)
    indices = brightness.transpose(0, 2, 1, 3).reshape(rows, cols, -1).argmax(axis=2)
    pixels = cv2.copyMakeBorder(hazy, *pads)
    y = np.arange(rows)[:, None] * block + indices // block
    x = np.arange(cols)[None, :] * block + indices % block
    coarse = cv2.resize(pixels[y, x], (cols * block, rows * block))[:height, :width]
    filtered = [_guided_filter(guide, coarse[..., c], 30, 0.0025) for c in range(3)]
    return np.clip(np.stack(filtered, axis=-1), 0.02, 1)


def _smoothstep(values, low, high):
    fraction = np.clip((values - low) / (high - low), 0, 1)
    return fraction * fraction * (3 - 2 * fraction)


def _recover_shadows(image, restored, glow):
    """Lift structured shadows on the restored image without mixing input RGB back."""
    input_luma = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    restored_luma = cv2.cvtColor(restored, cv2.COLOR_RGB2GRAY)
    glow_luma = cv2.cvtColor(glow, cv2.COLOR_RGB2GRAY)

    def blur(values, sigma):
        return cv2.GaussianBlur(values, (0, 0), sigma)

    # Compare two scales of the restored image to avoid relying on raw pixel noise.
    local = blur(restored_luma, 2)
    surround = blur(local, 7)
    structure = blur(np.abs(local - surround), 12) / (blur(surround, 12) + 0.05)
    detail_weight = _smoothstep(structure, 0.012, 0.055)
    shadow_weight = 1 - _smoothstep(blur(input_luma, 8), 52 / 255, 130 / 255)
    local_glow = blur(glow_luma, 5) - blur(glow_luma, 22)
    halo_weight = 1 - _smoothstep(local_glow, 0.005, 0.023)

    loss = np.maximum(input_luma - restored_luma, 0)
    lift = np.minimum(np.minimum(blur(loss, 10), 0.055), loss)
    lift *= detail_weight * shadow_weight * halo_weight
    gain = 1 + np.minimum(lift / np.maximum(restored_luma, 1e-6), 0.36)
    headroom = 1 / np.maximum(np.max(restored, axis=-1), 1e-6)
    return restored * np.minimum(gain, headroom)[..., None]


def dehaze(image, *, glow_strength=0.65, haze_strength=0.65,
           regularization=500, gradient_threshold=0.0025, preserve_color=False,
           min_transmission=0.4, atmosphere_block=15, workers=4,
           protect_shadows=False):
    """Return restored RGB, estimated glow, and the transmission map."""
    separated = _separate_glow(image, regularization, gradient_threshold, workers)
    glow = np.clip(image - separated, 0, 1)
    if preserve_color:
        luminance = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        glow_luminance = cv2.cvtColor(glow, cv2.COLOR_RGB2GRAY)
        glow_fraction = np.clip(glow_luminance / np.maximum(luminance, 1e-6), 0, 1)
        hazy = image * (1 - glow_strength * glow_fraction[..., None])
    else:
        hazy = image - glow_strength * glow
    guide = cv2.cvtColor(hazy, cv2.COLOR_RGB2GRAY)
    atmosphere = _atmospheric_light(hazy, guide, block=atmosphere_block)
    normalized_dark = np.min(hazy / atmosphere, axis=2)
    dark_prior = cv2.erode(normalized_dark, np.ones((15, 15), dtype=np.uint8))
    rough = 1 - haze_strength * np.clip(dark_prior, 0, 1)
    transmission = np.clip(_guided_filter(guide, rough, 20, 0.0025), min_transmission, 1)
    scene = (hazy - atmosphere) / transmission[..., None] + atmosphere
    restored = np.clip(scene, 0, 1)
    if protect_shadows:
        restored = _recover_shadows(image, restored, glow)
    return restored, glow, transmission
