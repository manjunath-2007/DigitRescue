"""DigitRescue ML inference, preprocessing, and synthetic corruption pipeline."""

from __future__ import annotations

import base64
import os
from collections.abc import Callable
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from threading import Lock
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from scipy.ndimage import gaussian_filter


DAMAGE_CATALOG: dict[str, dict[str, str]] = {
    "gaussian": {
        "label": "Gaussian noise",
        "classical_filter": "3x3 Gaussian smoothing (sigma auto)",
        "synthetic_spec": "Zero-mean Gaussian noise (sigma = 0.40), clipped to [0, 1]",
    },
    "salt_pepper": {
        "label": "Salt-and-pepper",
        "classical_filter": "3x3 Median filter",
        "synthetic_spec": "15% impulse noise (7.5% black, 7.5% white pixels)",
    },
    "blur": {
        "label": "Blur",
        "classical_filter": "Unsharp masking (sigma = 1.0, weight 1.5 / -0.5)",
        "synthetic_spec": "Gaussian blur (sigma = 1.3)",
    },
    "fading": {
        "label": "Fading",
        "classical_filter": "CLAHE contrast enhancement (clipLimit = 2.0, grid 4x4)",
        "synthetic_spec": "Spatial brightness attenuation (factor 0.32-0.48, smooth field sigma = 4.0)",
    },
    "erasure": {
        "label": "Erasure",
        "classical_filter": "CLAHE contrast enhancement (clipLimit = 2.0, grid 4x4)",
        "synthetic_spec": "2 rectangular zeroed patches (4-6 px) centered on foreground strokes",
    },
    "unknown": {
        "label": "Unknown",
        "classical_filter": "Generic pipeline (Gaussian smoothing sigma = 0.7 + CLAHE clipLimit = 1.5)",
        "synthetic_spec": "Fallback Gaussian noise (sigma = 0.40) when synthetic damage is enabled",
    },
}

_CLAHE_STRONG = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
_CLAHE_MILD = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(4, 4))


@dataclass(frozen=True)
class ModelBundle:
    cnn: Callable[[np.ndarray], np.ndarray]
    autoencoder: Callable[[np.ndarray], np.ndarray]
    cnn_path: Path
    autoencoder_path: Path


def resolve_model_paths(base_dir: Path) -> tuple[Path, Path]:
    """Locate CNN and Autoencoder model files under models/ or project root."""
    extension = ".tflite" if os.getenv("DIGITRESCUE_LITE") == "1" else ".keras"
    candidates = [
        (base_dir / "models" / "digitrescue_cnn.keras", base_dir / "models" / "digitrescue_autoencoder.keras"),
        (base_dir / "digitrescue_cnn.keras", base_dir / "digitrescue_autoencoder.keras"),
    ]
    for cnn_p, ae_p in candidates:
        cnn_p = cnn_p.with_suffix(extension)
        ae_p = ae_p.with_suffix(extension)
        if cnn_p.exists() and ae_p.exists():
            return cnn_p, ae_p

    missing = [str(p.with_suffix(extension)) for p in candidates[0] if not p.exists()]
    raise FileNotFoundError(
        "Required model file(s) missing: " + ", ".join(missing)
    )


def _predictor(path: Path) -> Callable[[np.ndarray], np.ndarray]:
    if path.suffix == ".keras":
        import tensorflow as tf

        model = tf.keras.models.load_model(path, compile=False)
        return lambda batch: model(batch, training=False).numpy()

    from ai_edge_litert.interpreter import Interpreter

    interpreter = Interpreter(model_path=str(path), num_threads=1)
    interpreter.allocate_tensors()
    in_id = interpreter.get_input_details()[0]["index"]
    out_id = interpreter.get_output_details()[0]["index"]
    lock = Lock()

    def predict(batch: np.ndarray) -> np.ndarray:
        outputs = []
        with lock:  # A LiteRT interpreter owns one shared set of tensor buffers.
            for row in batch:
                interpreter.set_tensor(in_id, row[None])
                interpreter.invoke()
                outputs.append(interpreter.get_tensor(out_id))
        return np.concatenate(outputs)

    return predict


def load_models(base_dir: Path) -> ModelBundle:
    """Load the selected inference runtime once at application startup."""
    cnn_path, ae_path = resolve_model_paths(base_dir)
    return ModelBundle(_predictor(cnn_path), _predictor(ae_path), cnn_path, ae_path)


def decode_uploaded_image(raw_bytes: bytes) -> np.ndarray:
    """Decode a bounded PNG or JPEG and honor camera orientation."""
    if not raw_bytes:
        raise ValueError("Uploaded file is empty.")

    try:
        with Image.open(BytesIO(raw_bytes), formats=("PNG", "JPEG")) as source:
            if source.width * source.height > 16_000_000:
                raise ValueError("Image is too large. Crop it to under 16 megapixels.")
            source.thumbnail((2048, 2048))
            img = ImageOps.exif_transpose(source)
            if "A" in img.getbands() or "transparency" in img.info:
                rgba = img.convert("RGBA")
                img = Image.new("RGB", rgba.size, "white")
                img.paste(rgba, mask=rgba.getchannel("A"))
            return np.asarray(img.convert("L"))
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise ValueError("File could not be decoded as a valid PNG or JPEG image.") from exc


def split_number(gray: np.ndarray) -> tuple[list[np.ndarray], bool]:
    """Split a single row on empty columns. Keep disconnected strokes in one column together."""
    border = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
    inverted = bool(np.median(border) > 127)
    ink = 255 - gray if inverted else gray
    if np.ptp(ink) < 15:
        raise ValueError("No clear digits found. Increase the contrast and try again.")
    _, mask = cv2.threshold(ink, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Limit the mask size for phone photos before filtering isolated noise.
    if max(mask.shape) > 1024:
        scale = 1024 / max(mask.shape)
        mask = cv2.resize(mask, (max(1, round(mask.shape[1]*scale)), max(1, round(mask.shape[0]*scale))))
        ink = cv2.resize(ink, (mask.shape[1], mask.shape[0]))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    if n < 2 or areas.max() < 5:
        raise ValueError("No clear digits found. Try a closer crop.")
    keep = np.r_[False, areas >= max(3, areas.max() * 0.035)]
    mask = keep[labels]
    edges = np.flatnonzero(np.diff(np.r_[False, mask.any(axis=0), False]))
    boxes = []
    for left, right in edges.reshape(-1, 2):
        rows = np.flatnonzero(mask[:, left:right].any(axis=1))
        boxes.append((left, right, rows[0], rows[-1]+1))
    height = max(y2-y1 for _, _, y1, y2 in boxes)
    boxes = [b for b in boxes if b[3]-b[2] >= height * 0.35]
    if not 2 <= len(boxes) <= 10 or max(b[2] for b in boxes) >= min(b[3] for b in boxes):
        raise ValueError("Use one row of 2–10 digits with a clear space between each digit.")
    digits = []
    for left, right, top, bottom in boxes:
        roi = np.s_[top:bottom, left:right]
        crop = np.where(mask[roi], ink[roi], 0)
        digits.append(center_digit(crop))
    return digits, inverted


def prepare_digit(gray: np.ndarray) -> tuple[np.ndarray, bool]:
    """
    Normalize a grayscale image to MNIST format (28x28 uint8, white digit on black).

    28x28 MNIST-style inputs pass through without bounding-box cropping or resizing;
    larger images with dark strokes on light backgrounds are inverted, cropped to
    their foreground bounding box, and centered in a 20x20 box inside 28x28.
    """
    img = gray.astype(np.uint8, copy=True)
    border = np.concatenate([img[0, :], img[-1, :], img[:, 0], img[:, -1]])
    inverted = bool(np.mean(border) > 127.0)
    if inverted:
        img = 255 - img

    if img.shape == (28, 28):
        return img, inverted

    _, mask = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    points = cv2.findNonZero(mask)
    if points is None:
        return cv2.resize(img, (28, 28), interpolation=cv2.INTER_AREA), inverted

    x, y, w, h = cv2.boundingRect(points)
    return center_digit(img[y : y + h, x : x + w]), inverted


def center_digit(digit: np.ndarray) -> np.ndarray:
    """Scale a foreground crop to fit a centered 20-pixel box."""
    h, w = digit.shape
    scale = 20.0 / max(w, h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    digit_resized = cv2.resize(digit, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((28, 28), dtype=np.uint8)
    x_offset = (28 - new_w) // 2
    y_offset = (28 - new_h) // 2
    canvas[y_offset : y_offset + new_h, x_offset : x_offset + new_w] = digit_resized
    return canvas


def apply_synthetic_damage(
    image_u8: np.ndarray, damage_type: str, seed: int | None = None, strength: int = 100
) -> tuple[np.ndarray, str]:
    """Blend the original with notebook-strength damage at the requested percentage."""
    applied = "gaussian" if damage_type == "unknown" else damage_type
    if applied not in DAMAGE_CATALOG:
        raise ValueError(f"Unsupported damage type: {damage_type}")

    if not 0 <= strength <= 100:
        raise ValueError("Strength must be between 0 and 100.")
    rng = np.random.default_rng(seed)
    x = image_u8.astype(np.float32) / 255.0

    if applied == "gaussian":
        x = np.clip(x + rng.normal(0.0, 0.4, x.shape), 0.0, 1.0)
    elif applied == "salt_pepper":
        r = rng.random(x.shape)
        x[r < 0.075] = 0.0
        x[(r >= 0.075) & (r < 0.15)] = 1.0
    elif applied == "blur":
        x = gaussian_filter(x, sigma=1.3)
    elif applied == "fading":
        factor = float(rng.uniform(0.32, 0.48))
        smooth = gaussian_filter(rng.random(x.shape), sigma=4.0)
        low = float(smooth.min())
        high = float(smooth.max())
        smooth = (smooth - low) / (high - low + 1e-8)
        x = x * factor * (0.5 + 0.5 * smooth)
    elif applied == "erasure":
        out = image_u8.copy()
        ys, xs = np.nonzero(image_u8 > 80)
        if len(ys) > 0:
            for _ in range(2):
                k = int(rng.integers(len(ys)))
                h = int(rng.integers(4, 7))
                w = int(rng.integers(4, 7))
                top = max(0, int(ys[k]) - h // 2)
                left = max(0, int(xs[k]) - w // 2)
                out[top : top + h, left : left + w] = 0
    if applied != "erasure":
        out = np.clip(x * 255.0, 0.0, 255.0).astype(np.uint8)
    weight = strength / 100
    return cv2.addWeighted(image_u8, 1-weight, out, weight, 0), applied


def preprocess_classical(image_u8: np.ndarray, damage_type: str) -> np.ndarray:
    """Apply classical OpenCV preprocessing branch matching AutoDigit.ipynb Cell 39."""
    img = cv2.resize(image_u8, (28, 28), interpolation=cv2.INTER_AREA)
    if damage_type == "gaussian":
        return cv2.GaussianBlur(img, (3, 3), 0)
    if damage_type == "salt_pepper":
        return cv2.medianBlur(img, 3)
    if damage_type == "blur":
        blurred = cv2.GaussianBlur(img, (0, 0), 1.0)
        return cv2.addWeighted(img, 1.5, blurred, -0.5, 0)
    if damage_type in ("fading", "erasure"):
        return _CLAHE_STRONG.apply(img)
    if damage_type == "unknown":
        smoothed = cv2.GaussianBlur(img, (3, 3), 0.7)
        return _CLAHE_MILD.apply(smoothed)
    raise ValueError(f"Unsupported damage type: {damage_type}")


def summarize_prediction(probs: np.ndarray) -> dict[str, Any]:
    """Return the top three CNN scores for one digit."""
    top_indices = np.argsort(probs)[::-1][:3]
    top_digit = int(top_indices[0])
    return {
        "digit": top_digit,
        "confidence": round(float(probs[top_digit]) * 100.0, 2),
        "top3": [
            {"digit": int(idx), "probability": round(float(probs[idx]) * 100.0, 2)}
            for idx in top_indices
        ],
    }


def encode_png_bytes(image_u8: np.ndarray, upscale: int = 10) -> bytes:
    """Encode a 28x28 uint8 image as crisp nearest-neighbor upscaled PNG bytes."""
    if upscale > 1:
        h, w = image_u8.shape[:2]
        out = cv2.resize(image_u8, (w * upscale, h * upscale), interpolation=cv2.INTER_NEAREST)
    else:
        out = image_u8
    ok, buf = cv2.imencode(".png", out)
    if not ok:
        raise RuntimeError("Failed to encode PNG output.")
    return buf.tobytes()


def encode_png_data_url(image_u8: np.ndarray, upscale: int = 8) -> str:
    """Encode a 28x28 uint8 image as a base64 PNG data URL."""
    b64 = base64.b64encode(encode_png_bytes(image_u8, upscale=upscale)).decode("ascii")
    return f"data:image/png;base64,{b64}"


def run_full_pipeline(
    bundle: ModelBundle,
    raw_bytes: bytes,
    damage_type: str,
    add_synthetic_damage: bool = False,
    seed: int | None = None,
    mode: str = "single",
    strength: int = 100,
) -> dict[str, Any]:
    """Prepare one batch per network for the entire image."""
    if damage_type not in DAMAGE_CATALOG or mode not in ("single", "number"):
        raise ValueError("Unsupported damage type or input mode.")
    gray = decode_uploaded_image(raw_bytes)
    if mode == "number":
        digits, inverted = split_number(gray)
    else:
        digit, inverted = prepare_digit(gray)
        digits = [digit]
    applied = None
    if add_synthetic_damage:
        for i, digit in enumerate(digits):
            digits[i], applied = apply_synthetic_damage(
                digit, damage_type, None if seed is None else seed+i, strength
            )
    originals = np.stack(digits)
    filtered = np.stack([preprocess_classical(d, damage_type) for d in digits])
    inputs = originals[..., None].astype(np.float32) / 255
    restored = bundle.autoencoder(inputs)[..., 0]
    restored = np.clip(restored * 255, 0, 255).astype(np.uint8)
    stages = {"original": originals, "preprocessed": filtered, "restored": restored}
    batch = np.concatenate(list(stages.values()))[..., None].astype(np.float32) / 255
    scores = bundle.cnn(batch).reshape(3, len(digits), 10)
    items = [
        {name: {"image": encode_png_data_url(images[i]), **summarize_prediction(scores[j, i])}
         for j, (name, images) in enumerate(stages.items())}
        for i in range(len(digits))
    ]
    result = {
        "mode": mode, "damage_type": damage_type,
        "damage_label": DAMAGE_CATALOG[damage_type]["label"],
        "classical_filter": DAMAGE_CATALOG[damage_type]["classical_filter"],
        "inverted": inverted, "synthetic_damage_applied": applied,
        "strength": strength if applied else 0,
        "prediction": "".join(str(it["restored"]["digit"]) for it in items),
        "restored_download_bytes": encode_png_bytes(np.hstack(restored)),
    }
    if mode == "single":
        result.update(items[0])  # Preserve the original API contract.
    else:
        result["digits"] = items
    return result
