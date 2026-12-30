"""Create the reviewed enhanced set with per-image and per-region blending."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


# Per-image starting weights selected from the 30/40/50/60% visual sweep.
IMAGE_ALPHA = {
    "pexels_18740792.jpg": 0.30,
    "pexels_5554046.jpg": 0.38,
    "pexels_6606971.jpg": 0.30,
    "pexels_10033416.jpg": 0.30,
    "pexels_14430856.jpg": 0.30,
    "pexels_17746980.jpg": 0.40,
    "pexels_18441109.jpg": 0.50,
    "pexels_18161452.jpg": 0.40,
    "pexels_30750084.jpg": 0.28,
    "pexels_32693233.jpg": 0.35,
}


def main():
    parser = argparse.ArgumentParser(
        description="Blend more strongly in shadows and protect bright source regions."
    )
    parser.add_argument("--input-dir", default="data/test_data")
    parser.add_argument("--enhanced-dir", default="data/result_Zero_DCE++")
    parser.add_argument("--output-dir", default="data/result_Zero_DCE++_improved")
    parser.add_argument("--alpha", type=float, default=0.35,
                        help="Fallback enhanced-image weight for unlisted images.")
    args = parser.parse_args()
    if not 0 <= args.alpha <= 1:
        parser.error("--alpha must be between 0 and 1")

    input_dir, enhanced_dir, output_dir = map(
        Path, (args.input_dir, args.enhanced_dir, args.output_dir)
    )
    files = sorted(path for path in enhanced_dir.rglob("*") if path.is_file())
    if not files:
        parser.error(f"No enhanced images found in {enhanced_dir}")

    processed = 0
    for enhanced_path in files:
        relative_path = enhanced_path.relative_to(enhanced_dir)
        original_path = input_dir / relative_path
        if not original_path.is_file():
            print(f"Skipping; original not found: {original_path}")
            continue

        with Image.open(original_path) as image:
            original = image.convert("RGB")
        with Image.open(enhanced_path) as image:
            enhanced = image.convert("RGB")
        if original.width < enhanced.width or original.height < enhanced.height:
            raise ValueError(f"Enhanced image is larger than its original: {relative_path}")
        original = original.crop((0, 0, enhanced.width, enhanced.height))

        base_alpha = IMAGE_ALPHA.get(relative_path.name, args.alpha)
        if relative_path.name == "pexels_5554046.jpg":
            # This scene gains a strong red cast in RGB blending; use only model
            # luminance and preserve the source chroma for this one image.
            original_lab = original.convert("LAB")
            enhanced_lab = enhanced.convert("LAB")
            original_l = np.asarray(original_lab.getchannel("L"), dtype=np.float32) / 255.0
            enhanced_l = np.asarray(enhanced_lab.getchannel("L"), dtype=np.float32) / 255.0
            highlight = np.clip((original_l - 0.28) / 0.60, 0.0, 1.0) ** 1.5
            alpha_map = base_alpha * (1.0 - 0.80 * highlight)
            output_l = np.clip(original_l + alpha_map * (enhanced_l - original_l), 0, 1)
            output_l = Image.fromarray(np.round(output_l * 255).astype(np.uint8)).convert("L")
            result = Image.merge(
                "LAB",
                (output_l, original_lab.getchannel("A"), original_lab.getchannel("B")),
            ).convert("RGB")
        else:
            original_rgb = np.asarray(original, dtype=np.float32) / 255.0
            enhanced_rgb = np.asarray(enhanced, dtype=np.float32) / 255.0
            luma = original_rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
            highlight = np.clip((luma - 0.35) / 0.55, 0.0, 1.0) ** 1.5
            # Keep 25% of the base enhancement weight in bright source regions.
            alpha_map = base_alpha * (1.0 - 0.75 * highlight)
            result_array = np.clip(
                original_rgb + alpha_map[..., None] * (enhanced_rgb - original_rgb), 0, 1
            )
            result = Image.fromarray(np.round(result_array * 255).astype(np.uint8), mode="RGB")

        destination = output_dir / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        save_options = {"quality": 95} if destination.suffix.lower() in {".jpg", ".jpeg"} else {}
        result.save(destination, **save_options)
        processed += 1
        print(f"{relative_path}: base alpha={base_alpha:.2f}")

    print(f"Saved {processed} reviewed images to {output_dir}")


if __name__ == "__main__":
    main()
