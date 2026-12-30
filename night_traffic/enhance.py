"""Run Li–Tan–Brown nighttime dehazing on one image or a folder."""

import argparse
import math
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parent))
    __package__ = "night_traffic"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def read_rgb(path, max_side=0):
    pixels = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if pixels is None:
        raise ValueError(f"Cannot decode image: {path}")
    height, width = pixels.shape[:2]
    if max_side and max(height, width) > max_side:
        ratio = max_side / max(height, width)
        pixels = cv2.resize(
            pixels, (max(1, round(width * ratio)), max(1, round(height * ratio))),
            interpolation=cv2.INTER_AREA,
        )
    return cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB).astype(np.float32) / 255


def write_image(path, rgb):
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = np.uint8(np.rint(np.clip(rgb, 0, 1) * 255))
    if pixels.ndim == 3:
        pixels = cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(path.suffix or ".png", pixels)
    if not ok:
        raise OSError(f"Cannot encode image: {path}")
    encoded.tofile(path)


def _fraction(value):
    value = float(value)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError("Use a value in [0, 1].")
    return value


def _nonnegative(value):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError("Use a finite value of zero or greater.")
    return value


def _dehaze(image, args):
    from .li_tan_brown.code.dehaze import dehaze

    return dehaze(
        image, glow_strength=args.glow_strength, haze_strength=args.haze_strength,
        regularization=args.regularization, gradient_threshold=args.gradient_threshold,
        preserve_color=args.preserve_color, min_transmission=args.min_transmission,
        atmosphere_block=args.atmosphere_block, workers=args.threads,
        protect_shadows=args.protect_shadows,
    )


def _process_image(image, args):
    result, glow, transmission = _dehaze(image, args)
    return result, {"glow": glow, "transmission": transmission}


def _add_suffix(path, suffix):
    return path.with_name(f"{path.stem}_{suffix}.png")


def _write_layers(output, layers):
    for name, image in layers.items():
        write_image(_add_suffix(output, name), image)


def _build_parser():
    parser = argparse.ArgumentParser(
        description="Li–Tan–Brown nighttime haze and glow removal."
    )
    parser.add_argument("input", type=Path, help="An image file or a directory of images.")
    parser.add_argument("-o", "--output", type=Path,
                        help="Output file for one image, or output directory for a folder.")
    parser.add_argument("--max-side", type=int, default=0,
                        help="Resize the input for a preview or faster run.")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--glow-strength", type=_fraction, default=0.65)
    parser.add_argument("--haze-strength", type=_fraction, default=0.65)
    parser.add_argument("--regularization", type=_nonnegative, default=500.0,
                        help="Li–Tan–Brown glow smoothness (lambda).")
    parser.add_argument("--gradient-threshold", type=_nonnegative, default=0.0025,
                        help="Li–Tan–Brown gradient truncation (tau).")
    parser.add_argument("--preserve-color", action="store_true",
                        help="Preserve input chromaticity during glow subtraction.")
    parser.add_argument("--protect-shadows", action="store_true",
                        help="Recover structured shadows after dehazing, with reduced recovery near halos.")
    parser.add_argument("--min-transmission", type=_fraction, default=0.4,
                        help="Transmission floor limiting haze amplification.")
    parser.add_argument("--atmosphere-block", type=int, default=15,
                        help="Atmospheric light grid size in pixels.")
    parser.add_argument("--save-layers", action="store_true",
                        help="Save estimated glow and transmission layers.")
    return parser


def main():
    parser = _build_parser()
    args = parser.parse_args()
    if args.max_side < 0 or args.threads < 1:
        parser.error("Use a nonnegative max side and at least one thread.")
    if args.min_transmission == 0 or args.atmosphere_block < 1:
        parser.error("Use a positive transmission floor and atmospheric grid size.")
    if not args.input.exists():
        parser.error(f"Input does not exist: {args.input}")
    suffix = "dehaze"
    if args.input.is_file():
        if args.output:
            output = args.output
        else:
            output = HERE / "li_tan_brown" / "result" / f"{args.input.stem}_{suffix}.png"
        if output.resolve() == args.input.resolve():
            parser.error("Select an output path different from the input file.")
        image = read_rgb(args.input, args.max_side)
        start = perf_counter()
        result, layers = _process_image(image, args)
        if args.save_layers:
            _write_layers(output, layers)
        write_image(output, result)
        elapsed = (perf_counter() - start) * 1000
        print(f"dehaze | {result.shape[1]}x{result.shape[0]} | {elapsed:.1f} ms | {output}")
        return

    if not args.input.is_dir():
        parser.error(f"Input is neither a file nor a directory: {args.input}")
    output_dir = args.output or HERE / "li_tan_brown" / "result" / "dehaze_runs"
    inputs = sorted(
        path for path in args.input.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        and output_dir.resolve() not in path.resolve().parents
    )
    if not inputs:
        parser.error(f"No supported images found under {args.input}")

    for input_path in inputs:
        relative = input_path.relative_to(args.input)
        output = output_dir / relative.parent / f"{relative.stem}_{suffix}.png"
        image = read_rgb(input_path, args.max_side)
        start = perf_counter()
        result, layers = _process_image(image, args)
        if args.save_layers:
            _write_layers(output, layers)
        write_image(output, result)
        elapsed = (perf_counter() - start) * 1000
        print(f"{input_path.name}: {result.shape[1]}x{result.shape[0]} | {elapsed:.1f} ms | {output}")
    print(f"Processed {len(inputs)} images with Li–Tan–Brown; saved under {output_dir}")


if __name__ == "__main__":
    main()
