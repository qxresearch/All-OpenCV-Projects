"""Replace a green screen with a background image using OpenCV."""

import argparse

import cv2 as cv
import numpy as np


def replace_background(foreground, background):
    """Composite uint8 BGR images, resizing the background to the foreground."""
    for name, image in (("foreground", foreground), ("background", background)):
        if (
            not isinstance(image, np.ndarray)
            or image.ndim != 3
            or image.shape[2] != 3
            or image.size == 0
            or image.dtype != np.uint8
        ):
            raise ValueError(f"{name} must be a non-empty uint8 BGR image")

    height, width = foreground.shape[:2]
    if background.shape[:2] != (height, width):
        background = cv.resize(background, (width, height))

    mask = cv.inRange(foreground, (0, 200, 0), (250, 255, 250))
    return np.where(mask[:, :, None] != 0, background, foreground)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--foreground", required=True, help="image with a green screen")
    parser.add_argument(
        "--background", required=True, help="replacement background image"
    )
    parser.add_argument("--output", required=True, help="destination image filename")
    args = parser.parse_args(argv)

    images = []
    for filename in (args.foreground, args.background):
        image = cv.imread(filename)
        if image is None:
            parser.error(f"could not read image: {filename}")
        images.append(image)

    result = replace_background(*images)
    try:
        written = cv.imwrite(args.output, result)
    except cv.error as error:
        parser.error(f"could not write image: {args.output}: {error}")
    if not written:
        parser.error(f"could not write image: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
