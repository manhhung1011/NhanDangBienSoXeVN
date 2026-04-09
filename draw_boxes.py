#!/usr/bin/env python
"""Run EasyOCR and save an output image with detected boxes + text.

Usage:
    python draw_boxes.py --image path/to/image.jpg --output out.jpg --lang en

This script is meant to be run from the root of the repository.
"""

import argparse
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import easyocr


def draw_ocr_result(image, result, text_color=(0, 255, 0), box_color=(0, 255, 0), thickness=2):
    """Draw OCR result (boxes + text) on an image (BGR)."""

    # Convert to RGB PIL Image for better unicode support when drawing text
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil_img)

    try:
        # default font may not support all languages; if you have a TTF file, set it here
        font = ImageFont.load_default()
    except Exception:
        font = None

    for (box, text, conf) in result:
        pts = np.array(box).astype(np.int32).reshape((-1, 2))
        # draw polygon (box)
        pts_list = [tuple(p) for p in pts]
        draw.line(pts_list + [pts_list[0]], fill=box_color, width=thickness)

        # draw text above the top-left corner of the box
        x, y = pts[0]
        if x < 0:
            x = 0
        if y < 0:
            y = 0
        draw.text((x, max(0, y - 15)), text, fill=text_color, font=font)

    # Convert back to BGR for cv2 saving/showing
    out_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    return out_img


def main():
    parser = argparse.ArgumentParser(description="Run EasyOCR and draw bounding boxes on the output image.")
    parser.add_argument("--image", "-i", required=True, help="Path to input image")
    parser.add_argument("--output", "-o", default="out.jpg", help="Path to save output image")
    parser.add_argument("--lang", "-l", nargs="+", default=["en"], help="Language list (e.g. en ch_sim)")
    parser.add_argument("--gpu", action="store_true", help="Use GPU (if available)")
    parser.add_argument("--detail", type=int, choices=[0, 1], default=1, help="Output detail level")
    parser.add_argument("--show", action="store_true", help="Show the annotated image after processing")
    args = parser.parse_args()

    reader = easyocr.Reader(args.lang, gpu=args.gpu)

    # load image via OpenCV (BGR)
    if not os.path.isfile(args.image):
        raise FileNotFoundError(f"File not found: {args.image}")

    image = cv2.imread(args.image)
    if image is None:
        # Fallback to PIL (some image formats are not loaded by OpenCV)
        try:
            pil = Image.open(args.image).convert("RGB")
            image = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
        except Exception as e:
            raise FileNotFoundError(
                f"Unable to load image (cv2 and PIL failed): {args.image}\n" \
                f"Original error: {e}"
            ) from e

    result = reader.readtext(image, detail=args.detail)

    # If detail==0, readtext returns list of strings, so no boxes to draw
    if args.detail == 0:
        print("Result:", result)
        return

    out_img = draw_ocr_result(image, result)
    cv2.imwrite(args.output, out_img)
    print(f"Saved output to {args.output}")

    if args.show:
        cv2.imshow("EasyOCR result", out_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
