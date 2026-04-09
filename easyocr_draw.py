#!/usr/bin/env python
"""Run EasyOCR and save an output image with detected boxes + text.

Usage:
    python easyocr_draw.py --image path/to/image.jpg --output out.jpg --lang en
"""

import argparse
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import easyocr


def draw_ocr_result(image, result, text_color=(0, 255, 0), box_color=(0, 255, 0), thickness=2,
                    font_size=20, font_path=None):
    """Draw OCR result (boxes + text) on an image (BGR)."""

    # Convert to RGB PIL Image for better unicode support when drawing text
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil_img)

    # Use a truetype font for adjustable size when available
    font = None
    if font_path:
        try:
            font = ImageFont.truetype(font_path, font_size)
        except Exception:
            font = None

    if font is None:
        try:
            # Try a common system font if available
            font = ImageFont.truetype("arial.ttf", font_size)
        except Exception:
            try:
                font = ImageFont.load_default()
            except Exception:
                font = None

    for (box, text, conf) in result:
        pts = np.array(box).astype(np.int32).reshape((-1, 2))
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
    parser.add_argument("--output", "-o", default="out.jpg", help="Path to save output image file (or directory)")
    parser.add_argument("--output-dir", default=r"D:\TestAI\Datatrain", help="Directory to save output image (default: D:\\TestAI\\Datatrain)")
    parser.add_argument("--lang", "-l", nargs="+", default=["en"], help="Language list (e.g. en ch_sim)")
    parser.add_argument("--gpu", action="store_true", help="Use GPU (if available)")
    parser.add_argument("--detail", type=int, choices=[0, 1], default=1, help="Output detail level")
    parser.add_argument("--show", action="store_true", help="Show the annotated image after processing")
    parser.add_argument("--font-size", type=int, default=20, help="Font size for drawn text")
    parser.add_argument("--font-path", default=None, help="TTF font path to use for rendering text")
    parser.add_argument("--no-save", action="store_true", help="Do not save the output image file")
    args = parser.parse_args()

    reader = easyocr.Reader(args.lang, gpu=args.gpu)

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

    if args.detail == 0:
        print("Result:", result)
        return

    out_img = draw_ocr_result(
        image,
        result,
        font_size=args.font_size,
        font_path=args.font_path,
    )

    if not args.no_save:
        output_dir = args.output_dir
        os.makedirs(output_dir, exist_ok=True)

        # If output points to a directory (or ends with os.sep), build output filename.
        if os.path.isdir(args.output) or args.output.endswith(os.sep) or args.output.endswith("/"):
            base_name = os.path.basename(args.image)
            name, ext = os.path.splitext(base_name)
            out_path = os.path.join(output_dir, f"{name}_out{ext}")
        else:
            out_path = os.path.join(output_dir, args.output) if not os.path.isabs(args.output) else args.output

        cv2.imwrite(out_path, out_img)
        print(f"Saved output to {out_path}")

    if args.show:
        try:
            cv2.imshow("EasyOCR result", out_img)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        except cv2.error as e:
            print("Không thể hiển thị ảnh do OpenCV không có hỗ trợ GUI (cv2.imshow).")
            print("Nếu bạn đang dùng opencv-python-headless, hãy cài opencv-python để bật GUI:")
            print("  pip install opencv-python")
            print("Hoặc chạy trên môi trường có giao diện đồ họa (Windows/Mac/Linux có X11).\n")
            print(f"Chi tiết lỗi: {e}")


if __name__ == "__main__":
    main()
