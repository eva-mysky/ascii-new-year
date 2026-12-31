#!/usr/bin/env python3
"""Render the show to a 1080x1350 video, a GIF or a single PNG."""
import inspect
import io
import keyword
import sys
import tokenize
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from fireworks import DURATION, RAMP, Sky, check, options, show

W, H = 1080, 1350
CELL_W, CELL_H = 6, 11
COLS, ROWS = W // CELL_W, 82
SKY_H = ROWS * CELL_H
FONTS = ["/System/Library/Fonts/Menlo.ttc", "DejaVuSansMono.ttf",
         "C:/Windows/Fonts/consola.ttf"]
INK, DIM, PANEL = (222, 226, 240), (92, 98, 124), (17, 19, 31)
TONES = {"kw": (255, 122, 144), "call": (122, 190, 255), "const": (255, 200, 110)}


def font(size):
    for path in FONTS:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    sys.exit("No monospace font found. Add a path to FONTS in render.py.")


def glyphs():
    """Every RAMP character as a small brightness map."""
    f, out = font(10), []
    for ch in RAMP:
        im = Image.new("L", (CELL_W, CELL_H))
        ImageDraw.Draw(im).text((0, -1), ch, 255, font=f)
        out.append(np.asarray(im) / 255.0)
    return np.stack(out)


def draw_sky(atlas, chars, color):
    ink = atlas[chars][..., None] * color[:, :, None, None, :]
    img = ink.transpose(0, 2, 1, 3, 4).reshape(SKY_H, W, 3)
    solid = Image.fromarray((color * (chars > 0)[..., None] * 255).astype(np.uint8))
    glow = solid.filter(ImageFilter.GaussianBlur(1.6)).resize((W, SKY_H), Image.BICUBIC)
    img = img * 1.25 + np.asarray(glow) / 255 * 0.42 + np.array((4, 5, 12)) / 255
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def highlight(source):
    """(character, colour) pairs per line, using Python's own tokenizer."""
    lines = [[[c, INK] for c in line] for line in source.splitlines()]
    tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    for tok, after in zip(tokens, tokens[1:]):
        if tok.type != tokenize.NAME:
            continue
        tone = ("kw" if keyword.iskeyword(tok.string) else
                "call" if after.string == "(" else
                "const" if tok.string.isupper() else None)
        if tone:
            row, col = tok.start
            for i in range(col, tok.end[1]):
                lines[row - 1][i][1] = TONES[tone]
    return lines


class Editor:
    """The panel that types out the source of show()."""

    def __init__(self):
        source, self.first = inspect.getsourcelines(show)
        self.lines = highlight("".join(source))
        self.total = sum(len(line) + 1 for line in self.lines)
        self.f, self.small = font(21), font(16)
        self.step = self.f.getlength("M")

    def draw(self, t):
        h = H - SKY_H
        im = Image.new("RGB", (W, h), (4, 5, 12))
        d = ImageDraw.Draw(im)
        d.rounded_rectangle((36, 14, W - 36, h - 36), 16, PANEL, (44, 48, 70), 2)
        d.text((64, 29), "fireworks.py", INK, font=self.small)
        d.text((W - 64, 29), "show(sky, t = %05.2f)" % t, TONES["const"],
               font=self.small, anchor="ra")
        d.line((38, 60, W - 38, 60), (44, 48, 70), 2)
        left = int(self.total * min(1, t / (DURATION * 0.80)))
        shown = []
        for i, line in enumerate(self.lines):
            shown.append((self.first + i, line[:left], left <= len(line)))
            left -= len(line) + 1
            if left < 0:
                break
        room = 11
        for i, (number, line, cursor) in enumerate(shown[-room:]):
            y = 74 + i * 29
            d.text((104, y + 4), str(number), DIM, font=self.small, anchor="ra")
            for j, (ch, tone) in enumerate(line):
                d.text((128 + j * self.step, y), ch, tone, font=self.f)
            if cursor or (i == len(shown[-room:]) - 1 and left >= 0):
                if t < DURATION * 0.8 or int(t * 2) % 2 == 0:
                    x = 128 + len(line) * self.step
                    d.rectangle((x + 1, y + 1, x + 3, y + 25), INK)
        return np.asarray(im)


def main():
    p = options(__doc__)
    p.add_argument("-o", "--out", default="fireworks.mp4", help=".mp4, .gif or .png")
    p.add_argument("--fps", type=int, default=None, help="30 for mp4, 10 for gif")
    p.add_argument("--at", type=float, default=10.6, help="moment used for a .png")
    args = p.parse_args()
    check(p, args)
    sky, atlas, editor = Sky(COLS, ROWS, args.old, args.new, args.wish), glyphs(), Editor()

    def picture(t):
        return np.vstack([draw_sky(atlas, *sky.frame(t)), editor.draw(t)])

    kind = Path(args.out).suffix.lower()
    if kind == ".png":
        Image.fromarray(picture(args.at)).save(args.out)
    elif kind == ".gif":
        fps = args.fps or 10
        frames = [Image.fromarray(picture(i / fps)).resize((432, 540), Image.LANCZOS)
                  .quantize(48, dither=Image.Dither.NONE)
                  for i in range(int(DURATION * fps))]
        frames[0].save(args.out, save_all=True, append_images=frames[1:],
                       duration=round(1000 / fps), loop=0, optimize=True)
    elif kind == ".mp4":
        import imageio_ffmpeg
        fps = args.fps or 30
        out = imageio_ffmpeg.write_frames(
            args.out, (W, H), fps=fps, codec="libx264", macro_block_size=2,
            output_params=["-crf", "17", "-preset", "slow", "-movflags", "+faststart"])
        out.send(None)
        for i in range(int(DURATION * fps)):
            out.send(np.ascontiguousarray(picture(i / fps)))
            print("\rframe %d/%d" % (i + 1, DURATION * fps), end="", flush=True)
        out.close()
        print()
    else:
        p.error("--out must end in .mp4, .gif or .png")
    print("saved", args.out)


if __name__ == "__main__":
    main()
