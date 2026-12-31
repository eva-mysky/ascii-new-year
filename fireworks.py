#!/usr/bin/env python3
"""ASCII fireworks that turn the old year into the new one.

    python fireworks.py                    play in the terminal
    python render.py                       render the video

There is no simulation state. Every spark's position is a plain function of
time, so any frame can be drawn on its own, in any order.
"""
import argparse
import shutil
import sys
import time
from dataclasses import dataclass

import numpy as np

RAMP = " .,:;~+=*ox%#&@"      # dim to bright
DURATION = 16.0

LAUNCH, BURST, MIDNIGHT, WISH, FALL = 0.2, 1.7, 5.0, 8.2, 13.0

GOLD = (1.0, 0.74, 0.32)
WHITE = (1.0, 0.95, 0.86)
EMBER = (1.0, 0.42, 0.16)
COLORS = [(1.0, 0.30, 0.38), (0.35, 0.72, 1.0), (0.45, 1.0, 0.62),
          (0.80, 0.48, 1.0), (1.0, 0.62, 0.20), (0.35, 0.95, 0.95)]

# 5x7 pixel font, one row per string
FONT = {
    "0": "01110 10001 10001 10001 10001 10001 01110",
    "1": "00100 01100 00100 00100 00100 00100 01110",
    "2": "01110 10001 00001 00110 01000 10000 11111",
    "3": "11110 00001 00001 01110 00001 00001 11110",
    "4": "00010 00110 01010 10010 11111 00010 00010",
    "5": "11111 10000 11110 00001 00001 10001 01110",
    "6": "01110 10000 10000 11110 10001 10001 01110",
    "7": "11111 00001 00010 00100 01000 01000 01000",
    "8": "01110 10001 10001 01110 10001 10001 01110",
    "9": "01110 10001 10001 01111 00001 00001 01110",
    "A": "01110 10001 10001 11111 10001 10001 10001",
    "B": "11110 10001 10001 11110 10001 10001 11110",
    "C": "01110 10001 10000 10000 10000 10001 01110",
    "D": "11110 10001 10001 10001 10001 10001 11110",
    "E": "11111 10000 10000 11110 10000 10000 11111",
    "F": "11111 10000 10000 11110 10000 10000 10000",
    "G": "01110 10001 10000 10111 10001 10001 01110",
    "H": "10001 10001 10001 11111 10001 10001 10001",
    "I": "01110 00100 00100 00100 00100 00100 01110",
    "J": "00111 00010 00010 00010 00010 10010 01100",
    "K": "10001 10010 10100 11000 10100 10010 10001",
    "L": "10000 10000 10000 10000 10000 10000 11111",
    "M": "10001 11011 10101 10101 10001 10001 10001",
    "N": "10001 11001 10101 10011 10001 10001 10001",
    "O": "01110 10001 10001 10001 10001 10001 01110",
    "P": "11110 10001 10001 11110 10000 10000 10000",
    "Q": "01110 10001 10001 10001 10101 10010 01101",
    "R": "11110 10001 10001 11110 10100 10010 10001",
    "S": "01111 10000 10000 01110 00001 00001 11110",
    "T": "11111 00100 00100 00100 00100 00100 00100",
    "U": "10001 10001 10001 10001 10001 10001 01110",
    "V": "10001 10001 10001 10001 10001 01010 00100",
    "W": "10001 10001 10001 10101 10101 11011 10001",
    "X": "10001 10001 01010 00100 01010 10001 10001",
    "Y": "10001 10001 01010 00100 00100 00100 00100",
    "Z": "11111 00001 00010 00100 01000 10000 11111",
    "!": "00100 00100 00100 00100 00100 00000 00100",
    " ": "00000 00000 00000 00000 00000 00000 00000",
}


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def drift(age, drag):
    """Distance covered by a spark thrown at speed 1 that air slows down."""
    return (1 - np.exp(-drag * age)) / drag


def sphere(n, rng):
    """n directions spread evenly over a ball, seen from the front."""
    z = 1 - 2 * (np.arange(n) + 0.5) / n
    turn = np.arange(n) * 2.39996 + rng.uniform(0, 6.28)
    ring = np.sqrt(1 - z * z)
    return np.stack([ring * np.cos(turn), ring * np.sin(turn)], 1)


@dataclass
class Sparks:
    """Sparks that explode from `start` and settle on `target`."""
    start: np.ndarray
    target: np.ndarray
    speed: np.ndarray
    color: np.ndarray
    seed: np.ndarray
    settle: float = 1.7
    halo: np.ndarray = None     # cells darkened behind the finished letters


@dataclass
class Shell:
    at: float
    center: np.ndarray
    speed: np.ndarray
    color: tuple


class Sky:
    """A character grid that light is added to. x and y are both in columns."""

    def __init__(self, cols, rows, old="2026", new="2027", wish="SRETNA NOVA",
                 aspect=11 / 6, seed=7):
        self.cols, self.rows, self.aspect = cols, rows, aspect
        self.rng = np.random.default_rng(seed)
        self.horizon = int(rows * 0.84)
        self.height = self.horizon * aspect
        self.unit = min(cols, self.height * 1.45)
        self.center = np.array([cols / 2, self.height * 0.36])
        self.light = np.zeros((rows, cols, 3))
        self._stars()
        self._city()
        self._letters(old, new, wish)
        self._salvo()

    # ---- setup ----------------------------------------------------------

    def _stars(self):
        n = self.cols * self.horizon // 90
        self.star_at = (self.rng.integers(0, self.horizon, n),
                        self.rng.integers(0, self.cols, n))
        self.star_phase = self.rng.uniform(0, 6.28, n)

    def _city(self):
        rng, tall = self.rng, self.horizon * 0.20
        roof = np.zeros(self.cols, int)
        x = 0
        while x < self.cols:
            w = int(rng.integers(4, 11))
            hill = 0.55 + 0.45 * np.cos((x / self.cols - 0.5) * 9)
            roof[x:x + w] = max(2, tall * (0.25 + 0.5 * hill * rng.random()))
            x += w
        for middle, size in ((0.27, 1.0), (0.31, 1.0), (0.74, 0.8)):  # spires
            c = int(self.cols * middle)
            for d in range(-2, 3):
                if 0 <= c + d < self.cols:
                    roof[c + d] = max(roof[c + d], tall * size * (1 - abs(d) * 0.22))
        r = np.arange(self.rows)[:, None]
        self.city = (r >= self.horizon - roof) & (r < self.horizon)
        lit = rng.random(self.city.shape) < 0.24
        lit[:, ::3] = False
        self.windows = self.city & lit & np.roll(self.city, 1, 0)
        self.window_tint = np.where(rng.random(self.city.shape)[..., None] < 0.8,
                                    (1.0, 0.70, 0.34), (0.55, 0.75, 1.0))

    def _pixels(self, text, width, top, fill, tall=0):
        """Points covering `text`, one array per character."""
        px = width / (len(text) * 6 - 1)
        out = []
        for i, ch in enumerate(text):
            grid = [[int(b) for b in row] for row in FONT[ch].split()]
            ys, xs = np.nonzero(grid)
            step = (np.arange(fill) + 0.5) / fill
            gx, gy = (g.ravel() for g in np.meshgrid(step, step))
            x = (xs[:, None] + gx + i * 6).ravel() * px
            y = (ys[:, None] + gy).ravel() * max(px, tall)
            out.append(np.stack([x + (self.cols - width) / 2, y + top], 1))
        return out

    def _sparks(self, start, target, power, color, settle=1.7):
        n = len(target)
        rays = sphere(80, self.rng)[self.rng.integers(0, 80, n)]
        speed = rays * power * self.rng.uniform(0.35, 1.15, (n, 1))
        halo = np.zeros((self.rows, self.cols), bool)
        c = target[:, 0].astype(int)
        r = (target[:, 1] / self.aspect).astype(int)
        for dr in (-1, 0, 1):
            for dc in (-2, -1, 0, 1, 2):
                halo[np.clip(r + dr, 0, self.rows - 1),
                     np.clip(c + dc, 0, self.cols - 1)] = True
        return Sparks(np.broadcast_to(start, target.shape), target, speed,
                      np.broadcast_to(color, (n, 3)), self.rng.random(n), settle, halo)

    def _letters(self, old, new, wish):
        if len(old) != len(new):
            raise ValueError("the two years need the same number of digits")
        width = self.unit * 0.74
        top = self.center[1] - width * 7 / 23 / 2
        fill = max(2, int(np.ceil(width / 23)))
        a, b = (self._pixels(s, width, top, fill) for s in (old, new))
        same = [x == y for x, y in zip(old, new)]
        pick = lambda parts, keep: np.concatenate(
            [p for p, s in zip(parts, same) if s == keep] or [np.zeros((0, 2))])
        power = self.unit * 0.95
        self.kept = self._sparks(self.center, pick(a, True), power, GOLD)
        self.old = self._sparks(self.center, pick(a, False), power, GOLD)
        target = pick(b, False)
        source = self.old.target
        if len(source):
            start = source[self.rng.integers(0, len(source), len(target))]
        else:
            start = self.center
        tint = np.array(COLORS)[self.rng.integers(0, len(COLORS), len(target))]
        self.new = self._sparks(start, target, power * 1.15, tint, settle=2.0)
        self.flash_at = source.mean(0) if len(source) else self.center

        cell = max(1, int(self.cols * 0.94 // (len(wish) * 6 - 1)))
        width = min(cell * (len(wish) * 6 - 1), self.cols * 0.94)
        letters = self._pixels(wish, width, self.height * 0.60, max(2, cell + 1),
                               tall=self.aspect)     # at least one row per pixel
        self.wish = self._sparks([self.cols / 2, self.height * 0.66],
                                 np.concatenate(letters), self.unit * 0.5, WHITE, 1.4)

    def _salvo(self):
        self.salvo = []
        spots = [(.14, .20), (.86, .16), (.50, .10), (.10, .52), (.91, .50),
                 (.30, .13), (.72, .12), (.17, .36), (.84, .34), (.50, .15)]
        for i in range(17):
            x, y = np.array(spots[i % len(spots)]) + self.rng.uniform(-.03, .03, 2)
            n = int(self.rng.integers(44, 72))
            speed = sphere(n, self.rng) * self.unit * self.rng.uniform(.30, .52)
            self.salvo.append(Shell(6.4 + i * 0.36,
                                    np.array([x * self.cols, y * self.height]),
                                    speed, COLORS[i % len(COLORS)]))

    # ---- drawing --------------------------------------------------------

    def add(self, xy, color, power):
        """Add light to the grid; overlapping sparks get brighter."""
        c = np.floor(xy[:, 0]).astype(int)
        r = np.floor(xy[:, 1] / self.aspect).astype(int)
        ok = (c >= 0) & (c < self.cols) & (r >= 0) & (r < self.horizon)
        glow = np.broadcast_to(color, (len(xy), 3)) * np.reshape(power, (-1, 1))
        np.add.at(self.light, (r[ok], c[ok]), glow[ok])

    def stars(self, t):
        self.light[self.star_at] += (0.10 + 0.07 * np.sin(
            t * 2 + self.star_phase))[:, None] * np.array((0.7, 0.8, 1.0))

    def rocket(self, age):
        flight = BURST - LAUNCH
        if not 0 < age < flight + 0.3:
            return
        back = np.arange(26) * 0.016
        p = np.clip((age - back) / flight, 0, 1)
        y = self.height + (self.center[1] - self.height) * (1 - (1 - p) ** 2)
        x = self.center[0] + np.sin(p * 9) * self.unit * 0.006
        fade = np.exp(-back * 8) * (age - back < flight)
        self.add(np.stack([x, y], 1), GOLD, 1.8 * fade)

    def flash(self, age, at=None, size=0.09):
        if not 0 <= age < 0.7:
            return
        at = self.flash_at if at is None else at
        r, c = np.mgrid[:self.horizon, :self.cols]
        d2 = (c - at[0]) ** 2 + (r * self.aspect - at[1]) ** 2
        glow = np.exp(-d2 / (self.unit * size) ** 2) * 2.2 * np.exp(-age * 7)
        glow[glow < 0.05] = 0
        self.light[:self.horizon] += glow[..., None] * np.array(WHITE)

    def sparks(self, s, age, fall):
        """Explode, gather into the target shape, hold, then rain down."""
        if age < 0 or not len(s.target):
            return
        settled = ease((age - s.settle + 0.5) / 0.5) * (1 - ease((age - fall) / 0.8))
        self.light[s.halo] *= 1 - 0.93 * settled
        for k in range(9):                                  # k > 0 is the trail
            a = max(age - k * 0.028, 0)
            thrown = s.start + s.speed * drift(a, 3.2)
            thrown[:, 1] += 5 * a * a
            pull = ease((a - 0.45 - 0.35 * s.seed) / (s.settle - 0.8))[:, None]
            p = thrown + (s.target - thrown) * pull
            down = np.maximum(a - fall - 0.7 * s.seed, 0)
            p[:, 1] += self.unit * 0.42 * (down - drift(down, 1.6))
            moving = max(1 - ease((age - s.settle) / 0.4), float(age > fall))
            if k and not moving:
                break
            twinkle = 0.72 + 0.28 * np.sin(age * 9 + s.seed * 40)
            life = np.exp(-down * (0.7 + 5 * (s.seed * 13 % 1)))
            heat = ease(age / s.settle) ** 3
            color = s.color * (1 - heat) + np.array(GOLD) * heat
            color = color + (np.array(EMBER) - color) * ease(down / 1.8)[:, None]
            self.add(p, color, twinkle * life * (0.95 - 0.35 * moving if k == 0 else
                                               0.26 * moving * 0.80 ** k))

    def peony(self, shell, age):
        if not 0 <= age < 2.2:
            return
        self.flash(age, shell.center, size=0.03)
        for k in range(14):
            a = max(age - k * 0.03, 0)
            p = shell.center + shell.speed * drift(a, 2.6)
            p[:, 1] += self.unit * 0.05 * a * a
            self.add(p, shell.color, 1.3 * np.exp(-age * 1.2) * 0.84 ** k
                     * (1 - ease((age - 1.3) / 0.9)))

    def city_and_water(self, t):
        h = self.horizon
        ambient = np.minimum(self.light[:h].mean((0, 1)), 0.25)
        self.light[self.city] = (0.035, 0.045, 0.08) + ambient * 0.35
        flicker = 0.75 + 0.06 * np.sin(t * 3 + np.arange(self.cols) * 1.7)
        self.light += (self.windows * flicker)[..., None] * self.window_tint
        for r in range(h, self.rows):                       # mirrored in water
            depth = r - h
            source = max(0, h - 1 - int(depth * 2.6))
            wave = int(round(np.sin(t * 2.2 + r * 1.3) * (0.6 + depth * 0.22)))
            ripple = 0.62 + 0.38 * np.sin(np.arange(self.cols) * 0.8 + t * 2 + r * 2.1)
            self.light[r] = (np.roll(self.light[source], wave, 0) * 0.55
                             * ripple[:, None] + (0.004, 0.007, 0.016))

    def frame(self, t):
        """Return (character indices into RAMP, colours 0..1) at time t."""
        self.light[:] = 0
        show(self, t)
        level = 1 - np.exp(-1.5 * self.light.max(2))
        chars = np.clip(np.ceil(level * (len(RAMP) - 1) - 0.35), 0, len(RAMP) - 1)
        hue = self.light / np.maximum(self.light.max(2, keepdims=True), 1e-6)
        hot = np.clip(level - 0.8, 0, 1)[..., None] * 1.6
        color = (hue + (1 - hue) * hot) * (0.28 + 0.72 * level[..., None])
        return chars.astype(int), np.clip(color, 0, 1)


# This is the code typed out in the video.
def show(sky, t):
    sky.stars(t)
    for shell in sky.salvo:
        sky.peony(shell, t - shell.at)

    sky.rocket(t - LAUNCH)
    sky.flash(t - BURST, sky.center)
    sky.sparks(sky.kept, t - BURST, FALL - BURST)

    if t < MIDNIGHT:
        sky.sparks(sky.old, t - BURST, FALL)
    else:
        sky.flash(t - MIDNIGHT)
        sky.sparks(sky.new, t - MIDNIGHT, FALL - MIDNIGHT)
    sky.sparks(sky.wish, t - WISH, FALL - WISH)
    sky.city_and_water(t)


def to_ansi(chars, color):
    rgb = (color * 255).astype(int) // 8 * 8
    lines = []
    for row, tint in zip(chars, rgb):
        line, last = [], None
        for ch, c in zip(row, tint):
            c = tuple(c)
            if ch and c != last:
                line.append("\x1b[38;2;%d;%d;%dm" % c)
                last = c
            line.append(RAMP[ch])
        lines.append("".join(line))
    return "\x1b[H\x1b[48;2;4;5;12m" + "\x1b[K\n".join(lines) + "\x1b[K"


def options(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--old", default="2026", help="year that explodes")
    p.add_argument("--new", default="2027", help="year it turns into")
    p.add_argument("--wish", default="SRETNA NOVA", type=str.upper,
                   help="greeting under the year (A-Z, 0-9, !)")
    return p


def check(p, args):
    unknown = set(args.old + args.new + args.wish) - set(FONT)
    if unknown:
        p.error("the pixel font has no: " + " ".join(sorted(unknown)))
    if len(args.old) != len(args.new) or not args.wish.strip():
        p.error("--old and --new must be equally long and --wish not empty")


def main():
    p = options("ASCII fireworks in the terminal")
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--loop", action="store_true")
    args = p.parse_args()
    check(p, args)
    size = shutil.get_terminal_size((120, 40))
    sky = Sky(size.columns, size.lines, args.old, args.new, args.wish, aspect=2.0)
    sys.stdout.write("\x1b[?1049h\x1b[?25l")
    try:
        start = time.perf_counter()
        while args.loop or time.perf_counter() - start < DURATION:
            now = time.perf_counter()
            sys.stdout.write(to_ansi(*sky.frame((now - start) % DURATION)))
            sys.stdout.flush()
            time.sleep(max(0, 1 / args.fps - (time.perf_counter() - now)))
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write("\x1b[0m\x1b[?25h\x1b[?1049l")


if __name__ == "__main__":
    main()
