# ASCII New Year

Fireworks made of text characters. A rocket goes up, its sparks spell **2026**, and at midnight the 6 explodes and lands as a 7.

![The sparks of 2026 turning into 2027](docs/preview.gif)

The code being typed in the video is the real `show()` function from [`fireworks.py`](fireworks.py), read from the source file while rendering.

## Run it

```bash
git clone https://github.com/eva-mysky/ascii-new-year.git
cd ascii-new-year
pip install -r requirements.txt
python fireworks.py
```

This plays in the terminal. Use one with 24-bit colour (iTerm2, Windows Terminal, the VS Code terminal) and make the window large. `Ctrl+C` stops it, `--loop` keeps it going.

## Make your own greeting

```bash
python render.py --wish "HAPPY NEW YEAR" -o greeting.mp4
python render.py --old 2027 --new 2028 -o next-year.mp4
```

The output is a 1080×1350 video, the 4:5 portrait size that suits a LinkedIn or Instagram feed. An `-o` name ending in `.gif` or `.png` gives a GIF or a still. The pixel font covers A–Z, 0–9 and `!`.

## How it works

- **No simulation state.** A spark's position is a function of time, so any frame can be computed without the ones before it. Air drag has a closed form: a spark thrown at speed `v` has travelled `v * (1 - exp(-k*t)) / k`.
- **Explosion to digit.** Each spark follows its explosion path and is gradually blended towards one point of a digit. The new digit's sparks start where the old digit's sparks were.
- **Trails.** The same spark is drawn again at slightly earlier times, dimmer each time.
- **Light to characters.** Sparks add colour to a 180×82 grid. The brightness of each cell picks a character from `` .,:;~+=*ox%#&@ ``.
- **Water.** The rows below the skyline mirror the ones above, shifted sideways by a sine wave.

NumPy does the maths, Pillow draws the characters and FFmpeg encodes the video.

## Copyright

© 2026 eva-mysky. Released under the [MIT license](LICENSE).
