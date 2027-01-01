"""Sounds that go on: rain, wind, sand. And thunder, which does not.

A bed is a loop without a seam, rendered once on a thread and held on a channel of its own;
its level glides to what it was last told. A bed nobody has asked for in `STALE` seconds
fades out, so a game that stops to a menu need not say so.

    beds = Beds(volume=lambda: 0.9)
    beds.set("rain", 0.6)
    beds.update()               # often
"""

from __future__ import annotations

import threading
import time

import numpy as np

from .dsp import _band_noise
from .sfx import _mix, _place, recipe

#: name -> (fn(sr, rng) -> samples x 2, level in dB RMS over the whole loop)
LOOPS: dict = {}
STALE = 3.0


def loop(name: str, level: float):
    def deco(fn):
        LOOPS[name] = fn, level
        return fn
    return deco


def render_loop(name: str, sr: int = 44100, rng=None) -> np.ndarray:
    fn, level = LOOPS[name]
    rng = rng if rng is not None else np.random.default_rng()
    x = np.stack([fn(sr, rng), fn(sr, rng)], axis=1)        # (each ear its own)
    return (x * 10 ** (level / 20) / np.sqrt(np.mean(x ** 2))).astype(np.float32)


# ── What goes round without a seam ───────────────────────────────────────────
# Noise shaped by its spectrum is already a ring (`_band_noise`); whatever swells it has to
# go round a whole number of times, and a drop near the end rings on at the beginning.


def _noise(n, sr, lo, hi, rng):
    x = _band_noise(n, sr, lo, hi, rng)
    return x / np.sqrt(np.mean(x ** 2))


def _swell(n, rng, times=(1, 2, 3, 5), depth=0.5):
    """1, give or take `depth`, wandering, and where it began when it ends."""
    a = 2 * np.pi * np.arange(n) / n
    w = sum(rng.uniform(.5, 1) * np.sin(a * k + rng.uniform(0, 6.28)) for k in times)
    return 1 + depth * w / np.abs(w).max()


def _drops(n, sr, each_second, lo, hi, decay, rng, pitched=0.5):
    """Small things landing: each a tick of noise with some pitch in it, few loud, most not."""
    out = np.zeros(n)
    for f in np.geomspace(lo, hi, 9):
        hits = np.zeros(n)
        count = rng.poisson(each_second * n / sr / 9)
        hits[rng.integers(0, n, count)] = rng.pareto(2.6, count).clip(0, 8) * rng.choice((-1, 1), count)
        t = np.arange(int(sr * decay * 7)) / sr
        ping = pitched * np.sin(2 * np.pi * f * t) + (1 - pitched) * rng.standard_normal(len(t))
        k = np.zeros(n)
        k[:len(t)] = ping * np.exp(-t / decay) * np.minimum(1, t / .0004)
        out += np.fft.irfft(np.fft.rfft(hits) * np.fft.rfft(k), n)
    return out / np.sqrt(np.mean(out ** 2))


def _soften(x, sr, hi):
    """Less and less of it above `hi`: what falls on earth does not hiss as metal does."""
    f = np.fft.rfftfreq(len(x), 1 / sr)
    return np.fft.irfft(np.fft.rfft(x) / (1 + (f / hi) ** 2), len(x))


@loop("rain", level=-33)
def rain(sr, rng):
    """Steady light rain on soft ground: drops you can nearly count, over a hush."""
    n = 11 * sr
    near = _drops(n, sr, 70, 900, 4200, .006, rng, .55)
    many = _drops(n, sr, 900, 2000, 7000, .0025, rng, .25)
    return _soften(.7 * near + .6 * many + .6 * _noise(n, sr, 700, 4500, rng) * _swell(n, rng, depth=.15), sr, 3200)


@loop("rain_hard", level=-25)
def rain_hard(sr, rng):
    """A downpour: a roar with a body to it, and the splash of it on standing water."""
    n = 13 * sr
    return (_noise(n, sr, 500, 5200, rng) * _swell(n, rng, depth=.18)
            + .55 * _noise(n, sr, 130, 700, rng) * _swell(n, rng, depth=.3)
            + .55 * _drops(n, sr, 1500, 700, 5000, .004, rng, .35))


@loop("wind_low", level=-27)
def wind_low(sr, rng):
    """The weight of the wind: it pushes more than it sounds."""
    n = 17 * sr
    return (_noise(n, sr, 60, 330, rng) * _swell(n, rng, (2, 3, 5, 8), .45)
            + .35 * _noise(n, sr, 260, 1100, rng) * _swell(n, rng, (1, 4, 7), .6))


@loop("wind_howl", level=-29)
def wind_howl(sr, rng):
    """The wind finding an edge: a hollow note that climbs and sinks."""
    n = 19 * sr
    out = np.zeros(n)
    for base, much in ((420, 1.0), (690, .5)):
        at = np.log(base) + .34 * (_swell(n, rng, (2, 3, 5), 1.0) - 1)
        for f in np.geomspace(base * .6, base * 1.75, 11):
            out += much * _noise(n, sr, f * .96, f * 1.04, rng) * np.exp(-((at - np.log(f)) ** 2) / (2 * .07 ** 2))
    return out * _swell(n, rng, (2, 5, 7), .55) + .06 * np.std(out) * _noise(n, sr, 300, 2500, rng)


@loop("sand", level=-31)
def sand(sr, rng):
    """Grains by the thousand, hissing over the ground and past the ears."""
    n = 11 * sr
    return _soften(_noise(n, sr, 2000, 7000, rng) * _swell(n, rng, (3, 5, 9, 14), .5)
                   + .6 * _drops(n, sr, 2600, 2400, 7000, .0015, rng, .1) * _swell(n, rng, (2, 7, 11), .5), sr, 5500)


@recipe("thunder", level=-15)
def thunder(sr, rng, near=0.5):
    """`near` 1: a tearing crack, then the roll. 0: only the roll, low and long, from far away."""
    secs = 7.5 - 2.0 * near
    n = int(sr * secs)
    t = np.arange(n) / sr
    # The roll: the far end of the bolt is heard last, and it comes in lumps.
    env = np.zeros(n)
    for _ in range(int(9 + 4 * near)):
        at = rng.uniform(0, secs * .62) ** 1.15 * (1 - .25 * near)
        rise, fall = rng.uniform(.05, .35) * (1.6 - near), rng.uniform(.35, 1.1)
        d = t - at
        env += rng.uniform(.3, 1) * np.where(d < 0, 0, np.minimum(1, d / rise)) * np.exp(-np.maximum(0, d - rise) / fall) \
            * np.exp(-at * (.35 + .25 * near))
    top = 170 + 480 * near ** 1.5
    roll = _band_noise(n, sr, 42, top, rng)
    roll = roll / np.std(roll) * env / env.max()
    grit = _band_noise(n, sr, 120, top * 3.2, rng)
    roll += (.18 + .30 * near) * grit / np.std(grit) * (env / env.max()) ** 1.7
    out = roll * np.minimum(1, t / (.02 + .5 * (1 - near) ** 2)) * np.clip((secs - t) / 1.2, 0, 1)
    if near > .35:
        crack = np.zeros(int(sr * 1.1))
        for i, at in enumerate(np.cumsum(rng.uniform(.012, .075, 7))):
            m = int(sr * .5)
            clap = _band_noise(m, sr, 160, 2600 + 4200 * near, rng)
            clap *= np.exp(-np.arange(m) / sr / rng.uniform(.03, .10)) / np.std(clap)
            _place(crack, clap, at * sr, rng.uniform(.5, 1) * .86 ** i)
        out = _mix(out, 4.2 * (near - .35) / .65 * crack)
    return np.tanh(out * .55)


# ── Held, on channels of their own ───────────────────────────────────────────


class Beds:
    def __init__(self, first: int = 1, volume=lambda: 1.0, glide: float = 0.9):
        """`first`: the first of `len(LOOPS)` mixer channels to keep. `glide`: seconds to get there."""
        import pygame

        self.pg, self.volume, self.glide = pygame, volume, glide
        self.sr, _size, self.chans = pygame.mixer.get_init()[:3]
        last = first + len(LOOPS)
        if pygame.mixer.get_num_channels() < last + 16:
            pygame.mixer.set_num_channels(last + 16)
        pygame.mixer.set_reserved(last)             # (and the music's, before them)
        self._channel = {name: pygame.mixer.Channel(first + i) for i, name in enumerate(LOOPS)}
        self._sound: dict = {}                      # name -> Sound, or None while it is made
        self.want: dict = {}                        # name -> (level, pan, when it was last said)
        self.now: dict = {}                         # name -> (level, pan) as it is heard
        self._t = time.monotonic()

    def set(self, name: str, level: float, pan: float = 0.0) -> None:
        if name not in LOOPS:
            raise ValueError(f"unknown bed {name!r}; have {list(LOOPS)}")
        self.want[name] = max(0.0, min(1.5, level)), max(-1.0, min(1.0, pan)), time.monotonic()
        if level > 0 and name not in self._sound:
            self._sound[name] = None
            threading.Thread(target=self._make, args=(name,), name="drift-bed", daemon=True).start()

    def _make(self, name):
        x = render_loop(name, self.sr)
        x = x.mean(axis=1, keepdims=True) if self.chans == 1 else x
        pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16)
        if self.chans > 2:
            pcm = np.concatenate([pcm, np.zeros((len(pcm), self.chans - 2), np.int16)], axis=1)
        self._sound[name] = self.pg.mixer.Sound(buffer=np.ascontiguousarray(pcm).tobytes())

    def update(self) -> None:
        t = time.monotonic()
        k = 1 - np.exp(-min(.25, t - self._t) / self.glide * 3)
        self._t = t
        for name, (level, pan, said) in self.want.items():
            sound = self._sound.get(name)
            if sound is None:
                continue
            level = 0.0 if t - said > STALE else level
            was, side = self.now.get(name, (0.0, pan))
            v, side = was + (level - was) * k, side + (pan - side) * k
            ch = self._channel[name]
            if level == 0 and v < .004:
                v = 0.0
                if ch.get_busy():
                    ch.stop()
            elif not ch.get_busy():
                ch.play(sound, loops=-1)
            self.now[name] = v, side
            loud = min(1.0, v) * self.volume()
            ch.set_volume(loud * min(1.0, 1 - side), loud * min(1.0, 1 + side))
