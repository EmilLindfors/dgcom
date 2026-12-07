#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scipy", "imageio-ffmpeg"]
# ///
"""The site film's sound: an ambience per shot, synthesised here (nothing
recorded or licensed), under an optional music track, put on the film.

usage: uv run scripts/blender/promo_audio.py FILM.mp4 OUT.mp4 FRAMES_DIR MOTION_DIR STREAKS_DIR
           [music=FILE] [music_start=0] [sfx_db=-8] [seed=1] [wav=FILE]

FILM.mp4 is `promo_video.py`'s cut, with its `FILM.timeline.json` (where
each shot sits, in video frames; the cross-fades overlap). FRAMES_DIR holds
the shots' `name.json` (each frame's UTC), MOTION_DIR `motion.json` and
STREAKS_DIR the current shot's `streaks.json`.

The ambiences:
- aerial: wind and the distant sea, the sea nearer as the camera comes down;
- model (the viewer, high over the sound): wind and the distant sea, the sea
  nearer as the view comes down to the farm;
- pens (the viewer over the pen box): the flow following the mean current at
  the pens over the shot's hours (`motion.json`, through each frame's UTC),
  over the sea;
- current: the run's surface current as a flowing hiss, its loudness and
  brightness following the streaks' mean speed frame by frame (the model's
  tide, sped up as the picture is);
- collar: water lapping at the pipes, the sea, a little wind;
- school: under water (a low swell, muffled surface noise, bubbles), with a
  plunge where the picture cuts below the surface;
- nets: under water, its flow following the mean current at the pens over
  the time-lapse (`motion.json`, through each frame's UTC);
- outro: a rise out of the water, then wind and the sea falling away.

Bubbles are Minnaert resonances rising in pitch as they near the surface
(van den Doel, "Physically based models for liquid sounds", ACM TAP 2005):
f(t) = f₀(1 + σt), σ = ξd, damping d = 0.13f₀ + 0.0072f₀^1.5, ξ = 0.1.

The music (`music=`, any format ffmpeg reads) is trimmed from
`music_start` seconds to the film's length and faded out over its last 3 s;
the ambience sits `sfx_db` under it (alone, at 0 dB, without music). The mix
is brought to −16 LUFS (ITU-R BS.1770-4, measured here) by one gain, its few
peaks above −2 dBTP held by a limiter, and encoded (AAC, 192 kb/s) beside
the film's untouched video. An ambience alone comes out quieter: its slaps
and splash stand some 20 dB over its loudness, where −16 LUFS under −2 dBTP
leaves 14, so the gain stops where the limiter takes at most 3.5 dB off a
peak (the music's mix needed 3.4) rather than flatten them.
"""

import json
import subprocess
import sys
import zlib
from datetime import datetime
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from scipy.io import wavfile
from scipy.ndimage import minimum_filter1d, uniform_filter1d
from scipy.signal import butter, fftconvolve, lfilter, resample_poly, sosfilt

SR = 48000
TAU = 2 * np.pi
LUFS = -16.0  # integrated loudness: a usual target online (broadcast's EBU R128 is −23)
CEILING = -2.0  # dBTP before AAC: under −1.5 after it (the encoder added 0.1 dB here)
MAX_CUT = 3.5  # dB the limiter may take off a peak; beyond it the whole mix comes down


# --- signals --------------------------------------------------------------


def colored(rng, n, slope):
    """Noise of n samples with power ∝ f^−slope (0 white, 1 pink, 2 brown),
    unit standard deviation."""
    X = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / SR)
    f[0] = f[1]
    X *= f ** (-slope / 2)
    x = np.fft.irfft(X, n)
    return x / x.std()


def band(x, lo=None, hi=None, order=4):
    if lo and hi:
        sos = butter(order, [lo, hi], "bandpass", fs=SR, output="sos")
    elif lo:
        sos = butter(order, lo, "highpass", fs=SR, output="sos")
    else:
        sos = butter(order, hi, "lowpass", fs=SR, output="sos")
    return sosfilt(sos, x, axis=-1)


def slow(rng, n, every, lo=0.0, hi=1.0):
    """A smooth random control: a new value every `every` s, cosine-eased."""
    pts = rng.uniform(lo, hi, int(n / (every * SR)) + 3)
    t = np.arange(n) / SR / every
    i = np.floor(t).astype(int)
    w = (1 - np.cos(np.pi * (t - i))) / 2
    return pts[i] * (1 - w) + pts[i + 1] * w


def stereo(rng, n, one, width=0.6):
    """Two takes of a mono sound as mid and side."""
    m, s = one(rng, n), one(rng, n)
    return np.stack([m + width * s, m - width * s]) / (1 + width)


def rms_to(x, db):
    r = np.sqrt(np.mean(x**2))
    return x * (10 ** (db / 20) / r) if r > 0 else x


def loudness(x):
    """Integrated loudness of a 48 kHz stereo signal in LUFS (ITU-R
    BS.1770-4): K-weighted (its two biquads at 48 kHz), mean power in 400 ms
    blocks every 100 ms, gated at −70 LUFS, then 10 LU under the mean."""
    assert SR == 48000, "the K-weighting coefficients are for 48 kHz"
    shelf = ([1.53512485958697, -2.69169618940638, 1.19839281085285], [1.0, -1.69065929318241, 0.73248077421585])
    rlb = ([1.0, -2.0, 1.0], [1.0, -1.99004745483398, 0.99007225036621])
    y = lfilter(*rlb, lfilter(*shelf, x, axis=-1), axis=-1)
    c = np.concatenate([np.zeros((y.shape[0], 1)), np.cumsum(y**2, axis=-1)], axis=-1)
    B, step = int(0.4 * SR), int(0.1 * SR)
    i = np.arange(0, y.shape[1] - B + 1, step)
    z = ((c[:, i + B] - c[:, i]) / B).sum(axis=0)
    lk = lambda p: -0.691 + 10 * np.log10(p)
    z = z[lk(np.maximum(z, 1e-20)) > -70]
    return lk(z[lk(z) > lk(z.mean()) - 10].mean())


def true_peak(x):
    """Each sample's peak over the channels, 4× oversampled (BS.1770-4 Annex 2)."""
    up = resample_poly(x, 4, 1, axis=-1)
    return np.abs(up).max(axis=0)[: 4 * x.shape[1]].reshape(-1, 4).max(axis=1)


def true_peak_limit(x, db):
    """Hold the true peak (4× oversampled, BS.1770-4 Annex 2) under `db`
    dBTP: each sample's required gain, its minimum over ±20 ms, averaged
    over 20 ms (never above the required gain, so no overshoot). Returns
    the signal and the deepest cut in dB."""
    need = np.minimum(1.0, 10 ** (db / 20) / np.maximum(true_peak(x), 1e-12))
    if need.min() >= 1.0:
        return x, 0.0
    w = int(0.02 * SR)
    g = uniform_filter1d(minimum_filter1d(need, 2 * w + 1), w)
    return x * g, -20 * np.log10(g.min())


def reverb(x, rng, seconds=1.4, lowpass=2000.0, wet=0.35):
    """A diffuse tail: each channel convolved with decaying, low-passed noise."""
    n = int(seconds * SR)
    t = np.arange(n) / SR
    out = np.empty_like(x)
    for c in range(x.shape[0]):
        ir = band(rng.standard_normal(n), hi=lowpass) * np.exp(-6.9 * t / seconds)
        ir /= np.sqrt(np.sum(ir**2))
        out[c] = fftconvolve(x[c], ir)[: x.shape[1]]
    return (1 - wet) * x + wet * out


def ramp(n, a, b):
    return np.linspace(a, b, n)


# --- sounds ---------------------------------------------------------------


def wind(rng, n):
    def one(rng, n):
        x = colored(rng, n, 1)
        g = slow(rng, n, 2.5, 0.15, 1.0)  # gusts
        return (band(x, hi=350) * (0.6 + 0.4 * g) + 0.5 * band(x, 300, 1800) * g**2) * (0.4 + 0.6 * g)

    return stereo(rng, n, one)


def sea(rng, n):
    """The open sea a few hundred metres off: a wash rising and falling with
    the swell, a little foam on its crests."""

    def one(rng, n):
        t = np.arange(n) / SR
        p1, p2 = rng.uniform(0, TAU, 2)
        swell = 0.55 + 0.3 * np.sin(TAU * t / 8.3 + p1) + 0.15 * np.sin(TAU * t / 11.7 + p2)
        body = band(colored(rng, n, 1.5), 60, 700)
        foam = 0.15 * band(colored(rng, n, 0), 1500, 7000)
        return body * swell + foam * swell**3

    return stereo(rng, n, one)


def bubbles(rng, n, times, f_lo=500.0, f_hi=3000.0, gain=1.0):
    """Minnaert bubbles at `times` (s), each a damped sine rising in pitch."""
    out = np.zeros((2, n))
    for t0 in times:
        f0 = np.exp(rng.uniform(np.log(f_lo), np.log(f_hi)))
        d = 0.13 * f0 + 0.0072 * f0**1.5
        L = int(min(7.0 / d, 0.3) * SR)
        i0 = int(t0 * SR)
        if L < 8 or i0 + L >= n or i0 < 0:
            continue
        t = np.arange(L) / SR
        sigma = 0.1 * d
        s = np.sin(TAU * f0 * (t + 0.5 * sigma * t**2)) * np.exp(-d * t)
        a = gain * rng.uniform(0.3, 1.0) * np.sqrt(f_lo / f0)
        pan = rng.uniform(-0.7, 0.7)
        out[0, i0 : i0 + L] += a * (1 - pan) / 2 * s
        out[1, i0 : i0 + L] += a * (1 + pan) / 2 * s
    return out


def poisson(rng, seconds, rate, t0=0.0):
    k = rng.poisson(rate * seconds)
    return np.sort(t0 + rng.uniform(0, seconds, k))


def lapping(rng, n):
    """Water slapping and sloshing at a floating collar's pipes."""
    out = np.zeros((2, n))
    t = rng.uniform(0, 0.4)
    while t < n / SR - 0.7:
        L = int(rng.uniform(0.3, 0.7) * SR)
        c = rng.uniform(250, 900)
        burst = band(rng.standard_normal(L), c / 2, c * 2.2)
        tt = np.arange(L) / SR
        a = rng.uniform(0.02, 0.07)
        env = np.minimum(tt / a, 1) * np.exp(-np.maximum(tt - a, 0) / rng.uniform(0.08, 0.2))
        s = burst * env * rng.uniform(0.4, 1.0)
        if rng.random() < 0.4:  # the pipe's dull knock
            s += 0.6 * np.sin(TAU * rng.uniform(55, 85) * tt) * np.exp(-tt / 0.12) * np.minimum(tt / 0.005, 1)
        pan = rng.uniform(-0.6, 0.6)
        i0 = int(t * SR)
        out[0, i0 : i0 + L] += (1 - pan) / 2 * s
        out[1, i0 : i0 + L] += (1 + pan) / 2 * s
        t += rng.uniform(0.45, 1.3)
    wash = stereo(rng, n, lambda r, m: band(colored(r, m, 2), 100, 1200))
    gurgle = bubbles(rng, n, poisson(rng, n / SR, 3.0), 300, 1500)
    return rms_to(out, -20) + rms_to(wash, -30) + rms_to(gurgle, -36)


def underwater(rng, n):
    def one(rng, n):
        t = np.arange(n) / SR
        swell = 0.6 + 0.4 * np.sin(TAU * t / 10 + rng.uniform(0, TAU))
        rumble = band(colored(rng, n, 2), 20, 220)
        muffled = 0.12 * band(colored(rng, n, 1), 300, 900)
        return (rumble + muffled) * swell

    bed = rms_to(stereo(rng, n, one), -24)
    bub = rms_to(bubbles(rng, n, poisson(rng, n / SR, 1.5), 600, 3000), -38)
    return reverb(bed + bub, rng, 1.6, 1500, 0.3)


def flow(rng, n, speed, under=False):
    """Moving water whose loudness and brightness follow `speed` (0–1)."""

    def one(rng, n):
        x = colored(rng, n, 1)
        lo, hi = band(x, 80, 500), band(x, 500, 3000)
        if under:
            lo, hi = band(lo, hi=300), band(hi, hi=900)
        return lo * (0.3 + 0.7 * speed) + 0.6 * hi * speed**1.5

    return stereo(rng, n, one) * (0.15 + 0.85 * speed)


def plunge(rng, n, at):
    """The camera going under: a splash, a muffled roar and a burst of bubbles."""
    out = np.zeros((2, n))
    L = int(1.6 * SR)
    i0 = int(at * SR) - int(0.15 * SR)
    t = np.arange(L) / SR
    splash = band(rng.standard_normal((2, L)), 400, 5000) * (np.minimum(t / 0.01, 1) * np.exp(-t / 0.18))
    roar = band(rng.standard_normal((2, L)), 60, 600) * (np.minimum(t / 0.05, 1) * np.exp(-t / 0.6))
    # levels over the 1.6 s; the splash's first 0.2 s carry 89 % of it, 8.5 dB
    # above. With the splash at −14, the roar at −18 and the burst below
    # scaled over the whole film, the plunge peaked 11 dB over everything
    # else (a jolt, and the loudness normalisation compressed the whole mix
    # around it); now about 2 dB over the music's peaks.
    seg = rms_to(splash, -23) + rms_to(roar, -22)
    out[:, i0 : i0 + L] += seg[:, : max(0, min(L, n - i0))]
    # the burst's level over its own 1.5 s (over the whole film it came out
    # 16 dB louder in the burst, and depended on the film's length)
    times = at + rng.exponential(0.4, 60)
    burst = bubbles(rng, n, times, 500, 4000)
    j = slice(int(at * SR), int((at + 1.5) * SR))
    r = np.sqrt(np.mean(burst[:, j] ** 2))
    return out + (burst * 10 ** (-26 / 20) / r if r > 0 else 0)


def surfacing(rng, n, at):
    """Rising out of the water: a swell of noise that breaks at `at`."""
    out = np.zeros((2, n))
    L = int(1.4 * SR)
    i1 = int(at * SR)
    i0 = i1 - L
    t = np.arange(L) / SR
    rise = band(rng.standard_normal((2, L)), 300, 4000) * np.exp(3.0 * (t / t[-1] - 1)) * np.minimum(t / 0.3, 1)
    B = int(0.5 * SR)
    tb = np.arange(B) / SR
    brk = band(rng.standard_normal((2, B)), 800, 6000) * np.exp(-tb / 0.12)
    out[:, max(i0, 0) : i1] += rms_to(rise, -20)[:, max(0, -i0) :]
    out[:, i1 : i1 + B] += rms_to(brk, -18)[:, : max(0, min(B, n - i1))]
    return out


# --- the film -------------------------------------------------------------


def unix(s):
    return datetime.fromisoformat(s).timestamp()


def speeds_current(streaks_dir, count):
    pf = json.loads((Path(streaks_dir) / "streaks.json").read_text())["per_frame"]
    v = np.array([f["mean_speed"] for f in pf][:count])
    return v / v.max()


def speeds_at_pens(frames_dir, motion_dir, name, count):
    """The mean current at the pens through each of a shot's frames (its
    UTC), over the shot's largest."""
    shot = json.loads((Path(frames_dir) / name / f"{name}.json").read_text())["frames"]
    m = json.loads((Path(motion_dir) / "motion.json").read_text())["frames"]
    mu = np.array([unix(f["utc"]) for f in m])
    ms = np.array([np.mean(np.linalg.norm(np.array(f["current"]), axis=1)) for f in m])
    v = np.interp([unix(f["utc"]) for f in shot][:count], mu, ms)
    return v / v.max()


def per_sample(values, n):
    """Per-frame values stretched over n samples, linear between frames."""
    x = np.linspace(0, len(values) - 1, n)
    return np.interp(x, np.arange(len(values)), values)


def draws(seed, name):
    """A random stream of its own for each shot and event: a shot added to
    the cut, or moved, leaves the others' noise (and the slaps and splash
    that set the mix's gain) as they were."""
    return np.random.default_rng([seed, zlib.crc32(name.encode())])


def ambience(timeline, frames_dir, motion_dir, streaks_dir, seed=1):
    fps, fade = timeline["fps"], timeline["fade"]
    total = int(timeline["frames"] / fps * SR)
    mix = np.zeros((2, total))
    shots = timeline["shots"]
    for k, s in enumerate(shots):
        a, b = int(s["start"] / fps * SR), int(s["end"] / fps * SR)
        n = b - a
        count = s["end"] - s["start"]
        name = s["shot"]
        rng = draws(seed, name)
        if name == "aerial":
            bed = rms_to(wind(rng, n), -30) * ramp(n, 1.0, 0.6) + rms_to(sea(rng, n), -26) * ramp(n, 0.35, 1.0)
        elif name == "model":
            bed = rms_to(wind(rng, n), -30) * ramp(n, 1.0, 0.6) + rms_to(sea(rng, n), -27) * ramp(n, 0.5, 1.0)
        elif name == "pens":
            v = per_sample(speeds_at_pens(frames_dir, motion_dir, "pens", count), n)
            bed = rms_to(flow(rng, n, v), -27) + rms_to(sea(rng, n), -33)
        elif name == "current":
            v = per_sample(speeds_current(streaks_dir, count), n)
            bed = rms_to(flow(rng, n, v), -26) + rms_to(wind(rng, n), -36)
        elif name == "collar":
            bed = lapping(rng, n) + rms_to(sea(rng, n), -30) + rms_to(wind(rng, n), -38)
        elif name == "school":
            bed = underwater(rng, n)
        elif name == "nets":
            v = per_sample(speeds_at_pens(frames_dir, motion_dir, "nets", count), n)
            bed = underwater(rng, n) * 0.8 + rms_to(flow(rng, n, v, under=True), -27)
        elif name == "outro":
            bed = rms_to(wind(rng, n), -31) * ramp(n, 0.6, 1.0) + rms_to(sea(rng, n), -27) * ramp(n, 1.0, 0.3)
        else:
            continue
        # equal-power fades over the cross-fades; in from black, out at the end
        f_in = int((fade if k else 12) / fps * SR)
        f_out = int(fade / fps * SR) if k < len(shots) - 1 else int(2.5 * SR)
        env = np.ones(n)
        env[:f_in] = np.sin(np.linspace(0, np.pi / 2, f_in))
        env[n - f_out :] *= np.cos(np.linspace(0, np.pi / 2, f_out))
        mix[:, a:b] += bed * env
        print(f"{name}: {n / SR:.1f} s", flush=True)
    # the camera through the surface, at the middle of those cross-fades
    middle = {s["shot"]: (s["start"] + fade / 2) / fps for s in shots}
    if "school" in middle:
        mix += plunge(draws(seed, "plunge"), total, middle["school"])
    if "outro" in middle:
        mix += surfacing(draws(seed, "surfacing"), total, middle["outro"])
    return mix


def read_audio(path, start, n):
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    raw = subprocess.run([ffmpeg, "-v", "error", "-ss", str(start), "-i", str(path), "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"], capture_output=True, check=True).stdout
    x = np.frombuffer(raw, np.float32).reshape(-1, 2).T.astype(float)
    if x.shape[1] < n:
        print(f"the music is {x.shape[1] / SR:.1f} s, the film {n / SR:.1f} s: silence after it")
        x = np.pad(x, ((0, 0), (0, n - x.shape[1])))
    return x[:, :n]


def main(argv):
    flags = [a for a in argv if "=" not in a]
    opts = dict(a.split("=", 1) for a in argv if "=" in a)
    film, out, frames_dir, motion_dir, streaks_dir = (Path(a) for a in flags)
    timeline = json.loads(film.with_suffix(".timeline.json").read_text())
    sfx = ambience(timeline, frames_dir, motion_dir, streaks_dir, int(opts.get("seed", 1)))
    sfx = band(sfx, lo=25, order=2)  # nothing below hearing
    n = sfx.shape[1]
    if "music" in opts:
        music = rms_to(read_audio(opts["music"], float(opts.get("music_start", 0)), n), -20)
        f_in, f_out = int(0.3 * SR), int(3.0 * SR)
        music[:, :f_in] *= np.linspace(0, 1, f_in)
        music[:, n - f_out :] *= np.linspace(1, 0, f_out) ** 2
        mix = music + rms_to(sfx, -20) * 10 ** (float(opts.get("sfx_db", -8)) / 20)
    else:
        mix = rms_to(sfx, -20)
    # one gain to −16 LUFS, then the few peaks above the ceiling held: the
    # mix's own dynamics stay (ffmpeg's one-pass loudnorm compressed the
    # whole film and still landed 1 LU off). The ceiling leaves room for
    # the AAC encoder's overshoot. The limiter's deepest cut falls dB for dB
    # with the gain, so the gain stops short of −16 LUFS where that cut
    # would pass MAX_CUT.
    before = loudness(mix)
    gain = min(LUFS - before, CEILING + MAX_CUT - 20 * np.log10(true_peak(mix).max()))
    mix *= 10 ** (gain / 20)
    mix, cut = true_peak_limit(mix, CEILING)
    wav = Path(opts.get("wav", out.with_suffix(".wav")))
    wavfile.write(wav, SR, mix.T.astype(np.float32))
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run(
        [ffmpeg, "-y", "-v", "error", "-i", str(film), "-i", str(wav), "-map", "0:v", "-map", "1:a", "-c:v", "copy",
         "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(out)],
        check=True,
    )
    held = f", held under {LUFS:.0f} by its peaks" if gain < LUFS - before else ""
    print(f"mix at {before:.1f} LUFS -> {loudness(mix):.1f}{held} (peaks cut by up to {cut:.1f} dB to {CEILING} dBTP)")
    print(f"{n / SR:.1f} s of sound ({'music and ' if 'music' in opts else ''}ambience) to {out}; the mix in {wav}")


if __name__ == "__main__":
    main(sys.argv[1:])
