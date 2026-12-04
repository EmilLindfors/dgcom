#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# ///
"""The site film's music from a text-to-music model (Google's Lyria 3,
through OpenRouter), scored to the cut's shots.

usage: uv run scripts/blender/promo_music.py FILM.timeline.json OUT_DIR
           [style=lofi|chiptune|documentary] [model=google/lyria-3-pro-preview]
           [seed=N] [takes=1] [first=1] [prompt=FILE]

The key is `OPENROUTER_API_KEY`, from the environment or the repository's
git-ignored `.env`. The prompt (written to OUT_DIR/prompt_takes_A-B.txt;
`prompt=` replaces it) asks for an instrumental track in `style` as long as
the film, its small changes at the shots' times from `promo_video.py`'s
timeline. Takes are numbered from `first`. Lyria 3 Pro
costs $0.08 a song (OpenRouter's model page, 2026-12-03); the prompt names
no person, company or place beyond "the Norwegian coast".

OpenRouter documents audio output for chat completions as streamed base64
PCM16 (`choices[0].delta.audio.data`, with `modalities: ["text", "audio"]`
and `stream: true`); its Lyria page shows only text. So each take is asked
for that way, then without streaming, and whatever audio comes back (in a
delta, a message's `audio`, or a content part) is decoded: a WAV, MP3, FLAC
or Ogg by its header, else PCM16 taken as 48 kHz stereo (Lyria's output
rate). Each take's raw response is kept beside it (`take_N.raw`) to check
against.

What came back (2026-12-03, three takes for the 57 s cut): the stream's
first chunk carries section markers as text (`[[A0]] [[B1]] …`), then one
`delta.audio.data` holds a whole MP3 (44.1 kHz stereo, 192 kb/s) of
63–66 s, which ends with its own fade. Two takes followed the sections
about 4 s later than asked (the pulse in at 12 s for 0:08), in 6 s phrases
at the 80 BPM asked for; one stayed level throughout. `promo_audio.py`'s
`music_start` trims the lead so a take's entries land on the cuts.

Google marks Lyria's output with SynthID, an inaudible watermark that says
it was generated.
"""

import base64
import json
import os
import sys
import urllib.error
import urllib.request
import wave
from pathlib import Path

URL = "https://openrouter.ai/api/v1/chat/completions"

# The styles (`style=`). The first takes, asked for a cinematic, building
# score, came back too dramatic for a factual film ("a bit cringe",
# 2026-12-03); so did a "documentary" brief, if less: the film asks for
# something lighter, lo-fi or 8-bit. Each style: what it is, and what it
# must not be.
STYLES = {
    "lofi": (
        "an instrumental lo-fi hip hop (chillhop) beat: relaxed, warm and unassuming. A mellow electric piano "
        "playing soft jazzy chords, a round muted bass, laid-back dusty drums with a light swing, a little vinyl "
        "crackle and tape warble. About 75 BPM",
        "Not dramatic and not cinematic: no build-ups, no risers, no crescendos, no strings, no big finish; the "
        "same easy groove all the way through",
    ),
    "chiptune": (
        "an instrumental 8-bit chiptune, as an old game console's sound chip plays it: a square-wave lead, a "
        "triangle-wave bass and noise-channel percussion. Light, friendly and a little playful, like a calm "
        "menu or overworld theme. About 100 BPM",
        "Not heroic and not epic: no fanfares, no battle-music intensity, no key changes upward, no big finish; "
        "an easy loop at an even level",
    ),
    "documentary": (
        "understated background music, like the music under a science documentary: felt piano, a soft pad, "
        "perhaps light guitar, at an even, low-to-medium level. About 75 BPM",
        "Not cinematic and not epic: no trailer-style build-ups, no crescendos, no swelling strings, no big "
        "drums, no grand finale",
    ),
}

# Small changes at the cuts only (the take that stayed level was liked
# best of the first three)
MOODS = {
    "aerial": "start quietly, a few notes only",
    "current": "the groove comes in, easy and steady",
    "collar": "carry on as before",
    "school": "the drums drop out and the rest sounds muffled, as if heard from under water",
    "nets": "the groove returns, no louder than before",
    "outro": "end simply: the groove stops and a last soft chord fades out",
}


def api_key():
    key = os.environ.get("OPENROUTER_API_KEY")
    env = Path(__file__).resolve().parents[2] / ".env"
    if not key and env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            k, _, v = line.partition("=")
            if k.strip() == "OPENROUTER_API_KEY":
                key = v.strip().strip('"').strip("'")
    if not key:
        raise SystemExit("no OPENROUTER_API_KEY in the environment or in .env")
    return key


def mmss(seconds):
    return f"{int(seconds // 60)}:{int(round(seconds % 60)):02d}"


def prompt_for(timeline, style="lofi"):
    what, never = STYLES[style]
    fps = timeline["fps"]
    total = timeline["frames"] / fps
    shots = timeline["shots"]
    # each section from the middle of the cross-fade into its shot
    cuts = [0.0] + [(s["start"] + timeline["fade"] / 2) / fps for s in shots[1:]] + [total]
    parts = [f"{mmss(a)} to {mmss(b)}: {MOODS.get(s['shot'], 'continue')}" for s, a, b in zip(shots, cuts, cuts[1:])]
    return (
        f"Instrumental only: no vocals, no lyrics, no spoken words. {round(total)} seconds of {what}, under a "
        f"short, factual film about the tidal currents around a fish farm on the Norwegian coast. {never}. "
        "The changes are small:\n" + "\n".join(parts)
    )


def kind(b):
    if b[:4] == b"RIFF":
        return "wav"
    if b[:3] == b"ID3" or (len(b) > 1 and b[0] == 0xFF and (b[1] & 0xE0) == 0xE0):
        return "mp3"
    if b[:4] == b"fLaC":
        return "flac"
    if b[:4] == b"OggS":
        return "ogg"
    return "pcm"


def find_audio(obj, found):
    """Base64 audio anywhere in a response: `audio.data`, data URLs, or
    content parts of an audio type."""
    if isinstance(obj, dict):
        audio = obj.get("audio")
        if isinstance(audio, dict) and isinstance(audio.get("data"), str):
            found.append(audio["data"])
        for k in ("input_audio", "output_audio", "audio_url"):
            v = obj.get(k)
            if isinstance(v, dict):
                d = v.get("data") or v.get("url")
                if isinstance(d, str):
                    found.append(d.split(",", 1)[1] if d.startswith("data:") else d)
        for k, v in obj.items():
            if k != "audio":
                find_audio(v, found)
    elif isinstance(obj, list):
        for v in obj:
            find_audio(v, found)
    return found


def text_of(obj, out):
    if isinstance(obj, dict):
        for k in ("content", "text", "transcript"):
            v = obj.get(k)
            if isinstance(v, str):
                out.append(v)
        for v in obj.values():
            text_of(v, out)
    elif isinstance(obj, list):
        for v in obj:
            text_of(v, out)
    return out


def ask(key, body, raw_path):
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    chunks, texts = [], []
    try:
        with urllib.request.urlopen(req, timeout=600) as r, open(raw_path, "wb") as raw:
            if body.get("stream"):
                for line in r:
                    raw.write(line)
                    line = line.decode("utf-8", "replace").strip()
                    if not line.startswith("data:") or line == "data: [DONE]":
                        continue
                    try:
                        ev = json.loads(line[5:])
                    except json.JSONDecodeError:
                        continue
                    find_audio(ev, chunks)
                    text_of(ev.get("choices", []), texts)
            else:
                data = r.read()
                raw.write(data)
                ev = json.loads(data)
                find_audio(ev, chunks)
                text_of(ev.get("choices", []), texts)
    except urllib.error.HTTPError as e:
        msg = e.read().decode("utf-8", "replace")
        Path(raw_path).write_text(msg, encoding="utf-8")
        print(f"  HTTP {e.code}: {msg[:300]}")
        return None, ""
    return b"".join(base64.b64decode(c) for c in chunks), "".join(texts)


def main(argv):
    flags = [a for a in argv if "=" not in a]
    opts = dict(a.split("=", 1) for a in argv if "=" in a)
    timeline = json.loads(Path(flags[0]).read_text())
    out = Path(flags[1])
    out.mkdir(parents=True, exist_ok=True)
    style = opts.get("style", "lofi")
    prompt = Path(opts["prompt"]).read_text(encoding="utf-8") if "prompt" in opts else prompt_for(timeline, style)
    first, takes = int(opts.get("first", 1)), int(opts.get("takes", 1))
    (out / f"prompt_takes_{first}-{first + takes - 1}.txt").write_text(prompt, encoding="utf-8")
    print(prompt)
    key = api_key()
    model = opts.get("model", "google/lyria-3-pro-preview")
    for take in range(first, first + takes):
        body = {"model": model, "messages": [{"role": "user", "content": prompt}], "modalities": ["text", "audio"]}
        if "seed" in opts:
            body["seed"] = int(opts["seed"]) + take - 1
        audio = None
        for stream in (True, False):
            print(f"take {take}: asking {model}, {'streamed' if stream else 'whole'}", flush=True)
            audio, text = ask(key, {**body, "stream": stream}, out / f"take_{take}{'' if stream else '_whole'}.raw")
            if audio:
                break
            if text:
                print(f"  text only: {text[:300]}")
        if not audio:
            print(f"take {take}: no audio came back; the raw responses are in {out}")
            continue
        k = kind(audio)
        path = out / f"take_{take}.{k if k != 'pcm' else 'wav'}"
        if k == "pcm":
            with wave.open(str(path), "wb") as w:
                w.setnchannels(2)
                w.setsampwidth(2)
                w.setframerate(48000)
                w.writeframes(audio)
            print(f"take {take}: {len(audio) / 4 / 48000:.1f} s if 48 kHz stereo PCM16 -> {path}")
        else:
            path.write_bytes(audio)
            print(f"take {take}: {k}, {len(audio) / 1e6:.1f} MB -> {path}")


if __name__ == "__main__":
    main(sys.argv[1:])
