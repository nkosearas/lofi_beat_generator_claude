"""Vectorized (numpy + scipy) audio synthesis and lo-fi mastering chain.

Where the original engine rendered every sample with a pure-Python loop, this
version builds each drum hit / note as a numpy array in one shot, which is
roughly two to three orders of magnitude faster and lets the GUI regenerate a
take almost instantly. Tracks are kept as four separate stereo buffers
(drums, chords, bass, melody) plus a shared vinyl-texture layer so the player
can remix mute/level changes live, instead of requiring a full re-render.
"""

import math
import random
import re
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.ndimage import maximum_filter1d

from theory import (
    BASS_CHANNEL,
    CHORD_CHANNEL,
    CLOSED_HAT,
    DRUM_CHANNEL,
    GHOST_SNARE,
    KICK,
    MELODY_CHANNEL,
    OPEN_HAT,
    PPQ,
    SNARE,
    NoteEvent,
    create_arrangement,
)

SAMPLE_RATE = 44100

WINDOWS_RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
    "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
}


def note_frequency(note: int) -> float:
    return 440.0 * (2.0 ** ((note - 69) / 12.0))


def tick_to_sample(tick: int, bpm: int, sample_rate: int = SAMPLE_RATE) -> int:
    seconds = (tick / PPQ) * (60 / bpm)
    return int(seconds * sample_rate)


def clean_mp3_filename(name: str | None, fallback: str) -> str:
    if not name or not name.strip():
        return fallback
    stem = Path(name.strip()).stem
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", stem).strip(" .")
    if not stem or stem.upper() in WINDOWS_RESERVED_NAMES:
        stem = fallback.removesuffix(".mp3")
    return f"{stem}.mp3"


# ---------------------------------------------------------------------------
# Per-event synthesis (all vectorized: one numpy array per hit/note, not a
# per-sample Python loop).
# ---------------------------------------------------------------------------

def _time_axis(n_samples: int, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    return np.arange(n_samples, dtype=np.float64) / sample_rate


def synth_kick(velocity: int, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    length = int(0.52 * sample_rate)
    t = _time_axis(length, sample_rate)
    drop = np.minimum(1.0, t / 0.22)
    freq = 112.0 * (1 - drop) + 47.0 * drop
    phase = 2 * np.pi * np.cumsum(freq) / sample_rate
    body_env = np.exp(-t * 7.2)
    sub_env = np.exp(-t * 4.5)
    transient_env = np.exp(-t * 155.0)

    body = np.sin(phase) * body_env
    sub = 0.38 * np.sin(2 * np.pi * 43 * t) * sub_env
    knock = 0.2 * np.sin(2 * np.pi * 180 * t) * np.exp(-t * 28.0)
    click = 0.08 * transient_env * np.random.uniform(-1, 1, length)

    gain = 0.82 * (velocity / 127)
    return np.tanh((body + sub + knock + click) * 1.35) * gain


_NOISE_PARAMS = {
    "snare": dict(length_s=0.31, gain=0.42, tone_freq=196, decay=15, band=(180, 5200)),
    "ghost": dict(length_s=0.16, gain=0.20, tone_freq=212, decay=24, band=(180, 5200)),
    "open_hat": dict(length_s=0.42, gain=0.15, tone_freq=7600, decay=10, band=(6500, None)),
    "closed_hat": dict(length_s=0.095, gain=0.115, tone_freq=8800, decay=45, band=(7200, None)),
}


def synth_noise_hit(kind: str, velocity: int, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    params = _NOISE_PARAMS[kind]
    length = max(4, int(params["length_s"] * sample_rate))
    t = _time_axis(length, sample_rate)
    velocity_gain = params["gain"] * (velocity / 127)
    tone_freq = params["tone_freq"]
    decay = params["decay"]
    envelope = np.exp(-t * decay)

    noise = np.random.uniform(-1, 1, length)
    low, high = params["band"]
    if high is None:
        sos = signal.butter(2, low, btype="highpass", fs=sample_rate, output="sos")
    else:
        sos = signal.butter(2, [low, min(high, sample_rate / 2 - 100)], btype="bandpass", fs=sample_rate, output="sos")
    shaped = signal.sosfiltfilt(sos, noise) if length > 15 else noise

    if kind in ("snare", "ghost"):
        shell = 0.38 * np.sin(2 * np.pi * tone_freq * t) * np.exp(-t * 18.0)
        transient = 0.24 * np.random.uniform(-1, 1, length) * np.exp(-t * 90.0)
        raw = shell + shaped * 0.9 + transient
        value = np.tanh(raw * 1.15)
    else:
        metallic = (
            0.35 * np.sin(2 * np.pi * tone_freq * t)
            + 0.24 * np.sin(2 * np.pi * tone_freq * 1.37 * t)
            + 0.16 * np.sin(2 * np.pi * tone_freq * 1.71 * t)
        )
        tone = 0.24 * np.sin(2 * np.pi * tone_freq * t)
        raw = shaped * 0.75 + metallic + tone * 0.15
        value = np.tanh(raw * 0.85)

    return value * envelope * velocity_gain


_TONAL_PARAMS = {
    "bass": dict(gain=0.24, attack=0.018, release=0.12, decay_tau=1.5),
    "chords": dict(gain=0.095, attack=0.045, release=0.42, decay_tau=2.8),
    "melody_bell": dict(gain=0.07, attack=0.012, release=0.75, decay_tau=1.5),
    "melody_lead": dict(gain=0.046, attack=0.025, release=0.18, decay_tau=1.5),
    "melody_keys": dict(gain=0.072, attack=0.035, release=0.32, decay_tau=1.5),
}


def synth_tonal(freq: float, velocity: int, note_len_samples: int, instrument: str, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    params = _TONAL_PARAMS.get(instrument, _TONAL_PARAMS["melody_keys"])
    velocity_gain = params["gain"] * (velocity / 127)
    attack_len = max(1, int(params["attack"] * sample_rate))
    release_len = max(1, int(params["release"] * sample_rate))
    note_len = max(1, note_len_samples)
    total = note_len + release_len

    t = _time_axis(total, sample_rate)
    idx = np.arange(total)
    attack_env = np.minimum(1.0, idx / attack_len)
    release_env = np.ones(total)
    tail = idx > note_len
    release_env[tail] = np.maximum(0.0, 1 - (idx[tail] - note_len) / release_len)
    decay = np.exp(-t / params["decay_tau"])
    envelope = attack_env * release_env * decay

    phase_offset = random.random() * math.tau
    sine = np.sin(2 * np.pi * freq * t + phase_offset)

    if instrument == "bass":
        harmonic = 0.22 * np.sin(2 * np.pi * freq * 2 * t + phase_offset)
        value = np.tanh((sine + harmonic) * 0.9) * velocity_gain * envelope
    elif instrument == "chords":
        tremolo = 0.92 + 0.08 * np.sin(2 * np.pi * 4.6 * t)
        octave = 0.35 * np.sin(2 * np.pi * (freq / 2) * t + phase_offset)
        fifth = 0.18 * np.sin(2 * np.pi * (freq * 1.5) * t + phase_offset)
        value = (sine * 0.82 + octave + fifth) * velocity_gain * envelope * tremolo
    elif instrument == "melody_bell":
        partial = 0.52 * np.sin(2 * np.pi * (freq * 2.01) * t + phase_offset)
        air = 0.18 * np.sin(2 * np.pi * (freq * 3.02) * t + phase_offset)
        pluck_env = np.exp(-t * 3.6)
        value = (sine * 0.8 + partial + air) * velocity_gain * envelope * pluck_env
    elif instrument == "melody_lead":
        soft_square = 0.12 * np.tanh(np.sin(2 * np.pi * freq * t + phase_offset) * 1.55)
        sub = 0.08 * np.sin(2 * np.pi * (freq / 2) * t + phase_offset)
        vibrato = 1.0 + 0.002 * np.sin(2 * np.pi * 4.6 * t)
        rounded = np.sin(2 * np.pi * freq * vibrato * t + phase_offset)
        value = (rounded * 0.68 + soft_square + sub) * velocity_gain * envelope
    else:
        tine = 0.26 * np.sin(2 * np.pi * (freq * 2.0) * t + phase_offset)
        body = 0.16 * np.sin(2 * np.pi * (freq / 2) * t + phase_offset)
        wobble = 0.94 + 0.06 * np.sin(2 * np.pi * 3.8 * t + phase_offset)
        value = (sine * 0.76 + tine + body) * velocity_gain * envelope * wobble

    return value


def _add_snippet(buffer: np.ndarray, start: int, snippet: np.ndarray) -> None:
    n = len(buffer)
    if start >= n:
        return
    end = start + len(snippet)
    if start < 0:
        snippet = snippet[-start:]
        start = 0
        end = start + len(snippet)
    if end > n:
        snippet = snippet[: n - start]
        end = n
    if len(snippet):
        buffer[start:end] += snippet


def render_track_mono(events: list[NoteEvent], bpm: int, instrument: str, total_samples: int, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    buffer = np.zeros(total_samples, dtype=np.float64)
    for event in events:
        start = tick_to_sample(event.start, bpm, sample_rate)
        if instrument == "drums":
            if event.note == KICK:
                snippet = synth_kick(event.velocity, sample_rate)
            elif event.note == SNARE:
                snippet = synth_noise_hit("snare", event.velocity, sample_rate)
            elif event.note == GHOST_SNARE:
                snippet = synth_noise_hit("ghost", event.velocity, sample_rate)
            elif event.note == OPEN_HAT:
                snippet = synth_noise_hit("open_hat", event.velocity, sample_rate)
            elif event.note == CLOSED_HAT:
                snippet = synth_noise_hit("closed_hat", event.velocity, sample_rate)
            else:
                continue
        else:
            note_len_samples = max(1, tick_to_sample(event.duration, bpm, sample_rate))
            freq = note_frequency(event.note)
            snippet = synth_tonal(freq, event.velocity, note_len_samples, instrument, sample_rate)
        _add_snippet(buffer, start, snippet)
    return buffer.astype(np.float32)


def stereo_widen(mono: np.ndarray) -> np.ndarray:
    n = len(mono)

    def delayed(samples: int) -> np.ndarray:
        if n <= samples:
            return np.zeros(n, dtype=mono.dtype)
        return np.concatenate([np.zeros(samples, dtype=mono.dtype), mono[:-samples]])

    shimmer = (delayed(19) - delayed(337)) * 0.035
    left = mono - shimmer
    right = mono + shimmer
    return np.stack([left, right]).astype(np.float32)


# ---------------------------------------------------------------------------
# Shared, coherent lo-fi character: every track is warped by the *same* tape
# wow/flutter curve (so they drift together, not independently) and a shared
# vinyl noise/pop texture layer is generated once per render.
# ---------------------------------------------------------------------------

def build_warp_curve(total_samples: int, sample_rate: int = SAMPLE_RATE, seed: int | None = None,
                      depth: float = 0.0022, wow_hz: float = 0.7, flutter_hz: float = 6.0, flutter_depth: float = 0.0009) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(total_samples, dtype=np.float64) / sample_rate
    phase1 = rng.uniform(0, 2 * np.pi)
    phase2 = rng.uniform(0, 2 * np.pi)
    rate = 1.0 + depth * np.sin(2 * np.pi * wow_hz * t + phase1) + flutter_depth * np.sin(2 * np.pi * flutter_hz * t + phase2)
    warped = np.cumsum(rate)
    if warped[-1] > 0:
        warped *= (total_samples - 1) / warped[-1]
    return warped


def apply_warp(stereo: np.ndarray, warped_index: np.ndarray) -> np.ndarray:
    n = stereo.shape[1]
    src_index = np.arange(n, dtype=np.float64)
    out = np.empty_like(stereo)
    for ch in range(stereo.shape[0]):
        out[ch] = np.interp(warped_index, src_index, stereo[ch])
    return out


def build_vinyl_texture(total_samples: int, sample_rate: int = SAMPLE_RATE, seed: int | None = None,
                         hiss_level: float = 0.0009, pop_rate_per_sec: float = 1.1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    hiss = rng.uniform(-hiss_level, hiss_level, total_samples)
    duration = total_samples / sample_rate
    num_pops = int(rng.poisson(pop_rate_per_sec * duration))
    pop_track = np.zeros(total_samples, dtype=np.float64)
    kernel_len = 220
    if num_pops > 0 and total_samples > kernel_len:
        decay = np.exp(-np.arange(kernel_len) / 18.0)
        positions = rng.integers(0, total_samples - kernel_len, size=num_pops)
        amps = rng.uniform(0.015, 0.06, size=num_pops)
        signs = rng.choice([-1.0, 1.0], size=num_pops)
        for pos, amp, sign in zip(positions, amps, signs):
            pop_track[pos:pos + kernel_len] += amp * sign * decay
    mono = hiss + pop_track
    right_detune = rng.uniform(-hiss_level * 0.08, hiss_level * 0.08, total_samples)
    return np.stack([mono, mono * 0.97 + right_detune]).astype(np.float32)


def render_all_tracks(arrangement: dict, bpm: int, total_seconds: float, seed: int | None = None) -> dict:
    total_samples = int(math.ceil(total_seconds * SAMPLE_RATE)) + int(1.0 * SAMPLE_RATE)
    seed = seed if seed is not None else random.randint(0, 2**31 - 1)

    drums_mono = render_track_mono(arrangement["drums"], bpm, "drums", total_samples)
    chords_mono = render_track_mono(arrangement["chords"], bpm, "chords", total_samples)
    bass_mono = render_track_mono(arrangement["bass"], bpm, "bass", total_samples)
    melody_instrument = f"melody_{arrangement.get('melody_sound', 'keys')}"
    melody_mono = render_track_mono(arrangement["melody"], bpm, melody_instrument, total_samples)

    warp = build_warp_curve(total_samples, seed=seed)
    tracks = {}
    for name, mono in (("drums", drums_mono), ("chords", chords_mono), ("bass", bass_mono), ("melody", melody_mono)):
        tracks[name] = apply_warp(stereo_widen(mono), warp)
    tracks["texture"] = build_vinyl_texture(total_samples, seed=seed)

    rendered = {"tracks": tracks, "sample_rate": SAMPLE_RATE, "total_samples": total_samples, "bpm": bpm, "seed": seed}
    rendered["reference_gain"] = compute_makeup_gain(mix_tracks(rendered))
    return rendered


def mix_tracks(rendered: dict, levels: dict[str, float] | None = None, mutes: dict[str, bool] | None = None,
               include_texture: bool = True, texture_level: float = 0.5) -> np.ndarray:
    tracks = rendered["tracks"]
    n = rendered["total_samples"]
    levels = levels or {}
    mutes = mutes or {}
    mix = np.zeros((2, n), dtype=np.float32)
    for name in ("drums", "chords", "bass", "melody"):
        if mutes.get(name):
            continue
        mix += tracks[name] * float(levels.get(name, 1.0))
    if include_texture:
        mix += tracks["texture"] * texture_level
    return mix


def compute_makeup_gain(mix: np.ndarray) -> float:
    if mix.size == 0:
        return 1.0
    peak = max(0.01, float(np.max(np.abs(mix))))
    rms = float(np.sqrt(np.mean(np.square(mix))))
    return min(0.9 / peak, 0.28 / max(0.01, rms))


def add_room_echo(stereo: np.ndarray, sample_rate: int = SAMPLE_RATE, delay_s: float = 0.075, feedback: float = 0.22, wet: float = 0.05) -> np.ndarray:
    delay_samples = int(delay_s * sample_rate)
    n = stereo.shape[1]
    if n <= delay_samples * 2:
        return stereo
    processed = stereo.copy()
    for ch in range(stereo.shape[0]):
        x = stereo[ch].astype(np.float64)
        pad = (-len(x)) % delay_samples
        xp = np.concatenate([x, np.zeros(pad)]) if pad else x
        reshaped = xp.reshape(-1, delay_samples).T
        echoed = signal.lfilter([1.0], [1.0, -feedback], reshaped, axis=1)
        echoed = echoed.T.reshape(-1)[: len(x)]
        processed[ch] = (x + wet * echoed).astype(np.float32)
    return processed


def master_bus_process(mix: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    if mix.shape[1] == 0:
        return mix

    mono_ref = np.max(np.abs(mix), axis=0)
    attack_samples = max(1, int(0.006 * sample_rate))
    peak_env = maximum_filter1d(mono_ref, size=attack_samples)
    release_alpha = 1 - math.exp(-1 / (sample_rate * 0.25))
    smoothed_env = signal.lfilter([release_alpha], [1, -(1 - release_alpha)], peak_env)

    threshold, ratio = 0.35, 3.0
    over = np.maximum(smoothed_env - threshold, 0.0)
    target_env = threshold + over / ratio
    gain = np.where(smoothed_env > 1e-6, target_env / np.maximum(smoothed_env, 1e-6), 1.0)
    gain = np.minimum(gain, 1.0)
    compressed = mix * gain[np.newaxis, :]

    sos_low = signal.butter(2, 10500, btype="low", fs=sample_rate, output="sos")
    sos_high = signal.butter(2, 32, btype="high", fs=sample_rate, output="sos")
    warmed = signal.sosfiltfilt(sos_low, compressed, axis=1)
    warmed = signal.sosfiltfilt(sos_high, warmed, axis=1)

    saturated = np.tanh(warmed * 1.4) * 0.85
    roomed = add_room_echo(saturated, sample_rate)

    peak = max(0.01, float(np.max(np.abs(roomed))))
    rms = float(np.sqrt(np.mean(np.square(roomed)))) if roomed.size else 0.01
    target_gain = min(0.97 / peak, 0.3 / max(0.01, rms))
    final = roomed * target_gain
    return np.clip(final, -1.0, 1.0).astype(np.float32)


def render_master(rendered: dict, levels: dict[str, float] | None = None, mutes: dict[str, bool] | None = None) -> np.ndarray:
    mix = mix_tracks(rendered, levels, mutes)
    gain = compute_makeup_gain(mix)
    return master_bus_process(mix * gain, rendered["sample_rate"])


def write_wav(path: Path, stereo: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    clipped = np.clip(stereo, -1.0, 1.0)
    interleaved = np.empty(clipped.shape[1] * 2, dtype=np.int16)
    interleaved[0::2] = (clipped[0] * 32767).astype(np.int16)
    interleaved[1::2] = (clipped[1] * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(2)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(interleaved.tobytes())


def find_ffmpeg() -> str | None:
    local_ffmpeg = Path(__file__).resolve().parent / "tools" / "ffmpeg.exe"
    if local_ffmpeg.exists():
        return str(local_ffmpeg)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return ffmpeg
    winget_packages = Path.home() / "AppData" / "Local" / "Microsoft" / "WinGet" / "Packages"
    if winget_packages.exists():
        matches = list(winget_packages.glob("Gyan.FFmpeg.Essentials_*/*/bin/ffmpeg.exe"))
        if matches:
            return str(matches[0])
    return None


def encode_mp3(wav_path: Path, mp3_path: Path) -> None:
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required to create MP3 files. Install it and reopen the app.")
    subprocess.run(
        [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(wav_path), "-codec:a", "libmp3lame", "-b:a", "256k", str(mp3_path)],
        check=True,
    )


def render_song(
    key=None, bpm=None, prompt=None, progression=None, duration_seconds=None,
    density=None, melody_style=None, melody_sound=None, chord_style=None, mood=None,
    harmony_style="chord_wheel", drum_grid=None, seed=None,
) -> tuple[dict, dict]:
    """Build the arrangement and render its four tracks. Returns (arrangement, rendered)."""
    arrangement = create_arrangement(
        key=key, bpm=bpm, prompt=prompt, progression=progression, duration_seconds=duration_seconds,
        density=density, melody_style=melody_style, melody_sound=melody_sound, chord_style=chord_style,
        mood=mood, harmony_style=harmony_style, drum_grid=drum_grid,
    )
    selected_bpm = arrangement["bpm"]
    requested_seconds = arrangement.get("requested_duration_seconds")
    if requested_seconds is not None:
        total_seconds = max(2, int(requested_seconds))
    else:
        total_seconds = (arrangement["bars"] * arrangement["beats_per_bar"]) * (60 / selected_bpm) + 1.5
    rendered = render_all_tracks(arrangement, selected_bpm, total_seconds, seed=seed)
    return arrangement, rendered


def result_metadata(arrangement: dict, total_seconds: float) -> dict:
    return {
        "bpm": arrangement["bpm"],
        "key": arrangement["key"],
        "progression": " - ".join(arrangement["progression"]),
        "bars": arrangement["bars"],
        "time": f"{arrangement['beats_per_bar']}/4",
        "duration_seconds": round(total_seconds, 1),
        "requested_duration_seconds": arrangement.get("requested_duration_seconds"),
        "density": arrangement["density"],
        "melody_style": arrangement["melody_style"],
        "melody_sound": arrangement["melody_sound"],
        "mood": arrangement["mood"],
        "harmony_style": arrangement["harmony_style"],
    }


def generate_wav(output_dir: Path, filename: str = "_lofi_preview.wav", levels=None, mutes=None, **song_kwargs) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    arrangement, rendered = render_song(**song_kwargs)
    master = render_master(rendered, levels, mutes)
    total_seconds = rendered["total_samples"] / SAMPLE_RATE
    wav_path = output_dir / filename
    write_wav(wav_path, master)
    result = result_metadata(arrangement, total_seconds)
    result["wav_path"] = str(wav_path.resolve())
    return result


def generate_mp3(output_dir: Path, filename: str | None = None, levels=None, mutes=None, **song_kwargs) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    arrangement, rendered = render_song(**song_kwargs)
    master = render_master(rendered, levels, mutes)
    total_seconds = rendered["total_samples"] / SAMPLE_RATE
    default_filename = f"lofi_beat_{arrangement['bpm']}bpm.mp3"
    mp3_path = output_dir / clean_mp3_filename(filename, default_filename)

    with tempfile.TemporaryDirectory() as temp_dir:
        wav_path = Path(temp_dir) / "lofi_beat.wav"
        write_wav(wav_path, master)
        encode_mp3(wav_path, mp3_path)

    result = result_metadata(arrangement, total_seconds)
    result["mp3_path"] = str(mp3_path.resolve())
    return result
