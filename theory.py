"""Music theory + arrangement engine for the Lo-Fi Beat Generator (Claude Edition).

Builds a full drum/chord/bass/melody arrangement as NoteEvent lists from a key,
tempo, mood, chord progression, and/or a freeform text prompt. Also exports the
arrangement as MIDI (mido) so it can still be dragged into Ableton like the
original generator.
"""

import argparse
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path

from mido import Message, MetaMessage, MidiFile, MidiTrack, bpm2tempo

PPQ = 480
BARS = 8
BEATS_PER_BAR = 4
STEPS_PER_BAR = 16
EXPORT_DIR = Path("exports")

DRUM_CHANNEL = 9
CHORD_CHANNEL = 0
BASS_CHANNEL = 1
MELODY_CHANNEL = 2

KICK = 36
SNARE = 38
GHOST_SNARE = 37
CLOSED_HAT = 42
OPEN_HAT = 46

DRUM_LANES = ["kick", "snare", "ghost", "closed_hat", "open_hat"]
DRUM_LANE_NOTE = {
    "kick": KICK,
    "snare": SNARE,
    "ghost": GHOST_SNARE,
    "closed_hat": CLOSED_HAT,
    "open_hat": OPEN_HAT,
}

NOTE_NAMES = {
    "C": 0, "C#": 1, "DB": 1, "D": 2, "D#": 3, "EB": 3, "E": 4, "F": 5,
    "F#": 6, "GB": 6, "G": 7, "G#": 8, "AB": 8, "A": 9, "A#": 10, "BB": 10, "B": 11,
}

SCALE_INTERVALS = {
    "major": [0, 2, 4, 5, 7, 9, 11],
    "minor": [0, 2, 3, 5, 7, 8, 10],
    "dorian": [0, 2, 3, 5, 7, 9, 10],
    "phrygian": [0, 1, 3, 5, 7, 8, 10],
    "lydian": [0, 2, 4, 6, 7, 9, 11],
    "mixolydian": [0, 2, 4, 5, 7, 9, 10],
    "pentatonic": [0, 2, 3, 7, 10],
    "blues": [0, 3, 5, 6, 7, 10],
}

PROGRESSION_PRESETS = [
    ["Am7", "Fmaj7", "Cmaj7", "G7"],
    ["Fmaj7", "Em7", "Dm7", "Cmaj7"],
    ["Cm9", "Fm9", "Bb13", "Ebmaj7"],
    ["Dm7", "Gm7", "C7", "Fmaj7"],
    ["Em7", "A7", "Dmaj7", "B7"],
    ["Am9", "Dm9", "G13", "Cmaj7"],
    ["Cmaj7", "E7", "Am7", "Dm9", "G13", "Cmaj7"],
    ["Fmaj7", "G7", "Em7", "Am7"],
]

CHORD_QUALITIES = {
    "": [0, 4, 7],
    "m": [0, 3, 7],
    "maj": [0, 4, 7],
    "m7": [0, 3, 7, 10],
    "7": [0, 4, 7, 10],
    "maj7": [0, 4, 7, 11],
    "maj9": [0, 4, 7, 11, 14],
    "m9": [0, 3, 7, 10, 14],
    "9": [0, 4, 7, 10, 14],
    "13": [0, 4, 10, 14, 21],
    "dim": [0, 3, 6],
    "dim7": [0, 3, 6, 9],
}

CIRCLE_OF_FIFTHS = [0, 7, 2, 9, 4, 11, 6, 1, 8, 3, 10, 5]

MOOD_PROGRESSIONS = {
    "cozy": [
        ["Fmaj7", "G7", "Em7", "Am7"],
        ["Cmaj7", "Am7", "Dm9", "G13"],
        ["Bbmaj7", "Am7", "Gm7", "C9"],
    ],
    "dreamy": [
        ["Cmaj7", "E7", "Am7", "Dm9", "G13", "Cmaj7"],
        ["Fmaj7", "Em7", "Dm9", "G13"],
        ["Abmaj7", "Gm7", "Cm9", "Bb13"],
    ],
    "dark": [
        ["Cm9", "Abmaj7", "Fm9", "G7"],
        ["Am9", "Fmaj7", "Dm9", "E7"],
        ["Dm9", "Bbmaj7", "Gm9", "A7"],
    ],
    "soulful": [
        ["Am9", "Dm9", "G13", "Cmaj7"],
        ["Dm9", "G13", "Cmaj7", "A7"],
        ["Cm9", "F9", "Bb13", "Ebmaj7"],
    ],
}

AUTO_BEAT_PROFILES = [
    {"key": "A minor", "bpm": (72, 82), "mood": "cozy", "density": None, "melody_style": "sparse", "melody_sound": "keys"},
    {"key": "D dorian", "bpm": (76, 88), "mood": "soulful", "density": "full", "melody_style": "hook", "melody_sound": "keys"},
    {"key": "C minor", "bpm": (68, 78), "mood": "dark", "density": "sparse", "melody_style": "ambient", "melody_sound": "bell"},
    {"key": "F major", "bpm": (78, 92), "mood": "dreamy", "density": None, "melody_style": "melodic", "melody_sound": "bell"},
    {"key": "Bb major", "bpm": (74, 86), "mood": "cozy", "density": "full", "melody_style": "sparse", "melody_sound": "keys"},
    {"key": "E minor", "bpm": (82, 96), "mood": "soulful", "density": "full", "melody_style": "hook", "melody_sound": "bell"},
]

ROMAN_DEGREES = {"i": 0, "ii": 1, "iii": 2, "iv": 3, "v": 4, "vi": 5, "vii": 6}


@dataclass(frozen=True)
class NoteEvent:
    start: int
    duration: int
    note: int
    velocity: int
    channel: int


def normalize_chord_symbol(symbol: str) -> str:
    symbol = symbol.strip().replace("°", "dim")
    root = symbol[:2] if len(symbol) > 1 and symbol[1] in ("b", "#") else symbol[:1]
    quality = symbol[len(root):]
    lower_quality = quality.lower()
    if lower_quality in ("min", "minor"):
        lower_quality = "m"
    if lower_quality in ("major",):
        lower_quality = "maj"
    if lower_quality == "M":
        lower_quality = "maj"
    if lower_quality in ("o", "dim"):
        lower_quality = "dim"
    if lower_quality in ("o7", "dim7"):
        lower_quality = "dim7"
    return root[0].upper() + root[1:] + lower_quality


def note_name_from_pitch(pitch: int) -> str:
    names = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
    return names[pitch % 12]


def circle_distance(first: int, second: int) -> int:
    first_index = CIRCLE_OF_FIFTHS.index(first % 12)
    second_index = CIRCLE_OF_FIFTHS.index(second % 12)
    raw = abs(first_index - second_index)
    return min(raw, len(CIRCLE_OF_FIFTHS) - raw)


def parse_key(key_text: str) -> tuple[int, str]:
    parts = key_text.strip().replace("-", " ").split()
    if not parts:
        raise ValueError("Key cannot be empty.")

    root_name = parts[0].upper()
    mode = parts[1].lower() if len(parts) > 1 else "minor"

    if root_name not in NOTE_NAMES:
        raise ValueError(f"Unknown key root: {parts[0]}")
    if mode not in SCALE_INTERVALS:
        raise ValueError("Mode must be major, minor, dorian, phrygian, lydian, mixolydian, pentatonic, or blues.")

    return NOTE_NAMES[root_name], mode


def parse_chord(symbol: str) -> tuple[int, str]:
    symbol = normalize_chord_symbol(symbol.strip())
    root = symbol[:2] if len(symbol) > 1 and symbol[1] in ("b", "#") else symbol[:1]
    quality = symbol[len(root):]
    quality = quality or "maj7"

    if root.upper() not in NOTE_NAMES:
        raise ValueError(f"Unknown chord root: {symbol}")
    if quality not in CHORD_QUALITIES:
        raise ValueError(f"Unsupported chord quality: {symbol}")

    return NOTE_NAMES[root.upper()], quality


def humanize_tick(amount: int = 14) -> int:
    return random.randint(-amount, amount)


def clamp(value: int, minimum: int, maximum: int) -> int:
    return max(minimum, min(maximum, value))


def beat_to_tick(beat: float) -> int:
    return round(beat * PPQ)


def bars_for_duration(seconds: int, bpm: int, beats_per_bar: int) -> int:
    seconds_per_bar = beats_per_bar * (60 / bpm)
    return max(1, min(128, math.ceil(seconds / seconds_per_bar)))


def parse_prompt(prompt: str | None) -> dict:
    if not prompt or not prompt.strip():
        return {}

    text = prompt.strip()
    lowered = text.lower()
    settings: dict = {"prompt": text}

    if any(word in lowered for word in ("surprise", "random", "anything", "cool beat", "make a beat", "minimal input")):
        settings["auto_profile"] = True

    bpm_match = re.search(
        r"\b(?:bpm|tempo|speed)\s*(?:is|at|=|:)?\s*(\d{2,3})\b|\b(\d{2,3})\s*(?:bpm|tempo)\b",
        lowered,
    )
    if bpm_match:
        settings["bpm"] = int(next(group for group in bpm_match.groups() if group))
    elif any(word in lowered for word in ("slow", "sleepy", "laid back", "laid-back", "relaxed")):
        settings["bpm"] = random.randint(68, 76)
    elif any(word in lowered for word in ("upbeat", "faster", "fast", "bouncy")):
        settings["bpm"] = random.randint(88, 104)

    key_match = re.search(
        r"\b(?:key(?:\s+of)?|scale|in)\s+([a-g](?:#|b)?)(?:\s+|-)(major|minor|dorian|phrygian|lydian|mixolydian|pentatonic|blues)\b",
        lowered,
    )
    if not key_match:
        key_match = re.search(r"\b([a-g](?:#|b)?)(maj|major|min|minor|m)\b", lowered)
        if key_match:
            mode = "major" if key_match.group(2) in ("maj", "major") else "minor"
            settings["key"] = f"{key_match.group(1).upper()} {mode}"
            key_match = None
    if not key_match:
        key_match = re.search(
            r"\b([a-g](?:#|b)?)(?:\s+|-)(major|minor|dorian|phrygian|lydian|mixolydian|pentatonic|blues)\b",
            lowered,
        )
    if key_match:
        settings["key"] = f"{key_match.group(1).upper()} {key_match.group(2)}"

    bars_match = re.search(r"\b(\d{1,2})\s*(?:bar|bars)\b", lowered)
    if bars_match:
        settings["bars"] = max(1, min(32, int(bars_match.group(1))))

    time_match = re.search(r"\b([234567])\s*/\s*[48]\b|\b([234567])\s*(?:beat|beats)\b", lowered)
    if time_match:
        settings["beats_per_bar"] = int(next(group for group in time_match.groups() if group))

    seconds_match = re.search(r"\b(\d{1,3})\s*(?:s|sec|secs|second|seconds)\b", lowered)
    if seconds_match:
        settings["duration_seconds"] = max(2, min(900, int(seconds_match.group(1))))

    minutes_seconds_match = re.search(r"\b(\d{1,2})\s*:\s*([0-5]\d)\b", lowered)
    if minutes_seconds_match:
        minutes = int(minutes_seconds_match.group(1))
        seconds = int(minutes_seconds_match.group(2))
        settings["duration_seconds"] = max(2, min(900, minutes * 60 + seconds))
    else:
        minutes_match = re.search(r"\b(\d{1,2})\s*(?:min|minute|minutes)\b", lowered)
        if minutes_match:
            seconds_after_minutes = re.search(
                r"\b\d{1,2}\s*(?:min|minute|minutes)\s*(?:and\s*)?(\d{1,2})\s*(?:s|sec|secs|second|seconds)\b",
                lowered,
            )
            total_seconds = int(minutes_match.group(1)) * 60
            if seconds_after_minutes:
                total_seconds += int(seconds_after_minutes.group(1))
            settings["duration_seconds"] = max(2, min(900, total_seconds))

    if any(word in lowered for word in ("dark", "sad", "moody", "melancholy")) and "key" not in settings:
        settings["key"] = random.choice(["A minor", "D minor", "C minor"])
    if any(word in lowered for word in ("wheel walk", "generative wheel", "wander the wheel", "circle walk")):
        settings["harmony_style"] = "wheel_walk"
    elif any(word in lowered for word in ("circle of fifths", "chord wheel", "wheel harmony", "neighboring chords", "nostalgic harmony")):
        settings["harmony_style"] = "chord_wheel"
    elif any(word in lowered for word in ("classic progression", "simple chords", "basic chords")):
        settings["harmony_style"] = "classic"
    if any(word in lowered for word in ("jazzy", "jazz", "soulful")):
        settings["chord_style"] = "jazzy"
    if any(word in lowered for word in ("cozy", "warm", "coffee", "study", "nostalgic")):
        settings["mood"] = "cozy"
    elif any(word in lowered for word in ("dreamy", "float", "floating", "night drive")):
        settings["mood"] = "dreamy"
    elif any(word in lowered for word in ("dark", "sad", "moody", "melancholy")):
        settings["mood"] = "dark"
    elif any(word in lowered for word in ("soulful", "soul", "neo soul")):
        settings["mood"] = "soulful"
    if any(word in lowered for word in ("simple", "minimal", "sparse")):
        settings["density"] = "sparse"
    elif any(word in lowered for word in ("busy", "full", "complex", "more drums", "drum heavy")):
        settings["density"] = "full"
    if any(word in lowered for word in ("no melody", "without melody", "remove melody", "no lead", "without lead", "remove lead", "no lead synth")):
        settings["melody"] = "none"
    elif any(word in lowered for word in ("hook", "catchy")):
        settings["melody"] = "hook"
    elif any(word in lowered for word in ("ambient melody", "pad melody")):
        settings["melody"] = "ambient"
    elif any(word in lowered for word in ("melodic", "good melody")):
        settings["melody"] = "melodic"
    if any(word in lowered for word in ("bell", "music box", "glock")):
        settings["melody_sound"] = "bell"
    elif any(word in lowered for word in ("keys", "piano", "rhodes", "wurli")):
        settings["melody_sound"] = "keys"

    chord_source = text
    has_chord_section = False
    chord_section = re.search(
        r"(?:chords?|progression)\s*(?:are|is|should be|=|:)?\s*([A-Ga-g0-9#bmjMajnordim°,\-/\s]+)",
        text,
    )
    if chord_section:
        has_chord_section = True
        chord_source = chord_section.group(1)
    chord_source = chord_source.replace("°", "dim")

    chord_pattern = re.compile(r"\b[A-G](?:#|b)?(?:maj7|maj|major|m9|m7|min|minor|m|dim7|dim|°|13|9|7)?\b", re.IGNORECASE)
    chords = []
    for match in chord_pattern.finditer(chord_source):
        symbol = normalize_chord_symbol(match.group(0))
        if not has_chord_section and symbol.upper() in NOTE_NAMES and len(symbol) == 1:
            continue
        try:
            parse_chord(symbol)
        except ValueError:
            continue
        chords.append(symbol)

    if len(chords) >= 2:
        settings["progression"] = chords[:8]

    roman_match = re.search(r"\b([ivIV]{1,3}(?:\s*[-,]\s*|\s+)){2,}[ivIV]{1,3}\b", text)
    if roman_match:
        romans = re.findall(r"\b[ivIV]{1,3}\b", roman_match.group(0))
        if len(romans) >= 2:
            settings["roman_progression"] = romans[:8]

    return settings


def roman_to_progression(romans: list[str], key_root: int, mode: str) -> list[str]:
    intervals = SCALE_INTERVALS["minor" if mode in ("minor", "dorian", "phrygian", "blues", "pentatonic") else "major"]
    progression = []
    for roman in romans:
        raw = roman.strip()
        degree_key = raw.lower()
        if degree_key not in ROMAN_DEGREES:
            continue
        degree = ROMAN_DEGREES[degree_key]
        root = note_name_from_pitch(key_root + intervals[degree])
        is_major = raw.isupper()
        if is_major:
            quality = "maj7" if raw.upper() in ("I", "IV") else "7"
        else:
            quality = "m7"
        progression.append(f"{root}{quality}")
    return progression


def add_track_events(track: MidiTrack, events: list[NoteEvent]) -> None:
    timeline = []
    for event in events:
        start = max(0, event.start)
        end = max(start + 1, start + event.duration)
        timeline.append((start, 0, event))
        timeline.append((end, 1, event))

    timeline.sort(key=lambda item: (item[0], item[1]))

    last_tick = 0
    for tick, event_type, event in timeline:
        delta = tick - last_tick
        if event_type == 0:
            track.append(Message("note_on", note=event.note, velocity=event.velocity, time=delta, channel=event.channel))
        else:
            track.append(Message("note_off", note=event.note, velocity=0, time=delta, channel=event.channel))
        last_tick = tick


def write_midi(filename: Path, track_name: str, bpm: int, events: list[NoteEvent]) -> None:
    midi = MidiFile(ticks_per_beat=PPQ)
    track = MidiTrack()
    midi.tracks.append(track)

    track.append(MetaMessage("track_name", name=track_name, time=0))
    track.append(MetaMessage("set_tempo", tempo=bpm2tempo(bpm), time=0))
    add_track_events(track, events)
    track.append(MetaMessage("end_of_track", time=0))

    midi.save(filename)


def chord_symbol_from_interval(key_root: int, interval: int, quality: str) -> str:
    return f"{note_name_from_pitch(key_root + interval)}{quality}"


def score_circle_progression(progression: list[str]) -> int:
    roots = [parse_chord(symbol)[0] for symbol in progression]
    distances = [circle_distance(roots[index], roots[(index + 1) % len(roots)]) for index in range(len(roots))]
    return sum(distances) + max(distances)


def choose_chord_wheel_progression(key_root: int, mode: str, mood: str | None = None) -> list[str]:
    major_templates = [
        [(0, "maj9"), (9, "m9"), (5, "maj9"), (7, "13")],
        [(0, "maj9"), (4, "m7"), (9, "m9"), (2, "m9"), (7, "13"), (0, "maj9")],
        [(0, "maj9"), (10, "13"), (5, "maj9"), (0, "maj9")],
        [(5, "maj9"), (7, "13"), (4, "m7"), (9, "m9")],
        [(9, "m9"), (2, "m9"), (7, "13"), (0, "maj9")],
    ]
    minor_templates = [
        [(0, "m9"), (5, "m9"), (10, "13"), (3, "maj9")],
        [(0, "m9"), (8, "maj9"), (3, "maj9"), (10, "13")],
        [(0, "m9"), (5, "m9"), (7, "7"), (0, "m9")],
        [(8, "maj9"), (10, "13"), (0, "m9"), (5, "m9")],
        [(0, "m9"), (2, "m9"), (7, "7"), (0, "m9")],
    ]
    dreamy_templates = [
        [(0, "maj9"), (10, "13"), (5, "maj9"), (9, "m9")],
        [(0, "m9"), (8, "maj9"), (10, "13"), (5, "m9")],
    ]
    dark_templates = [
        [(0, "m9"), (8, "maj9"), (5, "m9"), (7, "7")],
        [(0, "m9"), (3, "maj9"), (10, "13"), (0, "m9")],
    ]

    minor_family = mode in ("minor", "dorian", "phrygian", "blues", "pentatonic")
    templates = minor_templates if minor_family else major_templates
    if mood == "dreamy":
        templates = templates + dreamy_templates
    elif mood == "dark":
        templates = dark_templates + templates
    elif mood == "soulful":
        templates = templates + [
            [(0, "m9"), (5, "m9"), (10, "13"), (3, "maj9")],
            [(2, "m9"), (7, "13"), (0, "maj9"), (9, "m9")],
        ]

    candidates = [
        [chord_symbol_from_interval(key_root, interval, quality) for interval, quality in template]
        for template in templates
    ]
    candidates.sort(key=score_circle_progression)
    return random.choice(candidates[: min(3, len(candidates))])


def walk_chord_wheel(key_root: int, mode: str, length: int = 4) -> list[str]:
    """Generative alternative to the template bank: a randomized walk around the
    circle of fifths that stays biased toward diatonic degrees of the key, so
    every run produces a fresh but still-related progression."""
    minor_family = mode in ("minor", "dorian", "phrygian", "blues", "pentatonic")
    scale = set(SCALE_INTERVALS["minor" if minor_family else "major"])
    diatonic_roots = {(key_root + interval) % 12 for interval in scale}

    start_index = CIRCLE_OF_FIFTHS.index(key_root % 12)
    current_index = start_index
    progression = []
    for step in range(length):
        root = CIRCLE_OF_FIFTHS[current_index % 12]
        is_diatonic = root in diatonic_roots
        is_tonic_step = step == length - 1
        if is_tonic_step:
            root = key_root % 12
            current_index = start_index

        if is_diatonic and root == key_root % 12:
            quality = "m9" if minor_family else "maj9"
        elif is_diatonic:
            quality = "m9" if (root - key_root) % 12 in (2, 5, 9) else "maj9"
        else:
            quality = "13" if random.random() < 0.6 else "7"
        progression.append(chord_symbol_from_interval(0, root, quality))

        if not is_tonic_step:
            step_choices = [1, -1, 2, -2]
            weights = [4, 4, 1, 1] if is_diatonic else [5, 5, 0.5, 0.5]
            current_index += random.choices(step_choices, weights=weights)[0]

    return progression


def choose_progression(
    key_root: int,
    mode: str,
    chord_style: str | None = None,
    mood: str | None = None,
    harmony_style: str | None = "chord_wheel",
) -> list[str]:
    if harmony_style == "wheel_walk":
        return walk_chord_wheel(key_root, mode, length=random.choice([4, 4, 6]))
    if harmony_style == "chord_wheel":
        return choose_chord_wheel_progression(key_root, mode, mood)
    if key_root == NOTE_NAMES["A"] and mode == "minor":
        return random.choice([PROGRESSION_PRESETS[0], ["Am9", "Dm9", "G13", "Cmaj7"], ["Am9", "Fmaj7", "Dm9", "E7"]])
    if key_root == NOTE_NAMES["C"] and mode == "minor":
        return random.choice([["Cm9", "Abmaj7", "Ebmaj7", "Bb7"], ["Cm9", "F9", "Bb13", "Ebmaj7"]])
    if key_root == NOTE_NAMES["D"] and mode == "minor":
        return random.choice([["Dm7", "Bbmaj7", "Fmaj7", "C7"], ["Dm9", "Gm9", "C13", "Fmaj7"]])
    if key_root == NOTE_NAMES["C"] and mode == "major":
        return random.choice([["Cmaj7", "Am7", "Fmaj7", "G7"], ["Cmaj7", "E7", "Am7", "Dm9", "G13", "Cmaj7"]])
    if mood in MOOD_PROGRESSIONS:
        return random.choice(MOOD_PROGRESSIONS[mood])
    if chord_style == "jazzy":
        return random.choice([PROGRESSION_PRESETS[2], PROGRESSION_PRESETS[3], PROGRESSION_PRESETS[4], PROGRESSION_PRESETS[5]])
    return random.choice(PROGRESSION_PRESETS)


def chord_notes(symbol: str, octave: int = 3) -> list[int]:
    root, quality = parse_chord(symbol)
    base = 12 * (octave + 1) + root
    notes = [base + interval for interval in CHORD_QUALITIES[quality]]
    while max(notes) > 72:
        notes[notes.index(max(notes))] -= 12
    return sorted(notes)


def smooth_chord_voicing(symbol: str, previous: list[int] | None = None) -> list[int]:
    root, quality = parse_chord(symbol)
    intervals = CHORD_QUALITIES[quality]
    root_note = 48 + root
    while root_note > 59:
        root_note -= 12

    upper_intervals = intervals[1:] if len(intervals) > 3 else intervals
    target_center = 61 if previous is None else round(sum(previous) / len(previous))
    notes = [root_note]
    for interval in upper_intervals:
        pitch_class = (root + interval) % 12
        notes.append(nearest_pitch_class(target_center, {pitch_class}, 50, 72))

    notes = sorted(set(notes))
    if previous:
        voiced = []
        previous_center = sum(previous) / len(previous)
        for note in notes:
            options = [note - 12, note, note + 12]
            voiced.append(min(options, key=lambda candidate: abs(candidate - previous_center)))
        notes = sorted(clamp(note, 45, 74) for note in voiced)

    while max(notes) - min(notes) > 20:
        highest = max(notes)
        notes[notes.index(highest)] = highest - 12
        notes = sorted(notes)
    return sorted(set(notes))


def scale_notes_for_key(key_root: int, mode: str, low: int, high: int) -> list[int]:
    pitch_classes = {(key_root + interval) % 12 for interval in SCALE_INTERVALS[mode]}
    return [note for note in range(low, high + 1) if note % 12 in pitch_classes]


def nearest_scale_note(target: int, scale: list[int]) -> int:
    return min(scale, key=lambda note: (abs(note - target), note))


def nearest_pitch_class(target: int, pitch_classes: set[int], low: int, high: int) -> int:
    candidates = [note for note in range(low, high + 1) if note % 12 in pitch_classes]
    return min(candidates, key=lambda note: (abs(note - target), note))


def clamp_to_range_by_octave(note: int, low: int, high: int) -> int:
    while note < low:
        note += 12
    while note > high:
        note -= 12
    return clamp(note, low, high)


def chord_tones_in_range(symbol: str, low: int, high: int) -> list[int]:
    root, quality = parse_chord(symbol)
    pitch_classes = {(root + interval) % 12 for interval in CHORD_QUALITIES[quality]}
    return [note for note in range(low, high + 1) if note % 12 in pitch_classes]


def smooth_melody_note(
    target: int,
    previous: int | None,
    scale: list[int],
    chord_tones: list[int],
    low: int,
    high: int,
    strong_beat: bool,
) -> int:
    target = nearest_scale_note(clamp(target, low, high), scale)
    if strong_beat and chord_tones:
        target = min(chord_tones, key=lambda note: (abs(note - target), abs(note - 67)))

    if previous is None:
        pool = chord_tones if strong_beat and chord_tones else scale
        return min(pool, key=lambda note: abs(note - target))

    if abs(target - previous) > 7:
        direction = 1 if target > previous else -1
        step_targets = [note for note in scale if 2 <= abs(note - previous) <= 5 and (note - previous) * direction > 0]
        if step_targets:
            return min(step_targets, key=lambda note: abs(note - target))

    nearby = [note for note in scale if abs(note - previous) <= 5]
    if strong_beat and chord_tones:
        nearby_tones = [note for note in chord_tones if abs(note - previous) <= 7]
        nearby = nearby_tones or nearby
    return min(nearby or scale, key=lambda note: (abs(note - target), abs(note - previous)))


def build_drums(bars: int = BARS, beats_per_bar: int = BEATS_PER_BAR, density: str | None = None) -> list[NoteEvent]:
    events = []
    kick_skip = 0.22 if density == "sparse" else 0.04 if density == "full" else 0.12
    ghost_probability = 0.35 if density == "sparse" else 0.82 if density == "full" else 0.62
    open_hat_probability = 0.45 if density == "sparse" else 0.9 if density == "full" else 0.72

    if beats_per_bar == 3:
        kick_pattern = [0, 1.5, 2.5]
        snare_pattern = [1.0, 2.25]
    else:
        kick_pattern = [0, 1.5, 2.75, 3.5]
        snare_pattern = [1, 3]

    for bar in range(bars):
        bar_offset = bar * beats_per_bar

        for beat in kick_pattern:
            if beat >= beats_per_bar:
                continue
            if random.random() > kick_skip:
                start = beat_to_tick(bar_offset + beat) + humanize_tick(6)
                velocity = random.randint(84, 112)
                events.append(NoteEvent(start, beat_to_tick(0.08), KICK, velocity, DRUM_CHANNEL))

        for beat in snare_pattern:
            if beat >= beats_per_bar:
                continue
            start = beat_to_tick(bar_offset + beat) + humanize_tick(5)
            velocity = random.randint(88, 116)
            events.append(NoteEvent(start, beat_to_tick(0.1), SNARE, velocity, DRUM_CHANNEL))

        for beat in [0.75, 2.5, 3.75, 4.75, 5.75]:
            if beat >= beats_per_bar:
                continue
            if random.random() < ghost_probability:
                start = beat_to_tick(bar_offset + beat) + humanize_tick(8)
                velocity = random.randint(28, 52)
                events.append(NoteEvent(start, beat_to_tick(0.07), GHOST_SNARE, velocity, DRUM_CHANNEL))

        for step in range(beats_per_bar * 2):
            if density == "sparse" and step % 2 == 1 and random.random() < 0.45:
                continue
            beat = step * 0.5
            swing = 0.065 if step % 2 else 0
            start = beat_to_tick(bar_offset + beat + swing) + humanize_tick(4)
            velocity = random.randint(42, 74) if step % 2 else random.randint(56, 84)
            events.append(NoteEvent(start, beat_to_tick(0.08), CLOSED_HAT, velocity, DRUM_CHANNEL))

        if random.random() < open_hat_probability:
            start = beat_to_tick(bar_offset + max(0.5, beats_per_bar - 0.5)) + humanize_tick(5)
            events.append(NoteEvent(start, beat_to_tick(0.25), OPEN_HAT, random.randint(54, 82), DRUM_CHANNEL))

    return events


def random_drum_grid(density: str | None = None, steps: int = STEPS_PER_BAR) -> dict[str, list[int]]:
    """Build one loopable bar of step-sequencer data (velocity 0-127 per step,
    0 = off) so the GUI grid always starts from a sensible, editable pattern."""
    kick_hits = {0: 108, 6: 92, 11: 100, 14: 78} if steps == 16 else {0: 108, 6: 96}
    snare_hits = {4: 112, 12: 108}
    grid = {lane: [0] * steps for lane in DRUM_LANES}

    for step, base_vel in kick_hits.items():
        if step < steps and random.random() > (0.2 if density == "sparse" else 0.03 if density == "full" else 0.1):
            grid["kick"][step] = clamp(base_vel + random.randint(-8, 8), 60, 127)
    for step, base_vel in snare_hits.items():
        if step < steps:
            grid["snare"][step] = clamp(base_vel + random.randint(-8, 8), 70, 127)

    ghost_probability = 0.3 if density == "sparse" else 0.75 if density == "full" else 0.55
    for step in (3, 10, 15):
        if step < steps and random.random() < ghost_probability:
            grid["ghost"][step] = random.randint(30, 55)

    for step in range(steps):
        if density == "sparse" and step % 2 == 1 and random.random() < 0.5:
            continue
        if random.random() < (0.92 if density == "full" else 0.78):
            grid["closed_hat"][step] = random.randint(45, 85) if step % 2 else random.randint(60, 95)

    open_step = steps - 2
    if random.random() < (0.45 if density == "sparse" else 0.85 if density == "full" else 0.65):
        grid["open_hat"][open_step] = random.randint(55, 85)

    return grid


def build_drums_from_grid(
    grid: dict[str, list[int]],
    bars: int = BARS,
    beats_per_bar: int = BEATS_PER_BAR,
    swing: float = 0.06,
) -> list[NoteEvent]:
    steps = len(next(iter(grid.values()))) if grid else STEPS_PER_BAR
    beats_per_step = beats_per_bar / steps
    durations = {"kick": 0.08, "snare": 0.1, "ghost": 0.07, "closed_hat": 0.08, "open_hat": 0.25}

    events = []
    for bar in range(bars):
        bar_offset = bar * beats_per_bar
        for lane in DRUM_LANES:
            steps_row = grid.get(lane)
            if not steps_row:
                continue
            for step, velocity in enumerate(steps_row):
                if velocity <= 0:
                    continue
                beat = step * beats_per_step
                swing_offset = swing * beats_per_step if (step % 2 == 1) else 0.0
                start = beat_to_tick(bar_offset + beat + swing_offset) + humanize_tick(4)
                jittered_velocity = clamp(velocity + random.randint(-6, 6), 1, 127)
                events.append(
                    NoteEvent(start, beat_to_tick(durations[lane]), DRUM_LANE_NOTE[lane], jittered_velocity, DRUM_CHANNEL)
                )
    return events


def build_chords(progression: list[str], bars: int = BARS, beats_per_bar: int = BEATS_PER_BAR) -> list[NoteEvent]:
    events = []
    chord_duration = beat_to_tick(max(0.75, beats_per_bar - 0.28))
    voicings = []
    previous_voicing: list[int] | None = None
    for symbol in progression:
        voicing = smooth_chord_voicing(symbol, previous_voicing)
        voicings.append(voicing)
        previous_voicing = voicing

    for bar in range(bars):
        voicing = voicings[bar % len(voicings)]
        start = beat_to_tick(bar * beats_per_bar) + humanize_tick(6)
        velocity_base = random.randint(50, 68)

        for index, note in enumerate(voicing):
            strum = index * random.randint(3, 8)
            velocity = clamp(velocity_base + random.randint(-8, 8), 42, 86)
            events.append(NoteEvent(start + strum, chord_duration, note, velocity, CHORD_CHANNEL))

        if random.random() < 0.45:
            stab_start = beat_to_tick(bar * beats_per_bar + min(2.5, beats_per_bar - 0.5)) + humanize_tick(8)
            for note in voicing[1:4]:
                events.append(NoteEvent(stab_start, beat_to_tick(0.42), note, random.randint(36, 54), CHORD_CHANNEL))

    return events


def build_bass(progression: list[str], bars: int = BARS, beats_per_bar: int = BEATS_PER_BAR) -> list[NoteEvent]:
    events = []

    for bar in range(bars):
        current_root, _ = parse_chord(progression[bar % len(progression)])
        next_root, _ = parse_chord(progression[(bar + 1) % len(progression)])
        base_note = 36 + current_root
        next_note = 36 + next_root

        while base_note > 48:
            base_note -= 12
        while next_note > 48:
            next_note -= 12

        bar_offset = bar * beats_per_bar
        events.append(
            NoteEvent(beat_to_tick(bar_offset) + humanize_tick(5), beat_to_tick(1.15), base_note, random.randint(70, 96), BASS_CHANNEL)
        )

        fifth = base_note + 7
        if beats_per_bar >= 3 and random.random() < 0.7:
            events.append(
                NoteEvent(
                    beat_to_tick(bar_offset + min(1.75, beats_per_bar - 1.0)) + humanize_tick(6),
                    beat_to_tick(0.55), fifth, random.randint(52, 76), BASS_CHANNEL,
                )
            )

        passing = base_note + 2 if next_note >= base_note else base_note - 2
        passing = clamp(passing, 34, 50)
        events.append(
            NoteEvent(
                beat_to_tick(bar_offset + max(0.75, beats_per_bar - 0.75)) + humanize_tick(6),
                beat_to_tick(0.5), passing, random.randint(48, 70), BASS_CHANNEL,
            )
        )

    return events


def build_melody(
    key_root: int,
    mode: str,
    progression: list[str],
    bars: int = BARS,
    beats_per_bar: int = BEATS_PER_BAR,
    density: str | None = None,
    style: str | None = None,
    melody_sound: str | None = None,
    bpm: int = 78,
) -> list[NoteEvent]:
    events = []
    if density == "none" or style == "none":
        return events

    low, high = 60, 77
    scale = scale_notes_for_key(key_root, mode, low, high)
    if mode in ("blues", "phrygian"):
        plain_mode = "minor" if mode == "blues" else "dorian"
        scale = scale_notes_for_key(key_root, plain_mode, low, high)

    style = style or density or "balanced"
    if melody_sound == "lead" or style == "lead_accent":
        seconds_per_bar = beats_per_bar * (60 / bpm)
        interval_bars = max(1, round(20 / seconds_per_bar))
        first_bar = min(bars - 1, random.randint(1, min(3, max(1, bars - 1)))) if bars > 1 else 0
        anchor_choices = [note for note in scale if 62 <= note <= 72] or scale

        for bar in range(first_bar, bars, interval_bars):
            bar_offset = bar * beats_per_bar
            note_count = 1 if random.random() < 0.72 else 2
            first_note = random.choice(anchor_choices)
            phrase = [first_note]
            if note_count == 2:
                nearby = [note for note in scale if note != first_note and 1 <= abs(note - first_note) <= 4]
                phrase.append(random.choice(nearby or anchor_choices))

            starts = [0.5, 0.95]
            for index, note in enumerate(phrase):
                start = beat_to_tick(bar_offset + starts[index]) + humanize_tick(3)
                events.append(
                    NoteEvent(start, beat_to_tick(random.choice([0.22, 0.28, 0.34])), note, random.randint(38, 56), MELODY_CHANNEL)
                )
        return events

    rest_probability = {
        "ambient": 0.58, "sparse": 0.48, "balanced": 0.24, "melodic": 0.12, "hook": 0.08, "full": 0.10,
    }.get(style, 0.24)
    phrase_cells = {
        "ambient": [[0.5, 2.5], [1.0, 3.0]],
        "sparse": [[0.5, 1.5], [2.5, 3.5]],
        "balanced": [[0.5, 1.5, 2.5], [0.75, 1.5, 3.0], [1.0, 2.0, 3.5]],
        "melodic": [[0.5, 1.0, 1.75, 2.5], [0.75, 1.5, 2.5, 3.25], [0.5, 1.5, 2.0, 3.0]],
        "hook": [[0.5, 1.0, 1.75, 2.5], [0.5, 1.0, 2.0, 3.0]],
        "full": [[0.5, 1.0, 1.5, 2.5, 3.25], [0.25, 0.75, 1.5, 2.5, 3.5]],
    }
    contour_bank = [[0, 2, 4, 2], [0, -2, -4, -2], [0, 3, 2, -2], [0, 2, -1, -3], [0, 4, 5, 2]]
    motif_contour = random.choice(contour_bank)
    last_note: int | None = None
    motif_anchor: int | None = None

    for bar in range(bars):
        if random.random() < rest_probability:
            continue

        chord_tones = chord_tones_in_range(progression[bar % len(progression)], low, high)
        if motif_anchor is None or bar % 2 == 0:
            anchor_pool = chord_tones or scale
            center = 67 + random.choice([-2, 0, 2])
            motif_anchor = min(anchor_pool, key=lambda note: abs(note - center))
            if style in ("hook", "melodic") and bar >= 2 and last_note is not None:
                motif_anchor = smooth_melody_note(last_note + random.choice([-2, 2, 3]), last_note, scale, chord_tones, low, high, True)

        cell = random.choice(phrase_cells.get(style, phrase_cells["balanced"]))
        starts = [beat for beat in cell if beat < beats_per_bar]
        if beats_per_bar == 3:
            starts = [beat for beat in starts if beat < 3]
        if style == "hook" and bar % 4 in (2, 3):
            starts = [beat + 0.25 if beat + 0.25 < beats_per_bar else beat for beat in starts]

        for index, beat in enumerate(starts):
            strong_beat = index == 0 or abs(beat - round(beat)) < 0.05
            contour = motif_contour[index % len(motif_contour)]
            target = clamp_to_range_by_octave(motif_anchor + contour, low, high)
            if not strong_beat and random.random() < 0.45:
                step_choices = [note for note in scale if last_note is not None and 1 <= abs(note - last_note) <= 3]
                if step_choices:
                    target = random.choice(step_choices)
            note = smooth_melody_note(target, last_note, scale, chord_tones, low, high, strong_beat)
            next_beat = starts[index + 1] if index + 1 < len(starts) else min(beats_per_bar, beat + 1.0)
            duration = min(random.choice([0.42, 0.5, 0.72, 0.9]), max(0.28, next_beat - beat - 0.08))
            start = beat_to_tick(bar * beats_per_bar + beat) + humanize_tick(4)
            events.append(
                NoteEvent(
                    start, beat_to_tick(duration), note,
                    random.randint(44, 66) if style == "ambient" else random.randint(50, 72), MELODY_CHANNEL,
                )
            )
            last_note = note

        if bar % 4 == 3:
            motif_contour = random.choice(contour_bank)

    return events


def create_arrangement(
    key: str | list[str] | None = None,
    bpm: int | None = None,
    prompt: str | None = None,
    progression: list[str] | None = None,
    duration_seconds: int | None = None,
    density: str | None = None,
    melody_style: str | None = None,
    melody_sound: str | None = None,
    chord_style: str | None = None,
    mood: str | None = None,
    harmony_style: str | None = "chord_wheel",
    drum_grid: dict[str, list[int]] | None = None,
) -> dict:
    prompt_settings = parse_prompt(prompt)
    minimal_request = not any(
        value is not None
        for value in (key, bpm, progression, duration_seconds, density, melody_style, chord_style, mood)
    ) and not prompt_settings
    auto_profile = random.choice(AUTO_BEAT_PROFILES) if minimal_request or prompt_settings.get("auto_profile") else {}

    if "bpm" in prompt_settings:
        selected_bpm = prompt_settings["bpm"]
    elif bpm is not None:
        selected_bpm = bpm
    elif auto_profile:
        low, high = auto_profile["bpm"]
        selected_bpm = random.randint(low, high)
    else:
        selected_bpm = random.randint(72, 86)
    if not 40 <= selected_bpm <= 220:
        raise ValueError("BPM must be between 40 and 220.")

    key_text = prompt_settings.get("key") or (" ".join(key) if isinstance(key, list) else key) or auto_profile.get("key")
    key_root, mode = parse_key(key_text or random.choice(["A minor", "C minor", "C major"]))
    beats_per_bar = prompt_settings.get("beats_per_bar", BEATS_PER_BAR)
    requested_duration = duration_seconds if duration_seconds is not None else prompt_settings.get("duration_seconds")
    if requested_duration is not None and "bars" not in prompt_settings:
        bars = bars_for_duration(int(requested_duration), selected_bpm, beats_per_bar)
    else:
        bars = prompt_settings.get("bars", BARS)

    selected_progression = prompt_settings.get("progression")
    if not selected_progression and "roman_progression" in prompt_settings:
        selected_progression = roman_to_progression(prompt_settings["roman_progression"], key_root, mode)
    selected_progression = selected_progression or progression or choose_progression(
        key_root, mode,
        prompt_settings.get("chord_style", chord_style),
        prompt_settings.get("mood", mood or auto_profile.get("mood")),
        prompt_settings.get("harmony_style", harmony_style),
    )
    selected_density = prompt_settings.get("density", density if density is not None else auto_profile.get("density"))
    selected_melody_style = prompt_settings.get("melody", melody_style if melody_style is not None else auto_profile.get("melody_style"))
    if prompt_settings.get("melody") == "none":
        selected_melody_style = "none"
    elif selected_melody_style in ("melodic", "hook", "ambient", "sparse", "full", "none"):
        pass
    else:
        selected_melody_style = "none"

    drums = build_drums_from_grid(drum_grid, bars, beats_per_bar) if drum_grid else build_drums(bars, beats_per_bar, selected_density)

    return {
        "bpm": selected_bpm,
        "key": key_text or "auto",
        "key_root": key_root,
        "mode": mode,
        "bars": bars,
        "beats_per_bar": beats_per_bar,
        "duration_seconds": round(bars * beats_per_bar * (60 / selected_bpm), 1),
        "requested_duration_seconds": requested_duration,
        "progression": selected_progression,
        "prompt": prompt_settings.get("prompt", ""),
        "density": selected_density or "normal",
        "melody_style": selected_melody_style or "none",
        "melody_sound": prompt_settings.get("melody_sound", melody_sound or auto_profile.get("melody_sound") or "keys"),
        "mood": prompt_settings.get("mood", mood or auto_profile.get("mood") or "auto"),
        "harmony_style": prompt_settings.get("harmony_style", harmony_style or "classic"),
        "drums": drums,
        "chords": build_chords(selected_progression, bars, beats_per_bar),
        "bass": build_bass(selected_progression, bars, beats_per_bar),
        "melody": build_melody(
            key_root, mode, selected_progression, bars, beats_per_bar, selected_density, selected_melody_style,
            prompt_settings.get("melody_sound", melody_sound or auto_profile.get("melody_sound") or "keys"), selected_bpm,
        ),
    }


def generate(key=None, bpm=None, prompt=None, duration_seconds=None) -> dict[str, str | int]:
    arrangement = create_arrangement(key=key, bpm=bpm, prompt=prompt, duration_seconds=duration_seconds)
    selected_bpm = arrangement["bpm"]
    progression = arrangement["progression"]

    EXPORT_DIR.mkdir(exist_ok=True)
    write_midi(EXPORT_DIR / "drums.mid", "Lo-Fi Drums", selected_bpm, arrangement["drums"])
    write_midi(EXPORT_DIR / "chords.mid", "Lo-Fi Chords", selected_bpm, arrangement["chords"])
    write_midi(EXPORT_DIR / "bass.mid", "Lo-Fi Bass", selected_bpm, arrangement["bass"])
    write_midi(EXPORT_DIR / "melody.mid", "Lo-Fi Melody", selected_bpm, arrangement["melody"])

    print(f"Generated {arrangement['bars']}-bar lo-fi MIDI loop at {selected_bpm} BPM")
    print(f"Key: {arrangement['key']}")
    print(f"Progression: {' - '.join(progression)}")
    print(f"Files written to: {EXPORT_DIR.resolve()}")

    return {
        "bpm": selected_bpm, "key": arrangement["key"], "progression": " - ".join(progression),
        "bars": arrangement["bars"], "time": f"{arrangement['beats_per_bar']}/4",
        "duration_seconds": arrangement["duration_seconds"], "export_dir": str(EXPORT_DIR.resolve()),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate Ableton-ready MIDI files for lo-fi hip hop beats.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    generate_parser = subparsers.add_parser("generate", help="Create drums, chords, bass, and optional melody MIDI files.")
    generate_parser.add_argument("--key", nargs="+", default=None, help='Song key, for example "A minor", C major, or Bb minor.')
    generate_parser.add_argument("--bpm", type=int, default=None, help="Tempo. Defaults to a random 72-86 BPM.")
    generate_parser.add_argument("--prompt", default=None, help="Freeform request, such as key, chords, tempo, bars, or time.")
    generate_parser.add_argument("--duration-seconds", type=int, default=None, help="Approximate song length.")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "generate":
        generate(key=args.key, bpm=args.bpm, prompt=args.prompt, duration_seconds=args.duration_seconds)


if __name__ == "__main__":
    main()
