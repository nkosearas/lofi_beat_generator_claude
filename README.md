# Lo-Fi Beat Generator — Claude Edition

A ground-up rebuild of the original `lofi_beat_generator` Tkinter app, aimed at
three concrete upgrades over it:

1. **Numpy/scipy synthesis instead of pure-Python sample loops.** The original
   engine rendered every sample of every drum hit and note with a Python
   `for` loop. This engine builds each hit/note as a vectorized array, which
   is roughly 10-50x faster — a beat that used to take several seconds to
   render now renders in well under a second, so the whole app can
   regenerate on almost every tweak instead of requiring a dedicated
   "Launch" step.
2. **An actual drum step sequencer.** The original only exposed a
   sparse/normal/full density knob — drums were never directly editable.
   This version has a 16-step x 5-lane grid (kick, snare, ghost snare, closed
   hat, open hat) you click straight into, in addition to a "Randomize"
   button that seeds it procedurally.
3. **Real-time streaming playback (PyAudio) with live mixing.** The original
   played back a fully pre-rendered file with `winsound.PlaySound`, so muting
   or leveling a track required a full re-render before you could hear the
   change, and the playhead was a client-side timer guess, not the real
   audio position. Here the four tracks (drums/chords/bass/melody) are kept
   as separate buffers and mixed live inside the audio callback, so
   mute/level changes are audible instantly mid-playback, and the playhead
   follows the actual sample cursor the sound card has consumed.

Everything else about the sound design intentionally keeps what already
worked in the original: the chord-wheel/circle-of-fifths harmony engine,
voice-leading-aware chord voicings, rule-based melody generation with
chord-tone gravity, and the freeform prompt parser. A new **wheel_walk**
harmony mode was added alongside the original template-based chord wheel: a
randomized walk around the circle of fifths biased toward the current key's
diatonic degrees, so progressions vary more between takes.

## Setup

```powershell
pip install -r requirements.txt
```

`numpy`, `scipy`, and `mido` are pure Python-wheel installs. `PyAudio` needs
a working PortAudio binding, which the prebuilt Windows wheel already
includes. `ffmpeg.exe` is bundled in `tools/` for MP3 export (same as the
original).

## Usage

```powershell
pythonw app.py
```

or double-click the **Lo-Fi Beat Generator (Claude)** shortcut on the
Desktop.

- **Chord Wheel** — left-click a slice for a major-family chord (maj9),
  right-click for a minor-family chord (m9). Click a chip in **Progression**
  to select it, then click the wheel to replace that slot. **New Chords**
  rerolls the whole progression using the current Harmony mode.
- **Drum Step Sequencer** — click a step to cycle it off → hit → accent →
  off. **Randomize** reseeds the grid from the current density; **Clear**
  empties it.
- **Mixer** — mute/level changes take effect immediately, even mid-playback.
- **Waveform** — click anywhere to seek.
- **Prompt box** — same freeform parsing as the original (key, bpm, bars,
  duration, chord list, roman numerals, mood/density/melody keywords). Applying
  a prompt switches drums back to procedural generation for that take (the
  step grid is reseeded afterward so you can keep editing).
- **Export WAV / Export MP3** — renders the current mixer balance through the
  full mastering chain (compressor, warm low-pass, tape-style room echo) and
  saves it.
- **Export MIDI** — writes `drums.mid` / `chords.mid` / `bass.mid` /
  `melody.mid` into `exports/`, same as the original, for dragging into
  Ableton.

## Files

- `theory.py` — music theory and arrangement engine (keys/scales/chords,
  prompt parser, chord-wheel and wheel-walk harmony, drum/bass/chord/melody
  generation, MIDI export). Adapted from the original `lofi.py`, plus
  step-grid drum support and the generative wheel-walk harmony mode.
- `audio_engine.py` — numpy/scipy synthesis (kick/snare/hat/tonal voices),
  a shared tape wow/flutter warp and vinyl-crackle texture layer so all
  tracks drift together, and the mastering chain (envelope-follower
  compressor, warm EQ, soft saturation, room echo).
- `player.py` — PyAudio streaming playback that mixes the four track buffers
  live from whatever mute/level state the GUI currently holds.
- `app.py` — the Tkinter GUI.

## CLI (MIDI only, no audio)

```powershell
python theory.py generate --key A minor --bpm 78
python theory.py generate --prompt "4 bars, 82 bpm, key of D minor, chords Dm7 - Gm7 - C7 - Fmaj7"
```
