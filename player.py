"""Real-time streaming playback with sample-accurate position.

Unlike a fire-and-forget `winsound.PlaySound`, this keeps the four rendered
track buffers (drums/chords/bass/melody) plus the vinyl-texture layer
separately and mixes them live, in the audio callback, using whatever
mute/level values the GUI currently has set. That means toggling a mute or
dragging a level slider takes effect immediately while the beat is playing,
with no re-render needed. Playback position is the actual sample cursor the
soundcard has consumed, so the on-screen playhead cannot drift out of sync.
"""

import threading

import numpy as np
import pyaudio
from scipy import signal

SAMPLE_RATE = 44100
FRAMES_PER_BUFFER = 1024
TRACK_NAMES = ("drums", "chords", "bass", "melody")


class Player:
    def __init__(self):
        self._pa = pyaudio.PyAudio()
        self._stream: pyaudio.Stream | None = None
        self._lock = threading.Lock()
        self._rendered: dict | None = None
        self._position = 0
        self._playing = False
        self.levels = {name: 1.0 for name in TRACK_NAMES}
        self.mutes = {name: False for name in TRACK_NAMES}
        self.texture_level = 0.5
        self._sos_warmth = signal.butter(2, 10500, btype="low", fs=SAMPLE_RATE, output="sos")
        self._warmth_zi = None
        self._on_finished = None

    def set_on_finished(self, callback) -> None:
        self._on_finished = callback

    def load(self, rendered: dict) -> None:
        with self._lock:
            self._rendered = rendered
            self._position = 0
            zi0 = signal.sosfilt_zi(self._sos_warmth)
            self._warmth_zi = [zi0 * 0.0, zi0 * 0.0]
        self._ensure_stream()

    def _ensure_stream(self) -> None:
        if self._stream is not None:
            return
        self._stream = self._pa.open(
            format=pyaudio.paInt16,
            channels=2,
            rate=SAMPLE_RATE,
            output=True,
            frames_per_buffer=FRAMES_PER_BUFFER,
            stream_callback=self._callback,
        )
        self._stream.start_stream()

    def play(self) -> None:
        if self._rendered is None:
            return
        self._ensure_stream()
        with self._lock:
            self._playing = True

    def pause(self) -> None:
        with self._lock:
            self._playing = False

    def stop(self) -> None:
        with self._lock:
            self._playing = False
            self._position = 0

    def toggle(self) -> None:
        if self.is_playing():
            self.pause()
        else:
            self.play()

    def is_playing(self) -> bool:
        with self._lock:
            return self._playing

    def seek_seconds(self, seconds: float) -> None:
        with self._lock:
            if self._rendered is None:
                return
            total = self._rendered["total_samples"]
            self._position = max(0, min(total - 1, int(seconds * SAMPLE_RATE)))

    def position_seconds(self) -> float:
        with self._lock:
            return self._position / SAMPLE_RATE

    def duration_seconds(self) -> float:
        with self._lock:
            if self._rendered is None:
                return 0.0
            return self._rendered["total_samples"] / SAMPLE_RATE

    def _callback(self, in_data, frame_count, time_info, status):
        with self._lock:
            rendered = self._rendered
            playing = self._playing
            start = self._position

        silence = np.zeros(frame_count * 2, dtype=np.int16).tobytes()
        if not playing or rendered is None:
            return (silence, pyaudio.paContinue)

        total = rendered["total_samples"]
        end = min(total, start + frame_count)
        chunk_len = max(0, end - start)
        if chunk_len == 0:
            with self._lock:
                self._playing = False
            if self._on_finished:
                self._on_finished()
            return (silence, pyaudio.paComplete)

        tracks = rendered["tracks"]
        mix = np.zeros((2, frame_count), dtype=np.float32)
        for name in TRACK_NAMES:
            if self.mutes.get(name):
                continue
            level = float(self.levels.get(name, 1.0))
            if level == 0.0:
                continue
            mix[:, :chunk_len] += tracks[name][:, start:end] * level
        mix[:, :chunk_len] += tracks["texture"][:, start:end] * self.texture_level
        mix *= float(rendered.get("reference_gain", 1.0))

        for ch in range(2):
            filtered, self._warmth_zi[ch] = signal.sosfilt(self._sos_warmth, mix[ch], zi=self._warmth_zi[ch])
            mix[ch] = filtered
        mix = np.tanh(mix * 1.15) * 0.92
        mix = np.clip(mix, -1.0, 1.0)

        interleaved = np.zeros(frame_count * 2, dtype=np.int16)
        interleaved[0 : chunk_len * 2 : 2] = (mix[0, :chunk_len] * 32767).astype(np.int16)
        interleaved[1 : chunk_len * 2 : 2] = (mix[1, :chunk_len] * 32767).astype(np.int16)

        with self._lock:
            self._position = end
            finished = end >= total
            if finished:
                self._playing = False

        if finished and self._on_finished:
            self._on_finished()

        return (interleaved.tobytes(), pyaudio.paContinue if not finished else pyaudio.paComplete)

    def close(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop_stream()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        self._pa.terminate()
