"""Lo-Fi Beat Generator — Claude Edition.

A from-scratch rebuild of the original Tkinter lo-fi generator with three
concrete upgrades:

1. Numpy/scipy synthesis (audio_engine.py) instead of pure-Python
   sample-by-sample loops -> renders in a fraction of a second instead of
   many seconds, so the whole app can regenerate on almost every tweak.
2. A real drum step sequencer (16 steps x 5 lanes) you can click-edit
   directly, instead of only choosing a density preset.
3. Real-time streaming playback (player.py, PyAudio) that mixes the four
   track buffers live -- muting/leveling a track takes effect instantly
   while the beat is playing, and the playhead follows the actual sample
   cursor instead of a client-side timer guess.
"""

import queue
import random
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np

import audio_engine as ae
import theory
from player import Player

APP_DIR = Path(__file__).resolve().parent
EXPORT_DIR = APP_DIR / "exports"

BG = "#14141b"
PANEL = "#1e1e29"
PANEL_ALT = "#272735"
BORDER = "#34344a"
TEXT = "#eee9f5"
MUTED = "#8f8ba8"
ACCENT = "#f2a65a"
ACCENT_DIM = "#8a5e33"
ACCENT2 = "#7c83fd"
GOOD = "#8fd6a5"
WARN = "#f08fb0"
GRID_OFF = "#2c2c3b"
GRID_ON = "#c98a4b"
GRID_ACCENT = "#ff7a6b"

KEY_ROOTS = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
MODES = list(theory.SCALE_INTERVALS.keys())
MOODS = ["auto", "cozy", "dreamy", "dark", "soulful"]
DENSITIES = ["auto", "sparse", "normal", "full"]
MELODY_STYLES = ["none", "sparse", "balanced", "melodic", "hook", "ambient"]
MELODY_SOUNDS = ["keys", "bell", "lead"]
HARMONY_STYLES = ["chord_wheel", "wheel_walk", "classic"]
CHORD_STYLES = ["auto", "jazzy"]

DRUM_LANE_LABELS = {
    "kick": "Kick", "snare": "Snare", "ghost": "Ghost", "closed_hat": "Closed Hat", "open_hat": "Open Hat",
}


def _cell_color(velocity: int) -> str:
    if velocity <= 0:
        return GRID_OFF
    if velocity >= 110:
        return GRID_ACCENT
    return GRID_ON


class LofiBeatGeneratorApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Lo-Fi Beat Generator — Claude Edition")
        self.configure(bg=BG)
        self.geometry("1180x860")
        self.minsize(1020, 760)

        self.player = Player()
        self.player.set_on_finished(lambda: self.after(0, self._on_playback_finished))

        self.arrangement: dict | None = None
        self.rendered: dict | None = None
        self._generating = False
        self._dirty = False
        self.selected_slot: int | None = None
        self._result_queue: queue.Queue = queue.Queue()

        key_root, mode = "A", "minor"
        self.key_root_var = tk.StringVar(value=key_root)
        self.mode_var = tk.StringVar(value=mode)
        self.bpm_var = tk.IntVar(value=80)
        self.mood_var = tk.StringVar(value="auto")
        self.density_var = tk.StringVar(value="auto")
        self.melody_style_var = tk.StringVar(value="none")
        self.melody_sound_var = tk.StringVar(value="keys")
        self.harmony_style_var = tk.StringVar(value="chord_wheel")
        self.chord_style_var = tk.StringVar(value="auto")
        self.duration_var = tk.StringVar(value="")
        self.prompt_var = tk.StringVar(value="")
        self.status_var = tk.StringVar(value="Ready.")

        self.track_levels = {"drums": 1.0, "chords": 1.0, "bass": 1.0, "melody": 1.0}
        self.track_mutes = {"drums": False, "chords": False, "bass": False, "melody": False}

        krt, md = theory.parse_key(f"{key_root} {mode}")
        self.progression = theory.choose_progression(krt, md, None, None, "chord_wheel")
        self.drum_grid = theory.random_drum_grid("normal")

        self._build_style()
        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self._redraw_wheel()
        self._refresh_progression_chips()
        self._redraw_drum_grid()
        self._start_generate(autoplay=False)
        self.after(50, self._tick_playhead)
        self.after(80, self._poll_worker_queue)

    # ------------------------------------------------------------------ style
    def _build_style(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(".", background=PANEL, foreground=TEXT, fieldbackground=PANEL_ALT, borderwidth=0)
        style.configure("TFrame", background=PANEL)
        style.configure("Card.TFrame", background=PANEL_ALT)
        style.configure("TLabel", background=PANEL, foreground=TEXT)
        style.configure("Muted.TLabel", background=PANEL, foreground=MUTED)
        style.configure("Card.TLabel", background=PANEL_ALT, foreground=TEXT)
        style.configure("TButton", background=PANEL_ALT, foreground=TEXT, padding=6, borderwidth=0)
        style.map("TButton", background=[("active", BORDER)])
        style.configure("Accent.TButton", background=ACCENT, foreground="#241202", padding=8)
        style.map("Accent.TButton", background=[("active", "#f5b877")])
        style.configure("Mute.TButton", background=PANEL_ALT, foreground=MUTED, padding=4)
        style.configure("MuteActive.TButton", background=WARN, foreground="#2a0d18", padding=4)
        style.configure("TCombobox", fieldbackground=PANEL_ALT, background=PANEL_ALT, foreground=TEXT)
        style.configure("TScale", background=PANEL)
        style.configure("TEntry", fieldbackground=PANEL_ALT, foreground=TEXT)
        style.configure("TSpinbox", fieldbackground=PANEL_ALT, foreground=TEXT, arrowsize=12)

    # -------------------------------------------------------------------- ui
    def _build_ui(self) -> None:
        header = tk.Frame(self, bg=BG)
        header.pack(fill="x", padx=14, pady=(12, 6))
        tk.Label(header, text="Lo-Fi Beat Generator", bg=BG, fg=TEXT, font=("Segoe UI", 18, "bold")).pack(side="left")
        tk.Label(header, text="  Claude Edition", bg=BG, fg=ACCENT, font=("Segoe UI", 12, "italic")).pack(side="left")

        transport = tk.Frame(header, bg=BG)
        transport.pack(side="right")
        ttk.Button(transport, text="Surprise Me", style="Accent.TButton", command=self._surprise_me).pack(side="left", padx=3)
        self.play_button = ttk.Button(transport, text="▶ Play", command=self._toggle_play)
        self.play_button.pack(side="left", padx=3)
        ttk.Button(transport, text="■ Stop", command=self._stop).pack(side="left", padx=3)
        ttk.Button(transport, text="Export WAV", command=lambda: self._export("wav")).pack(side="left", padx=3)
        ttk.Button(transport, text="Export MP3", command=lambda: self._export("mp3")).pack(side="left", padx=3)
        ttk.Button(transport, text="Export MIDI", command=self._export_midi).pack(side="left", padx=3)

        controls = tk.Frame(self, bg=PANEL)
        controls.pack(fill="x", padx=14, pady=6)
        self._build_controls(controls)

        prompt_row = tk.Frame(self, bg=BG)
        prompt_row.pack(fill="x", padx=14, pady=(0, 8))
        ttk.Entry(prompt_row, textvariable=self.prompt_var).pack(side="left", fill="x", expand=True, ipady=3)
        ttk.Button(prompt_row, text="Apply Prompt", command=self._apply_prompt).pack(side="left", padx=(6, 0))

        main = tk.Frame(self, bg=BG)
        main.pack(fill="both", expand=True, padx=14, pady=6)
        main.columnconfigure(0, weight=1)
        main.columnconfigure(1, weight=1)
        main.rowconfigure(0, weight=1)

        self._build_wheel_panel(main).grid(row=0, column=0, sticky="nsew", padx=(0, 7))
        self._build_drum_panel(main).grid(row=0, column=1, sticky="nsew", padx=(7, 0))

        wave_card = tk.Frame(self, bg=PANEL_ALT)
        wave_card.pack(fill="x", padx=14, pady=6)
        tk.Label(wave_card, text="Waveform  (click to seek)", bg=PANEL_ALT, fg=MUTED, font=("Segoe UI", 9)).pack(anchor="w", padx=8, pady=(6, 0))
        self.wave_canvas = tk.Canvas(wave_card, bg="#0e0e14", height=140, highlightthickness=0)
        self.wave_canvas.pack(fill="x", padx=8, pady=8)
        self.wave_canvas.bind("<Button-1>", self._seek_from_click)
        self.wave_canvas.bind("<Configure>", lambda e: self._draw_waveform())

        self._build_mixer().pack(fill="x", padx=14, pady=(0, 10))

        status = tk.Label(self, textvariable=self.status_var, bg=BG, fg=MUTED, anchor="w", font=("Segoe UI", 9))
        status.pack(fill="x", padx=16, pady=(0, 8))

    def _labeled(self, parent, text, widget_factory):
        col = tk.Frame(parent, bg=PANEL)
        tk.Label(col, text=text, bg=PANEL, fg=MUTED, font=("Segoe UI", 8)).pack(anchor="w")
        widget = widget_factory(col)
        widget.pack(fill="x")
        col.pack(side="left", padx=6, pady=6)
        return widget

    def _build_controls(self, parent) -> None:
        def combo(values, var, width=9):
            return lambda p: ttk.Combobox(p, values=values, textvariable=var, state="readonly", width=width)

        self._labeled(parent, "Key", combo(KEY_ROOTS, self.key_root_var, 5))
        self._labeled(parent, "Mode", combo(MODES, self.mode_var, 11))

        bpm_col = tk.Frame(parent, bg=PANEL)
        tk.Label(bpm_col, text="BPM", bg=PANEL, fg=MUTED, font=("Segoe UI", 8)).pack(anchor="w")
        ttk.Spinbox(bpm_col, from_=50, to=180, textvariable=self.bpm_var, width=6).pack(fill="x")
        bpm_col.pack(side="left", padx=6, pady=6)

        self._labeled(parent, "Mood", combo(MOODS, self.mood_var, 9))
        self._labeled(parent, "Density", combo(DENSITIES, self.density_var, 8))
        self._labeled(parent, "Melody", combo(MELODY_STYLES, self.melody_style_var, 9))
        self._labeled(parent, "Melody Sound", combo(MELODY_SOUNDS, self.melody_sound_var, 6))
        self._labeled(parent, "Harmony", combo(HARMONY_STYLES, self.harmony_style_var, 11))
        self._labeled(parent, "Chords", combo(CHORD_STYLES, self.chord_style_var, 6))

        dur_col = tk.Frame(parent, bg=PANEL)
        tk.Label(dur_col, text="Duration (s, blank=auto)", bg=PANEL, fg=MUTED, font=("Segoe UI", 8)).pack(anchor="w")
        ttk.Entry(dur_col, textvariable=self.duration_var, width=8).pack(fill="x")
        dur_col.pack(side="left", padx=6, pady=6)

        gen_col = tk.Frame(parent, bg=PANEL)
        ttk.Button(gen_col, text="Regenerate", style="Accent.TButton", command=lambda: self._start_generate(autoplay=True)).pack(pady=(14, 0))
        gen_col.pack(side="left", padx=10)

    def _build_wheel_panel(self, parent) -> tk.Frame:
        card = tk.Frame(parent, bg=PANEL_ALT)
        tk.Label(card, text="Chord Wheel", bg=PANEL_ALT, fg=TEXT, font=("Segoe UI", 11, "bold")).pack(anchor="w", padx=10, pady=(8, 0))
        tk.Label(
            card,
            text="Left-click a slice for a major-family chord, right-click for minor. Click a chip below, then\nthe wheel, to replace that slot.",
            bg=PANEL_ALT, fg=MUTED, font=("Segoe UI", 8), justify="left",
        ).pack(anchor="w", padx=10)

        self.wheel_canvas = tk.Canvas(card, bg=PANEL_ALT, width=300, height=300, highlightthickness=0)
        self.wheel_canvas.pack(padx=10, pady=8)

        chip_header = tk.Frame(card, bg=PANEL_ALT)
        chip_header.pack(fill="x", padx=10)
        tk.Label(chip_header, text="Progression", bg=PANEL_ALT, fg=TEXT, font=("Segoe UI", 10, "bold")).pack(side="left")
        ttk.Button(chip_header, text="New Chords", command=self._new_chords).pack(side="right")

        self.chip_frame = tk.Frame(card, bg=PANEL_ALT)
        self.chip_frame.pack(fill="x", padx=10, pady=(4, 10))
        return card

    def _build_drum_panel(self, parent) -> tk.Frame:
        card = tk.Frame(parent, bg=PANEL_ALT)
        header = tk.Frame(card, bg=PANEL_ALT)
        header.pack(fill="x", padx=10, pady=(8, 0))
        tk.Label(header, text="Drum Step Sequencer", bg=PANEL_ALT, fg=TEXT, font=("Segoe UI", 11, "bold")).pack(side="left")
        ttk.Button(header, text="Randomize", command=self._randomize_drums).pack(side="right", padx=2)
        ttk.Button(header, text="Clear", command=self._clear_drums).pack(side="right", padx=2)
        tk.Label(
            card, text="Click a step to cycle off → hit → accent → off. Loops every bar.",
            bg=PANEL_ALT, fg=MUTED, font=("Segoe UI", 8),
        ).pack(anchor="w", padx=10)

        self.drum_canvas = tk.Canvas(card, bg=PANEL_ALT, width=440, height=210, highlightthickness=0)
        self.drum_canvas.pack(padx=10, pady=10, fill="x")
        self.drum_canvas.bind("<Configure>", lambda e: self._redraw_drum_grid())
        return card

    def _build_mixer(self) -> tk.Frame:
        card = tk.Frame(self, bg=PANEL_ALT)
        tk.Label(card, text="Mixer  (mute/level changes apply live during playback)", bg=PANEL_ALT, fg=MUTED, font=("Segoe UI", 9)).pack(anchor="w", padx=10, pady=(6, 0))
        row = tk.Frame(card, bg=PANEL_ALT)
        row.pack(fill="x", padx=10, pady=8)
        self.mute_buttons: dict[str, ttk.Button] = {}
        for name in ("drums", "chords", "bass", "melody"):
            col = tk.Frame(row, bg=PANEL_ALT)
            col.pack(side="left", expand=True, fill="x", padx=6)
            tk.Label(col, text=name.title(), bg=PANEL_ALT, fg=TEXT, font=("Segoe UI", 9, "bold")).pack()
            mute_btn = ttk.Button(col, text="Mute", style="Mute.TButton", width=8, command=lambda n=name: self._toggle_mute(n))
            mute_btn.pack(pady=2)
            self.mute_buttons[name] = mute_btn
            scale = ttk.Scale(col, from_=0.0, to=1.3, value=1.0, command=lambda v, n=name: self._on_level_change(n, v))
            scale.pack(fill="x")
        return card

    # ------------------------------------------------------------ chord wheel
    def _current_key(self) -> tuple[int, str]:
        return theory.parse_key(f"{self.key_root_var.get()} {self.mode_var.get()}")

    def _redraw_wheel(self) -> None:
        canvas = self.wheel_canvas
        canvas.delete("all")
        cx, cy, radius = 150, 150, 128
        key_root, mode = self._current_key()
        diatonic = {(key_root + interval) % 12 for interval in theory.SCALE_INTERVALS[mode]}

        for i, root in enumerate(theory.CIRCLE_OF_FIFTHS):
            start_angle = 90 - (i + 1) * 30
            if root == key_root % 12:
                color = ACCENT
            elif root in diatonic:
                color = GOOD
            else:
                color = "#3a3a4c"
            tag = f"wheel{i}"
            canvas.create_arc(
                cx - radius, cy - radius, cx + radius, cy + radius,
                start=start_angle, extent=30, fill=color, outline=PANEL_ALT, width=2, tags=(tag,),
            )
            import math
            mid_angle = math.radians(90 - (i + 0.5) * 30)
            label_x = cx + radius * 0.68 * math.cos(mid_angle)
            label_y = cy - radius * 0.68 * math.sin(mid_angle)
            canvas.create_text(label_x, label_y, text=theory.note_name_from_pitch(root), fill="#150d05" if color == ACCENT else "#101018", font=("Segoe UI", 11, "bold"), tags=(tag,))
            canvas.tag_bind(tag, "<Button-1>", lambda e, idx=i: self._wheel_click(idx, "major"))
            canvas.tag_bind(tag, "<Button-3>", lambda e, idx=i: self._wheel_click(idx, "minor"))

        canvas.create_oval(cx - 46, cy - 46, cx + 46, cy + 46, fill=PANEL, outline=BORDER, width=2)
        canvas.create_text(cx, cy - 8, text=f"{theory.note_name_from_pitch(key_root)}", fill=TEXT, font=("Segoe UI", 14, "bold"))
        canvas.create_text(cx, cy + 12, text=mode, fill=MUTED, font=("Segoe UI", 9))

    def _wheel_click(self, index: int, family: str) -> None:
        root = theory.CIRCLE_OF_FIFTHS[index]
        quality = "m9" if family == "minor" else "maj9"
        symbol = theory.chord_symbol_from_interval(0, root, quality)
        if self.selected_slot is not None and 0 <= self.selected_slot < len(self.progression):
            self.progression[self.selected_slot] = symbol
        elif len(self.progression) < 8:
            self.progression.append(symbol)
        self._refresh_progression_chips()
        self._mark_dirty()

    def _refresh_progression_chips(self) -> None:
        for child in self.chip_frame.winfo_children():
            child.destroy()
        for idx, symbol in enumerate(self.progression):
            selected = idx == self.selected_slot
            chip = tk.Frame(self.chip_frame, bg=ACCENT if selected else PANEL, highlightbackground=BORDER, highlightthickness=1)
            chip.pack(side="left", padx=3, pady=2)
            fg = "#241202" if selected else TEXT
            btn = tk.Label(chip, text=symbol, bg=chip["bg"], fg=fg, font=("Segoe UI", 9, "bold"), padx=8, pady=4, cursor="hand2")
            btn.pack(side="left")
            btn.bind("<Button-1>", lambda e, i=idx: self._select_slot(i))
            close = tk.Label(chip, text="×", bg=chip["bg"], fg=fg, padx=4, cursor="hand2")
            close.pack(side="left")
            close.bind("<Button-1>", lambda e, i=idx: self._delete_slot(i))

    def _select_slot(self, idx: int) -> None:
        self.selected_slot = None if self.selected_slot == idx else idx
        self._refresh_progression_chips()

    def _delete_slot(self, idx: int) -> None:
        if len(self.progression) <= 2:
            return
        del self.progression[idx]
        self.selected_slot = None
        self._refresh_progression_chips()
        self._mark_dirty()

    def _new_chords(self) -> None:
        key_root, mode = self._current_key()
        mood = None if self.mood_var.get() == "auto" else self.mood_var.get()
        chord_style = None if self.chord_style_var.get() == "auto" else self.chord_style_var.get()
        self.progression = theory.choose_progression(key_root, mode, chord_style, mood, self.harmony_style_var.get())
        self.selected_slot = None
        self._refresh_progression_chips()
        self._mark_dirty()

    # -------------------------------------------------------------- drum grid
    def _redraw_drum_grid(self) -> None:
        canvas = self.drum_canvas
        canvas.delete("all")
        width = canvas.winfo_width() or 440
        height = canvas.winfo_height() or 210
        lanes = theory.DRUM_LANES
        label_w = 78
        grid_w = width - label_w - 8
        steps = len(self.drum_grid[lanes[0]])
        cell_w = grid_w / steps
        cell_h = height / len(lanes)

        for row, lane in enumerate(lanes):
            y0 = row * cell_h
            canvas.create_text(6, y0 + cell_h / 2, text=DRUM_LANE_LABELS[lane], fill=MUTED, font=("Segoe UI", 8), anchor="w")
            for step in range(steps):
                x0 = label_w + step * cell_w
                velocity = self.drum_grid[lane][step]
                color = _cell_color(velocity)
                beat_edge = "#484860" if step % 4 == 0 else PANEL_ALT
                tag = f"cell{row}_{step}"
                canvas.create_rectangle(x0 + 2, y0 + 3, x0 + cell_w - 2, y0 + cell_h - 3, fill=color, outline=beat_edge, width=1, tags=(tag,))
                canvas.tag_bind(tag, "<Button-1>", lambda e, l=lane, s=step: self._cycle_cell(l, s))

    def _cycle_cell(self, lane: str, step: int) -> None:
        vel = self.drum_grid[lane][step]
        if vel <= 0:
            new_vel = 95
        elif vel < 110:
            new_vel = 127
        else:
            new_vel = 0
        self.drum_grid[lane][step] = new_vel
        self._redraw_drum_grid()
        self._mark_dirty()

    def _randomize_drums(self) -> None:
        density = None if self.density_var.get() == "auto" else self.density_var.get()
        self.drum_grid = theory.random_drum_grid(density)
        self._redraw_drum_grid()
        self._mark_dirty()

    def _clear_drums(self) -> None:
        for lane in theory.DRUM_LANES:
            self.drum_grid[lane] = [0] * len(self.drum_grid[lane])
        self._redraw_drum_grid()
        self._mark_dirty()

    # ----------------------------------------------------------------- mixer
    def _on_level_change(self, name: str, value_str: str) -> None:
        value = float(value_str)
        self.track_levels[name] = value
        self.player.levels[name] = value

    def _toggle_mute(self, name: str) -> None:
        muted = not self.track_mutes[name]
        self.track_mutes[name] = muted
        self.player.mutes[name] = muted
        self.mute_buttons[name].configure(style="MuteActive.TButton" if muted else "Mute.TButton")

    # -------------------------------------------------------------- generate
    def _mark_dirty(self) -> None:
        self._dirty = True
        self.after(350, self._debounced_generate)

    def _debounced_generate(self) -> None:
        if self._dirty and not self._generating:
            self._start_generate(autoplay=False)

    def _gather_song_kwargs(self) -> dict:
        duration_text = self.duration_var.get().strip()
        return dict(
            key=f"{self.key_root_var.get()} {self.mode_var.get()}",
            bpm=int(self.bpm_var.get()),
            progression=list(self.progression) if self.progression else None,
            duration_seconds=int(duration_text) if duration_text.isdigit() else None,
            density=None if self.density_var.get() == "auto" else self.density_var.get(),
            melody_style=self.melody_style_var.get(),
            melody_sound=self.melody_sound_var.get(),
            chord_style=None if self.chord_style_var.get() == "auto" else self.chord_style_var.get(),
            mood=None if self.mood_var.get() == "auto" else self.mood_var.get(),
            harmony_style=self.harmony_style_var.get(),
            drum_grid={lane: list(vals) for lane, vals in self.drum_grid.items()},
        )

    def _start_generate(self, autoplay: bool = False) -> None:
        if self._generating:
            return
        self._generating = True
        self._dirty = False
        self.status_var.set("Rendering…")
        kwargs = self._gather_song_kwargs()

        def worker():
            try:
                arrangement, rendered = ae.render_song(**kwargs)
                self._result_queue.put(("generated", arrangement, rendered, autoplay))
            except Exception as exc:  # noqa: BLE001 - surface any generation error to the UI
                self._result_queue.put(("error", exc))

        threading.Thread(target=worker, daemon=True).start()

    def _poll_worker_queue(self) -> None:
        try:
            while True:
                item = self._result_queue.get_nowait()
                kind = item[0]
                if kind == "generated":
                    _, arrangement, rendered, autoplay = item
                    self._on_generated(arrangement, rendered, autoplay)
                elif kind == "prompt_generated":
                    _, arrangement, rendered = item
                    self._on_prompt_generated(arrangement, rendered)
                elif kind == "error":
                    self._on_generate_error(item[1])
        except queue.Empty:
            pass
        self.after(80, self._poll_worker_queue)

    def _on_generate_error(self, exc: Exception) -> None:
        self._generating = False
        self.status_var.set("Error - see dialog.")
        messagebox.showerror("Couldn't render", str(exc))

    def _on_generated(self, arrangement: dict, rendered: dict, autoplay: bool) -> None:
        self._generating = False
        self.arrangement = arrangement
        self.rendered = rendered
        was_playing = self.player.is_playing()
        self.player.load(rendered)
        self.player.levels.update(self.track_levels)
        self.player.mutes.update(self.track_mutes)
        self._sync_controls_from_arrangement(arrangement)
        total_seconds = rendered["total_samples"] / ae.SAMPLE_RATE
        self.status_var.set(
            f"{arrangement['key']} · {arrangement['bpm']} BPM · {' - '.join(arrangement['progression'])} "
            f"· {total_seconds:.1f}s · {arrangement['mood']} / {arrangement['density']}"
        )
        self._draw_waveform()
        if autoplay or was_playing:
            self.player.play()
            self.play_button.configure(text="⏸ Pause")
        if self._dirty:
            self.after(10, self._debounced_generate)

    def _sync_controls_from_arrangement(self, arrangement: dict) -> None:
        note_names = {v: k for k, v in theory.NOTE_NAMES.items() if len(k) <= 2}
        root_name = theory.note_name_from_pitch(arrangement["key_root"])
        if root_name in KEY_ROOTS:
            self.key_root_var.set(root_name)
        self.mode_var.set(arrangement["mode"])
        self.bpm_var.set(arrangement["bpm"])
        self.progression = list(arrangement["progression"])
        self.selected_slot = None
        self._refresh_progression_chips()
        self._redraw_wheel()

    # --------------------------------------------------------------- prompt
    def _apply_prompt(self) -> None:
        text = self.prompt_var.get().strip()
        if not text:
            return
        if self._generating:
            return
        self._generating = True
        self._dirty = False
        self.status_var.set("Rendering from prompt…")
        kwargs = self._gather_song_kwargs()
        kwargs["prompt"] = text
        kwargs["drum_grid"] = None

        def worker():
            try:
                arrangement, rendered = ae.render_song(**kwargs)
                self._result_queue.put(("prompt_generated", arrangement, rendered))
            except Exception as exc:  # noqa: BLE001
                self._result_queue.put(("error", exc))

        threading.Thread(target=worker, daemon=True).start()

    def _on_prompt_generated(self, arrangement: dict, rendered: dict) -> None:
        density = None if arrangement["density"] == "normal" else arrangement["density"]
        self.drum_grid = theory.random_drum_grid(density)
        self._redraw_drum_grid()
        self._on_generated(arrangement, rendered, autoplay=True)

    # ------------------------------------------------------------- surprise
    def _surprise_me(self) -> None:
        profile = random.choice(theory.AUTO_BEAT_PROFILES)
        root, mode = profile["key"].split()
        self.key_root_var.set(root)
        self.mode_var.set(mode)
        self.bpm_var.set(random.randint(*profile["bpm"]))
        self.mood_var.set(profile["mood"] or "auto")
        self.density_var.set(profile["density"] or "auto")
        self.melody_style_var.set(profile["melody_style"] or "none")
        self.melody_sound_var.set(profile["melody_sound"])
        self.harmony_style_var.set(random.choice(["chord_wheel", "wheel_walk"]))
        self.duration_var.set("")
        self.prompt_var.set("")

        key_root, mode_val = theory.parse_key(profile["key"])
        mood = None if self.mood_var.get() == "auto" else self.mood_var.get()
        self.progression = theory.choose_progression(key_root, mode_val, None, mood, self.harmony_style_var.get())
        self.selected_slot = None
        density = None if self.density_var.get() == "auto" else self.density_var.get()
        self.drum_grid = theory.random_drum_grid(density)

        self._redraw_wheel()
        self._refresh_progression_chips()
        self._redraw_drum_grid()
        self._start_generate(autoplay=True)

    # ---------------------------------------------------------- playback ui
    def _toggle_play(self) -> None:
        if self.rendered is None:
            return
        self.player.toggle()
        self.play_button.configure(text="⏸ Pause" if self.player.is_playing() else "▶ Play")

    def _stop(self) -> None:
        self.player.stop()
        self.play_button.configure(text="▶ Play")
        self._draw_playhead()

    def _on_playback_finished(self) -> None:
        self.play_button.configure(text="▶ Play")

    def _seek_from_click(self, event) -> None:
        if self.rendered is None:
            return
        width = self.wave_canvas.winfo_width() or 1
        fraction = max(0.0, min(1.0, event.x / width))
        self.player.seek_seconds(fraction * self.player.duration_seconds())
        self._draw_playhead()

    # -------------------------------------------------------------- drawing
    def _draw_waveform(self) -> None:
        canvas = self.wave_canvas
        canvas.delete("all")
        if self.rendered is None:
            return
        width = max(50, canvas.winfo_width())
        height = max(40, canvas.winfo_height())
        mix = ae.mix_tracks(self.rendered, self.track_levels, self.track_mutes)
        mono = np.max(np.abs(mix), axis=0) if mix.size else np.array([])
        n = len(mono)
        if n == 0:
            return
        bucket = max(1, n // width)
        usable = (n // bucket) * bucket
        buckets = mono[:usable].reshape(-1, bucket).max(axis=1)
        mid = height / 2
        for x, val in enumerate(buckets):
            if x >= width:
                break
            h = float(val) * mid * 0.95
            canvas.create_line(x, mid - h, x, mid + h, fill=ACCENT2, tags="wave")
        self._draw_playhead()

    def _draw_playhead(self) -> None:
        canvas = self.wave_canvas
        canvas.delete("playhead")
        if self.rendered is None:
            return
        duration = self.player.duration_seconds()
        if duration <= 0:
            return
        width = max(50, canvas.winfo_width())
        height = max(40, canvas.winfo_height())
        fraction = max(0.0, min(1.0, self.player.position_seconds() / duration))
        x = fraction * width
        canvas.create_line(x, 0, x, height, fill=ACCENT, width=2, tags="playhead")

    def _tick_playhead(self) -> None:
        self._draw_playhead()
        if not self.player.is_playing() and self.play_button["text"] != "▶ Play":
            self.play_button.configure(text="▶ Play")
        self.after(50, self._tick_playhead)

    # --------------------------------------------------------------- export
    def _export(self, kind: str) -> None:
        if self.rendered is None:
            messagebox.showinfo("Nothing to export", "Render a beat first.")
            return
        default_name = f"lofi_beat_{self.rendered['bpm']}bpm.{kind}"
        filetypes = [("WAV audio", "*.wav")] if kind == "wav" else [("MP3 audio", "*.mp3")]
        path = filedialog.asksaveasfilename(
            initialdir=str(EXPORT_DIR), initialfile=default_name, defaultextension=f".{kind}", filetypes=filetypes,
        )
        if not path:
            return
        try:
            master = ae.render_master(self.rendered, self.track_levels, self.track_mutes)
            if kind == "wav":
                ae.write_wav(Path(path), master)
            else:
                import tempfile
                with tempfile.TemporaryDirectory() as tmp:
                    wav_path = Path(tmp) / "render.wav"
                    ae.write_wav(wav_path, master)
                    ae.encode_mp3(wav_path, Path(path))
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Export failed", str(exc))
            return
        messagebox.showinfo("Exported", f"Saved to:\n{path}")

    def _export_midi(self) -> None:
        if self.arrangement is None:
            messagebox.showinfo("Nothing to export", "Render a beat first.")
            return
        EXPORT_DIR.mkdir(exist_ok=True)
        bpm = self.arrangement["bpm"]
        theory.write_midi(EXPORT_DIR / "drums.mid", "Lo-Fi Drums", bpm, self.arrangement["drums"])
        theory.write_midi(EXPORT_DIR / "chords.mid", "Lo-Fi Chords", bpm, self.arrangement["chords"])
        theory.write_midi(EXPORT_DIR / "bass.mid", "Lo-Fi Bass", bpm, self.arrangement["bass"])
        theory.write_midi(EXPORT_DIR / "melody.mid", "Lo-Fi Melody", bpm, self.arrangement["melody"])
        messagebox.showinfo("Exported", f"MIDI files written to:\n{EXPORT_DIR.resolve()}")

    # ---------------------------------------------------------------- close
    def _on_close(self) -> None:
        try:
            self.player.close()
        except Exception:
            pass
        self.destroy()


def main() -> None:
    EXPORT_DIR.mkdir(exist_ok=True)
    app = LofiBeatGeneratorApp()
    app.mainloop()


if __name__ == "__main__":
    main()
