# -*- coding: utf-8 -*-
"""Desktop GUI for the Galactic Census model.

The GUI exposes run/scenario modes and every ModelParams field without requiring
users to remember command-line switches. Settings are saved as portable JSON
files that can also be supplied to the CLI with --settings_file.
"""

from __future__ import annotations

import dataclasses
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import galactic_census as model
import galactic_census_gui_help as gui_help
import install_kimura_data as kimura_data


APP_TITLE = f"Galactic Census - v{model.MODEL_VERSION}"
SETTINGS_SCHEMA_VERSION = 3
PACKAGE_DIR = Path(__file__).resolve().parent
MODEL_SCRIPT = PACKAGE_DIR / "galactic_census.py"
GUI_RUN_DIR = PACKAGE_DIR / "gui_runs"
RUN_SETTINGS_FILENAME = "run_settings.json"


RUN_MODE_FIELDS = [
    "galaxy_mode",
    "hypothesis",
    "westby",
    "life_model",
]

RUN_CONTROL_FIELDS = [
    "science_suite",
    "summary_json",
    "n_mcr",
    "workers",
    "n_stars",
    "n_cells",
    "n_stars_mw",
    "scale",
    "local_supercluster_mw_equiv",
    "observable_universe_mw_equiv",
    "n_stars_observable_universe",
    "no_extragalactic_scaling",
    "sample_uncertain_params",
    "param_sets",
    "checkpoint",
    "resume",
    "checkpoint_fsync",
    "checkpoint_dir",
    "checkpoint_prefix",
    "no_plot",
    "outfile",
    "gallery_dir",
    "no_gallery",
    "gallery_png_only",
    "seed_offset",
]

MODEL_MODE_FIELDS = [
    "evolution_clock_model",
    "environment_model",
    "tectonic_regime",
    "copt_assessment",
    "land_model",
    "occurrence_reference",
    "water_inventory_source",
    "lifetime_model",
    "alive_now_estimator",
    "stellar_population_model",
    "stellar_accounting_scope",
    "planet_occurrence_model",
    "hz_model",
    "pms_high_o2_mode",
    "rare_moon_mode",
    "rare_outer_giant_mode",
    "copt_mode",
    "copt_stage",
    "copt_water_model",
    "climate_model",
    "abiogenesis_clock",
    "abiogenesis_restart_mode",
    "birth_component_prior",
    "copt_tectonics_mode",
    "filter_mode",
]

MODEL_CHOICES: Dict[str, list[str]] = {
    "lifetime_model": ["lognormal", "normal_clamped"],
    "alive_now_estimator": ["trend_adjusted_birth_history", "adaptive_birth_history", "birth_history_convolution", "recent_rate", "galactic_average_rate", "survival_sample"],
    "stellar_population_model": ["component_conditioned", "legacy_independent"],
    "stellar_accounting_scope": ["full_history", "present_day_cohort"],
    "planet_occurrence_model": ["hz_occurrence", "legacy_system"],
    "hz_model": ["kopparapu", "legacy_distance"],
    "pms_high_o2_mode": ["unresolved", "optimistic", "reject"],
    "rare_moon_mode": ["probabilistic", "optional", "required"],
    "rare_outer_giant_mode": ["probabilistic", "optional", "required", "life_penalty"],
    "copt_mode": ["none", "conditional", "drake_proxy"],
    "copt_stage": ["pre_civilisation", "pre_life"],
    "copt_water_model": ["lognormal", "kimura_ikoma_approx"],
    "copt_tectonics_mode": ["none", "archean_permissive", "manual", "stern_delayed"],
    "filter_mode": ["smooth", "hard"],
}
MODEL_CHOICES.update(model.MODEL_ENUMS)

FRIENDLY_LABELS = {
    "water_inventory_source": "Primordial surface-water controls",
    "copt_water_median_oceans": "Alternate primordial water median (oceans)",
    "copt_water_sigma_dex": "Alternate primordial water scatter (dex)",
    "environment_model": "Environment model (coupled is exploratory)",
    "science_suite": "Scientific scenario comparison",
    "summary_json": "Structured run summary",
    "galaxy_mode": "Galaxy estimator",
    "hypothesis": "Hypothesis / scenario set",
    "westby": "Westby filter runs",
    "life_model": "Life evolution model",
    "n_mcr": "Monte Carlo realisations",
    "workers": "Parallel MCR workers (0 = automatic, capped at 4)",
    "n_stars": "Stars per MCR (sampled mode)",
    "n_cells": "Cells per MCR (weighted mode)",
    "n_stars_mw": "Milky Way stars represented",
    "scale": "Sampled-mode scale (blank = automatic)",
    "no_plot": "Skip result plot",
    "outfile": "Result plot filename",
    "gallery_dir": "Scientific figure gallery folder",
    "no_gallery": "Skip additional gallery figures",
    "gallery_png_only": "Generate PNG only (skip SVG)",
    "sample_uncertain_params": "Sample uncertain parameters",
    "param_sets": "Outer parameter sets",
    "checkpoint": "Write checkpoints",
    "resume": "Resume matching checkpoint",
    "checkpoint_fsync": "Durable checkpoint fsync",
    "checkpoint_dir": "Checkpoint directory",
    "checkpoint_prefix": "Checkpoint prefix",
    "seed_offset": "Random seed offset",
    "copt_mode": "COPT mode",
    "copt_stage": "COPT application stage",
    "copt_water_model": "Water model (KI22 raw M-dwarf data only)",
    "climate_model": "Climate model (0D CO2 cycle is a proxy, not photochemistry)",
    "abiogenesis_clock": "Life-origin hazard across separate viable episodes",
    "abiogenesis_restart_mode": "Independent life origins after habitat or sterilization resets",
    "birth_component_prior": "Stellar birth-component prior (avoid double weighting)",
    "copt_tectonics_mode": "COPT tectonics model",
    "pms_high_o2_mode": "High-O2 climate treatment",
}



def _scenario_managed_fields() -> tuple[str, ...]:
    """Fields controlled by any single hypothesis preset.

    The GUI mirrors these values visibly whenever a single scenario is selected,
    so the user never has to infer hidden post-selection changes.
    """
    base = model.ModelParams()
    managed: set[str] = set()
    for hypothesis in (
        "baseline",
        "rare_earth_strict",
        "rare_earth_moderate",
        "rare_earth_loose",
        "rare_earth_ultra_strict",
    ):
        scenario = model.apply_hypothesis_preset(base, hypothesis)
        for field in dataclasses.fields(model.ModelParams):
            name = field.name
            if getattr(scenario, name) != getattr(base, name):
                managed.add(name)
    # These are explicitly assigned by Rare-Earth presets even though their
    # preset value currently equals the global default, so switching scenarios
    # must still reset them visibly.
    managed.update({"rare_moon_mode", "rare_outer_giant_mode"})
    return tuple(sorted(managed))


SCENARIO_MANAGED_FIELDS = _scenario_managed_fields()
SCENARIO_COPT_DEPENDENT_FIELDS = ("geological_complexity_name", "geological_complexity_factor")


RESOLUTION_PRESETS: Dict[str, Optional[Dict[str, Any]]] = {
    "Custom": None,
    "Very coarse - 1M cells/MCR x 4 MCRs": {
        "n_cells": 1_000_000, "n_mcr": 4,
        "reference_noise": "~95% per MCR; ~48% ideal ensemble-mean noise",
    },
    "Coarse - 5M cells/MCR x 4 MCRs": {
        "n_cells": 5_000_000, "n_mcr": 4,
        "reference_noise": "~43% per MCR; ~21% ideal ensemble-mean noise",
    },
    "Medium - 10M cells/MCR x 6 MCRs": {
        "n_cells": 10_000_000, "n_mcr": 6,
        "reference_noise": "~30% per MCR; ~12% ideal ensemble-mean noise",
    },
    "Fine - 25M cells/MCR x 8 MCRs": {
        "n_cells": 25_000_000, "n_mcr": 8,
        "reference_noise": "~19% per MCR; ~7% ideal ensemble-mean noise",
    },
    "Very fine - 50M cells/MCR x 8 MCRs": {
        "n_cells": 50_000_000, "n_mcr": 8,
        "reference_noise": "~13% per MCR; ~5% ideal ensemble-mean noise",
    },
    "Extreme - 100M cells/MCR x 10 MCRs": {
        "n_cells": 100_000_000, "n_mcr": 10,
        "reference_noise": "~10% per MCR; ~3% ideal ensemble-mean noise",
    },
}


PRESETS: Dict[str, Dict[str, Dict[str, Any]]] = {
    "Model defaults": {},
    "Coupled environment + hybrid evolution": {
        "run_options": {"galaxy_mode": "weighted_galaxy", "hypothesis": "baseline", "westby": "none"},
        "model_params": {"environment_model": "coupled", "evolution_clock_model": "hybrid", "tectonic_regime": "mixture", "copt_mode": "conditional", "copt_water_model": "lognormal", "copt_kimura_ikoma_data_path": model.BUNDLED_KI22_FILENAME, "copt_require_mobile_lid": False},
    },
    "Ultra Strict realistic stress test": {
        "run_options": {
            "n_stars_mw": 152_000_000_000.,
            "galaxy_mode": "weighted_galaxy",
            "hypothesis": "rare_earth_ultra_strict",
            "westby": "none",
            "life_model": "full_extinction_model",
            "science_suite": "none",
        },
        "model_params": {
            "f_life": 0.5,
            "recent_sfr_fraction": 0.324,
            "copt_apply_mass_filter": False,
            "sample_f_life_uncertainty": False,
            "environment_model": "coupled",
            "evolution_clock_model": "hybrid",
            "tectonic_regime": "mixture",
            "copt_require_mobile_lid": True,
            "copt_allow_episodic_lid": True,
            "copt_mode": "conditional",
            "copt_stage": "pre_civilisation",
            "copt_water_model": "lognormal",
            "copt_kimura_ikoma_data_path": model.BUNDLED_KI22_FILENAME,
            "copt_assessment": "through_emergence",
            "copt_tectonics_mode": "archean_permissive",
            "copt_tectonics_required_duration_gyr": 0.5,
            "land_model": "basin_capacity",
            "filter_mode": "smooth",
            "pms_high_o2_mode": "unresolved",
            "alive_now_estimator": "trend_adjusted_birth_history",
            "compare_fast_when_full": False,
            "moon_probability": 0.08,
            "rare_moon_mode": "probabilistic",
            "rare_outer_giant_mode": "optional",
            "rare_outer_giant_no_giant_life_multiplier": 1.00,
            "galactic_extinction_fraction": 0.05,
            "extinction_complex_rate_earth": 9.2,
            "extinction_early_severity_mean": 0.25,
            "rare_planet_mass_min": 0.60,
            "rare_planet_mass_max": 2.00,
            "rare_star_mass_min": 0.60,
            "rare_star_mass_max": 1.20,
            "land_fraction_min": 0.05,
            "land_fraction_max": 0.90,
            "star_chunk": 100_000,
        },
    },
    "Legacy physical assumptions (corrected accounting)": {
        "run_options": {"hypothesis": "baseline", "westby": "none"},
        "model_params": {"environment_model": "legacy", "evolution_clock_model": "legacy_normal", "land_model": "water_window", "copt_assessment": "early_interval", "occurrence_reference": "single_stars"},
    },
    "Quick test - baseline": {
        "run_options": {"galaxy_mode": "sampled_monte_carlo", "hypothesis": "baseline", "westby": "none", "life_model": "full_extinction_model", "n_mcr": 1, "n_stars": 10000, "no_plot": True},
        "model_params": {"copt_mode": "none"},
    },
    "Baseline": {
        "run_options": {"galaxy_mode": "sampled_monte_carlo", "hypothesis": "baseline", "westby": "none"},
        "model_params": {"copt_mode": "none"},
    },
    "Baseline + conditional COPT": {
        "run_options": {"galaxy_mode": "sampled_monte_carlo", "hypothesis": "baseline", "westby": "none"},
        "model_params": {"copt_mode": "conditional", "copt_stage": "pre_civilisation"},
    },
    "Rare Earth strict + COPT": {
        "run_options": {"galaxy_mode": "sampled_monte_carlo", "hypothesis": "rare_earth_strict", "westby": "none"},
        "model_params": {"copt_mode": "conditional", "copt_stage": "pre_civilisation"},
    },
    "All Rare Earth variants": {
        "run_options": {"hypothesis": "rare_earth_all_plus_ultra", "westby": "none"},
    },
    "Weighted galaxy": {
        "run_options": {"galaxy_mode": "weighted_galaxy", "hypothesis": "baseline", "westby": "none"},
    },
}


def humanize(name: str) -> str:
    return FRIENDLY_LABELS.get(name, name.replace("_", " ").strip().title())


def model_category(name: str) -> str:
    if name in MODEL_MODE_FIELDS:
        return "Modes"
    if name.startswith(("atmosphere_", "water_", "land_", "basin_", "mantle_water", "environment_", "tectonic_", "climate_")):
        return "Environment"
    if name.startswith("bio_"):
        return "Biology"
    if name.startswith(("copt_", "radiogenic_")):
        return "COPT & Geophysics"
    if name.startswith("rare_") or name.startswith("geological_") or name in {"strict_geology_probability", "ultra_geology_probability", "mass_width_planet", "mass_width_star", "age_width", "feh_width"}:
        return "Rare Earth"
    if name.startswith(("extinction_", "recovery_", "biodiv_", "sterilization_")) or name == "use_earth_extinctions":
        return "Extinctions"
    if name.startswith(("galactic_", "stellar_", "radial_migration_")) or name in {
        "recent_sfr_fraction", "future_sfr_relative", "birth_history_batch_factor", "thin_disk_fraction", "thick_disk_fraction", "bulge_fraction", "halo_fraction", "include_radial_migration"
    }:
        return "Galaxy"
    if name.startswith(("planet_", "pms_", "tidal_", "eta_hz_", "rocky_", "outer_giant_", "hz_")) or name in {
        "n_planets_mean", "m_giant_thresh", "moon_probability", "include_binary_stability", "include_pre_main_sequence_water_loss", "include_tidal_heating", "future_simulation_horizon_gyr"
    }:
        return "Planets & HZ"
    if name.startswith(("t_civ_", "alive_", "tau_step_", "technological_")) or name in {
        "civilisation_hab_min", "f_life", "n_steps", "min_step_duration", "lifetime_model"
    }:
        return "Biology"
    if name in {"star_chunk", "life_chunk", "max_civs_for_icp", "icp_sample", "max_radial_samples", "max_icp_pairs_store", "serial_validation_subset", "compare_fast_when_full"}:
        return "Performance"
    return "Advanced"


class ScrollableFrame(ttk.Frame):
    def __init__(self, parent: tk.Misc) -> None:
        super().__init__(parent)
        self.canvas = tk.Canvas(self, highlightthickness=0)
        self.scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = ttk.Frame(self.canvas, padding=(12, 10))
        self.inner.bind("<Configure>", lambda _e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.window_id = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.canvas.bind("<Configure>", self._resize_inner)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.scrollbar.grid(row=0, column=1, sticky="ns")
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)

    def _resize_inner(self, event: tk.Event) -> None:
        self.canvas.itemconfigure(self.window_id, width=event.width)


class HoverTooltip:
    """Small delayed hover popup with wrapped plain-language help."""

    def __init__(self, widget: tk.Widget, text_provider, delay_ms: int = 450) -> None:
        self.widget = widget
        self.text_provider = text_provider
        self.delay_ms = delay_ms
        self.after_id: Optional[str] = None
        self.popup: Optional[tk.Toplevel] = None
        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")

    def _schedule(self, _event: tk.Event) -> None:
        self._cancel()
        self.after_id = self.widget.after(self.delay_ms, self._show)

    def _cancel(self) -> None:
        if self.after_id is not None:
            self.widget.after_cancel(self.after_id)
            self.after_id = None

    def _show(self) -> None:
        self.after_id = None
        text = str(self.text_provider()).strip()
        if not text or self.popup is not None:
            return
        popup = tk.Toplevel(self.widget)
        popup.wm_overrideredirect(True)
        popup.wm_geometry(f"+{self.widget.winfo_pointerx() + 14}+{self.widget.winfo_pointery() + 12}")
        label = tk.Label(
            popup,
            text=text,
            justify="left",
            wraplength=520,
            background="#fffbd6",
            foreground="#202020",
            relief="solid",
            borderwidth=1,
            padx=8,
            pady=6,
            font=("Segoe UI", 9),
        )
        label.pack()
        self.popup = popup

    def _hide(self, _event: Optional[tk.Event] = None) -> None:
        self._cancel()
        if self.popup is not None:
            self.popup.destroy()
            self.popup = None


class GalacticCensusGUI:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("1280x900")
        self.root.minsize(980, 680)

        self.process: Optional[subprocess.Popen[str]] = None
        self.current_stop_file: Optional[Path] = None
        self._graceful_stop_requested = False
        self._safe_stop_observed = False
        self._close_after_stop = False
        self._run_checkpoint_enabled = False
        self.output_queue: queue.Queue[Optional[str]] = queue.Queue()
        self.kimura_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.kimura_downloading = False
        self.kimura_buttons: list[ttk.Button] = []
        self.kimura_status_var = tk.StringVar(value=self._kimura_initial_status())
        self.run_options: Dict[str, tk.Variable] = {}
        self.model_vars: Dict[str, tk.Variable] = {}
        self.field_widgets: Dict[str, tk.Widget] = {}
        self.model_dirty: set[str] = set()
        self._suspend_dirty = True
        self._scenario_sync_in_progress = False
        self._resolution_sync_in_progress = False
        self.model_defaults = model.ModelParams()
        self.parser = model.build_arg_parser()
        self.run_actions = {a.dest: a for a in self.parser._actions if a.dest != "help"}
        self.model_field_map = {f.name: f for f in dataclasses.fields(model.ModelParams)}
        self.help_text = self._build_help_text()
        self.tooltips: list[HoverTooltip] = []
        self.last_settings_path: Optional[Path] = None

        self._configure_style()
        self._build_layout()
        self.reset_defaults(announce=False)
        self._suspend_dirty = False
        self._poll_output_queue()
        self._poll_kimura_queue()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _configure_style(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("vista")
        except tk.TclError:
            pass
        style.configure("Title.TLabel", font=("Segoe UI", 15, "bold"))
        style.configure("Section.TLabel", font=("Segoe UI", 10, "bold"))
        style.configure("Status.TLabel", padding=(8, 3))

    def _build_help_text(self) -> Dict[str, str]:
        return {**gui_help.RUN_HELP, **gui_help.MODEL_HELP}

    def _build_layout(self) -> None:
        outer = ttk.Frame(self.root, padding=8)
        outer.pack(fill="both", expand=True)
        outer.rowconfigure(1, weight=1)
        outer.columnconfigure(0, weight=1)

        header = ttk.Frame(outer)
        header.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        header.columnconfigure(1, weight=1)
        ttk.Label(header, text="Galactic Census", style="Title.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(header, text="v5.2.13 - science scenarios, resume and figure gallery").grid(row=0, column=1, sticky="w", padx=(12, 0))

        self.paned = ttk.Panedwindow(outer, orient="vertical")
        self.paned.grid(row=1, column=0, sticky="nsew")

        top = ttk.Frame(self.paned)
        bottom = ttk.Frame(self.paned)
        self.paned.add(top, weight=4)
        self.paned.add(bottom, weight=2)

        self.notebook = ttk.Notebook(top)
        self.notebook.pack(fill="both", expand=True)
        self._build_run_tab()
        for category in ["Biology", "Environment", "Extinctions", "Galaxy", "Planets & HZ", "Rare Earth", "COPT & Geophysics", "Performance", "Advanced"]:
            self._build_model_category_tab(category)

        self._build_console(bottom)

        status_frame = ttk.Frame(outer)
        status_frame.grid(row=2, column=0, sticky="ew", pady=(6, 0))
        status_frame.columnconfigure(0, weight=1)
        self.status_var = tk.StringVar(value="Ready")
        ttk.Label(status_frame, textvariable=self.status_var, style="Status.TLabel").grid(row=0, column=0, sticky="w")
        self.progress = ttk.Progressbar(status_frame, mode="indeterminate", length=180)
        self.progress.grid(row=0, column=1, sticky="e", padx=(8, 0))

    def _build_run_tab(self) -> None:
        tab = ScrollableFrame(self.notebook)
        self.notebook.add(tab, text="Run & Modes")
        frame = tab.inner
        frame.columnconfigure(1, weight=1)
        frame.columnconfigure(3, weight=1)

        ttk.Label(frame, text="Quick presets", style="Section.TLabel").grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 5))
        self.preset_var = tk.StringVar(value="Model defaults")
        preset_box = ttk.Combobox(frame, textvariable=self.preset_var, values=list(PRESETS), state="readonly", width=36)
        preset_box.grid(row=1, column=0, columnspan=2, sticky="ew", padx=(0, 8))
        apply_preset_button = ttk.Button(frame, text="Apply preset", command=self.apply_selected_preset)
        apply_preset_button.grid(row=1, column=2, sticky="w")
        self.preset_help_var = tk.StringVar(value=gui_help.preset_help(self.preset_var.get()))
        preset_help_label = ttk.Label(frame, textvariable=self.preset_help_var, wraplength=1100)
        preset_help_label.grid(row=2, column=0, columnspan=4, sticky="w", pady=(5, 0))
        self.preset_var.trace_add("write", self._on_preset_changed)
        for target in (preset_box, apply_preset_button, preset_help_label):
            self.tooltips.append(HoverTooltip(target, lambda: gui_help.preset_help(self.preset_var.get())))

        row = 3
        ttk.Separator(frame).grid(row=row, column=0, columnspan=4, sticky="ew", pady=8)
        row += 1
        ttk.Label(frame, text="Modes", style="Section.TLabel").grid(row=row, column=0, columnspan=4, sticky="w")
        row += 1
        ttk.Label(
            frame,
            text="For a single scenario, its preset values are copied into the visible fields. What you see when you press Run is what the model uses. Hover over any label or control for a plain-language explanation.",
            wraplength=1100,
        ).grid(row=row, column=0, columnspan=4, sticky="w", pady=(0, 6))
        row += 1
        row = self._render_run_fields(frame, RUN_MODE_FIELDS, row)
        row = self._render_model_fields(frame, MODEL_MODE_FIELDS, row)

        # Optional scientific data: users can install the pinned upstream dataset
        # from the GUI without changing model assumptions or leaving the app.
        download_controls = ttk.Frame(frame)
        download_controls.grid(row=row, column=0, columnspan=4, sticky="ew", pady=(5, 6))
        ttk.Label(download_controls, text="Kimura–Ikoma M-dwarf water tables:").pack(side="left", padx=(0, 9))
        self._add_kimura_button(download_controls, "Download / Verify data")
        ttk.Label(download_controls, textvariable=self.kimura_status_var).pack(side="left", padx=(10, 0))
        row += 1

        ttk.Separator(frame).grid(row=row, column=0, columnspan=4, sticky="ew", pady=8)
        row += 1
        ttk.Label(frame, text="Run size, output, and reproducibility", style="Section.TLabel").grid(row=row, column=0, columnspan=4, sticky="w")
        row += 1
        ttk.Label(frame, text="Weighted resolution preset").grid(row=row, column=0, sticky="w", padx=(0, 8), pady=3)
        self.resolution_var = tk.StringVar(value="Custom")
        resolution_box = ttk.Combobox(frame, textvariable=self.resolution_var, values=list(RESOLUTION_PRESETS), state="readonly", width=46)
        resolution_box.grid(row=row, column=1, sticky="ew", padx=(0, 8), pady=3)
        resolution_button = ttk.Button(frame, text="Apply resolution", command=self.apply_resolution_preset)
        resolution_button.grid(row=row, column=2, sticky="w", pady=3)
        self.resolution_help_var = tk.StringVar(value=self._resolution_help("Custom"))
        resolution_help = ttk.Label(frame, textvariable=self.resolution_help_var, wraplength=520)
        resolution_help.grid(row=row, column=3, sticky="w", pady=3)
        self.resolution_var.trace_add("write", self._on_resolution_preset_changed)
        for target in (resolution_box, resolution_button, resolution_help):
            self.tooltips.append(HoverTooltip(target, lambda: self._resolution_help(self.resolution_var.get())))
        row += 1
        row = self._render_run_fields(frame, RUN_CONTROL_FIELDS, row)

        ttk.Separator(frame).grid(row=row, column=0, columnspan=4, sticky="ew", pady=8)
        row += 1
        buttons = ttk.Frame(frame)
        buttons.grid(row=row, column=0, columnspan=4, sticky="ew", pady=(4, 8))
        for col in range(8):
            buttons.columnconfigure(col, weight=0)
        ttk.Button(buttons, text="Start / Continue", command=self.run_model).grid(row=0, column=0, padx=(0, 6))
        ttk.Button(buttons, text="Resume previous run...", command=self.resume_previous_run_dialog).grid(row=0, column=1, padx=6)
        ttk.Button(buttons, text="Stop", command=self.stop_model).grid(row=0, column=2, padx=6)
        ttk.Button(buttons, text="Validate settings", command=self.validate_settings_dialog).grid(row=0, column=3, padx=6)
        ttk.Button(buttons, text="Save settings...", command=self.save_settings_dialog).grid(row=0, column=4, padx=6)
        ttk.Button(buttons, text="Load settings...", command=self.load_settings_dialog).grid(row=0, column=5, padx=6)
        ttk.Button(buttons, text="Reset defaults", command=self.reset_defaults).grid(row=0, column=6, padx=6)
        ttk.Button(buttons, text="Open run folder", command=self.open_run_folder).grid(row=0, column=7, padx=6)

    def _build_model_category_tab(self, category: str) -> None:
        tab = ScrollableFrame(self.notebook)
        self.notebook.add(tab, text=category)
        frame = tab.inner
        frame.columnconfigure(1, weight=1)
        frame.columnconfigure(3, weight=1)
        names = [f.name for f in dataclasses.fields(model.ModelParams) if model_category(f.name) == category]
        if not names:
            ttk.Label(frame, text="No parameters in this category.").grid(row=0, column=0, sticky="w")
            return
        self._render_model_fields(frame, names, 0)

    def _render_run_fields(self, parent: ttk.Frame, names: Iterable[str], start_row: int) -> int:
        row = start_row
        col_pair = 0
        for name in names:
            if name not in self.run_actions:
                continue
            action = self.run_actions[name]
            default = action.default
            var = self._make_var(default)
            self.run_options[name] = var
            if name == "hypothesis":
                var.trace_add("write", self._on_hypothesis_changed)
            if name in {"n_cells", "n_mcr"}:
                var.trace_add("write", self._on_run_size_changed)
            pair_col = (col_pair % 2) * 2
            if col_pair and pair_col == 0:
                row += 1
            self._add_field(parent, row, pair_col, name, var, default, getattr(action, "choices", None), run_field=True)
            col_pair += 1
        return row + 1

    def _render_model_fields(self, parent: ttk.Frame, names: Iterable[str], start_row: int) -> int:
        row = start_row
        col_pair = 0
        for name in names:
            field_def = self.model_field_map[name]
            default = getattr(self.model_defaults, name)
            if name in self.model_vars:
                var = self.model_vars[name]
            else:
                var = self._make_var(default)
                self.model_vars[name] = var
                var.trace_add("write", lambda *_args, n=name: self._mark_model_dirty(n))
                if name in {"copt_mode", "copt_drake_proxy_factor", "ultra_geology_probability"}:
                    var.trace_add("write", self._on_copt_mode_changed)
                if name in {"water_inventory_source", "copt_water_model"}:
                    var.trace_add("write", lambda *_args: self._refresh_water_controls())
            pair_col = (col_pair % 2) * 2
            if col_pair and pair_col == 0:
                row += 1
            self._add_field(parent, row, pair_col, name, var, default, MODEL_CHOICES.get(name), run_field=False)
            col_pair += 1
        return row + 1

    def _make_var(self, default: Any) -> tk.Variable:
        if isinstance(default, bool):
            return tk.BooleanVar(value=default)
        value = "" if default is None else str(default)
        return tk.StringVar(value=value)

    def _add_field(
        self,
        parent: ttk.Frame,
        row: int,
        col: int,
        name: str,
        var: tk.Variable,
        default: Any,
        choices: Optional[Iterable[Any]],
        run_field: bool,
    ) -> None:
        label = ttk.Label(parent, text=humanize(name))
        label.grid(row=row, column=col, sticky="w", padx=(0, 6), pady=3)
        width = 28
        if isinstance(default, bool):
            widget: tk.Widget = ttk.Checkbutton(parent, variable=var)
        elif choices:
            widget = ttk.Combobox(parent, textvariable=var, values=[str(v) for v in choices], state="readonly", width=width)
        else:
            entry_frame = ttk.Frame(parent)
            entry_frame.columnconfigure(0, weight=1)
            entry = ttk.Entry(entry_frame, textvariable=var, width=width)
            entry.grid(row=0, column=0, sticky="ew")
            if name in {"outfile"}:
                ttk.Button(entry_frame, text="...", width=3, command=lambda n=name: self._browse_output(n)).grid(row=0, column=1, padx=(4, 0))
            elif name in {"checkpoint_dir"}:
                ttk.Button(entry_frame, text="...", width=3, command=lambda n=name: self._browse_directory(n, run_field=True)).grid(row=0, column=1, padx=(4, 0))
            elif name == "copt_kimura_ikoma_data_path":
                ttk.Button(entry_frame, text="...", width=3, command=lambda n=name: self._browse_ki22(n)).grid(row=0, column=1, padx=(4, 0))
                self._add_kimura_button(entry_frame, "Download / Verify", row=0, column=2)
            widget = entry_frame
        widget.grid(row=row, column=col + 1, sticky="ew", padx=(0, 14), pady=3)
        self.field_widgets[name] = widget

        def help_provider(n=name, v=var) -> str:
            return gui_help.field_help(n, v.get())

        targets = [label, widget]
        targets.extend(widget.winfo_children())
        for target in targets:
            target.bind("<Enter>", lambda _e, n=name, p=help_provider: self._show_help(n, p()), add="+")
            self.tooltips.append(HoverTooltip(target, help_provider))

    def _show_help(self, name: str, help_text: str) -> None:
        if hasattr(self, "status_var") and self.process is None:
            self.status_var.set(f"{name}: {help_text}")

    def _on_preset_changed(self, *_args: Any) -> None:
        if hasattr(self, "preset_help_var"):
            self.preset_help_var.set(gui_help.preset_help(self.preset_var.get()))
        if hasattr(self, "status_var") and self.process is None:
            self.status_var.set(gui_help.preset_help(self.preset_var.get()))

    def _resolution_help(self, name: str) -> str:
        preset = RESOLUTION_PRESETS.get(name)
        if preset is None:
            return ("Manual run size. Resolution presets affect only weighted-mode cells/MCR and MCR count; "
                    "they do not change any scientific assumptions.")
        return (f"Sets {int(preset['n_cells']):,} cells/MCR and {int(preset['n_mcr'])} MCRs. "
                f"Ultra-Strict reference sampling: {preset['reference_noise']}. "
                "Noise figures are rough reference values from a sparse Ultra-Strict case, not a universal error bar.")

    def _on_resolution_preset_changed(self, *_args: Any) -> None:
        if hasattr(self, "resolution_help_var"):
            self.resolution_help_var.set(self._resolution_help(self.resolution_var.get()))

    def _on_run_size_changed(self, *_args: Any) -> None:
        if self._suspend_dirty or self._resolution_sync_in_progress or not hasattr(self, "resolution_var"):
            return
        self._sync_resolution_selector_from_values()

    def _sync_resolution_selector_from_values(self) -> None:
        if not hasattr(self, "resolution_var") or "n_cells" not in self.run_options or "n_mcr" not in self.run_options:
            return
        try:
            n_cells = int(str(self.run_options["n_cells"].get()).strip())
            n_mcr = int(str(self.run_options["n_mcr"].get()).strip())
        except Exception:
            match = "Custom"
        else:
            match = "Custom"
            for name, preset in RESOLUTION_PRESETS.items():
                if preset and int(preset["n_cells"]) == n_cells and int(preset["n_mcr"]) == n_mcr:
                    match = name
                    break
        self._resolution_sync_in_progress = True
        try:
            self.resolution_var.set(match)
        finally:
            self._resolution_sync_in_progress = False

    def apply_resolution_preset(self) -> None:
        name = self.resolution_var.get()
        preset = RESOLUTION_PRESETS.get(name)
        if preset is None:
            if hasattr(self, "status_var"):
                self.status_var.set("Resolution is Custom; enter cells/MCR and MCRs manually.")
            return
        self._resolution_sync_in_progress = True
        try:
            if "galaxy_mode" in self.run_options:
                self.run_options["galaxy_mode"].set("weighted_galaxy")
            self.run_options["n_cells"].set(int(preset["n_cells"]))
            self.run_options["n_mcr"].set(int(preset["n_mcr"]))
        finally:
            self._resolution_sync_in_progress = False
        if hasattr(self, "status_var"):
            self.status_var.set(f"Applied weighted resolution: {name}. {preset['reference_noise']} (reference only).")

    def _mark_model_dirty(self, name: str) -> None:
        if not self._suspend_dirty:
            self.model_dirty.add(name)

    def _refresh_water_controls(self) -> None:
        if "water_inventory_source" not in self.model_vars:
            return
        alternate = self.model_vars["water_inventory_source"].get() == "copt_parameters"
        empirical = (self.model_vars.get("copt_water_model") is not None
                     and self.model_vars["copt_water_model"].get() == "kimura_ikoma_approx"
                     and self.model_vars.get("copt_mode") is not None
                     and self.model_vars["copt_mode"].get() == "conditional")
        for name in ["copt_water_median_oceans", "copt_water_sigma_dex", "pms_initial_water_median_oceans", "pms_initial_water_sigma_dex"]:
            frame = self.field_widgets.get(name)
            if frame is None:
                continue
            enabled = not empirical and (alternate if name.startswith("copt_") else not alternate)
            for child in frame.winfo_children():
                if isinstance(child, ttk.Entry):
                    child.configure(state="normal" if enabled else "disabled")

    def _safe_current_model_value(self, name: str, fallback: Any) -> Any:
        """Read one GUI field without making scenario selection depend on unrelated invalid entries."""
        var = self.model_vars.get(name)
        if var is None:
            return fallback
        default = getattr(self.model_defaults, name)
        try:
            return self._coerce(var.get(), default, name)
        except Exception:
            return fallback

    def _scenario_reference_params(self) -> model.ModelParams:
        """Base state used only to resolve context-dependent preset values visibly."""
        base = model.ModelParams()
        for name in ("copt_mode", "copt_drake_proxy_factor", "ultra_geology_probability"):
            if hasattr(base, name):
                setattr(base, name, self._safe_current_model_value(name, getattr(base, name)))
        return base

    def _on_hypothesis_changed(self, *_args: Any) -> None:
        if self._suspend_dirty or self._scenario_sync_in_progress:
            return
        self._sync_visible_scenario_fields()

    def _on_copt_mode_changed(self, *_args: Any) -> None:
        if self._suspend_dirty or self._scenario_sync_in_progress:
            return
        self._sync_copt_dependent_scenario_fields()
        self._refresh_water_controls()

    def _single_selected_hypothesis(self) -> Optional[str]:
        var = self.run_options.get("hypothesis")
        if var is None:
            return None
        try:
            hypotheses = model._expand_hypotheses(str(var.get()))
        except Exception:
            return None
        return hypotheses[0] if len(hypotheses) == 1 else None

    def _sync_visible_scenario_fields(self, announce: bool = True) -> None:
        """Copy the selected single-scenario preset into the visible GUI fields.

        This removes hidden preset precedence. After this copy, users may edit any
        field; all visible values are sent back as final overrides when the run starts.
        """
        hypothesis = self._single_selected_hypothesis()
        if hypothesis is None:
            if announce and hasattr(self, "status_var"):
                self.status_var.set(
                    "Multiple scenarios selected: each keeps its own preset; fields you edit are shared overrides."
                )
            return
        base = self._scenario_reference_params()
        scenario = model.apply_hypothesis_preset(base, hypothesis)
        previous_suspend = self._suspend_dirty
        self._scenario_sync_in_progress = True
        self._suspend_dirty = True
        try:
            for name in SCENARIO_MANAGED_FIELDS:
                if name in self.model_vars:
                    self.model_vars[name].set(getattr(scenario, name))
            self.model_dirty.difference_update(SCENARIO_MANAGED_FIELDS)
        finally:
            self._suspend_dirty = previous_suspend
            self._scenario_sync_in_progress = False
        if announce and hasattr(self, "status_var"):
            self.status_var.set(
                f"Scenario defaults shown in fields: {hypothesis}. Edit any field afterward to override it."
            )

    def _sync_copt_dependent_scenario_fields(self) -> None:
        """Refresh only preset fields whose resolved value depends on COPT mode."""
        hypothesis = self._single_selected_hypothesis()
        if hypothesis is None:
            return
        base = self._scenario_reference_params()
        scenario = model.apply_hypothesis_preset(base, hypothesis)
        previous_suspend = self._suspend_dirty
        self._scenario_sync_in_progress = True
        self._suspend_dirty = True
        try:
            for name in SCENARIO_COPT_DEPENDENT_FIELDS:
                if name in self.model_vars:
                    self.model_vars[name].set(getattr(scenario, name))
            self.model_dirty.difference_update(SCENARIO_COPT_DEPENDENT_FIELDS)
        finally:
            self._suspend_dirty = previous_suspend
            self._scenario_sync_in_progress = False

    def _browse_output(self, name: str) -> None:
        current = str(self.run_options[name].get() or "galactic_census_results.png")
        initial = Path(current)
        filename = filedialog.asksaveasfilename(
            title="Choose result plot filename",
            initialdir=str((PACKAGE_DIR / initial.parent).resolve()) if not initial.is_absolute() else str(initial.parent),
            initialfile=initial.name,
            defaultextension=".png",
            filetypes=[("PNG image", "*.png"), ("All files", "*.*")],
        )
        if filename:
            try:
                rel = Path(filename).resolve().relative_to(PACKAGE_DIR)
                self.run_options[name].set(str(rel))
            except ValueError:
                self.run_options[name].set(filename)

    def _browse_directory(self, name: str, run_field: bool = False) -> None:
        directory = filedialog.askdirectory(title=f"Choose {humanize(name)}")
        if directory:
            target = self.run_options if run_field else self.model_vars
            target[name].set(directory)

    @staticmethod
    def _kimura_initial_status() -> str:
        """Existence is not a verification claim; verification occurs on demand."""
        return "Local file found (not yet verified)" if kimura_data.TARGET.is_file() else "Not installed"

    def _add_kimura_button(
        self, parent: ttk.Frame, label: str, *, row: int | None = None, column: int = 0
    ) -> None:
        """Add a control wired to the same asynchronous upstream installer."""
        button = ttk.Button(parent, text=label, command=self.download_kimura_from_gui)
        if row is None:
            button.pack(side="left")
        else:
            button.grid(row=row, column=column, padx=(5, 0))
        if self.kimura_downloading:
            button.configure(state="disabled")
        self.kimura_buttons.append(button)
        self.tooltips.append(HoverTooltip(
            button,
            lambda: "Fetch the original Kimura–Ikoma 2022 M-dwarf tables from a pinned "
                    "upstream commit, validate their hashes, and save them beside the model. "
                    "Does not change the selected planetary water model.",
        ))

    def download_kimura_from_gui(self, *, force: bool = False) -> None:
        """Download or verify Kimura data without blocking the Tk main thread."""
        if self.kimura_downloading:
            return
        self.kimura_downloading = True
        for button in self.kimura_buttons:
            button.configure(state="disabled")
        self.kimura_status_var.set("Downloading & verifying…" if force or not kimura_data.TARGET.exists()
                                   else "Verifying existing data…")
        self.status_var.set("Kimura–Ikoma data: processing")
        self.append_console(
            f"[GUI] Kimura–Ikoma dataset: {'re-download' if force else 'install / verify'} "
            f"from upstream revision {kimura_data.UPSTREAM_COMMIT}.\n"
        )

        def worker() -> None:
            try:
                def on_progress(received: int, total: int | None) -> None:
                    self.kimura_queue.put(("progress", (received, total)))

                destination = kimura_data.install(
                    target=kimura_data.TARGET, force=force, progress=on_progress
                )
            except Exception as exc:
                self.kimura_queue.put(("error", (str(exc), force)))
            else:
                self.kimura_queue.put(("success", str(destination)))

        threading.Thread(target=worker, daemon=True, name="kimura-data-download").start()

    def _poll_kimura_queue(self) -> None:
        """Apply worker notifications on Tk's UI thread; never touch widgets in worker."""
        try:
            while True:
                event, value = self.kimura_queue.get_nowait()
                if event == "progress":
                    received, total = value
                    mib = 1024 * 1024
                    if total is not None and total > 0:
                        pct = min(100, 100 * received / total)
                        self.kimura_status_var.set(f"Downloading {pct:.0f}% ({received/mib:.1f}/{total/mib:.1f} MiB)")
                    else:
                        self.kimura_status_var.set(f"Downloading {received/mib:.1f} MiB…")
                elif event == "success":
                    self._finish_kimura_download()
                    self.kimura_status_var.set("Installed and verified")
                    # The verified file lives in the package root, so the
                    # portable relative path works for CLI and saved presets.
                    if "copt_kimura_ikoma_data_path" in self.model_vars:
                        self.model_vars["copt_kimura_ikoma_data_path"].set(model.BUNDLED_KI22_FILENAME)
                    self.status_var.set("Kimura–Ikoma data installed and verified")
                    self.append_console(f"[GUI] Verified Kimura–Ikoma data at {value}.\n")
                    messagebox.showinfo(
                        "Kimura–Ikoma data ready",
                        "The original M-dwarf water tables were verified and saved to:\n\n"
                        f"{value}\n\n"
                        "Select 'kimura_ikoma_approx' as the COPT water model to use the tables. "
                        "This download has not changed your model assumptions.",
                    )
                elif event == "error":
                    error_message, was_forced = value
                    self._finish_kimura_download()
                    self.kimura_status_var.set("Install failed")
                    self.status_var.set("Kimura–Ikoma download / verification failed")
                    self.append_console(f"[GUI] Kimura–Ikoma download failed: {error_message}\n")
                    if kimura_data.TARGET.exists() and not was_forced:
                        if messagebox.askyesno(
                            "Could not verify existing Kimura–Ikoma data",
                            f"The existing data file failed validation:\n\n{error_message}\n\n"
                            "Re-download a verified copy from the original repository?",
                        ):
                            self.download_kimura_from_gui(force=True)
                    else:
                        messagebox.showerror(
                            "Kimura–Ikoma data unavailable",
                            f"Could not download or validate the data:\n\n{error_message}\n\n"
                            "Check your internet connection and try again. "
                            "Your existing model settings were not changed.",
                        )
        except queue.Empty:
            pass
        if self.root.winfo_exists():
            self.root.after(150, self._poll_kimura_queue)

    def _finish_kimura_download(self) -> None:
        self.kimura_downloading = False
        for button in self.kimura_buttons:
            button.configure(state="normal")

    def _browse_ki22(self, name: str) -> None:
        filename = filedialog.askopenfilename(
            title="Choose Kimura-Ikoma data ZIP or file (a directory can also be typed manually)",
            initialdir=str(PACKAGE_DIR),
            filetypes=[("ZIP files", "*.zip"), ("Text files", "*.txt"), ("All files", "*.*")],
        )
        if filename:
            self.model_vars[name].set(filename)

    def reset_defaults(self, announce: bool = True) -> None:
        previous = self._suspend_dirty
        self._suspend_dirty = True
        try:
            defaults = self.parser.parse_args([])
            for name, var in self.run_options.items():
                value = getattr(defaults, name)
                var.set("" if value is None else value)
            fresh = model.ModelParams()
            for name, var in self.model_vars.items():
                var.set(getattr(fresh, name))
            self.model_dirty.clear()
        finally:
            self._suspend_dirty = previous
        if hasattr(self, "resolution_var"):
            self._sync_resolution_selector_from_values()
        if announce and hasattr(self, "status_var"):
            self.status_var.set("Reset to model and run defaults")
        self._refresh_water_controls()

    def apply_selected_preset(self) -> None:
        name = self.preset_var.get()
        if name == "Model defaults":
            self.reset_defaults()
            return
        payload = PRESETS.get(name, {})
        self.reset_defaults(announce=False)
        previous = self._suspend_dirty
        self._suspend_dirty = True
        try:
            for key, value in payload.get("run_options", {}).items():
                if key in self.run_options:
                    self.run_options[key].set(value)
            for key, value in payload.get("model_params", {}).items():
                if key in self.model_vars:
                    self.model_vars[key].set(value)
        finally:
            self._suspend_dirty = previous
        # Resolve the scenario after COPT mode is visible, then reapply the
        # preset's explicit values. This lets a named preset intentionally
        # override a hypothesis default such as Ultra Strict F_LIFE=0.8.
        self._sync_visible_scenario_fields(announce=False)
        previous = self._suspend_dirty
        self._suspend_dirty = True
        try:
            for key, value in payload.get("model_params", {}).items():
                if key in self.model_vars:
                    self.model_vars[key].set(value)
        finally:
            self._suspend_dirty = previous
        self._refresh_water_controls()
        self._sync_resolution_selector_from_values()
        self.status_var.set(f"Applied preset visibly: {name}. Visible values are final when Run is pressed.")

    @staticmethod
    def _coerce(value: Any, default: Any, name: str) -> Any:
        if isinstance(default, bool):
            return bool(value)
        if default is None:
            text = str(value).strip()
            return None if text == "" else float(text)
        if isinstance(default, int) and not isinstance(default, bool):
            text = str(value).strip()
            if text == "":
                raise ValueError(f"{name} cannot be blank")
            return int(text)
        if isinstance(default, float):
            text = str(value).strip()
            if text == "":
                raise ValueError(f"{name} cannot be blank")
            return float(text)
        return str(value)

    def collect_settings(self) -> Dict[str, Any]:
        parser_defaults = self.parser.parse_args([])
        run_options: Dict[str, Any] = {}
        for name, var in self.run_options.items():
            default = getattr(parser_defaults, name)
            run_options[name] = self._coerce(var.get(), default, name)

        model_params: Dict[str, Any] = {}
        defaults = model.ModelParams()
        for name, var in self.model_vars.items():
            default = getattr(defaults, name)
            model_params[name] = self._coerce(var.get(), default, name)

        selected = model._expand_hypotheses(str(run_options.get("hypothesis", "baseline")))
        if len(selected) == 1:
            # Single-scenario GUI contract: every visible model field is final.
            # Reapply the complete visible state after the backend scenario preset,
            # eliminating hidden precedence (e.g. visible f_life=0.005 vs preset 0.8).
            post_preset = dict(model_params)
        else:
            # A multi-scenario run has intentionally different scenario defaults.
            # Only fields explicitly edited in the GUI are shared overrides.
            post_preset = {name: model_params[name] for name in sorted(self.model_dirty)}
        return {
            "schema_version": SETTINGS_SCHEMA_VERSION,
            "run_options": run_options,
            "model_params": model_params,
            "post_preset_model_params": post_preset,
            "metadata": {
                "created_by": "galactic_census_gui.py",
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "model_source": MODEL_SCRIPT.name,
                "model_version": model.MODEL_VERSION,
                "edited_model_params": sorted(self.model_dirty),
                "resolution_preset": self.resolution_var.get() if hasattr(self, "resolution_var") else "Custom",
            },
        }

    def apply_settings(self, payload: Dict[str, Any]) -> None:
        run_options = payload.get("run_options", {})
        model_params = payload.get("model_params", {})
        post_preset = payload.get("post_preset_model_params", {})
        unknown_run = sorted(set(run_options) - set(self.run_options))
        unknown_model = sorted((set(model_params) | set(post_preset)) - set(self.model_vars))
        if unknown_run or unknown_model:
            parts = []
            if unknown_run:
                parts.append("run options: " + ", ".join(unknown_run))
            if unknown_model:
                parts.append("model parameters: " + ", ".join(unknown_model))
            if not messagebox.askyesno("Unknown settings", "The file contains settings this GUI does not expose:\n\n" + "\n".join(parts) + "\n\nLoad the known settings anyway?"):
                return
        previous = self._suspend_dirty
        self.reset_defaults(announce=False)
        self._suspend_dirty = True
        try:
            for name, value in run_options.items():
                if name in self.run_options:
                    self.run_options[name].set("" if value is None else value)
            for name, value in model_params.items():
                if name in self.model_vars:
                    self.model_vars[name].set(value)
            for name, value in post_preset.items():
                if name in self.model_vars:
                    self.model_vars[name].set(value)
            edited = payload.get("metadata", {}).get("edited_model_params")
            self.model_dirty = {name for name in (post_preset if edited is None else edited) if name in self.model_vars}
        finally:
            self._suspend_dirty = previous
        requested_resolution = payload.get("metadata", {}).get("resolution_preset")
        if hasattr(self, "resolution_var") and requested_resolution in RESOLUTION_PRESETS:
            self.resolution_var.set(requested_resolution)
            preset = RESOLUTION_PRESETS.get(requested_resolution)
            if preset is not None:
                try:
                    if (int(str(self.run_options["n_cells"].get())) != int(preset["n_cells"]) or
                            int(str(self.run_options["n_mcr"].get())) != int(preset["n_mcr"])):
                        self.resolution_var.set("Custom")
                except Exception:
                    self.resolution_var.set("Custom")
        elif hasattr(self, "resolution_var"):
            self._sync_resolution_selector_from_values()
        self.status_var.set("Settings loaded")
        self._refresh_water_controls()

    def _validated_payload(self) -> Dict[str, Any]:
        payload = self.collect_settings()
        run = payload["run_options"]
        args = self.parser.parse_args([])
        for name, value in run.items():
            setattr(args, name, value)
        setattr(args, "_settings_model_params", dict(payload["model_params"]))
        params = model.params_from_args(args)
        model.validate_params(params)
        post = dict(payload.get("post_preset_model_params", {}))
        for hypothesis in model._expand_hypotheses(args.hypothesis):
            scenario = model.apply_hypothesis_preset(params, hypothesis)
            scenario = model._apply_model_param_overrides(scenario, post)
            model.validate_params(scenario)
        if args.westby in {"weak", "strong", "both"}:
            scenario = model.apply_hypothesis_preset(params, "baseline")
            scenario = model._apply_model_param_overrides(scenario, post)
            model.validate_params(scenario)
        if args.n_mcr <= 0 or args.n_stars <= 0 or args.n_cells <= 0 or args.n_stars_mw <= 0:
            raise ValueError("n_mcr, n_stars, n_cells, and n_stars_mw must be positive")
        if args.workers < 0:
            raise ValueError("workers must be zero (automatic) or a positive integer")
        if args.param_sets <= 0:
            raise ValueError("param_sets must be positive")
        return payload

    def validate_settings_dialog(self) -> None:
        try:
            self._validated_payload()
        except Exception as exc:
            messagebox.showerror("Invalid settings", str(exc))
            self.status_var.set(f"Settings invalid: {exc}")
            return
        messagebox.showinfo("Settings valid", "All run controls and ModelParams passed validation.")
        self.status_var.set("Settings valid")

    def save_settings_dialog(self) -> None:
        try:
            payload = self._validated_payload()
        except Exception as exc:
            messagebox.showerror("Cannot save invalid settings", str(exc))
            return
        filename = filedialog.asksaveasfilename(
            title="Save Galactic Census settings",
            initialdir=str(PACKAGE_DIR),
            initialfile="galactic_census_gui_settings.json",
            defaultextension=".json",
            filetypes=[("JSON settings", "*.json"), ("All files", "*.*")],
        )
        if not filename:
            return
        path = Path(filename)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        self.last_settings_path = path
        self.status_var.set(f"Saved settings: {path}")

    def load_settings_dialog(self) -> None:
        filename = filedialog.askopenfilename(
            title="Load Galactic Census settings",
            initialdir=str(PACKAGE_DIR),
            filetypes=[("JSON settings", "*.json"), ("All files", "*.*")],
        )
        if not filename:
            return
        try:
            payload = json.loads(Path(filename).read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("Settings file must contain a JSON object")
            self.apply_settings(payload)
            self.last_settings_path = Path(filename)
        except Exception as exc:
            messagebox.showerror("Could not load settings", str(exc))

    @staticmethod
    def _resolve_checkpoint_dir(value: Any) -> Path:
        text = str(value or "checkpoints").strip() or "checkpoints"
        path = Path(text).expanduser()
        if not path.is_absolute():
            path = PACKAGE_DIR / path
        return path.resolve()

    @staticmethod
    def _checkpoint_artifacts_exist(path: Path) -> bool:
        if not path.is_dir():
            return False
        return any(path.glob("*.progress.pkl")) or any(path.glob("*.jsonl"))

    @staticmethod
    def _create_checkpoint_run_dir(base_dir: Path, stamp: str) -> Path:
        base_dir.mkdir(parents=True, exist_ok=True)
        for _ in range(32):
            candidate = base_dir / f"run_{stamp}_{uuid.uuid4().hex[:8]}"
            try:
                candidate.mkdir(parents=False, exist_ok=False)
                return candidate.resolve()
            except FileExistsError:
                continue
        raise FileExistsError(f"Could not allocate a unique checkpoint run directory under {base_dir}")

    def resume_previous_run_dialog(self) -> None:
        """Load an earlier run's exact settings and arm Resume explicitly."""
        initial = GUI_RUN_DIR if GUI_RUN_DIR.exists() else PACKAGE_DIR
        filename = filedialog.askopenfilename(
            title="Resume previous run - select run_settings.json or the run's settings_*.json",
            initialdir=str(initial),
            filetypes=[("Run settings", "*.json"), ("All files", "*.*")],
        )
        if not filename:
            return
        try:
            path = Path(filename)
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("Selected file must contain a JSON settings object")
            run = dict(payload.get("run_options", {}))
            # GUI launch settings from v5.2.6/v5.2.7 contain this hidden, stale
            # per-process stop flag. Never carry it into a resumed run.
            run.pop("stop_request_file", None)
            checkpoint_dir = self._resolve_checkpoint_dir(run.get("checkpoint_dir", "checkpoints"))
            if not self._checkpoint_artifacts_exist(checkpoint_dir):
                raise FileNotFoundError(
                    f"No checkpoint files were found in {checkpoint_dir}. "
                    "Select the settings file belonging to the checkpointed run."
                )
            run["checkpoint"] = True
            run["resume"] = True
            run["checkpoint_fsync"] = True
            run["checkpoint_dir"] = str(checkpoint_dir)
            payload = dict(payload)
            payload["run_options"] = run
            self.apply_settings(payload)
            self.last_settings_path = path
            self.status_var.set(f"Resume armed: {checkpoint_dir}")
            messagebox.showinfo(
                "Resume armed",
                "The previous run settings were loaded and Resume is ON.\n\n"
                f"Checkpoint folder:\n{checkpoint_dir}\n\n"
                "Press Start / Continue to continue that checkpoint. It will NOT create or overwrite a different checkpoint set.",
            )
        except Exception as exc:
            messagebox.showerror("Could not arm resume", str(exc))

    def _build_console(self, parent: ttk.Frame) -> None:
        parent.rowconfigure(1, weight=1)
        parent.columnconfigure(0, weight=1)
        toolbar = ttk.Frame(parent)
        toolbar.grid(row=0, column=0, sticky="ew", pady=(4, 4))
        ttk.Label(toolbar, text="Run output", style="Section.TLabel").pack(side="left")
        ttk.Button(toolbar, text="Clear", command=lambda: self.console.delete("1.0", "end")).pack(side="right")
        self.console = tk.Text(parent, wrap="none", height=12, font=("Consolas", 9))
        yscroll = ttk.Scrollbar(parent, orient="vertical", command=self.console.yview)
        xscroll = ttk.Scrollbar(parent, orient="horizontal", command=self.console.xview)
        self.console.configure(yscrollcommand=yscroll.set, xscrollcommand=xscroll.set)
        self.console.grid(row=1, column=0, sticky="nsew")
        yscroll.grid(row=1, column=1, sticky="ns")
        xscroll.grid(row=2, column=0, sticky="ew")

    def append_console(self, text: str) -> None:
        self.console.insert("end", text)
        self.console.see("end")

    def run_model(self) -> None:
        if self.process is not None:
            messagebox.showwarning("Already running", "A model run is already active.")
            return
        try:
            payload = self._validated_payload()
        except Exception as exc:
            messagebox.showerror("Invalid settings", str(exc))
            self.status_var.set(f"Settings invalid: {exc}")
            return

        GUI_RUN_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        settings_path = GUI_RUN_DIR / f"settings_{stamp}.json"
        stop_file = (GUI_RUN_DIR / f"stop_request_{stamp}.flag").resolve()
        try:
            stop_file.unlink(missing_ok=True)
        except OSError:
            pass

        run_payload = json.loads(json.dumps(payload))
        run_options = run_payload["run_options"]
        resume_requested = bool(run_options.get("resume"))
        checkpoint_enabled = bool(run_options.get("checkpoint") or resume_requested)
        checkpoint_dir: Optional[Path] = None

        if checkpoint_enabled:
            requested_dir = self._resolve_checkpoint_dir(run_options.get("checkpoint_dir", "checkpoints"))
            if resume_requested:
                # Resume is read-only with respect to run selection: never invent
                # a new directory and never silently fall back to a fresh run.
                if not self._checkpoint_artifacts_exist(requested_dir):
                    messagebox.showerror(
                        "No checkpoint to resume",
                        f"Resume is ON, but no checkpoint files exist in:\n{requested_dir}\n\n"
                        "Use 'Resume previous run...' to select the correct run. Nothing was started or overwritten.",
                    )
                    self.status_var.set("Resume refused: no checkpoint found")
                    return
                checkpoint_dir = requested_dir
            else:
                # Every fresh run owns a brand-new checkpoint directory. The
                # UUID makes collisions impossible even if two runs start in
                # the same microsecond or reuse the same scenario/seed.
                checkpoint_dir = self._create_checkpoint_run_dir(requested_dir, stamp)
            run_options["checkpoint_dir"] = str(checkpoint_dir)

        # Save an exact, reusable settings snapshot without the transient stop
        # flag. New checkpoint runs also keep a copy beside their checkpoints.
        reusable_payload = json.loads(json.dumps(run_payload))
        reusable_payload["run_options"].pop("stop_request_file", None)
        reusable_payload.setdefault("metadata", {})["checkpoint_directory"] = str(checkpoint_dir) if checkpoint_dir else ""
        reusable_payload["metadata"]["resume_requested"] = resume_requested
        if checkpoint_dir is not None and not resume_requested:
            (checkpoint_dir / RUN_SETTINGS_FILENAME).write_text(
                json.dumps(reusable_payload, indent=2, sort_keys=True), encoding="utf-8"
            )

        # Default GUI galleries are isolated per launch. Users can supply a
        # custom gallery folder (e.g. docs/figures) to export GitHub-ready plots.
        if run_options.get("gallery_dir", "results/figures") in ("", "results/figures"):
            run_options["gallery_dir"] = str((GUI_RUN_DIR / f"figures_{stamp}").resolve())
        run_payload["run_options"]["stop_request_file"] = str(stop_file)
        settings_path.write_text(json.dumps(run_payload, indent=2, sort_keys=True), encoding="utf-8")
        (GUI_RUN_DIR / "last_settings.json").write_text(json.dumps(reusable_payload, indent=2, sort_keys=True), encoding="utf-8")
        self.last_settings_path = settings_path
        self.current_stop_file = stop_file
        self._run_checkpoint_enabled = checkpoint_enabled
        self._graceful_stop_requested = False
        self._safe_stop_observed = False

        command = [sys.executable, "-u", str(MODEL_SCRIPT), "--settings_file", str(settings_path)]
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env.setdefault("MPLBACKEND", "Agg")
        self.append_console("\n" + "=" * 80 + "\n")
        self.append_console(f"Settings: {settings_path}\n")
        self.append_console(f"Launching: {Path(sys.executable).name} {MODEL_SCRIPT.name} --settings_file {settings_path.name}\n")
        if checkpoint_dir is not None:
            mode = "RESUME" if resume_requested else "NEW isolated run"
            self.append_console(f"Checkpoint mode: {mode}\nCheckpoint folder: {checkpoint_dir}\n")
        self.append_console("\n")
        self.append_console(
            "The completed MCR line appears only after one full realisation. "
            "Long runs report synthesis progress and ETA every 10 seconds. "
            "With Checkpoint enabled, every completed stellar chunk is atomically resumable.\n\n"
        )

        try:
            popen_options: Dict[str, Any] = {}
            if os.name == "nt":
                popen_options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
            else:
                popen_options["start_new_session"] = True
            self.process = subprocess.Popen(
                command,
                cwd=str(PACKAGE_DIR),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
                **popen_options,
            )
        except Exception as exc:
            self.process = None
            messagebox.showerror("Could not start model", str(exc))
            return

        self.status_var.set("Model running")
        self.progress.start(10)
        threading.Thread(target=self._reader_thread, daemon=True).start()

    def _reader_thread(self) -> None:
        assert self.process is not None
        proc = self.process
        try:
            if proc.stdout is not None:
                for line in proc.stdout:
                    if "SAFE STOP" in line:
                        self._safe_stop_observed = True
                    self.output_queue.put(line)
            rc = proc.wait()
            self.output_queue.put(f"\n[GUI] Model exited with code {rc}.\n")
        except Exception as exc:
            self.output_queue.put(f"\n[GUI] Output reader error: {exc}\n")
        finally:
            self.output_queue.put(None)

    def _poll_output_queue(self) -> None:
        try:
            while True:
                item = self.output_queue.get_nowait()
                if item is None:
                    rc = self.process.returncode if self.process is not None else None
                    if self.process is not None and self.process.stdout is not None:
                        try:
                            self.process.stdout.close()
                        except Exception:
                            pass
                    self.progress.stop()
                    if self._safe_stop_observed:
                        self.status_var.set("Run safely stopped; full checkpoints saved")
                    else:
                        self.status_var.set("Run completed" if rc == 0 else f"Run stopped/failed (exit {rc})")
                    self.process = None
                    if self.current_stop_file is not None:
                        try:
                            self.current_stop_file.unlink(missing_ok=True)
                        except OSError:
                            pass
                    self.current_stop_file = None
                    self._graceful_stop_requested = False
                    if self._close_after_stop:
                        self.root.destroy()
                        return
                else:
                    self.append_console(item)
        except queue.Empty:
            pass
        self.root.after(100, self._poll_output_queue)

    def stop_model(self) -> None:
        if self.process is None or self.process.poll() is not None:
            self.status_var.set("No model process is running")
            return
        if not self._graceful_stop_requested:
            if not self._run_checkpoint_enabled:
                if messagebox.askyesno(
                    "Checkpoints were disabled",
                    "This run was started without Checkpoint/Resume enabled, so it cannot save full resumable state now. Force stop anyway?",
                ):
                    self._terminate_process_tree()
                return
            if self.current_stop_file is None:
                messagebox.showerror("Could not stop safely", "This run has no stop-request file. Use Force Stop only if necessary.")
                return
            try:
                self.current_stop_file.parent.mkdir(parents=True, exist_ok=True)
                self.current_stop_file.write_text("stop\n", encoding="utf-8")
                self._graceful_stop_requested = True
                self.status_var.set("Safe stop requested: finishing current stellar chunk and saving full checkpoint...")
                self.append_console(
                    "\n[GUI] SAFE STOP requested. Workers will finish their current stellar chunk, "
                    "atomically save full MCR state, then exit. Press Stop again only to FORCE kill.\n"
                )
            except Exception as exc:
                messagebox.showerror("Could not request safe stop", str(exc))
            return

        if not messagebox.askyesno(
            "Force stop?",
            "A safe stop is already pending. Force-killing now can discard work since the last completed stellar chunk. Force stop anyway?",
        ):
            return
        self.status_var.set("Force stopping model...")
        try:
            self._terminate_process_tree()
        except Exception as exc:
            messagebox.showerror("Could not force stop model", str(exc))

    def _terminate_process_tree(self) -> None:
        """Stop the model parent and every parallel MCR worker it created."""
        if self.process is None or self.process.poll() is not None:
            return
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(self.process.pid), "/T", "/F"],
                check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        else:
            os.killpg(os.getpgid(self.process.pid), signal.SIGTERM)

    def open_run_folder(self) -> None:
        GUI_RUN_DIR.mkdir(parents=True, exist_ok=True)
        path = str(GUI_RUN_DIR.resolve())
        try:
            if os.name == "nt":
                os.startfile(path)  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", path])
            else:
                subprocess.Popen(["xdg-open", path])
        except Exception as exc:
            messagebox.showerror("Could not open folder", str(exc))

    def _on_close(self) -> None:
        if self.process is not None:
            if not messagebox.askyesno(
                "Model is running",
                "Request a safe stop, save the current MCR chunks, then close the GUI?",
            ):
                return
            self._close_after_stop = True
            self.stop_model()
            return
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    GalacticCensusGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
