"""Abstract base class, typed configuration, and result objects for flattening backends."""

from __future__ import annotations

import copy
import json
import os
import time
import typing
import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from ..io import load_json
from ..logging import restore_logging, setup_logging
from ..metrics import compute_flatmap_metrics, write_metrics_sidecars
from ._threading import configure_threading


class FlattenCancelledError(Exception):
    """Raised when a flattening solve is cancelled via ``should_cancel``."""


def _unwrap_optional(annotation: Any) -> tuple[Any, bool]:
    """Return ``(inner_type, allows_none)`` for an annotation."""
    origin = typing.get_origin(annotation)
    if origin is typing.Union or isinstance(annotation, type(int | None)):
        args = typing.get_args(annotation)
        allows_none = type(None) in args
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) == 1:
            return non_none[0], allows_none
    return annotation, False


def _coerce_value(raw: Any, target_type: Any, current_value: Any) -> Any:
    """Coerce a CLI/JSON override value to match the target dataclass field type."""
    inner_type, allows_none = _unwrap_optional(target_type)

    if isinstance(raw, str):
        stripped = raw.strip()
        lower = stripped.lower()
        if allows_none and lower in ("none", "null"):
            return None

        if inner_type is bool:
            if lower in ("true", "1", "yes", "on"):
                return True
            if lower in ("false", "0", "no", "off"):
                return False
            raise ValueError(f"Cannot parse boolean from {raw!r}")

        if inner_type is int:
            return int(stripped)

        if inner_type is float:
            return float(stripped)

        if inner_type is str:
            return raw

        origin = typing.get_origin(inner_type)
        if origin in (tuple, list) or inner_type in (tuple, list):
            if stripped.startswith("[") or stripped.startswith("("):
                try:
                    parsed = json.loads(stripped.replace("(", "[").replace(")", "]"))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid sequence value {raw!r}: {exc}") from exc
            else:
                parts = [p.strip() for p in stripped.split(",") if p.strip()]
                parsed = []
                elem_args = typing.get_args(inner_type)
                elem_type = (
                    elem_args[0] if elem_args and elem_args[0] is not Ellipsis else None
                )
                for part in parts:
                    if elem_type is not None:
                        parsed.append(_coerce_value(part, elem_type, None))
                    else:
                        try:
                            parsed.append(json.loads(part))
                        except json.JSONDecodeError:
                            parsed.append(part)
            return (
                tuple(parsed)
                if (origin is tuple or inner_type is tuple)
                else list(parsed)
            )

        # Fallback JSON parse for untyped/complex values
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return raw

    if (typing.get_origin(inner_type) is tuple or inner_type is tuple) and isinstance(
        raw, list
    ):
        return tuple(raw)
    if (typing.get_origin(inner_type) is list or inner_type is list) and isinstance(
        raw, tuple
    ):
        return list(raw)
    return raw


def _parse_override_sequence(items: Sequence[str]) -> dict[str, Any]:
    """Parse ``KEY=VALUE`` strings into a mapping."""
    parsed: dict[str, Any] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Invalid override {item!r}; expected KEY=VALUE format.")
        key, value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Empty key in override {item!r}.")
        parsed[key] = value
    return parsed


def _apply_dataclass_updates(
    obj: Any, updates: Mapping[str, Any], *, strict: bool = True
) -> None:
    """Recursively apply flat, nested-dict, or dotted-key overrides to a dataclass."""
    type_hints = typing.get_type_hints(type(obj))
    field_map = {f.name: f for f in fields(obj)}

    for raw_key, raw_val in updates.items():
        if "." in raw_key:
            head, tail = raw_key.split(".", 1)
            if head not in field_map:
                msg = f"Unknown {type(obj).__name__} option: {raw_key!r}"
                if strict:
                    raise ValueError(msg)
                warnings.warn(msg, UserWarning, stacklevel=3)
                continue
            sub_obj = getattr(obj, head)
            if not is_dataclass(sub_obj):
                msg = f"Option {head!r} on {type(obj).__name__} is not a nested config"
                if strict:
                    raise ValueError(msg)
                warnings.warn(msg, UserWarning, stacklevel=3)
                continue
            _apply_dataclass_updates(sub_obj, {tail: raw_val}, strict=strict)
            continue

        if raw_key not in field_map:
            msg = f"Unknown {type(obj).__name__} option: {raw_key!r}"
            if strict:
                raise ValueError(msg)
            warnings.warn(msg, UserWarning, stacklevel=3)
            continue

        current_val = getattr(obj, raw_key)
        field_type = type_hints.get(raw_key, field_map[raw_key].type)
        _, allows_none = _unwrap_optional(field_type)
        if raw_val is None and (is_dataclass(current_val) or not allows_none):
            continue
        if is_dataclass(current_val) and isinstance(raw_val, Mapping):
            _apply_dataclass_updates(current_val, raw_val, strict=strict)
        elif is_dataclass(raw_val):
            setattr(obj, raw_key, copy.deepcopy(raw_val))
        elif raw_key == "phases" and isinstance(raw_val, list):
            # Support list of dicts for PhaseConfig lists
            inner, _ = _unwrap_optional(field_type)
            elem_args = typing.get_args(inner)
            elem_cls = elem_args[0] if elem_args else None
            if elem_cls is not None and is_dataclass(elem_cls):
                new_list = []
                for item in raw_val:
                    if is_dataclass(item):
                        new_list.append(copy.deepcopy(item))
                    elif isinstance(item, Mapping):
                        inst = elem_cls(
                            **{
                                f.name: item[f.name]
                                for f in fields(elem_cls)
                                if f.name in item
                            }
                        )
                        new_list.append(inst)
                    else:
                        new_list.append(item)
                setattr(obj, raw_key, new_list)
            else:
                setattr(obj, raw_key, raw_val)
        else:
            coerced = _coerce_value(raw_val, field_type, current_val)
            setattr(obj, raw_key, coerced)


def _dataclass_to_dict(obj: Any) -> Any:
    """Serialize a dataclass tree into JSON-safe Python primitives."""
    if is_dataclass(obj):
        return {f.name: _dataclass_to_dict(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, tuple):
        return [_dataclass_to_dict(v) for v in obj]
    if isinstance(obj, list):
        return [_dataclass_to_dict(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


@dataclass
class BackendConfig:
    """Base configuration shared by every flattening backend.

    Attributes
    ----------
    n_jobs : int
        Number of CPU threads/jobs (``-1`` = all available CPUs).
    verbose : bool
        Whether to print progress messages.
    overwrite : bool
        Whether to overwrite an existing flat patch file.
    save_metrics : bool
        Whether to compute and write ``.metrics.tsv`` and ``.metrics.json``
        sidecar files next to the output flat patch.
    snapshot_path : str or None
        Optional ``.npz`` path to record intermediate optimization snapshots.
    snapshot_every : int or None
        Snapshot capture stride in iterations (None uses the backend default).
    """

    n_jobs: int = -1
    verbose: bool = True
    overwrite: bool = True
    save_metrics: bool = True
    snapshot_path: str | None = None
    snapshot_every: int | None = None

    @classmethod
    def _presets(cls) -> dict[str, Callable[[], "BackendConfig"]]:
        """Return mapping of preset name -> zero-arg factory."""
        return {"default": cls}

    @classmethod
    def available_presets(cls) -> tuple[str, ...]:
        """Return names of supported parameter presets for this config."""
        return tuple(cls._presets().keys())

    @classmethod
    def from_preset(cls, preset: str = "default", **overrides: Any) -> "BackendConfig":
        """Instantiate a configuration from a named parameter preset."""
        presets = cls._presets()
        key = preset.strip().lower().replace("-", "_")
        if key not in presets:
            raise ValueError(
                f"Unknown preset {preset!r} for {cls.__name__}. "
                f"Available presets: {tuple(presets.keys())}"
            )
        cfg = presets[key]()
        return cfg.with_overrides(overrides, strict=True) if overrides else cfg

    def to_dict(self) -> dict[str, Any]:
        """Convert configuration to a JSON-serializable dictionary."""
        return _dataclass_to_dict(self)

    def to_json(self, indent: int = 2) -> str:
        """Serialize configuration to a JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    def to_json_file(self, path: str | Path) -> None:
        """Write configuration to a JSON file."""
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.to_json(indent=2))

    @classmethod
    def from_dict(
        cls, data: Mapping[str, Any], *, strict: bool = False
    ) -> "BackendConfig":
        """Create configuration from a dictionary (partial dicts keep defaults)."""
        cfg = cls()
        _apply_dataclass_updates(cfg, data, strict=strict)
        return cfg

    @classmethod
    def from_json(cls, json_str: str, *, strict: bool = False) -> "BackendConfig":
        """Create configuration from a JSON string."""
        return cls.from_dict(json.loads(json_str), strict=strict)

    @classmethod
    def from_json_file(
        cls, path: str | Path, *, strict: bool = False
    ) -> "BackendConfig":
        """Load configuration from a JSON file."""
        return cls.from_dict(load_json(os.fspath(path)), strict=strict)

    def with_overrides(
        self,
        overrides: Mapping[str, Any] | Sequence[str],
        *,
        strict: bool = True,
    ) -> "BackendConfig":
        """Return a copy of this configuration with overrides applied."""
        cfg = copy.deepcopy(self)
        mapping = (
            _parse_override_sequence(overrides)
            if isinstance(overrides, Sequence)
            and not isinstance(overrides, (str, bytes))
            else dict(overrides)
        )
        _apply_dataclass_updates(cfg, mapping, strict=strict)
        return cfg


@dataclass
class FlattenResult(os.PathLike[str]):
    """Result returned by :meth:`FlattenBackend.flatten`.

    Implements :class:`os.PathLike` so ``os.fspath(result)`` and
    ``Path(result)`` resolve to :attr:`output_path`.
    """

    output_path: str
    backend: str
    preset: str
    config: BackendConfig
    metrics: dict[str, Any] = field(default_factory=dict)
    elapsed_seconds: float = 0.0
    log_path: str | None = None
    metrics_tsv_path: str | None = None
    metrics_json_path: str | None = None
    snapshot_path: str | None = None
    skipped: bool = False

    def __fspath__(self) -> str:
        return self.output_path


@dataclass
class MeshFlattenResult:
    """Result returned by :meth:`FlattenBackend.flatten_mesh`."""

    uv: np.ndarray
    backend: str
    elapsed_seconds: float
    n_flipped: int
    mean_pct_error: float
    vertex_distortion_pct: np.ndarray
    used_warm_start: bool = False


def _infer_hemi_from_paths(*paths: str | Path | None) -> str | None:
    """Infer 'lh' or 'rh' from patch/surface filenames if prefixed."""
    for p in paths:
        if p is None:
            continue
        name = Path(p).name.lower()
        if name.startswith("lh."):
            return "lh"
        if name.startswith("rh."):
            return "rh"
    return None


def _infer_subject_from_surface(surface_path: str | Path) -> str | None:
    """Infer FreeSurfer subject ID from ``.../<sub>/surf/<hemi>.*``."""
    surf_obj = Path(surface_path).resolve()
    if surf_obj.parent.name == "surf":
        return surf_obj.parent.parent.name
    return None


class FlattenBackend(ABC):
    """Abstract base class for cortical surface flattening backends."""

    name: ClassVar[str]
    label: ClassVar[str]
    badge_tone: ClassVar[str] = "neutral"
    config_class: ClassVar[type[BackendConfig]] = BackendConfig
    supports_in_memory: ClassVar[bool] = False
    default_snapshot_every: ClassVar[int] = 10

    @abstractmethod
    def is_available(self) -> bool:
        """Check whether this backend's runtime dependencies are available."""

    def get_install_instructions(self) -> str:
        """Return instructions for installing this backend's dependencies."""
        return f"Backend '{self.name}' is not available."

    def validate_environment(self) -> None:
        """Validate runtime environment and raise ``RuntimeError`` if unusable."""
        if not self.is_available():
            raise RuntimeError(
                f"Backend '{self.name}' is not available.\n"
                f"{self.get_install_instructions()}"
            )

    def warmup(self) -> None:
        """Optionally warm up JIT/Numba kernels ahead of interactive use."""

    def interactive_config(
        self, *, n_vertices: int = 16000, warm_start: bool = False
    ) -> BackendConfig:
        """Return a tuned configuration for interactive/GUI solving."""
        if "interactive" in self.config_class.available_presets():
            return self.config_class.from_preset("interactive")
        return self.config_class.from_preset("default")

    def build_config(
        self,
        config: BackendConfig | str | Path | Mapping[str, Any] | None = None,
        *,
        preset: str = "default",
        overrides: Mapping[str, Any] | Sequence[str] | None = None,
        n_jobs: int | None = None,
        verbose: bool | None = None,
        overwrite: bool | None = None,
        save_metrics: bool | None = None,
        snapshot_path: str | None = None,
        snapshot_every: int | None = None,
    ) -> BackendConfig:
        """Resolve a typed :class:`BackendConfig` from preset, JSON/dict, and overrides."""
        if isinstance(config, BackendConfig):
            if not isinstance(config, self.config_class):
                raise TypeError(
                    f"Backend '{self.name}' requires {self.config_class.__name__}, "
                    f"got {type(config).__name__}."
                )
            if preset != "default":
                raise ValueError(
                    "Pass either a config instance or a non-default preset, not both."
                )
            cfg = copy.deepcopy(config)
        else:
            cfg = self.config_class.from_preset(preset)
            if isinstance(config, (str, Path)):
                json_data = load_json(os.fspath(config))
                if not isinstance(json_data, Mapping):
                    raise ValueError(
                        f"Config file {config} must contain a JSON object."
                    )
                cfg = cfg.with_overrides(json_data, strict=False)
            elif isinstance(config, Mapping):
                cfg = cfg.with_overrides(config, strict=True)
            elif config is not None:
                raise TypeError(f"Unsupported config type: {type(config).__name__}")

        if overrides:
            cfg = cfg.with_overrides(overrides, strict=True)

        if n_jobs is not None:
            cfg.n_jobs = int(n_jobs)
        if verbose is not None:
            cfg.verbose = bool(verbose)
        if overwrite is not None:
            cfg.overwrite = bool(overwrite)
        if save_metrics is not None:
            cfg.save_metrics = bool(save_metrics)
        if snapshot_path is not None:
            cfg.snapshot_path = os.fspath(snapshot_path)
        if snapshot_every is not None:
            cfg.snapshot_every = int(snapshot_every)

        return cfg

    def flatten(
        self,
        patch_path: str | Path,
        surface_path: str | Path,
        output_path: str | Path,
        config: BackendConfig | str | Path | Mapping[str, Any] | None = None,
        *,
        preset: str = "default",
        overrides: Mapping[str, Any] | Sequence[str] | None = None,
        n_jobs: int | None = None,
        verbose: bool | None = None,
        overwrite: bool | None = None,
        save_metrics: bool | None = None,
        snapshot_path: str | None = None,
        snapshot_every: int | None = None,
        subject: str | None = None,
        snapshot_callback: Callable[[np.ndarray, dict[str, Any]], None] | None = None,
        snapshot_min_interval_s: float = 0.0,
        should_cancel: Callable[[], bool] | None = None,
    ) -> FlattenResult:
        """Flatten a cortical surface patch file and compute standardized metrics."""
        patch_str = os.fspath(patch_path)
        surface_str = os.fspath(surface_path)
        output_str = os.fspath(output_path)

        cfg = self.build_config(
            config,
            preset=preset,
            overrides=overrides,
            n_jobs=n_jobs,
            verbose=verbose,
            overwrite=overwrite,
            save_metrics=save_metrics,
            snapshot_path=snapshot_path,
            snapshot_every=snapshot_every,
        )
        inferred_hemi = _infer_hemi_from_paths(patch_str, output_str, surface_str)
        inferred_subject = (
            subject
            or getattr(cfg, "subject", None)
            or _infer_subject_from_surface(surface_str)
        )

        out_parent = os.path.dirname(os.path.abspath(output_str))
        if out_parent:
            os.makedirs(out_parent, exist_ok=True)

        if os.path.exists(output_str) and not cfg.overwrite:
            if cfg.verbose:
                print(
                    f"Flat file {output_str} already exists, skipping "
                    "(use overwrite=True / --overwrite to force)"
                )
            existing_metrics: dict[str, Any] = {}
            tsv_path_str: str | None = None
            json_path_str: str | None = None
            if cfg.save_metrics and os.path.isfile(surface_str):
                mres = compute_flatmap_metrics(output_str, surface_str)
                existing_metrics = mres["metrics"]
                tsv_path_str, json_path_str = write_metrics_sidecars(
                    output_str,
                    metrics=existing_metrics,
                    qc_status=mres["qc_status"],
                    qc_checks=mres["qc_checks"],
                    backend=self.name,
                    backend_label=self.label,
                    preset=preset,
                    config_dict=cfg.to_dict(),
                    subject=inferred_subject,
                    hemi=inferred_hemi,
                    elapsed_seconds=0.0,
                    files={
                        "patch_path": patch_str,
                        "surface_path": surface_str,
                        "flat_patch_path": output_str,
                    },
                )
            log_candidate = f"{output_str}.log"
            return FlattenResult(
                output_path=output_str,
                backend=self.name,
                preset=preset,
                config=cfg,
                metrics=existing_metrics,
                elapsed_seconds=0.0,
                log_path=log_candidate if os.path.isfile(log_candidate) else None,
                metrics_tsv_path=tsv_path_str,
                metrics_json_path=json_path_str,
                snapshot_path=cfg.snapshot_path,
                skipped=True,
            )

        # Configure threading BEFORE any lazy JAX/Numba initialization inside solver
        configure_threading(cfg.n_jobs)

        original_stdout, log_file = setup_logging(output_str, verbose=cfg.verbose)
        log_path = f"{output_str}.log"
        t0 = time.perf_counter()
        collector = None

        try:
            if cfg.verbose:
                print(f"Running {self.name} backend")
                print(f"  Preset: {preset}")
                print(f"  Input patch: {patch_str}")
                print(f"  Base surface: {surface_str}")
                print(f"  Output: {output_str}")

            combined_cb = snapshot_callback
            if cfg.snapshot_path is not None:
                from ..animation import SnapshotCollector

                stride = (
                    cfg.snapshot_every
                    if cfg.snapshot_every is not None
                    else self.default_snapshot_every
                )
                collector = SnapshotCollector(every_n=stride)
                if snapshot_callback is not None:

                    def _both(
                        uv: np.ndarray, metadata: dict[str, Any] | None = None
                    ) -> None:
                        collector(uv, metadata=metadata)
                        snapshot_callback(uv, metadata=metadata)

                    combined_cb = _both
                else:
                    combined_cb = collector

            solver_out = (
                self._flatten_file(
                    patch_str,
                    surface_str,
                    output_str,
                    cfg,
                    subject=inferred_subject,
                    snapshot_callback=combined_cb,
                    snapshot_min_interval_s=snapshot_min_interval_s,
                    should_cancel=should_cancel,
                )
                or {}
            )

            if (
                collector is not None
                and collector.n_snapshots > 0
                and cfg.snapshot_path is not None
            ):
                snap_mesh = solver_out.get("snapshot_mesh")
                if snap_mesh is not None:
                    verts_3d, faces_arr, orig_idx = snap_mesh
                    collector.save(
                        cfg.snapshot_path,
                        vertices_3d=verts_3d,
                        faces=faces_arr,
                        orig_indices=orig_idx,
                    )
                else:
                    collector.save(cfg.snapshot_path)

        finally:
            restore_logging(original_stdout, log_file)

        elapsed = time.perf_counter() - t0
        solver_metrics = solver_out.get("solver_metrics") or {}
        metrics: dict[str, Any] = dict(solver_metrics)
        tsv_path_str = None
        json_path_str = None

        if os.path.isfile(output_str) and os.path.isfile(surface_str):
            mres = compute_flatmap_metrics(
                output_str,
                surface_str,
                solver_metrics=solver_metrics,
            )
            metrics = mres["metrics"]
            if cfg.save_metrics:
                tsv_path_str, json_path_str = write_metrics_sidecars(
                    output_str,
                    metrics=metrics,
                    qc_status=mres["qc_status"],
                    qc_checks=mres["qc_checks"],
                    backend=self.name,
                    backend_label=self.label,
                    preset=preset,
                    config_dict=cfg.to_dict(),
                    subject=inferred_subject,
                    hemi=inferred_hemi,
                    elapsed_seconds=elapsed,
                    files={
                        "patch_path": patch_str,
                        "surface_path": surface_str,
                        "flat_patch_path": output_str,
                    },
                )

        return FlattenResult(
            output_path=output_str,
            backend=self.name,
            preset=preset,
            config=cfg,
            metrics=metrics,
            elapsed_seconds=elapsed,
            log_path=log_path if os.path.isfile(log_path) else None,
            metrics_tsv_path=tsv_path_str,
            metrics_json_path=json_path_str,
            snapshot_path=cfg.snapshot_path,
            skipped=False,
        )

    @abstractmethod
    def _flatten_file(
        self,
        patch_path: str,
        surface_path: str,
        output_path: str,
        config: BackendConfig,
        *,
        subject: str | None = None,
        snapshot_callback: Callable[[np.ndarray, dict[str, Any]], None] | None = None,
        snapshot_min_interval_s: float = 0.0,
        should_cancel: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Backend-specific file-to-file flattening implementation."""

    def flatten_mesh(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        config: BackendConfig | str | Path | Mapping[str, Any] | None = None,
        *,
        preset: str = "default",
        overrides: Mapping[str, Any] | Sequence[str] | None = None,
        n_jobs: int | None = None,
        verbose: bool | None = None,
        ref_vertices: np.ndarray | None = None,
        uv_init: np.ndarray | None = None,
        snapshot_callback: Callable[[np.ndarray, dict[str, Any]], None] | None = None,
        snapshot_min_interval_s: float = 0.0,
        should_cancel: Callable[[], bool] | None = None,
    ) -> MeshFlattenResult:
        """Flatten an in-memory disk-topology triangle mesh."""
        raise NotImplementedError(
            f"Backend '{self.name}' does not support in-memory mesh flattening."
        )


__all__ = [
    "BackendConfig",
    "FlattenBackend",
    "FlattenCancelledError",
    "FlattenResult",
    "MeshFlattenResult",
]
