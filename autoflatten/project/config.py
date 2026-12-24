"""Configuration, template library discovery, and patch naming for projection."""

from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

HERE = Path(__file__).parent
DEFAULT_TEMPLATE_DIR = HERE / "default_templates"

fsaverage_cut_template = DEFAULT_TEMPLATE_DIR / "fsaverage_cuts_template.json"

_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9_-]|\.(?!\.)){0,63}$")
_WINDOWS_RESERVED_STEMS: frozenset[str] = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)


def get_config_dir(config_dir: str | Path | None = None) -> Path:
    """Return the base AutoFlatten user configuration directory.

    Resolution order:
    1. Explicit ``config_dir`` argument
    2. ``AUTOFLATTEN_CONFIG_DIR`` environment variable
    3. ``$XDG_CONFIG_HOME/autoflatten`` (when ``XDG_CONFIG_HOME`` is set)
    4. ``~/.config/autoflatten``

    Does not create the directory on disk.
    """
    if config_dir is not None and str(config_dir).strip():
        return Path(config_dir).expanduser().resolve()
    env_cfg = os.environ.get("AUTOFLATTEN_CONFIG_DIR", "").strip()
    if env_cfg:
        return Path(env_cfg).expanduser().resolve()
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    if xdg:
        return Path(xdg).expanduser().resolve() / "autoflatten"
    return Path.home() / ".config" / "autoflatten"


def get_templates_dir(templates_dir: str | Path | None = None) -> Path:
    """Return the user template library directory.

    Resolution order:
    1. Explicit ``templates_dir`` argument
    2. ``AUTOFLATTEN_TEMPLATES_DIR`` environment variable
    3. ``<config_dir>/templates``

    Does not create the directory on disk.
    """
    if templates_dir is not None and str(templates_dir).strip():
        return Path(templates_dir).expanduser().resolve()
    env_tpl = os.environ.get("AUTOFLATTEN_TEMPLATES_DIR", "").strip()
    if env_tpl:
        return Path(env_tpl).expanduser().resolve()
    return get_config_dir() / "templates"


def get_parcellations_dir(parcellations_dir: str | Path | None = None) -> Path:
    """Return the user parcellations (``.annot``) directory.

    Resolution order:
    1. Explicit ``parcellations_dir`` argument
    2. ``AUTOFLATTEN_PARCELLATIONS_DIR`` environment variable
    3. ``<config_dir>/parcellations``

    Does not create the directory on disk.
    """
    if parcellations_dir is not None and str(parcellations_dir).strip():
        return Path(parcellations_dir).expanduser().resolve()
    env_parc = os.environ.get("AUTOFLATTEN_PARCELLATIONS_DIR", "").strip()
    if env_parc:
        return Path(env_parc).expanduser().resolve()
    return get_config_dir() / "parcellations"


def sanitize_template_name(raw_name: str) -> str:
    """Validate and normalize a template library name (without ``.json``)."""
    if not isinstance(raw_name, str):
        raise ValueError("Template name must be a string.")
    s = raw_name.strip()
    if s.lower().endswith(".json"):
        s = s[:-5].strip()
    if not s:
        raise ValueError("Template name cannot be empty.")
    if any(ch in s for ch in ("/", "\\", "\x00", ":")) or ".." in s:
        raise ValueError(
            "Invalid template name: path separators, colons, and '..' are not allowed."
        )
    if any(ch.isspace() for ch in s):
        raise ValueError("Invalid template name: whitespace is not allowed.")
    cleaned = s.lstrip("._-")
    if not cleaned or cleaned.endswith("."):
        raise ValueError(
            "Invalid template name: must start with a letter or digit and not end with '.'."
        )
    if not _SAFE_NAME_RE.match(cleaned):
        raise ValueError(
            "Invalid template name: use only letters, digits, '_', '-', and single '.' "
            "(max 64 characters)."
        )
    if cleaned.split(".", 1)[0].upper() in _WINDOWS_RESERVED_STEMS:
        raise ValueError(f"Invalid template name: {cleaned!r} is a reserved name.")
    return cleaned


def sanitize_patch_name(raw_name: str | None) -> str | None:
    """Validate and normalize an optional patch name tag (e.g. ``'atl'``).

    Returns ``None`` for empty/None or the default ``'autoflatten'`` name.
    Strips a leading ``'autoflatten.'`` prefix if present so outputs follow
    FreeSurfer's ``{hemi}.autoflatten.{patch_name}.patch.3d`` convention
    without double-prefixing.
    """
    if raw_name is None:
        return None
    if not isinstance(raw_name, str):
        raise ValueError("Patch name must be a string.")
    s = raw_name.strip()
    if not s:
        return None
    if s.lower().startswith("autoflatten."):
        s = s[len("autoflatten.") :].strip()
    if not s or s.lower() == "autoflatten":
        return None
    return sanitize_template_name(s)


def patch_output_stem(hemi: str, patch_name: str | None = None) -> str:
    """Return the FreeSurfer/AutoFlatten filename stem for a hemisphere patch.

    Examples
    --------
    - ``patch_output_stem("lh")`` -> ``"lh.autoflatten"``
    - ``patch_output_stem("lh", "atl")`` -> ``"lh.autoflatten.atl"``
    """
    clean = sanitize_patch_name(patch_name)
    if clean:
        return f"{hemi}.autoflatten.{clean}"
    return f"{hemi}.autoflatten"


def _inspect_template_file(path: Path, source: str) -> dict[str, Any] | None:
    """Extract lightweight summary metadata from a template JSON file."""
    try:
        with open(path, "r", encoding="utf-8") as fp:
            data = json.load(fp)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(data, dict):
        return None

    hemis: list[str] = []
    has_excluded = False
    n_cuts: dict[str, int] = {}
    for h in ("lh", "rh"):
        prefix = f"{h}_"
        h_keys = [
            k[len(prefix) :]
            for k, v in data.items()
            if isinstance(k, str) and k.startswith(prefix) and isinstance(v, list)
        ]
        if h_keys:
            hemis.append(h)
            if "excluded" in h_keys:
                has_excluded = True
            n_cuts[h] = sum(
                1
                for k in h_keys
                if k not in ("mwall", "excluded") and not k.startswith("_")
            )

    if not hemis:
        return None

    raw_patch_name = data.get("patch_name")
    patch_name = (
        raw_patch_name
        if isinstance(raw_patch_name, str) and raw_patch_name.strip()
        else None
    )
    raw_src = data.get("source_subject")
    source_subject = (
        raw_src if isinstance(raw_src, str) and raw_src.strip() else "fsaverage"
    )
    return {
        "name": path.stem,
        "path": str(path.resolve()),
        "source": source,
        "patch_name": patch_name,
        "source_subject": source_subject,
        "hemis": hemis,
        "kind": "subpatch" if has_excluded else "full",
        "n_cuts": n_cuts,
    }


def list_templates(
    templates_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """List user library templates and built-in templates.

    User templates are listed first (sorted alphabetically), followed by
    built-in templates. If a user template shares a stem with a built-in
    template, both are distinguishable by ``source`` (user takes resolution
    precedence).
    """
    entries: list[dict[str, Any]] = []
    seen_paths: set[Path] = set()

    user_dir = get_templates_dir(templates_dir)
    if user_dir.is_dir():
        for p in sorted(user_dir.glob("*.json")):
            if not p.is_file():
                continue
            rp = p.resolve()
            if rp in seen_paths:
                continue
            info = _inspect_template_file(rp, source="user")
            if info is not None:
                seen_paths.add(rp)
                entries.append(info)

    if DEFAULT_TEMPLATE_DIR.is_dir():
        for p in sorted(DEFAULT_TEMPLATE_DIR.glob("*.json")):
            if not p.is_file():
                continue
            rp = p.resolve()
            if rp in seen_paths:
                continue
            info = _inspect_template_file(rp, source="builtin")
            if info is not None:
                seen_paths.add(rp)
                entries.append(info)

    return entries


def resolve_template_path(
    template_spec: str | Path | None,
    templates_dir: str | Path | None = None,
) -> Path:
    """Resolve a template path or library name into an existing JSON file path.

    Parameters
    ----------
    template_spec : str or Path or None
        ``None`` returns the built-in ``fsaverage_cuts_template.json``.
        Otherwise accepts either an existing file path or a template name
        (e.g. ``'atl'``) looked up in ``get_templates_dir(templates_dir)`` and
        then ``DEFAULT_TEMPLATE_DIR``.
    templates_dir : str or Path, optional
        Custom user template library directory override.
    """
    if template_spec is None or (
        isinstance(template_spec, str) and not template_spec.strip()
    ):
        return fsaverage_cut_template.resolve()

    raw_str = os.fspath(template_spec).strip()
    cand_path = Path(raw_str).expanduser()
    if cand_path.is_file():
        return cand_path.resolve()

    # If it has no path separators, look up by name in user & built-in libraries
    if "/" not in raw_str and "\\" not in raw_str:
        try:
            clean_name = sanitize_template_name(raw_str)
        except ValueError:
            clean_name = None
        if clean_name:
            user_cand = get_templates_dir(templates_dir) / f"{clean_name}.json"
            if user_cand.is_file():
                return user_cand.resolve()
            builtin_cand = DEFAULT_TEMPLATE_DIR / f"{clean_name}.json"
            if builtin_cand.is_file():
                return builtin_cand.resolve()

    avail = [t["name"] for t in list_templates(templates_dir)]
    avail_hint = f" Available library templates: {', '.join(avail)}." if avail else ""
    raise FileNotFoundError(
        f"Template file or library entry not found: {template_spec!r}.{avail_hint}"
    )


def find_fsaverage_dir(subjects_dir: str | Path | None = None) -> Path | None:
    """Locate the FreeSurfer ``fsaverage`` subject directory, or return ``None``."""
    candidates: list[Path] = []
    if subjects_dir is not None and str(subjects_dir).strip():
        p = Path(subjects_dir).expanduser().resolve()
        if p.name == "fsaverage":
            candidates.append(p)
        else:
            candidates.append(p / "fsaverage")

    env_sd = os.environ.get("SUBJECTS_DIR", "").strip()
    if env_sd:
        candidates.append(Path(env_sd).expanduser().resolve() / "fsaverage")

    fs_home = os.environ.get("FREESURFER_HOME", "").strip()
    if fs_home:
        candidates.append(
            Path(fs_home).expanduser().resolve() / "subjects" / "fsaverage"
        )

    seen: set[Path] = set()
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        surf_dir = cand / "surf"
        if surf_dir.is_dir() and (
            (surf_dir / "lh.inflated").is_file() or (surf_dir / "rh.inflated").is_file()
        ):
            return cand
    return None


def save_template_json(
    data: dict[str, Any],
    output_path: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Atomically write a template JSON dictionary to ``output_path``."""
    target = Path(output_path).expanduser().resolve()
    if target.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink: {target}")
    if target.exists() and not overwrite:
        raise FileExistsError(f"Template file already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent), prefix=".af_tpl_", suffix=".json"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            json.dump(data, fp, separators=(",", ":"))
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
        raise
    return target


@dataclass
class ProjectionConfig:
    """Configuration for projecting template cuts or sub-patches onto a subject.

    Attributes
    ----------
    template_file : str or Path or None
        Path to a custom JSON template file or a template library name
        (e.g. ``'atl'``). When None, uses ``fsaverage_cuts_template.json``.
    templates_dir : str or Path or None
        Optional override for the user template library directory.
    patch_name : str or None
        Optional patch name tag (e.g. ``'atl'`` -> ``{hemi}.autoflatten.atl.patch.3d``).
        When None, uses ``patch_name`` stored inside the template JSON if present,
        otherwise defaults to ``{hemi}.autoflatten.patch.3d``.
    refine_geodesic : bool
        Whether to refine projected cuts using geodesic shortest paths.
    overwrite : bool
        Whether to overwrite an existing ``.patch.3d`` output file.
    verbose : bool
        Whether to print progress messages.
    """

    template_file: str | Path | None = None
    templates_dir: str | Path | None = None
    patch_name: str | None = None
    refine_geodesic: bool = False
    overwrite: bool = False
    verbose: bool = True
