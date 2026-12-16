"""Thread configuration for parallel backends.

This module provides utilities for controlling thread counts across
multiple parallelization backends used by pyflatten:
- JAX/XLA (CPU operations)
- Numba (k-ring distance computation)
- OpenMP, MKL, OpenBLAS (underlying BLAS/LAPACK)

IMPORTANT: configure_threading() must be called BEFORE importing JAX
for XLA thread limits to take effect.
"""

import os
import sys
from typing import Optional


def configure_threading(
    n_threads: Optional[int] = None, *, configure_xla: bool = True
) -> None:
    """Configure thread counts for all parallel backends.

    Sets environment variables and runtime settings to limit CPU
    parallelism across JAX, Numba, OpenMP, and BLAS libraries.

    IMPORTANT: Must be called BEFORE importing JAX for XLA settings
    to take effect. Numba settings can be applied at any time.

    Parameters
    ----------
    n_threads : int, optional
        Number of threads to use. If None or -1, uses all available CPUs.
        If 0, also uses all available CPUs (no limit).
    configure_xla : bool, default=True
        Whether to update ``XLA_FLAGS`` for JAX/XLA CPU threading. Non-JAX
        backends should pass ``False`` so they do not alter ``XLA_FLAGS``
        for subsequent in-process JAX calls.

    Notes
    -----
    Environment variables set:
    - XLA_FLAGS: JAX/XLA CPU thread count and Eigen thread-pool control
      (when ``configure_xla=True``)
        * --xla_force_host_platform_device_count
        * --xla_cpu_multi_thread_eigen
    - OMP_NUM_THREADS: OpenMP parallelism
    - MKL_NUM_THREADS: Intel MKL
    - OPENBLAS_NUM_THREADS: OpenBLAS
    - VECLIB_MAXIMUM_THREADS: Apple Accelerate
    - NUMEXPR_NUM_THREADS: NumExpr

    Examples
    --------
    >>> from autoflatten.backend._threading import configure_threading
    >>> configure_threading(4)  # Limit to 4 threads
    >>> # Now import JAX and other libraries
    >>> import jax
    """
    # None or -1 or 0 means use all CPUs (no limit)
    if n_threads is None or n_threads <= 0:
        if "numba" in sys.modules:
            import numba

            default_threads = int(
                getattr(numba.config, "NUMBA_NUM_THREADS", numba.get_num_threads())
            )
            try:
                numba.set_num_threads(max(1, default_threads))
            except ValueError:
                pass
        return

    def _append_xla_flag(current: str, flag: str) -> str:
        return f"{current} {flag}".strip()

    def _has_flag(env: str, prefix: str) -> bool:
        return any(part.startswith(prefix) for part in env.split())

    n_str = str(n_threads)

    # JAX/XLA - controls intra-op parallelism
    # Note: XLA has no --xla_cpu_multi_thread_eigen_thread_count flag (jaxlib aborts on it).
    if configure_xla:
        existing_xla = os.environ.get("XLA_FLAGS", "")
        updated_xla = existing_xla
        if not _has_flag(existing_xla, "--xla_force_host_platform_device_count"):
            xla_flag = f"--xla_force_host_platform_device_count={n_threads}"
            updated_xla = _append_xla_flag(updated_xla, xla_flag)
        if not _has_flag(existing_xla, "--xla_cpu_multi_thread_eigen"):
            eigen_bool = "false" if n_threads == 1 else "true"
            updated_xla = _append_xla_flag(
                updated_xla, f"--xla_cpu_multi_thread_eigen={eigen_bool}"
            )

        if updated_xla != existing_xla:
            os.environ["XLA_FLAGS"] = updated_xla

    # OpenMP - used by many numerical libraries
    if "OMP_NUM_THREADS" not in os.environ:
        os.environ["OMP_NUM_THREADS"] = n_str

    # Intel MKL
    if "MKL_NUM_THREADS" not in os.environ:
        os.environ["MKL_NUM_THREADS"] = n_str

    # OpenBLAS
    if "OPENBLAS_NUM_THREADS" not in os.environ:
        os.environ["OPENBLAS_NUM_THREADS"] = n_str

    # Apple Accelerate (macOS)
    if "VECLIB_MAXIMUM_THREADS" not in os.environ:
        os.environ["VECLIB_MAXIMUM_THREADS"] = n_str

    # NumExpr
    if "NUMEXPR_NUM_THREADS" not in os.environ:
        os.environ["NUMEXPR_NUM_THREADS"] = n_str

    # Numba - can be set at runtime (unlike env vars which need early setting)
    # Note: numba.set_num_threads raises ValueError if n > available cores
    try:
        import numba

        max_threads = int(
            getattr(numba.config, "NUMBA_NUM_THREADS", numba.get_num_threads())
        )
        numba.set_num_threads(max(1, min(n_threads, max_threads)))
    except ImportError:
        pass  # Numba not installed
    except ValueError:
        pass  # Requested threads exceed available cores
