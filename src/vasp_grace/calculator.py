"""
calculator.py

Shared GRACE calculator loading used by every vasp-grace module.

A model identifier is either a path to a fitted GRACE model on disk
(loaded with TPCalculator) or the name of a GRACE foundation model
such as GRACE-2L-OAM (loaded with grace_fm). Either can be followed by
+FILE with a correction from grace-calibrate, for example
GRACE-3L-OMAT-large+calibration.json.
"""

import contextlib
import ctypes
import glob
import importlib.util
import io
import os

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
# Take GPU memory as needed instead of reserving almost all of it at start-up,
# so several runs (or other GPU programs) can share the card.
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="tensorflow")

DEFAULT_MODEL = "GRACE-2L-OAM"


def _load_pip_nvjitlink():
    """
    Load the nvJitLink library that pip installed with TensorFlow, before TensorFlow
    starts. Next to an older system-wide CUDA 12, TensorFlow 2.21 otherwise finds the
    system's copy first, cannot load cuSPARSE with it, and silently runs on the CPU.
    """
    spec = importlib.util.find_spec("nvidia")
    for root in (spec.submodule_search_locations or []) if spec else []:
        for lib in glob.glob(os.path.join(root, "nvjitlink", "lib", "libnvJitLink.so.*")):
            try:
                ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
            except OSError:
                pass


_load_pip_nvjitlink()


def available_models():
    """Names of the GRACE foundation models known to the installed tensorpotential."""
    try:
        from tensorpotential.calculator.foundation_models import MODELS_NAME_LIST
    except ImportError:  # older tensorpotential releases
        return [DEFAULT_MODEL]
    return list(MODELS_NAME_LIST)


def model_id(model_identifier):
    """
    What identifies a model on disk: its path, and the sizes and times of its files,
    because a model that is trained or downloaded again can have the same path.
    """
    paths = [model_identifier]
    if os.path.isdir(model_identifier):
        paths = sorted(glob.glob(os.path.join(model_identifier, "**"), recursive=True))
    files = [(os.path.relpath(p, model_identifier), os.path.getsize(p), os.stat(p).st_mtime_ns)
             for p in paths if os.path.isfile(p)]
    return repr((os.path.abspath(model_identifier), files)) if files else model_identifier


def load_calculator(model_identifier=DEFAULT_MODEL, verbose=True, uq=False):
    """
    Return an ASE calculator for a GRACE model path or foundation model name.

    uq=True switches on GRACE's built-in CALM uncertainty: after each calculation
    calc.results["gamma"] holds the per-atom extrapolation grade (see enable_calm).
    """
    if not os.path.exists(model_identifier) and model_identifier.endswith(".json") and "+" in model_identifier:
        from .calibrate import load_calibration
        name, path = model_identifier.split("+", 1)
        if not os.path.exists(path):
            raise FileNotFoundError(f"calibration file {path} not found")
        base = load_calculator(name, verbose, uq)
        calc = load_calibration(path, base, name)
        calc.model_id = base.model_id + "+" + model_id(path)
        return calc
    if os.path.exists(model_identifier):
        from tensorpotential.calculator import TPCalculator
        if verbose:
            print(f"Loading custom GRACE model from path: {model_identifier}")
        calc = TPCalculator(model_identifier)
        files = model_identifier
    else:
        from tensorpotential.calculator.foundation_models import get_or_download_model, grace_fm
        if verbose:
            print(f"Loading GRACE foundation model: {model_identifier}")
        calc = grace_fm(model_identifier)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            files = get_or_download_model(model_identifier)     # the folder that was just loaded
    calc.model_id = model_id(files)

    if uq:
        enable_calm(calc, model_identifier)
    return calc


def enable_calm(calc, model_identifier=""):
    """
    Switch a GRACE calculator to CALM uncertainty mode.

    CALM gives each atom an extrapolation grade gamma = sigma / threshold, from the
    Mahalanobis distance of its local descriptor to the training-set clusters:
    gamma <= 1 means the environment is covered by the training data, gamma > 1
    means the model is extrapolating. One model is enough; no committee is needed.
    """
    modes = getattr(calc, "available_uq_modes", None) or []
    if not modes:
        raise ValueError(
            f"Model '{model_identifier}' does not provide CALM uncertainty. Use a model "
            "with UQ support (the UQ column of `grace_models list`, e.g. "
            "GRACE-2L-OMAT-medium-ft-AM) and tensorpotential >= 0.6."
        )
    calc.enable_uq("gamma_only" if "gamma_only" in modes else modes[0])
    return calc
