"""Resolve repository resources independently of the caller's working directory."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def resource(name, default):
    value = Path(os.environ.get(name) or default).expanduser()
    return (ROOT / value).resolve()

USIM = resource("NAV_USIM", "datasets/usim")
U0_FINAL = resource("NAV_U0_FINAL", "models/u0_final")
U0_MODEL = resource("NAV_U0_MODEL", "third_party/u0model")
U0_ENV = resource("NAV_U0_ENV", "third_party/u0env")

def model_dir(settings):
    return resource("NAV_BASE", settings["base_path"])
