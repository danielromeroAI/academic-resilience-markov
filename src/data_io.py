"""Read the frozen snapshot. Every analysis goes through these functions."""
import hashlib
import pandas as pd
from . import config


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_snapshot() -> None:
    """Stop the build if the data file is missing or differs from the frozen snapshot."""
    if not config.DATA_FILE.exists():
        raise FileNotFoundError(
            f"Data snapshot not found at {config.DATA_FILE}. "
            "Copy the frozen file there (see data/README.md).")
    digest = sha256(config.DATA_FILE)
    if digest != config.DATA_SHA256:
        raise ValueError(
            f"Data snapshot checksum mismatch.\n expected {config.DATA_SHA256}\n found    {digest}\n"
            "Do not edit the snapshot; if a new extract is intended, record it in data/README.md "
            "and update config.DATA_SHA256 with co-author agreement.")


def read_sheet(name: str) -> pd.DataFrame:
    verify_snapshot()
    return pd.read_excel(config.DATA_FILE, sheet_name=name)


def course_records() -> pd.DataFrame:
    return read_sheet(config.SHEET_COURSE).rename(columns={"CONSECUTIVO_CREE": "sid"})


def downstream_records() -> pd.DataFrame:
    return read_sheet(config.SHEET_DOWNSTREAM).rename(columns={"CONSECUTIVO_CREE": "sid"})


def socio_records() -> pd.DataFrame:
    return read_sheet(config.SHEET_SOCIO).rename(columns={"CONSECUTIVO_CREE": "sid"})
