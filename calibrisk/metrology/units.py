"""Minimal unit registry with explicit handling of absolute values vs differences.

Measurement errors, MPEs and uncertainties are *differences* of quantity values. Converting
a temperature difference from degC to K must not apply the 273.15 offset. This module makes
that distinction explicit instead of relying on a general-purpose unit library.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Kind = Literal["absolute", "difference"]


@dataclass(frozen=True)
class Unit:
    symbol: str
    dimension: str
    scale: float  # value_in_base = scale * value + offset
    offset: float = 0.0


# Base unit per dimension has scale 1, offset 0.
_UNITS: dict[str, Unit] = {
    # temperature (base: K)
    "K": Unit("K", "temperature", 1.0),
    "degC": Unit("degC", "temperature", 1.0, 273.15),
    "degF": Unit("degF", "temperature", 5.0 / 9.0, 273.15 - 32.0 * 5.0 / 9.0),
    # acidity (pH is dimensionless but treated as its own dimension to prevent mixing)
    "pH": Unit("pH", "acidity", 1.0),
    # volumetric flow (base: m3/s)
    "m3/s": Unit("m3/s", "volumetric_flow", 1.0),
    "m3/h": Unit("m3/h", "volumetric_flow", 1.0 / 3600.0),
    "m3/d": Unit("m3/d", "volumetric_flow", 1.0 / 86400.0),
    "L/s": Unit("L/s", "volumetric_flow", 1e-3),
    "L/min": Unit("L/min", "volumetric_flow", 1e-3 / 60.0),
    # pressure (base: Pa)
    "Pa": Unit("Pa", "pressure", 1.0),
    "kPa": Unit("kPa", "pressure", 1e3),
    "bar": Unit("bar", "pressure", 1e5),
    "mbar": Unit("mbar", "pressure", 1e2),
    # amount fraction / ratio (base: 1)
    "1": Unit("1", "ratio", 1.0),
    "%": Unit("%", "ratio", 1e-2),
    "ppm": Unit("ppm", "ratio", 1e-6),
    # mass concentration (base: kg/m3)
    "kg/m3": Unit("kg/m3", "mass_concentration", 1.0),
    "g/L": Unit("g/L", "mass_concentration", 1.0),
    "mg/L": Unit("mg/L", "mass_concentration", 1e-3),
    "mg/m3": Unit("mg/m3", "mass_concentration", 1e-6),
    "ug/m3": Unit("ug/m3", "mass_concentration", 1e-9),
}

_ALIASES = {
    "°C": "degC", "C": "degC", "celsius": "degC",
    "°F": "degF", "kelvin": "K",
    "m³/h": "m3/h", "m³/d": "m3/d", "m³/s": "m3/s",
    "percent": "%", "µg/m3": "ug/m3", "µg/m³": "ug/m3", "mg/m³": "mg/m3",
}


class UnitError(ValueError):
    pass


def get_unit(symbol: str) -> Unit:
    s = _ALIASES.get(symbol.strip(), symbol.strip())
    try:
        return _UNITS[s]
    except KeyError as exc:
        raise UnitError(f"Unknown unit '{symbol}'. Known: {sorted(_UNITS)}") from exc


def is_known(symbol: str) -> bool:
    try:
        get_unit(symbol)
        return True
    except UnitError:
        return False


def dimension(symbol: str) -> str:
    return get_unit(symbol).dimension


def convert(value, from_unit: str, to_unit: str, kind: Kind = "absolute"):
    """Convert a value (scalar or numpy array) between units of the same dimension.

    kind="difference" ignores offsets (use for errors, MPE, uncertainties, drift).
    """
    u_from, u_to = get_unit(from_unit), get_unit(to_unit)
    if u_from.dimension != u_to.dimension:
        raise UnitError(
            f"Cannot convert {from_unit} ({u_from.dimension}) to {to_unit} ({u_to.dimension})"
        )
    if kind == "difference":
        return value * (u_from.scale / u_to.scale)
    if kind != "absolute":
        raise ValueError("kind must be 'absolute' or 'difference'")
    base = value * u_from.scale + u_from.offset
    return (base - u_to.offset) / u_to.scale
