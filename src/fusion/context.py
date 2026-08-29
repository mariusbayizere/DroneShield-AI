"""C_context for Eq. 2 -- what we actually have, and what we do not.

The design document's `delta * C_context` term assumes contextual signals
that this project has no access to. Rather than stub that out silently (the
mistake called out for the Phase 2 mic-array config, which is marked
ASPIRATIONAL), this module makes the distinction explicit and machine-readable:
every provider reports `implemented: True/False` and every fused result
carries the provider's description.

## Implemented, using only data we really have

* `NullContext` (**the default**) -- reports that no contextual signal is
  available. The engine then renormalizes the remaining weights rather than
  inventing a value.
* `TimeOfDayContext` -- derived from the observation timestamp, which we
  genuinely have. It is a **weak prior**, not a measurement: it encodes the
  assumption that a night flight is more suspicious than a midday one. That
  assumption is untested here and is configurable.

## NOT implemented -- aspirational, needs data sources we do not have

* **ADS-B cross-check** (what the paper assumed): is there a transponder-
  equipped aircraft at this bearing? Needs a live ADS-B feed plus the
  sensor's own position and a bearing estimate from the detectors. We have
  none of the three.
* **Geofence / no-fly-zone proximity**: needs sensor geolocation and airspace
  polygons.
* **Authorized-flight whitelist**: needs an operations schedule.
* **Weather**: needs a feed; would also let the visual layer's rain/fog
  degradation be modelled instead of guessed.
* **Site incident history**: needs a deployment with a history.

## An honest note on what the context term can do

If a provider returns a **constant** (as `NullContext` effectively does, and
as `TimeOfDayContext` does for all observations within a given hour), then
`delta * C_context` adds the same offset to every threat score in that period.
It shifts the absolute number and **cannot change the ranking of one
observation against another**. A constant context term therefore does nothing
for discrimination; it only moves where a fixed alert threshold sits. Do not
read a nonzero context contribution as the system "using context".
"""

from __future__ import annotations

import time
from datetime import datetime, timezone


class ContextProvider:
    """Base class. `value()` returns C_context in [0, 1], or None if absent."""

    implemented: bool = False
    name: str = "base"

    def value(self, timestamp: float) -> float | None:
        raise NotImplementedError

    def describe(self) -> dict:
        return {
            "name": self.name,
            "implemented": self.implemented,
            "constant": True,
            "note": "",
        }


class NullContext(ContextProvider):
    """No contextual signal available. The honest default.

    Returns None rather than 0.0. Returning 0.0 would silently assert "context
    says no threat", which is a claim; None says "no information", and the
    engine renormalizes the other weights instead.
    """

    implemented = True  # the *absence* is correctly reported, which is real
    name = "null"

    def value(self, timestamp: float) -> float | None:
        return None

    def describe(self) -> dict:
        return {
            "name": self.name,
            "implemented": True,
            "constant": True,
            "note": (
                "No contextual data source is connected. C_context is omitted "
                "and alpha/beta/gamma are renormalized over the modalities "
                "actually present. This is the default and the honest state of "
                "the system."
            ),
        }


class TimeOfDayContext(ContextProvider):
    """A weak, real prior: night observations score higher than daytime ones.

    Uses only the observation timestamp, which we genuinely have. It is an
    ASSUMPTION about threat, not a measurement of one, and it is constant
    across all observations in the same period -- so per the module docstring
    it cannot change relative ranking within that period.
    """

    implemented = True
    name = "time_of_day"

    def __init__(self, night_value: float = 0.7, day_value: float = 0.3,
                 night_start_hour: int = 21, night_end_hour: int = 5,
                 use_utc: bool = True):
        self.night_value = night_value
        self.day_value = day_value
        self.night_start_hour = night_start_hour
        self.night_end_hour = night_end_hour
        self.use_utc = use_utc

    def _is_night(self, timestamp: float) -> bool:
        tz = timezone.utc if self.use_utc else None
        hour = datetime.fromtimestamp(timestamp, tz=tz).hour
        if self.night_start_hour <= self.night_end_hour:
            return self.night_start_hour <= hour < self.night_end_hour
        return hour >= self.night_start_hour or hour < self.night_end_hour

    def value(self, timestamp: float) -> float | None:
        return self.night_value if self._is_night(timestamp) else self.day_value

    def describe(self) -> dict:
        return {
            "name": self.name,
            "implemented": True,
            "constant": True,
            "night_value": self.night_value,
            "day_value": self.day_value,
            "night_hours_utc": [self.night_start_hour, self.night_end_hour],
            "note": (
                "UNCALIBRATED ASSUMPTION, not a measurement: encodes a guess "
                "that night flights are more suspicious. Constant within a "
                "period, so it shifts scores without changing their ranking."
            ),
        }


#: Documented but NOT implemented. Listed so the gap is visible in code, not
#: only in prose. Each needs a data source this project does not have.
ASPIRATIONAL_PROVIDERS = {
    "adsb_crosscheck": "needs a live ADS-B feed, sensor geolocation, and a "
                       "bearing estimate from the detectors -- we have none",
    "geofence_proximity": "needs sensor geolocation and airspace polygons",
    "authorized_flight_whitelist": "needs an operations schedule",
    "weather": "needs a weather feed; would also let the visual layer's "
               "rain/fog degradation be modelled rather than guessed",
    "site_incident_history": "needs a real deployment with a history",
}
