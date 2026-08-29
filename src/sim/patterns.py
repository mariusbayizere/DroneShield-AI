"""Behavioural intent archetypes as steering controllers.

# ⚠️ SIMULATION DATA -- not field validated
# ⚠️ THESE CLASS DEFINITIONS ARE AUTHORED ASSUMPTIONS, NOT OBSERVED BEHAVIOUR

Read this before using anything downstream of it.

There is no corpus of real drone incursions with adjudicated intent labels
available to this project. So the four classes below are **archetypes someone
wrote down** -- a guess at what "surveillance" or "approach" looks like as a
flight path. They are not distilled from real incidents, and nothing here
validates that a real surveilling drone flies like `surveillance()`.

The consequence, which Phase 6 must state plainly: **a classifier trained on
these trajectories learns to invert this generator.** High accuracy on this
data measures how separable these four hand-written controllers are from each
other. It does not measure intent recognition.
`scripts/trajectory_separability.py` quantifies exactly that, up front, so the
size of the effect is known before any model is trained on it.

Each controller returns a desired acceleration given the current state. The
integrator in `kinematics.py` then clamps it to what the airframe can do, so
no controller can cheat physics however aggressively it steers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from src.sim.scenario import Scenario

#: The four archetypes. Order is fixed and is the label index order.
INTENT_CLASSES = ["transit", "surveillance", "approach", "evasive"]

SIMULATION_NOTICE = "SIMULATION DATA - not field validated"

@dataclass(frozen=True)
class FlightParams:
    """Per-flight behavioural variation within one archetype.

    Without this every flight of a class is near-identical and the classes
    become perfectly separable -- measured: a trivial 8-feature baseline scores
    **1.0000** on fixed-parameter output, and one feature alone scores 0.97.
    A dataset nothing can fail to solve cannot demonstrate anything in Phase 6.

    Real behaviour varies: operators fly at different speeds and standoffs,
    approaches get aborted, transits slow to look at something. These
    parameters model that spread, and they deliberately create genuine overlap
    between classes -- an aborted approach really does resemble surveillance,
    and a slow close transit really does resemble an approach.

    This is added realism, not number-tuning: the fixed-parameter baseline is
    still reported alongside, so the effect of the choice is visible.
    """

    cruise_speed: float = 14.0
    orbit_radius_scale: float = 1.5
    orbit_speed: float = 6.0
    approach_speed: float = 16.0
    jitter: float = 6.0
    recentre_gain: float = 0.25
    #: Fraction of the flight after which an approach stops closing and holds.
    #: < 1.0 makes it an *aborted* approach, which looks like surveillance.
    abort_fraction: float = 1.0
    #: Fraction after which a transit slows and dwells -- a transit that
    #: pauses to look resembles surveillance or an approach.
    dwell_fraction: float = 1.0


def sample_params(intent: str, rng: np.random.Generator,
                  variability: float = 1.0) -> FlightParams:
    """Sample per-flight parameters for an archetype.

    `variability=0.0` reproduces the degenerate fixed-parameter generator, kept
    so the separability contrast can be measured rather than asserted.
    """
    def spread(low: float, high: float, default: float,
               minimum: float = 0.0) -> float:
        """Sample around the midpoint, widened by `variability`.

        Clamped at `minimum`: a variability above 1.0 widens the interval past
        the nominal bounds, and without the clamp it can go negative -- which
        crashed generation at variability 1.8 with `scale < 0` from a negative
        jitter standard deviation. Speeds and radii have no negative meaning.
        """
        if variability <= 0.0:
            return default
        centre = (low + high) / 2.0
        half = (high - low) / 2.0 * variability
        return float(max(minimum, rng.uniform(centre - half, centre + half)))

    if intent == "transit":
        return FlightParams(
            cruise_speed=spread(7.0, 19.0, 14.0, minimum=2.0),
            dwell_fraction=(1.0 if variability <= 0 else
                            float(rng.choice([1.0, 1.0, 1.0, 0.5, 0.35]))),
        )
    if intent == "surveillance":
        return FlightParams(
            orbit_radius_scale=spread(1.05, 3.2, 1.5, minimum=1.02),
            orbit_speed=spread(2.5, 11.0, 6.0, minimum=1.0),
        )
    if intent == "approach":
        return FlightParams(
            approach_speed=spread(5.0, 19.0, 16.0, minimum=2.0),
            abort_fraction=(1.0 if variability <= 0 else
                            float(rng.choice([1.0, 1.0, 0.6, 0.45, 0.3]))),
        )
    if intent == "evasive":
        return FlightParams(
            jitter=spread(2.5, 9.5, 6.0, minimum=0.5),
            recentre_gain=spread(0.05, 0.55, 0.25, minimum=0.01),
        )
    raise ValueError(f"unknown intent {intent!r}, expected one of {INTENT_CLASSES}")


Controller = Callable[[np.ndarray, np.ndarray, float, Scenario, "FlightParams",
                       np.random.Generator], np.ndarray]


def _seek(position: np.ndarray, velocity: np.ndarray, target: np.ndarray,
          desired_speed: float, gain: float = 1.2) -> np.ndarray:
    """Proportional steering toward a target at a desired speed.

    Classic seek: convert the offset into a desired velocity, then command the
    acceleration that closes the gap between desired and actual velocity.
    """
    offset = target - position
    distance = float(np.linalg.norm(offset))
    if distance < 1e-6:
        return -velocity * gain
    desired_velocity = offset / distance * desired_speed
    return (desired_velocity - velocity) * gain


def transit(position, velocity, t, scenario, params, rng) -> np.ndarray:
    """Passing through: hold a straight course, ignore the asset.

    Modelled as seeking a far waypoint on the far side of the site. It is the
    only archetype whose distance-to-asset profile is V-shaped by construction
    -- in, past, out -- without ever loitering.
    """
    # The course is carried by the velocity itself: keep flying the current
    # heading at cruise speed and let the integrator handle disturbances.
    horizontal = velocity[:2]
    if np.linalg.norm(horizontal) < 1e-6:
        horizontal = np.array([1.0, 0.0])
    speed = params.cruise_speed
    # A dwelling transit slows to a crawl partway through, which is exactly
    # the ambiguity a real operator creates by pausing to look at something.
    if t > params.dwell_fraction * scenario.duration_s:
        speed *= 0.2
    desired = np.zeros(3)
    desired[:2] = horizontal / np.linalg.norm(horizontal) * speed
    return (desired - velocity) * 0.8


def surveillance(position, velocity, t, scenario, params, rng) -> np.ndarray:
    """Loiter: orbit the asset at a standoff radius, holding altitude.

    Steers toward the point on the standoff circle just ahead of the current
    bearing, which produces a circular track without hard-coding a circle.
    """
    radius = scenario.protected_radius_m * params.orbit_radius_scale
    bearing = np.arctan2(position[1], position[0])
    lead = bearing + 0.25  # radians ahead: sets the orbit direction
    target = np.array([radius * np.cos(lead), radius * np.sin(lead), position[2]])
    return _seek(position, velocity, target, desired_speed=params.orbit_speed,
                 gain=1.0)


def approach(position, velocity, t, scenario, params, rng) -> np.ndarray:
    """Direct closing: fly at the asset, decelerating late.

    Speed tapers inside the protected radius so the track ends in a hover over
    the asset rather than an unrealistic overshoot.
    """
    distance = float(np.linalg.norm(position[:2]))
    # An aborted approach stops closing partway and holds its standoff, which
    # genuinely resembles surveillance -- the overlap is the point.
    if t > params.abort_fraction * scenario.duration_s:
        bearing = np.arctan2(position[1], position[0])
        hold = np.array([distance * np.cos(bearing), distance * np.sin(bearing),
                         position[2]])
        return _seek(position, velocity, hold, desired_speed=3.0, gain=0.8)
    speed = (params.approach_speed if distance > scenario.protected_radius_m
             else params.approach_speed * 0.25)
    target = np.array([0.0, 0.0, max(position[2] * 0.6, 20.0)])
    return _seek(position, velocity, target, desired_speed=speed, gain=1.1)


def evasive(position, velocity, t, scenario, params, rng) -> np.ndarray:
    """Erratic: frequent random heading and altitude changes.

    A correlated random walk in acceleration -- not white noise, which would
    average out to a straight line after integration. The bias term is what
    makes the track visibly jagged at 10 Hz.
    """
    jitter = rng.normal(0.0, params.jitter, size=3)
    jitter[2] *= 0.4  # vertical thrashing is more limited than horizontal
    # Weak pull toward the general area, so an evasive flight does not simply
    # wander off the map and become trivially separable by distance alone.
    recentre = _seek(position, velocity, np.zeros(3) + np.array([0, 0, position[2]]),
                     desired_speed=5.0, gain=params.recentre_gain)
    return jitter + recentre


CONTROLLERS: dict[str, Controller] = {
    "transit": transit,
    "surveillance": surveillance,
    "approach": approach,
    "evasive": evasive,
}


def initial_state(intent: str, scenario: Scenario,
                  rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Starting position and velocity for an archetype.

    Start states are randomized per flight (bearing, altitude, range) so a
    classifier cannot separate the classes on their first sample alone.
    """
    bearing = rng.uniform(0.0, 2.0 * np.pi)
    altitude = rng.uniform(30.0, 90.0)

    if intent == "transit":
        # Enters from the rim heading across the site with a random miss
        # distance, so some transits pass close and some far.
        start_range = scenario.approach_radius_m
        position = np.array([start_range * np.cos(bearing),
                             start_range * np.sin(bearing), altitude])
        # Up to 4x the protected radius: some transits skim the asset and
        # genuinely resemble an approach, which is realistic ambiguity.
        miss = rng.uniform(-1.0, 1.0) * scenario.protected_radius_m * 4.0
        across = np.array([-np.sin(bearing), np.cos(bearing), 0.0])
        aim = np.array([0.0, 0.0, altitude]) + across * miss
        direction = aim - position
        direction /= np.linalg.norm(direction)
        velocity = direction * 14.0
    elif intent == "surveillance":
        start_range = scenario.protected_radius_m * rng.uniform(1.3, 1.8)
        position = np.array([start_range * np.cos(bearing),
                             start_range * np.sin(bearing), altitude])
        tangent = np.array([-np.sin(bearing), np.cos(bearing), 0.0])
        velocity = tangent * 6.0
    elif intent == "approach":
        start_range = rng.uniform(scenario.approach_radius_m * 0.6,
                                  scenario.approach_radius_m)
        position = np.array([start_range * np.cos(bearing),
                             start_range * np.sin(bearing), altitude])
        inward = -position.copy()
        inward[2] = 0.0
        velocity = inward / np.linalg.norm(inward) * 12.0
    elif intent == "evasive":
        start_range = rng.uniform(scenario.protected_radius_m,
                                  scenario.approach_radius_m * 0.7)
        position = np.array([start_range * np.cos(bearing),
                             start_range * np.sin(bearing), altitude])
        velocity = rng.normal(0.0, 5.0, size=3)
        velocity[2] *= 0.3
    else:
        raise ValueError(f"unknown intent {intent!r}, expected one of {INTENT_CLASSES}")
    return position, velocity
