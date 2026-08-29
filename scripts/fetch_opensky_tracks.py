#!/usr/bin/env python3
"""Fetch real civilian flight tracks from the OpenSky Network (ADS-B).

REAL DATA. This is the only real trajectory source in Phase 5, and it grounds
exactly one thing: the benign/transit class's *behavioural shape*.

## The limitation you must read before using this

**OpenSky carries crewed aviation -- airliners and general aviation -- not
drones.** An A320 cruises at ~230 m/s at 10,000 m; the simulated drones fly at
7-19 m/s at 30-90 m. Absolute speed and altitude are therefore NOT comparable
between the two, and any claim that ADS-B "validates" drone kinematics in those
terms would be false.

What IS comparable is *behavioural shape* -- the scale-free properties of
flying a transit:

* **heading-change rate (deg/s)** -- a vehicle holding a course turns slowly,
  whatever its speed. Directly comparable in units.
* **speed coefficient of variation** -- dimensionless; how steady the speed is.
* **climb angle (deg)** -- vertical rate relative to ground speed; dimensionless
  in effect, and comparable across vehicle classes.

The OpenSky REST API returns instantaneous states, not tracks, so this polls
`/states/all` over a bounding box and reconstructs per-aircraft tracks by
matching `icao24` across polls. Anonymous access is rate-limited and served at
about 10 s resolution, which is why the default interval is 12 s.

Usage:
    python scripts/fetch_opensky_tracks.py
    python scripts/fetch_opensky_tracks.py --duration-s 900 --interval-s 12
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

API = "https://opensky-network.org/api/states/all"

# Central Europe: dense traffic, so a short poll window still yields many
# tracks. Kept under 500 square degrees to stay in the cheaper credit tier.
DEFAULT_BBOX = (46.0, 6.0, 51.0, 14.0)  # lamin, lomin, lamax, lomax


def poll(bbox: tuple[float, float, float, float], timeout: int = 30) -> list | None:
    url = (f"{API}?lamin={bbox[0]}&lomin={bbox[1]}&lamax={bbox[2]}&lomax={bbox[3]}")
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
        return payload.get("states") or []
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError,
            json.JSONDecodeError) as exc:
        print(f"  poll failed ({type(exc).__name__}: {exc}) -- continuing", flush=True)
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration-s", type=float, default=720.0)
    parser.add_argument("--interval-s", type=float, default=12.0)
    parser.add_argument("--bbox", type=float, nargs=4, default=list(DEFAULT_BBOX))
    parser.add_argument("--min-samples", type=int, default=15,
                        help="minimum polls an aircraft must appear in")
    parser.add_argument("--out", default="data/raw/opensky/tracks.json")
    args = parser.parse_args()

    bbox = tuple(args.bbox)
    samples: dict[str, list] = defaultdict(list)
    started = time.time()
    polls = 0
    failures = 0

    print(f"polling OpenSky {bbox} every {args.interval_s}s "
          f"for {args.duration_s}s ...", flush=True)
    while time.time() - started < args.duration_s:
        states = poll(bbox)
        polls += 1
        if states is None:
            failures += 1
        else:
            now = time.time()
            for s in states:
                icao24, on_ground = s[0], s[8]
                longitude, latitude, altitude = s[5], s[6], s[7]
                velocity, track, vertical_rate = s[9], s[10], s[11]
                if on_ground or None in (longitude, latitude, altitude, velocity,
                                         track, vertical_rate):
                    continue
                samples[icao24].append({
                    "t": now, "lat": latitude, "lon": longitude,
                    "altitude_m": altitude, "speed_mps": velocity,
                    "track_deg": track, "vertical_rate_mps": vertical_rate,
                })
            print(f"  poll {polls}: {len(states)} states, "
                  f"{len(samples)} aircraft seen", flush=True)
        remaining = args.duration_s - (time.time() - started)
        if remaining > 0:
            time.sleep(min(args.interval_s, remaining))

    tracks = {k: v for k, v in samples.items() if len(v) >= args.min_samples}
    payload = {
        "source": "OpenSky Network REST API /states/all",
        "data_status": "REAL DATA -- civilian ADS-B, crewed aviation",
        "critical_limitation": (
            "OpenSky carries CREWED AIRCRAFT, not drones. Absolute speed and "
            "altitude are NOT comparable to a small multirotor. Only scale-free "
            "behavioural shape (heading-change rate, speed coefficient of "
            "variation, climb angle) is meaningfully comparable."
        ),
        "bbox_lamin_lomin_lamax_lomax": list(bbox),
        "polls": polls,
        "failed_polls": failures,
        "interval_s": args.interval_s,
        "duration_s": args.duration_s,
        "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "n_aircraft_seen": len(samples),
        "n_tracks_kept": len(tracks),
        "min_samples": args.min_samples,
        "tracks": tracks,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload))
    print(f"\n{len(tracks)} tracks with >= {args.min_samples} samples "
          f"(of {len(samples)} aircraft seen, {failures}/{polls} polls failed)")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
