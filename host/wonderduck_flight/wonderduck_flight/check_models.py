"""Offline flight package preflight. Does not open any hardware devices."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from .controller import WonderDuckFlightController


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("--hover-only", action="store_true", help="Only load ground + hover/autoland models")
    args = parser.parse_args()
    controller = WonderDuckFlightController(args.assets, hover_only=args.hover_only)
    for key, session in controller.sessions.items():
        obs = np.zeros(session.in_dim, dtype=np.float32)
        samples = []
        for _ in range(100):
            start = perf_counter()
            result = session.run(obs)
            samples.append((perf_counter() - start) * 1000)
        print(f"{key} {session.in_name} {session.in_dim} -> {result.size} "
              f"CPU p99={np.percentile(samples, 99):.3f} ms max={max(samples):.3f} ms")


if __name__ == "__main__":
    main()
