"""Every number in the README.

    python3 scripts/benchmark.py tracking          fast motions with a payload the controller was not told about
    python3 scripts/benchmark.py contact           pushing into a wall that is not quite where it should be
    python3 scripts/benchmark.py identification    finding the arm's parameters from 1 to 20 seconds of data
    python3 scripts/benchmark.py all
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from multiprocessing import Pool

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from manipulator import control, dynamics, identify, robot, simulate  # noqa: E402

ARM = robot.seven_joint_arm()
NOISE = (2e-5, 2e-3)                             # rad and rad/s, as seen by the controllers
CENTRE = np.array([0.0, 0.6, 0.0, 1.2, 0.0, 0.6, 0.0])


def random_paths(count, seed):
    rng = np.random.default_rng(seed)
    return control.Sines(np.broadcast_to(CENTRE, (count, 7)), rng.uniform(0.15, 0.4, (count, 7, 2)),
                         2 * np.pi * rng.uniform(0.2, 0.6, (count, 7, 2)), rng.uniform(0, 2 * np.pi, (count, 7, 2)))


def tool_error(run, path):
    wanted = np.array([path(t)[0] for t in run.t])
    return np.linalg.norm(dynamics.tool_pose(ARM, run.q)[1] - dynamics.tool_pose(ARM, wanted)[1], axis=-1)


def rms(x):
    return float(np.sqrt(np.mean(x ** 2)))


# --- tracking -------------------------------------------------------------------------------------------------------

HELD = dict(mass=2.5, com=[0.02, 0.0, 0.12])
TRACKERS = {
    "Joint PD": lambda truth, path: control.PD(ARM, path),
    "Joint PD + gravity": lambda truth, path: control.PD(ARM, path, gravity=True),
    "Computed torque, payload unknown": lambda truth, path: control.ComputedTorque(ARM, path),
    "Adaptive, payload unknown": lambda truth, path: control.Adaptive(ARM, path),
    "Computed torque, payload known": lambda truth, path: control.ComputedTorque(truth, path),
}


def track(name, paths=8, seconds=10.0):
    truth, path = ARM.with_payload(**HELD), random_paths(paths, 0)
    controller = TRACKERS[name](truth, path)
    q0, qd0, _ = path(0.0)
    run = simulate.run(truth, controller, q0, qd0, seconds, dt=2e-3, noise=NOISE)
    error = tool_error(run, path)
    row = {"first_second_mm": 1e3 * rms(error[run.t < 1]), "after_5_s_mm": 1e3 * rms(error[run.t >= 5]),
           "share_saturated": float(np.mean(np.abs(run.torque) >= ARM.torque_limit - 1e-9)), "peak_joint_speed": float(np.abs(run.qd).max())}
    if isinstance(controller, control.Adaptive):
        row["learned_mass"] = controller.estimate[..., 3, 3].tolist()
        row["true_mass"] = float(truth.links[-1, 0])
    return name, row


def tracking(pool):
    out = dict(pool.map(track, TRACKERS))
    for name, row in out.items():
        print(f"{name}: {row['first_second_mm']:.2f} mm in the first second, {row['after_5_s_mm']:.2f} mm after 5 s", flush=True)
    print("learned mass", np.round(out["Adaptive, payload unknown"]["learned_mass"], 2), "true", out["Adaptive, payload unknown"]["true_mass"])
    return out


# --- contact --------------------------------------------------------------------------------------------------------

POSTURE = np.array([0.0, 0.5, 0.0, 1.7, 0.0, 0.9, 0.0])
STIFFNESS = {"Position control, 50 rad/s": None, "Impedance, 4000 N/m": (4000.0, 200.0), "Impedance, 1000 N/m": (1000.0, 100.0), "Impedance, 200 N/m": (200.0, 30.0)}
SURPRISE = np.array([-0.02, 0.0, 0.02])           # m: the wall is this much further than planned (negative: nearer)


def push(name, seconds=3.0):
    """The tool is told to move 10 cm at 0.1 m/s; a wall stands about half way."""
    rotation, start = dynamics.tool_pose(ARM, POSTURE)

    def target(t):
        moved = min(0.1 * t, 0.1)
        return start + [moved, 0, 0], np.array([0.1 if t < 1 else 0.0, 0, 0]), np.zeros(3)

    count = len(SURPRISE)
    wall = simulate.Wall(position=start[0] + 0.05 + SURPRISE)
    controller = control.ToolController(ARM, target, rotation, POSTURE, STIFFNESS[name], frequency=50.0)
    run = simulate.run(ARM, controller, np.tile(POSTURE, (count, 1)), np.zeros((count, 7)), seconds, wall=wall, noise=NOISE)
    force = -run.force[..., 0]
    stiff = STIFFNESS[name]
    expected = None if stiff is None else (stiff[0] * wall.stiffness / (stiff[0] + wall.stiffness) * (0.05 - SURPRISE)).tolist()
    contacts = np.sum(np.diff((force > 0).astype(int), axis=0) == 1, 0)
    return name, {"peak_force": force.max(0).tolist(), "final_force": force[-500:].mean(0).tolist(), "expected_force": expected,
                  "touchdowns": contacts.tolist(), "saturated": bool(np.any(np.abs(run.torque) >= ARM.torque_limit - 1e-9)),
                  "trace": {"t": run.t[::10].tolist(), "force": force[::10, 1].tolist()}}


def contact(pool):
    out = dict(pool.map(push, STIFFNESS))
    for name, row in out.items():
        print(name, {k: np.round(v, 1).tolist() if isinstance(v, list) else v for k, v in row.items() if k != "trace"}, flush=True)
    return out


# --- identification -------------------------------------------------------------------------------------------------

SECONDS = (1.0, 2.0, 5.0, 10.0, 20.0)
FLOWN = (1.0, 5.0, 20.0)                          # durations whose models also drive a controller


def held_out():
    motions = [identify.Fourier(np.random.default_rng(1000 + k))(np.linspace(0, 10, 200)) for k in range(5)]
    return motions, np.random.default_rng(5).uniform(-2.5, 2.5, (1000, 7))


def grade(model, motions, poses):
    errors = []
    for motion in motions:
        true = dynamics.inverse(ARM, *motion)
        errors.append(np.sqrt(np.mean((dynamics.inverse(model, *motion) - true) ** 2, 0) / np.mean(true ** 2, 0)))
    M = dynamics.mass_matrix(model, poses)
    return {"torque_error": float(np.mean(errors)), "bad_mass_matrix": float(np.mean(np.linalg.eigvalsh(M)[:, 0] <= 0))}


def identify_once(job):
    seed, seconds = job
    rng = np.random.default_rng([seed, int(10 * seconds)])
    motions, poses = held_out()
    guess = identify.rough_guess(ARM, np.random.default_rng(seed))
    path = identify.exciting_path(ARM, rng, seconds)
    data = identify.record(ARM, path, seconds, rng)
    fits = {"Rough guess": guess, "Least squares": identify.fit_least_squares(ARM, data), "Least squares pulled to the guess": identify.fit_ridge(ARM, data, guess),
            "Physically possible": identify.fit_consistent(ARM, data, guess)}
    out = {name: grade(ARM.with_parameters(*fit), motions, poses) for name, fit in fits.items()}
    if seconds in FLOWN and seed < 3:
        path = random_paths(4, 7)
        q0, qd0, _ = path(0.0)
        for name, fit in fits.items():
            try:
                run = simulate.run(ARM, control.ComputedTorque(ARM.with_parameters(*fit), path), q0, qd0, 4.0, dt=2e-3, noise=NOISE)
                out[name]["tool_error_mm"] = 1e3 * rms(tool_error(run, path))
            except FloatingPointError:
                out[name]["tool_error_mm"] = float("inf")
    return seconds, out


def identification(pool, seeds=20):
    jobs = [(seed, seconds) for seconds in SECONDS for seed in range(seeds)]
    rows = pool.map(identify_once, jobs, chunksize=1)
    out = {"combinations": identify.identifiable(ARM), "parameters": 13 * ARM.n, "seeds": seeds, "table": {}}
    for seconds in SECONDS:
        here = [r for s, r in rows if s == seconds]
        out["table"][str(seconds)] = {}
        for name in here[0]:
            flown = [r[name]["tool_error_mm"] for r in here if "tool_error_mm" in r[name]]
            row = {"torque_error": float(np.median([r[name]["torque_error"] for r in here])), "bad_mass_matrix": float(np.mean([r[name]["bad_mass_matrix"] for r in here])),
                   "tool_error_mm": float(np.median(flown)) if flown else None}
            out["table"][str(seconds)][name] = row
            print(f"{seconds:4.0f} s, {name}: torque error {100 * row['torque_error']:.1f}%, bad mass matrix in {100 * row['bad_mass_matrix']:.0f}% of poses, "
                  f"tool error {row['tool_error_mm'] if row['tool_error_mm'] is None else round(row['tool_error_mm'], 2)} mm", flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    jobs = {"tracking": tracking, "contact": contact, "identification": identification}
    parser.add_argument("what", choices=[*jobs, "all"])
    parser.add_argument("--processes", type=int, default=6)
    arguments = parser.parse_args()
    (ROOT / "results").mkdir(exist_ok=True)
    with Pool(arguments.processes) as pool:
        for name in (jobs if arguments.what == "all" else [arguments.what]):
            begin = time.time()
            result = jobs[name](pool)
            (ROOT / f"results/{name}.json").write_text(json.dumps(result, indent=1) + "\n")
            print(f"[{name}: {time.time() - begin:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
