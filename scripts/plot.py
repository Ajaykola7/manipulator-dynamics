"""The figure in the README, drawn from results/.

    python3 scripts/plot.py        (after scripts/benchmark.py all)
"""

import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent


def load(name):
    return json.loads((ROOT / f"results/{name}.json").read_text())


def main():
    figure, (bars, push, fits) = plt.subplots(1, 3, figsize=(16.5, 4.8), gridspec_kw={"width_ratios": [1.05, 1, 1]})
    tracking = load("tracking")
    names, y = list(tracking), np.arange(len(tracking))
    for offset, key, colour, label in ((-0.2, "first_second_mm", "#aecbfa", "first second"), (0.2, "after_5_s_mm", "#1a73e8", "after 5 s")):
        values = [tracking[n][key] for n in names]
        bars.barh(y + offset, values, 0.38, color=colour, label=label)
        for yi, v in zip(y + offset, values):
            bars.text(v * 1.1, yi, f"{v:.2g}" if v < 10 else f"{v:.0f}", va="center", fontsize=8)
    bars.set_xscale("log")
    bars.set_xlim(0.03, 400)
    bars.set_yticks(y, [n.replace(", ", ",\n") for n in names], fontsize=8.5)
    bars.invert_yaxis()
    bars.set_xlabel("tool error (mm, RMS)")
    bars.set_title("Tracking with a 2.5 kg payload")
    bars.legend(fontsize=8, loc="lower right")
    for (name, row), colour in zip(load("contact").items(), ("#d93025", "#e8710a", "#1a73e8", "#188038")):
        push.plot(row["trace"]["t"], row["trace"]["force"], color=colour, lw=1.4, label=name)
        if row["expected_force"]:
            push.axhline(row["expected_force"][1], color=colour, ls=":", lw=1)
    push.set_xlabel("time (s)")
    push.set_ylabel("force on the wall (N)")
    push.set_title("Told to go 5 cm into a wall (dotted: predicted)")
    push.legend(fontsize=8, loc="center right")
    table = load("identification")["table"]
    seconds = [float(s) for s in table]
    for name, colour in (("Rough guess", "#9aa0a6"), ("Least squares", "#d93025"), ("Least squares pulled to the guess", "#e8710a"), ("Physically possible", "#1a73e8")):
        fits.loglog(seconds, [100 * table[s][name]["torque_error"] for s in table], "o-", color=colour, ms=4, label=name)
    fits.set_xticks(seconds, [f"{s:.0f}" for s in seconds])
    fits.minorticks_off()
    fits.set_yticks([2, 5, 10, 20, 50, 100, 300], ["2", "5", "10", "20", "50", "100", "300"])
    fits.set_xlabel("seconds of recorded data")
    fits.set_ylabel("torque error on new motions (%)")
    fits.set_title("Identifying the arm from data (median of 20)")
    fits.grid(alpha=0.3)
    fits.legend(fontsize=8)
    figure.tight_layout()
    (ROOT / "docs").mkdir(exist_ok=True)
    figure.savefig(ROOT / "docs/overview.png", dpi=125, bbox_inches="tight", metadata={"Software": None})
    print("wrote docs/overview.png")


if __name__ == "__main__":
    main()
