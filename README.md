# manipulator-dynamics

The dynamics of a seven-joint robot arm written from first principles, and three things built on them: controllers
that track fast motions with a payload nobody told them about, force-aware contact with a wall, and identification of
the arm's masses, inertias and friction from recorded motion, restricted to bodies that could physically exist.
NumPy only for the dynamics; no robotics library.

![Tracking, contact and identification](docs/overview.png)

## Results

The arm is made up, about the size of a small collaborative robot: 1.23 m reach upwards, 17.8 kg of links, with geared
motors (rotor inertia, viscous and Coulomb friction) and torque limits. Controllers see joint angles and speeds with
noise (2e-5 rad, 2e-3 rad/s).

### Fast motion with an unknown payload

The arm moves along eight random paths, holding 2.5 kg. RMS error of the tool:

| Controller | First second | After 5 s |
|---|---|---|
| Joint PD | 76.8 mm | 104.9 mm |
| Joint PD + gravity of the empty arm | 45.3 mm | 64.8 mm |
| Computed torque, payload unknown | 23.9 mm | 32.8 mm |
| Adaptive, payload unknown | 7.5 mm | **2.2 mm** |
| Computed torque, payload known | **0.08 mm** | **0.09 mm** |

The adaptive controller (Slotine and Li, 1987) learns the last link's ten inertial numbers while it works and gets 15
times closer than computed torque with the same missing knowledge. It learns what the motion needs, not
necessarily the truth: its estimates of the last link's mass range from 2.9 to 4.0 kg over the eight paths, against
a true 3.0 kg. Its estimate moves along the natural gradient of the pseudo-inertia (Lee, Kwon and Park, 2018), so it
can never become a body that could not exist.

### Pushing against a wall

The tool is told to move 10 cm, and a stiff wall (50,000 N/m) stands in the way: 5 cm along, or 2 cm nearer or further
than that. Force on the wall at the end (and at its peak):

| Controller | Wall 2 cm nearer | Wall where expected | Wall 2 cm further | Predicted, middle case |
|---|---|---|---|---|
| Position control (50 rad/s) | 454 N (457) | 360 N (383) | 204 N (227) | - |
| Impedance, 4,000 N/m | 259 N (293) | 185 N (218) | 111 N (144) | 185 N |
| Impedance, 1,000 N/m | 69 N (88) | 49 N (68) | 29 N (48) | 49 N |
| Impedance, 200 N/m | 14 N (36) | 10 N (37) | 6 N (35) | 10 N |

Impedance control (Hogan, 1985) makes the tool behave like a damped spring tied to its target, so the force is chosen in
advance: every final force matches the two-springs-in-series prediction within 0.1 N. Position control pushes as hard
as its error times whatever stiffness it has in that pose, and runs into the motors' torque limits. Softness has a
limit too: at 200 N/m the peak (about 36 N) comes from the arm's own moving mass hitting the wall at 0.1 m/s, not from
the spring, and no choice of stiffness removes it.

### Identifying the arm

The torques are linear in 91 numbers (ten per link, three per motor), of which only 62 combinations can be known from
joint torques. The arm records well-chosen motions with noisy encoders (5e-5 rad, differentiated) and torques (noise of
1% of each motor's limit). Medians over 20 arms' worth of rough guesses and noise:

| Data | Method | Torque error on new motions | Poses with an impossible mass matrix | Tool error when used for control |
|---|---|---|---|---|
| none | Rough guess (masses off by up to 40%) | 17.1% | 0% | 4.9 mm |
| 1 s | Least squares | 290% | 100% | 981 mm |
| | Least squares pulled to the guess | 13.9% | 5% | 3.8 mm |
| | **Physically possible** | **10.5%** | **0%** | **2.1 mm** |
| 5 s | Least squares | 10.0% | 2% | 1.5 mm |
| | Least squares pulled to the guess | 6.1% | 0% | 0.73 mm |
| | **Physically possible** | **4.3%** | **0%** | **0.69 mm** |
| 20 s | Least squares | 3.7% | 0% | 0.77 mm |
| | Least squares pulled to the guess | 3.0% | 0% | 0.43 mm |
| | **Physically possible** | **2.3%** | **0%** | **0.38 mm** |

(Results for 2 and 10 s are in the figure and in `results/`. The control column is the median of three arms.)

- **Least squares does not know what a body is.** From one second of data it returns a mass matrix that is not positive
  definite in any of 1,000 poses, and a controller built on it throws the tool about by a metre.
- **Part of the gain is the prior, part is the physics.** Pulling plain least squares towards the rough guess already
  fixes most of the damage; allowing only possible bodies then lowers the torque error by a further 14 to 29%.
- **With 20 s of good data the methods converge**, and the simplest is good enough for many uses.

## How it works

| File | What it does |
|---|---|
| [`manipulator/spatial.py`](manipulator/spatial.py) | Six-dimensional motion and force vectors (Featherstone); a body as ten numbers, and as a 4 by 4 pseudo-inertia |
| [`manipulator/dynamics.py`](manipulator/dynamics.py) | Recursive Newton-Euler (motion to torque), composite rigid bodies (mass matrix), articulated bodies (torque to motion, without forming the mass matrix), the parameter regressor, tool pose, Jacobian, energy |
| [`manipulator/control.py`](manipulator/control.py) | PD, computed torque, adaptive control, impedance and position control of the tool with a posture task in the null space |
| [`manipulator/identify.py`](manipulator/identify.py) | Motions that excite the parameters well, simulated recordings, three ways to fit |
| [`manipulator/simulate.py`](manipulator/simulate.py) | Runge-Kutta simulation with torque limits, sensor noise and a wall |
| [`manipulator/robot.py`](manipulator/robot.py) | The arm |

- **Everything is batched**: the same code runs one arm or 200 at once (200 forward-dynamics evaluations take about
  twice as long as one), which is what makes the experiments quick in plain NumPy.
- **Two algorithms for everything**: each part of the dynamics is tested against another that shares as little code
  with it as possible (see Tests).
- **Physically possible fits**: a link's ten numbers belong to a real body exactly when its 4 by 4 pseudo-inertia is
  positive definite (Wensing, Kim and Slotine, 2018). Writing that matrix as U U' with a positive diagonal (Rucker and
  Wensing, 2022) turns the constraint into free numbers, fitted by Levenberg-Marquardt with exact (complex-step)
  derivatives and the rough guess as a prior.

## Limits

- Simulation only. A real arm adds joint flexibility, backlash, friction that depends on temperature and load, and
  delays, and the identification data here come from the exact model plus noise.
- Coulomb friction is smoothed over 0.05 rad/s so that it can be integrated; there is no true sticking, which
  flatters the final forces in the contact experiment.
- The wall is flat and frictionless, and the tool touches it at a point. Position control has no integral term, which
  on a real robot would push until the motors saturate.
- Identification assumes the torque noise level is known and that each motor's torque is measured.
- Controller gains and the learning rate were set by hand, once for all paths.

## Run it

Python 3.9 or later. No data needed.

```bash
pip install -r requirements.txt
python3 -m unittest discover -s tests -t .
python3 scripts/benchmark.py all        # about 5 minutes on 6 cores; or one of: tracking contact identification
python3 scripts/plot.py
```

Results are written to `results/`, the figure to `docs/`.

## Tests

22 tests. The mass matrix against Newton-Euler column by column; forward dynamics undoing inverse dynamics; the
regressor against both; gravity torque as the slope of potential energy; the Jacobian and the effect of a push on the
tool against finite differences and each other; the skew-symmetry that adaptive control's proof needs; energy kept
without motors; computed torque decaying exactly as designed; adaptive control starting from the model,
learning a payload and staying possible; critical damping of coupled modes; posture torques that leave the tool still; the impedance force; possible
and impossible bodies; perfect identification from perfect data; and possible fits where least squares fails.

## Where the numbers come from

Every number in this README comes from running the code in this repository.

## License

MIT, see [LICENSE](LICENSE).
