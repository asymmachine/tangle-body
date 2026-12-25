# Tangle Body · 纏繞體

**Live site: https://asymmachine.github.io/tangle-body/** (繁體中文) · [English](https://asymmachine.github.io/tangle-body/en/) · [3D replay](https://asymmachine.github.io/tangle-body/viewer.html)

An open research notebook: a frozen language model (Qwen2.5-3B) reads its body's state once a second and drives 1,000–10,000 randomly tangled, simulated artificial muscles through a region-based, self-calibrating cerebellum. Chapter 14 of the *New-era Bionics* series.

| Path | What |
|---|---|
| `index.html`, `en/` | write-up with results, charts, video, interactive 3D replay |
| `viewer.html`, `assets/viewer.js` | WebGL replay (three.js) of full-body recordings |
| `data/scenes/` | full-body recordings (`.json` topology + `.bin` int16 positions / uint8 activations) |
| `data/summary.json`, `data/raw/` | metrics and per-episode trajectories + every LLM output |
| `media/` | video, poster |
| `code/` | simulation (`tangle_sim2.py`, `tangle_loop.py`), experiment plan, analysis |
| `research/bionics/` | full research sources: feasibility report, all simulation code, run summaries, site templates and build scripts, Colab CLI tooling (see below) |

Run: see the *Reproduce* section of the site. Ran on one free Google Colab T4 (≈ 22 min total GPU time for this chapter).

Licences: text, data, figures, video — CC BY 4.0; code — MIT; three.js (`vendor/`) — MIT (see `vendor/THREE_LICENSE`).

## Chapter 15 · Robot dog (tendon-driven quadruped)

[asymmachine.github.io/tangle-body/dog/](https://asymmachine.github.io/tangle-body/dog/) · [English](https://asymmachine.github.io/tangle-body/en/dog/)

A 3.3 kg MuJoCo quadruped with no motors on its legs: 16 spool motors in the torso pull hips and knees through elastic fishing-line tendons. CPG + line-length mapping + co-contraction + vestibular reflex, evolved per line stiffness (soft / nylon / Dyneema), tested with cut tendons, side pushes and rough ground. Code: `code/dog.py` (CPU only). Data: `data/dog/`.

## Chapter 16 · Musculoskeletal quadruped with an LLM in the loop

[asymmachine.github.io/tangle-body/muscle/](https://asymmachine.github.io/tangle-body/muscle/) · [English](https://asymmachine.github.io/tangle-body/en/muscle/)

An 8 kg MuJoCo quadruped modelled down to individual motor units (28 muscles, 896 fascicles, 3,360 motor units plus 8 motors), with Claude in the loop: it reads clues, reasons and sets goals, and the simulation moves on by exactly as many seconds as it thinks. A 10 Hz local navigator and a 500 Hz spinal layer do the walking, and the spinal layer learns from tension feedback which muscle is damaged. The same spinal controller drives all-muscle, all-motor and hybrid bodies for a comparison of actuator routes; one muscle is also solved as a volumetric finite-element body. Code: `research/bionics/sim/muscle/` (CPU only). Pages: `research/bionics/site/build_muscle.py <repo_root>`. Replays: `data/muscle/`.

## Research sources (`research/bionics/`)

This repository is the long-term home of the *New-era Bionics* (纏繞體) research. The site at the root is the published output; `research/bionics/` holds everything it is built from. Paths inside keep their original `research/bionics/...` form, so commands in the report and READMEs work as written from the repository root.

| Path | What |
|---|---|
| `research/bionics/2026-12-10_新时代仿生学可行性研究.md` | feasibility report (ch. 1–13: theory, scaling walls, MAI layering, GPU sim plan, T4 measurements, LLM cerebellum) |
| `research/bionics/scaling/` | size-scaling analysis: do smaller drive units give finer control, force and sensitivity? (desk study, no hardware) |
| `research/bionics/sim/` | all simulators and experiments: `tangle_sim.py` / `tangle_sim2.py` (JAX multi-rate body), `tangle_loop.py` + `loop_plan.py` + `analyze_loop.py` (ch. 14 closed loop), `tangle_fiber.py` (14.6 physical fibres), `llm_cerebellum*.py` (ch. 13), `dog.py` / `dog_fine.py` (ch. 15), `tangle_viz.py` |
| `research/bionics/sim/results/` | run summaries and logs (T4 benchmarks, loop run, dog, renormalisation, Qwen3-4B thinking run) |
| `research/bionics/site/` | page templates, viewer, `build_site.py <repo_root>` (ch. 14 pages from `data/summary.json`), `build_dog.py <repo_root> <dog_out>`, `render_video.js` |
| `research/bionics/colab/` | `colab_sim.sh`: run any sim headless on a Colab GPU via the official Colab CLI (setup / up / sync / run / start / tail / fetch / down) |

`code/` at the root is the snapshot the site links to for reproduction; `research/bionics/sim/` is the working copy. History before the move came from a private notebook repository and was filtered to this folder.
