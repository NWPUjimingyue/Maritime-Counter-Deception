# Maritime-Counter-Deception

Code and results for the paper

> M. Ji, D. Zhao, Q. Pan. *Counter-Deception in Maritime Surveillance Using Recursive Active Inference with Model-Evidence Monitoring.* Submitted to *Expert Systems with Applications*, 2026.

The code simulates a surveillance game between a fishing fleet that may approach a protected zone along a cover course and a coastal authority (the observer) that assigns patrols and inspection flights. It implements:

- the recursive active-inference agents;
- the two-level generative model with its certified model-evidence audit;
- the commitment check and the audit agreement;
- all baselines and best-response fleets;
- the kinematic scenario;
- the validation on public AIS records.

## Quick start: redraw the figures from the stored results

```bash
pip install -r requirements.txt
bash code/make_figures.sh
```

The script decompresses `results/**/*.gz` and writes the simulation figures (Figs. 3 to 8) to `figures/` and the rows of Table 4 to `tables/`. It takes a few minutes on a laptop. Set `FIG_TW` (inches) to change the figure width; the default 7.22 matches the two-column layout.

## Full pipeline

```bash
bash code/run_all.sh          # every simulation, about two days on two CPU cores
```

Results are written to `results/sim/`. Hyperparameters are validated on the honest fleet and DPP only (`validate_m.py`, output `selected.json`), and the test runs reuse the selected values.

## AIS validation and decision support (Sections 5.6 and 5.7, Figs. 9 and 10)

The AIS data are the Kattegat records of the Danish Maritime Authority (1 January to 31 March 2019), in the processed form released with TrAISformer (Nguyen and Fablet). They are not redistributed here.

1. Clone https://github.com/CIA-Oceanix/TrAISformer.
2. Point `MCD_AIS_DATA` to its folder `data/ct_dma`.
3. Run:

```bash
cd code
export PYTHONPATH=$(pwd)
python3 ais_prep.py && python3 ais_fit.py && python3 ais_eval.py \
  && python3 ais_extra.py && python3 ais_patrol.py && python3 fig_ais_m.py && python3 fig_ops_m.py
```

`results/ais/` holds the fitted hyperparameters, the trained GRU weights and the summary results used in the paper. `fig_ops_m.py` draws the situation display of Fig. 10 on the Kattegat chart (test switch 569, two 30-kn patrols and the certified alarm at alpha = 0.1); the coastline comes from the 1-km GLOBE land mask of the package `global-land-mask`.

## Map from scripts to the paper

| Script | Content |
|---|---|
| `eng.py` | game parameters, generative models (level-k, signature, two-level), filters, expected free energy |
| `agents.py` | observers, fleets, commitment check (`HedgeCheck`), audit agreement (`AlarmGate`), episode loop |
| `kin_m.py`, `exp_kin_m.py` | kinematic Scenario B (Fig. 8(d)) |
| `marl.py`, `exp_marl.py` | tabular self-play MARL and its training curve (Fig. 8(b)) |
| `br.py`, `exp_br.py` | best-response fleets (Table 4, column BR) |
| `validate_m.py` | validation protocol and grids (Table 3) |
| `exp_rev2.py` | main comparison, ablations, fleet sizes, shifts, cover courses, credibility sweep (Tables 4 and 5, Figs. 4, 6 and 8) |
| `exp_det.py`, `analyze_det.py`, `det_sim.py` | detector comparison and theory checks (Fig. 5, Section 5.3) |
| `exp_rev3.py` | audit agreement, cross-play, commitment-check controls, epistemic test, MARL seeds, sensitivity (Figs. 6(d) and 7, Sections 5.4 and 5.5) |
| `exp_cost.py` | time per decision (Section 5.5) |
| `fig_*_m.py`, `make_tabA.py` | figures and the main table |
| `ais_*.py`, `fig_ais_m.py`, `fig_ops_m.py` | AIS validation and decision support (Sections 5.6 and 5.7, Figs. 9 and 10) |

## Agent codes

| Code | Agents |
|---|---|
| `R*` | observers: `R0`/O0, `IPOMDP`, `SPRT`, `aleph`, `MARL`, `Hedge`/even split, `Late`/late commit, `R1`/O1, `R1-M1`, `R2`/O2, `R2-Mix`, `R1-FE`, `R2-FE`, `R2-FE-C`/O2-FE-CC, `R2-FE-CA`/O2-FE-CCA |
| `B*` | fleets: `B0`/F0, `DPP`, `MARL-B`/MARL-F, `B1`/F1, `B2`/F2, `B2-A`/F2-A, `B2-MA`/F2-WB, `Q`/F2-Q |

The result store `feint` holds the 48 open-loop cover courses.

## Acknowledgments

The authors thank the Danish Maritime Authority for releasing the AIS records, and D. Nguyen and R. Fablet for making the processed Kattegat dataset of TrAISformer publicly available.

## License

MIT License, see `LICENSE`.
