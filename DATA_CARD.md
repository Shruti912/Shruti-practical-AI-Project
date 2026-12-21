# Data Card: NASA C-MAPSS Turbofan Engine Degradation (subset FD001)

## Source
- **Dataset:** C-MAPSS Jet Engine Simulated Data, subset FD001.
- **Landing page:** https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data
- **Catalog entry:** https://catalog.data.gov/dataset/cmapss-jet-engine-simulated-data
- **Direct download:** https://data.nasa.gov/docs/legacy/CMAPSSData.zip
- **Files used:** `train_FD001.txt`, `test_FD001.txt`, `RUL_FD001.txt` (copied unchanged into `data/raw/`).

## Purpose
This dataset was made available as a benchmark for prognostics algorithms that estimate the Remaining Useful Life (RUL) of turbofan engines. In this project, it is used to train RUL regressors and to gauge how their predictions and maintenance alarms degrade when the engine sensors themselves become noisy, drift, or get stuck.

## Authors
A. Saxena, K. Goebel, D. Simon and N. Eklund, NASA Ames Research Center, Prognostics Center of Excellence (PCoE).
Reference: "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation," Proceedings of the 1st
International Conference on Prognostics and Health Management (PHM08), Denver, CO, 2008.

## Owner
National Aeronautics and Space Administration (NASA), published by the Prognostics Center of Excellence.
Listed contact: Chris Teubert (christopher.a.teubert@nasa.gov).

## License
The catalog lists the dataset as public access but does not name a specific license. It is a work of the U.S.
Government, which is generally not subject to copyright in the United States. The authors ask that users cite the
PHM08 paper above, which this project does.

## Contents
- **Simulator:** NASA's Commercial Modular Aero-Propulsion System Simulation (C-MAPSS), a model of a large commercial
  turbofan engine. The data are simulated, not recorded from real aircraft.
- **FD001 conditions:** one operating condition (sea level) and one fault mode (high-pressure compressor degradation).
- **Size:** 100 training engines run to failure (20,631 rows) and 100 test engines truncated before failure
  (13,096 rows). Test engine histories range from 31 to 303 cycles.
- **Columns:** engine id, cycle, 3 operational settings and 21 sensor channels (temperatures in °R, pressures in psia,
  shaft speeds in rpm, ratios, bleed enthalpy and coolant bleed flows in lbm/s). Each row is one flight cycle.
- **Labels:** training RUL is derived from run-to-failure histories (cycles remaining until the last cycle). Test RUL
  is given only at each engine's last cycle in `RUL_FD001.txt`.
- **Noise:** the documentation states the data are contaminated with sensor noise.

## Processing carried out in this project
1. **Sensor selection.** Seven channels are constant or nearly constant in FD001 (s1, s5, s6, s10, s16, s18, s19) and
were removed, leaving 14 sensors.
2. **Labels.** Training RUL = last cycle minus current cycle. Test RUL at every row = official final RUL plus the
remaining cycles recorded in the data. The regression target is limited to a maximum of 125 cycles (piecewise-linear RUL).
3. **Ambiguous labels.** When a hinge is fitted to a PCA health index, the start of visible wear is placed at roughly 95 cycles before
failure. Rows with a longer remaining life are marked `is_ambiguous`, since their exact RUL cannot be determined from
the sensors.
4. **Exceptional cases.** The rows were checked for non-finite values and isolated one-cycle spikes (a reading more than
6 robust standard deviations from the mean of its two neighbours). No such cases were found. A simple fleet-wide outlier
rule would have dropped 497 rows, nearly all of them from the final cycles before failure, so it was intentionally not applied.
5. **Splits by engine.** Training engines were divided 70 / 15 / 15 into train, validation (hyperparameter tuning and
early stopping) and backtest (maintenance-cost simulation) groups, using a fixed seed. The official test set is used
only for final scoring.
6. **Scaling.** Sensors are z-scored using a scaler fitted only on the training engines.
7. **Windowing.** Every sample is a sliding window made up of the most recent cycles. Engines that are shorter than the window are
padded on the left using their first reading.

## Known limitations
- The data are simulated, so real-world effects such as maintenance actions, sensor replacement and flight-profile
  variability are absent.
- FD001 covers one operating condition and one fault mode. Conclusions may not transfer to FD002–FD004 or to
  real fleets.
- Only 100 run-to-failure engines are available, so validation and backtest groups contain 15 engines each.