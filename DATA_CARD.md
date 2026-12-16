# Data Card: NASA C-MAPSS Turbofan Engine Degradation (subset FD001)

## Source
- **Dataset:** C-MAPSS Jet Engine Simulated Data, subset FD001.
- **Landing page:** https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data
- **Catalog entry:** https://catalog.data.gov/dataset/cmapss-jet-engine-simulated-data
- **Direct download:** https://data.nasa.gov/docs/legacy/CMAPSSData.zip
- **Files used:** `train_FD001.txt`, `test_FD001.txt`, `RUL_FD001.txt` (copied unchanged into `data/raw/`).

## Purpose
The dataset was released to benchmark prognostics algorithms that predict the Remaining Useful Life (RUL) of turbofan
engines. In this project it is used to train RUL regressors and to measure how their predictions and maintenance
alarms degrade when the engine sensors themselves become noisy, drift or get stuck.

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

## Processing performed in this project
1. **Sensor selection.** Seven channels are constant or near-constant in FD001 (s1, s5, s6, s10, s16, s18, s19) and
   were dropped, leaving 14 sensors.
2. **Labels.** Training RUL = last cycle minus current cycle. Test RUL at every row = official final RUL plus the
   cycles remaining in the record. The regression target is capped at 125 cycles (piecewise-linear RUL).
3. **Ambiguous labels.** A hinge fit to a PCA health index places the onset of visible wear at about 95 cycles before
   failure. Rows with more life than that are flagged `is_ambiguous`, because their exact RUL cannot be inferred from
   the sensors.
4. **Exceptional cases.** Rows were screened for non-finite values and isolated one-cycle spikes (a reading more than
   6 robust standard deviations away from the mean of its two neighbours). None were found. A naive fleet-wide outlier
   rule would have removed 497 rows, almost all from the final cycles before failure, so it was deliberately not used.
5. **Splits by engine.** Training engines were split 70 / 15 / 15 into train, validation (hyperparameter tuning and
   early stopping) and backtest (maintenance-cost simulation) groups with a fixed seed. The official test set is used
   only for final scoring.
6. **Scaling.** Sensors are z-scored with a scaler fitted on the training engines only.
7. **Windowing.** Each sample is a sliding window of the most recent cycles. Engines shorter than the window are
   left-padded with their first reading.

## Known limitations
- The data are simulated, so real-world effects such as maintenance actions, sensor replacement and flight-profile
  variability are absent.
- FD001 covers one operating condition and one fault mode. Conclusions may not transfer to FD002–FD004 or to
  real fleets.
- Only 100 run-to-failure engines are available, so validation and backtest groups contain 15 engines each.