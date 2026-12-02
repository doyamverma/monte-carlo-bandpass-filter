# Monte Carlo Tolerance Analysis of an Op-Amp Band-Pass Filter

Automated LTspice + Python study of how 5% component tolerances affect the
centre frequency, bandwidth and gain of an OP07 multiple-feedback band-pass filter.

![Results](results/monte_carlo_report.png)

## Circuit
![Schematic](docs/schematic.png)
R1 = R2 = 10 kOhm, R3 = 51 kOhm, C1 = C2 = 10 nF, all with +/-5% uniform tolerance.

## How it works
1. `mc()` randomises every R and C; `.step param run 1 2500 1` creates 2500 circuits
2. Python runs LTspice in batch mode, parses the log, computes statistics
3. Histograms, yield, Cpk and a yield-vs-window feasibility plot are saved to `results/`

## Results (2500 runs)
| Metric | Mean | Std dev |
|---|---|---|
| Centre frequency | 996.8 Hz | 26.6 Hz |
| Gain | 2.552 V/V | 0.116 |
| Bandwidth | 623.2 Hz | 21.9 Hz |

Yield with fc +/-5% and gain +/-7%: **81.8%** (Cpk: fc 0.62, gain 0.51).
**Conclusion:** 5% parts are not sufficient for this spec; use tighter parts or trimming.

## Run it
1. Install LTspice and Python 3.10+
2. `pip install -r requirements.txt`
3. Set `LTSPICE_EXE` if LTspice is not in the default location
4. `python src/monte_carlo_analysis.py`

## Tools
LTspice, Python (pandas, NumPy, Matplotlib, Seaborn)