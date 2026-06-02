# HJM in C++

A C++17 port of a MATLAB Heath-Jarrow-Morton (HJM) interest-rate model written
for a CQF Module 6 assignment. Running the program reproduces the
**Heath Jarrow Morton** section of the original report as a LaTeX document: the
theory and equations come from a static template, while every figure, the
cap-pricing table, and the embedded numbers are computed by the C++ code.

**📄 [See the rendered report (PDF)](docs/hjm-report.pdf)** — the full output the
program produces.

## What it does

1. **Calibration** (`Calibration.cpp`, was `HJM.m`): reads the Bank of England
   forward-curve data, differences it, builds the annualised covariance matrix,
   runs PCA (Eigen `SelfAdjointEigenSolver`), forms the three volatility factors
   (eq 1.21), fits the volatility polynomials, and computes the risk-neutral
   drift `M` (eq 1.10). The fitted polynomials reproduce the report's hardcoded
   `P1Fun`/`P2Fun`/`P3Fun` constants to all printed digits.
2. **Monte Carlo** (`McEngine.cpp`, was `MCSimEngine2.m`): propagates the
   multi-factor forward curve under the Musiela parameterisation (eq 1.15).
3. **Pricing** (`Pricing.cpp`): caps/floors as sums of caplets (`PriceCapFloor.m`),
   the ZCB two ways (`PriceZCB.m`), the caplet-price convergence test, and a set
   of exotics that reuse the full simulated curve:
   - **European swaption** — par forward swap rate and annuity rebuilt at expiry.
   - **CMS spread option** — pays the difference of two swap rates; the product
     that exploits the three-factor decorrelation the PCA was built for, plus a
     strike × long-tenor **sensitivity grid** (`cmsSpreadGrid`, Figure 8).
   - **Bermudan swaption** — co-terminal, priced by Longstaff–Schwartz
     least-squares Monte Carlo (`valueBermudan`), reported against the best
     single-exercise European as a lower bound. The exercise policy learned
     in-sample is re-applied to a fresh, independent path set for an
     **out-of-sample** valuation; the two bracket the true price and agreeing to
     within Monte Carlo error confirms the look-ahead bias is negligible.

   At any simulation time the discount factors are reconstructed from the curve
   via `P(t,t+T)=exp(-∫ f(t,s) ds)` (`zcbFromCurve` / `parSwap`).
4. **Output** (`LatexWriter.cpp`): emits gnuplot scripts + data for Figures 1–7,
   the results table, and assembles `hjm.tex` from `templates/`.

## Build

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

Requires a C++17 compiler, [Eigen 3](https://eigen.tuxfamily.org) (found
automatically via CMake or under `/opt/homebrew/include/eigen3`), and — for
rendering — `gnuplot` and `pdflatex`.

## Run

```sh
./build/hjm                       # defaults: seed 12345, 1000 caplet sims, renders PDF
./build/hjm --no-render           # write hjm.tex + fig*.gnu/.dat only
./build/hjm --selftest            # print and check the calibration constants
```

Options: `--data <csv>`, `--out <dir>`, `--templates <dir>`, `--seed <n>`,
`--caplet-sims <n>`, `--zcb-sims <n>`, `--conv-sims <n>`, `--no-render`,
`--selftest`.

Output lands in `output/`: `hjm.pdf` (the reproduced report section) plus the
intermediate `hjm.tex`, `fig*.gnu`, `fig*.dat`, and `fig*.pdf`.

## Notes on fidelity

- The calibration is deterministic and matches the report exactly. Eigenvector
  signs are arbitrary, so PC2/PC3 are pinned to the report's orientation using
  the (smoothed) fitted volatility polynomial's constant term.
- Monte Carlo results match the report only statistically — C++ `std::mt19937_64`
  cannot reproduce MATLAB's `randn` byte-for-byte. With the default seed the
  5-year cap (K=3%) prices to ≈0.131 vs the report's 0.13483.
- The ZCB MC horizon is extended to 25 years (the committed `PriceZCB.m` used 10)
  so the MC curve overlays the numerical-integration curve across Figure 6.

## License

Released under the [MIT License](LICENSE).
