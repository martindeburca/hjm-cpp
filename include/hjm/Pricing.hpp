#pragma once

#include <vector>
#include <Eigen/Dense>
#include "hjm/Calibration.hpp"
#include "hjm/McEngine.hpp"
#include "hjm/Rng.hpp"

namespace hjm {

// ---- Caps / Floors ------------------------------------------------------

struct CapSpec {
    bool cap = true;        // true = cap (cfFlag==1), false = floor
    double notional = 1.0;
    double capMaturity = 5.0;
    double strike = 0.03;
    double tenor = 0.5;
    int nCaplets() const {
        return static_cast<int>(capMaturity / tenor + 0.5);
    }
};

struct CapResult {
    std::vector<double> capletPrices;   // one per caplet
    double capPrice = 0.0;              // sum
};

// Prices a single caplet/floorlet via Monte Carlo (== valueCaplet.m).
double valueCaplet(const McEngine& engine, bool cap, double K,
                   double capletExpiry, double capletMaturity,
                   double notional, int nSims, double dt, Rng& rng);

// Prices a full cap/floor as a sum of caplets/floorlets (== PriceCapFloor.m).
CapResult priceCapFloor(const McEngine& engine, const CapSpec& spec,
                        int nSims, double dt, Rng& rng);

// ---- Zero-coupon bond ---------------------------------------------------

struct ZcbCurves {
    // Approach 1: numerical (trapezium) integration of today's forward curve.
    std::vector<double> numTau;     // x = maturities
    std::vector<double> numPrice;   // y = Z(0,T)
    // Approach 2: MC of the short rate, averaged, snapshotted at several n.
    std::vector<int> mcCounts;                  // e.g. {200, 1000, 2500}
    std::vector<double> mcTime;                 // x = i*dt
    std::vector<std::vector<double>> mcPrice;   // one price vector per count
};

// Computes both ZCB approaches (== PriceZCB.m). The MC bond price is the
// risk-neutral expectation E[exp(-int r ds)] averaged over simulations, so it
// converges to the numerical-integration curve as the count grows (Figure 6).
ZcbCurves priceZcb(const McEngine& engine, double dt, double years2Simulate,
                   const std::vector<int>& counts, Rng& rng);

// ---- Convergence test ---------------------------------------------------

struct Convergence {
    std::vector<int> iterations;     // checkpoints (x of error plot, minus last)
    std::vector<double> price;       // running caplet price at each checkpoint
    std::vector<double> relErrorPct; // 100*|diff|/prev between checkpoints
};

// Running caplet price vs MC iteration count (== ConvergenceTest*.m).
Convergence convergenceTest(const McEngine& engine, const CapSpec& spec,
                            double capletExpiry, double capletMaturity,
                            int maxSims, double dt, Rng& rng);

// ---- Exotic interest-rate derivatives -----------------------------------
// These exploit the full simulated forward curve: at the option expiry we read
// the curve f(T0, T0+tau) straight off the simulation and reconstruct the
// discount factors P(T0, T0+tau) = exp(-int_0^tau f(T0,s) ds) needed to form
// forward swap rates. Each path carries its own stochastic discount to today.

// Reconstructs P(t, t+T) from a single (Musiela) forward-curve row at time t,
// integrating the curve in tau from 0 to T (piecewise-linear, flat below the
// first grid maturity). Exposed for reuse/testing.
double zcbFromCurve(const Eigen::VectorXd& maturities,
                    const Eigen::RowVectorXd& curve, double T);

// Par forward swap rate and annuity for a swap starting at the curve's
// observation time, with the given tenor and payment frequency.
struct SwapQuote { double rate; double annuity; };
SwapQuote parSwap(const Eigen::VectorXd& maturities,
                  const Eigen::RowVectorXd& curve, double tenor, double freq);

struct SwaptionSpec {
    bool payer = true;       // payer = call on the swap rate
    double notional = 1.0;
    double expiry = 5.0;     // T0: option expiry / swap start
    double tenor = 5.0;      // length of the underlying swap (years)
    double freq = 0.5;       // payment interval (years)
    double strike = 0.03;    // fixed rate
};

struct SwaptionResult {
    double price = 0.0;
    double fwdSwapRate = 0.0;   // forward swap rate from today's curve (context)
    double stderr = 0.0;        // Monte Carlo standard error
};

// European swaption via Monte Carlo.
SwaptionResult valueSwaption(const McEngine& engine, const SwaptionSpec& spec,
                             int nSims, double dt, Rng& rng);

struct CmsSpreadSpec {
    double notional = 1.0;
    double expiry = 5.0;       // T0: fixing / cash settlement date
    double longTenor = 10.0;   // tenor of the long CMS leg
    double shortTenor = 2.0;   // tenor of the short CMS leg
    double freq = 0.5;
    double strike = 0.0;       // strike on the spread
    bool call = true;          // call = max(spread - K, 0)
};

struct CmsSpreadResult {
    double price = 0.0;
    double fwdSpread = 0.0;     // long-short forward swap-rate spread today
    double stderr = 0.0;
};

// CMS spread option via Monte Carlo. Cash settled at expiry.
CmsSpreadResult valueCmsSpread(const McEngine& engine, const CmsSpreadSpec& spec,
                               int nSims, double dt, Rng& rng);

// Strike x long-tenor sensitivity grid for the CMS spread option. All cells are
// priced on the SAME set of simulated paths, so the surface is smooth and cheap.
struct CmsGrid {
    double expiry = 5.0;
    double shortTenor = 2.0;
    double freq = 0.5;
    bool call = true;
    std::vector<double> longTenors;            // grid rows
    std::vector<double> strikes;               // grid columns
    std::vector<std::vector<double>> price;    // price[tenorIdx][strikeIdx]
};
CmsGrid cmsSpreadGrid(const McEngine& engine, double expiry, double shortTenor,
                      const std::vector<double>& longTenors,
                      const std::vector<double>& strikes, double freq, bool call,
                      double notional, int nSims, double dt, Rng& rng);

// ---- Bermudan swaption (Longstaff-Schwartz) -----------------------------

struct BermudanSpec {
    bool payer = true;
    double notional = 1.0;
    double swapEnd = 6.0;                 // final maturity of the co-terminal swap
    std::vector<double> exerciseDates;    // e.g. {1,2,3,4,5}
    double freq = 0.5;
    double strike = 0.03;
};

struct BermudanResult {
    double price = 0.0;          // in-sample LSM estimate (slightly high-biased)
    double stderr = 0.0;
    double priceOOS = 0.0;       // out-of-sample: fitted policy on fresh paths
    double stderrOOS = 0.0;
    double europeanBest = 0.0;   // best single-exercise-date European (lower bound)
};

// Co-terminal Bermudan swaption priced by Longstaff-Schwartz least-squares MC.
// At each exercise date the immediate-exercise value of the remaining swap is
// compared against a regressed continuation value (polynomial in the swap rate).
//
// Pricing uses two independent path sets: the first trains the exercise policy
// (the per-date continuation-value regressions) and gives the in-sample price;
// the second applies that fixed policy forward to give an out-of-sample price
// free of look-ahead bias. Each set uses nSims paths.
BermudanResult valueBermudan(const McEngine& engine, const BermudanSpec& spec,
                             int nSims, double dt, Rng& rng);

}  // namespace hjm
