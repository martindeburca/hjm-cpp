#include "hjm/Pricing.hpp"

#include <algorithm>
#include <cmath>

namespace hjm {

namespace {
// MATLAB rounding of a/dt to an integer step count.
Eigen::Index steps(double t, double dt) {
    return static_cast<Eigen::Index>(std::llround(t / dt));
}
}  // namespace

double valueCaplet(const McEngine& engine, bool cap, double K,
                   double capletExpiry, double capletMaturity,
                   double notional, int nSims, double dt, Rng& rng) {
    const double years2Simulate = capletMaturity + 1.0;
    const Eigen::Index nSteps = steps(years2Simulate, dt);

    // MATLAB FRC(CapletExpiry/dt, 1:2): 1-based row -> 0-based index (no +1).
    const Eigen::Index expiryIdx = steps(capletExpiry, dt) - 1;
    // r_s(1:CapletMaturity/dt): rows 1..N (1-based) -> head(N).
    const Eigen::Index matSteps = steps(capletMaturity, dt);

    double sumPV = 0.0;
    for (int s = 0; s < nSims; ++s) {
        const Eigen::MatrixXd FRC = engine.simulate(nSteps, dt, rng);

        const double libor = 0.5 * (FRC(expiryIdx, 0) + FRC(expiryIdx, 1));
        const double payoff = cap ? std::max(libor - K, 0.0)
                                  : std::max(K - libor, 0.0);
        const double df = std::exp(-FRC.col(0).head(matSteps).sum() * dt);
        sumPV += df * payoff;
    }
    return (sumPV / nSims) * notional;
}

CapResult priceCapFloor(const McEngine& engine, const CapSpec& spec,
                        int nSims, double dt, Rng& rng) {
    CapResult res;
    const int n = spec.nCaplets();
    for (int i = 1; i <= n; ++i) {
        const double expiry = i * spec.tenor;
        const double maturity = i * spec.tenor + spec.tenor;
        const double price = valueCaplet(engine, spec.cap, spec.strike, expiry,
                                         maturity, spec.notional, nSims, dt, rng);
        res.capletPrices.push_back(price);
        res.capPrice += price;
    }
    return res;
}

ZcbCurves priceZcb(const McEngine& engine, double dt, double years2Simulate,
                   const std::vector<int>& counts, Rng& rng) {
    ZcbCurves zc;
    zc.mcCounts = counts;

    // --- Approach 1: numerical integration of today's forward curve. ---
    const Eigen::RowVectorXd fbar = engine.todayCurve();
    const Eigen::VectorXd& mats = engine.maturities();
    const Eigen::Index nMat = fbar.size();
    for (Eigen::Index i = 1; i <= nMat; ++i) {
        // trapz(fbar(1:i)) with unit spacing, then * 0.5 (MATLAB quirk).
        double trap = 0.0;
        for (Eigen::Index k = 0; k + 1 < i; ++k)
            trap += 0.5 * (fbar(k) + fbar(k + 1));
        zc.numTau.push_back(mats(i - 1));
        zc.numPrice.push_back(std::exp(-trap * 0.5));
    }

    // --- Approach 2: MC of the short rate, averaged. ---
    const Eigen::Index nSteps = steps(years2Simulate, dt);
    for (Eigen::Index i = 1; i <= nSteps; ++i) zc.mcTime.push_back(i * dt);

    const int maxCount = *std::max_element(counts.begin(), counts.end());
    Eigen::VectorXd accum = Eigen::VectorXd::Zero(nSteps);  // sum of DF over sims
    std::vector<int> sorted = counts;
    std::sort(sorted.begin(), sorted.end());
    std::size_t nextCp = 0;
    zc.mcPrice.assign(counts.size(), {});

    for (int s = 1; s <= maxCount; ++s) {
        const Eigen::MatrixXd FRC = engine.simulate(nSteps, dt, rng);
        const Eigen::VectorXd rs = FRC.col(0);
        double cum = 0.0;
        for (Eigen::Index i = 0; i < nSteps; ++i) {
            cum += rs(i);  // sum r_s(1:i+1)
            accum(i) += std::exp(-cum * dt);
        }
        while (nextCp < sorted.size() && s == sorted[nextCp]) {
            // store running average for this checkpoint
            const Eigen::VectorXd avg = accum / static_cast<double>(s);
            // find matching index in original counts order
            for (std::size_t c = 0; c < counts.size(); ++c) {
                if (counts[c] == sorted[nextCp] && zc.mcPrice[c].empty()) {
                    zc.mcPrice[c].assign(avg.data(), avg.data() + avg.size());
                    break;
                }
            }
            ++nextCp;
        }
    }
    return zc;
}

Convergence convergenceTest(const McEngine& engine, const CapSpec& spec,
                            double capletExpiry, double capletMaturity,
                            int maxSims, double dt, Rng& rng) {
    // Checkpoints: [2:10:100, 200:200:5000].
    std::vector<int> cps;
    for (int k = 2; k <= 100; k += 10) cps.push_back(k);
    for (int k = 200; k <= 5000; k += 200) cps.push_back(k);
    cps.erase(std::remove_if(cps.begin(), cps.end(),
                             [&](int v) { return v > maxSims; }),
              cps.end());

    const double years2Simulate = capletMaturity + 1.0;
    const Eigen::Index nSteps = steps(years2Simulate, dt);
    const Eigen::Index expiryIdx = steps(capletExpiry, dt) - 1;
    const Eigen::Index matSteps = steps(capletMaturity, dt);

    Convergence cv;
    double sumPV = 0.0;
    std::size_t nextCp = 0;
    for (int s = 1; s <= maxSims && nextCp < cps.size(); ++s) {
        const Eigen::MatrixXd FRC = engine.simulate(nSteps, dt, rng);
        const double libor = 0.5 * (FRC(expiryIdx, 0) + FRC(expiryIdx, 1));
        const double payoff = spec.cap ? std::max(libor - spec.strike, 0.0)
                                       : std::max(spec.strike - libor, 0.0);
        const double df = std::exp(-FRC.col(0).head(matSteps).sum() * dt);
        sumPV += df * payoff;

        if (s == cps[nextCp]) {
            cv.iterations.push_back(s);
            cv.price.push_back((sumPV / s) * spec.notional);
            ++nextCp;
        }
    }

    // Relative error (%) between consecutive checkpoints.
    for (std::size_t k = 0; k + 1 < cv.price.size(); ++k) {
        const double prev = cv.price[k];
        const double err = (prev != 0.0)
                               ? std::abs(cv.price[k + 1] - prev) / prev * 100.0
                               : 0.0;
        cv.relErrorPct.push_back(err);
    }
    return cv;
}

// ---- Exotic interest-rate derivatives -----------------------------------

double zcbFromCurve(const Eigen::VectorXd& mats,
                    const Eigen::RowVectorXd& curve, double T) {
    if (T <= 0.0) return 1.0;
    // Integral of the forward curve in tau from 0 to T.
    // Segment [0, mats(0)]: flat at curve(0).
    double integral = 0.0;
    double prevTau = 0.0;
    double prevVal = curve(0);
    for (Eigen::Index j = 0; j < mats.size(); ++j) {
        const double tau = mats(j);
        const double val = curve(j);
        if (tau >= T) {
            // Interpolate the curve value at T within [prevTau, tau].
            const double w = (tau > prevTau) ? (T - prevTau) / (tau - prevTau) : 0.0;
            const double vT = prevVal + w * (val - prevVal);
            integral += 0.5 * (prevVal + vT) * (T - prevTau);
            return std::exp(-integral);
        }
        integral += 0.5 * (prevVal + val) * (tau - prevTau);
        prevTau = tau;
        prevVal = val;
    }
    // T beyond the last maturity: extend flat at the last value.
    integral += prevVal * (T - prevTau);
    return std::exp(-integral);
}

SwapQuote parSwap(const Eigen::VectorXd& mats, const Eigen::RowVectorXd& curve,
                  double tenor, double freq) {
    const int n = static_cast<int>(std::llround(tenor / freq));
    double annuity = 0.0;
    for (int i = 1; i <= n; ++i)
        annuity += freq * zcbFromCurve(mats, curve, i * freq);
    const double pN = zcbFromCurve(mats, curve, tenor);
    const double rate = (annuity > 0.0) ? (1.0 - pN) / annuity : 0.0;
    return {rate, annuity};
}

namespace {
// Mean and standard error of a payoff accumulator.
struct MeanSE { double mean; double se; };
MeanSE meanSE(double sum, double sumSq, int n) {
    const double mean = sum / n;
    const double var = std::max(0.0, sumSq / n - mean * mean);
    return {mean, std::sqrt(var / n)};
}
}  // namespace

SwaptionResult valueSwaption(const McEngine& engine, const SwaptionSpec& spec,
                             int nSims, double dt, Rng& rng) {
    const Eigen::Index expiryRow = steps(spec.expiry, dt);
    const Eigen::VectorXd& mats = engine.maturities();

    SwaptionResult res;
    {  // Forward swap rate implied by today's curve (deterministic context).
        const SwapQuote q = parSwap(mats, engine.todayCurve(), spec.tenor, spec.freq);
        res.fwdSwapRate = q.rate;
    }

    double sum = 0.0, sumSq = 0.0;
    for (int s = 0; s < nSims; ++s) {
        const Eigen::MatrixXd FRC = engine.simulate(expiryRow, dt, rng);
        const Eigen::RowVectorXd curve = FRC.row(expiryRow);
        const SwapQuote q = parSwap(mats, curve, spec.tenor, spec.freq);

        const double intrinsic = spec.payer ? std::max(q.rate - spec.strike, 0.0)
                                            : std::max(spec.strike - q.rate, 0.0);
        const double payoff = intrinsic * q.annuity * spec.notional;
        const double df = std::exp(-FRC.col(0).head(expiryRow).sum() * dt);
        const double pv = df * payoff;
        sum += pv;
        sumSq += pv * pv;
    }
    const MeanSE m = meanSE(sum, sumSq, nSims);
    res.price = m.mean;
    res.stderr = m.se;
    return res;
}

CmsSpreadResult valueCmsSpread(const McEngine& engine, const CmsSpreadSpec& spec,
                               int nSims, double dt, Rng& rng) {
    const Eigen::Index expiryRow = steps(spec.expiry, dt);
    const Eigen::VectorXd& mats = engine.maturities();

    CmsSpreadResult res;
    {
        const Eigen::RowVectorXd today = engine.todayCurve();
        const double sl = parSwap(mats, today, spec.longTenor, spec.freq).rate;
        const double ss = parSwap(mats, today, spec.shortTenor, spec.freq).rate;
        res.fwdSpread = sl - ss;
    }

    double sum = 0.0, sumSq = 0.0;
    for (int s = 0; s < nSims; ++s) {
        const Eigen::MatrixXd FRC = engine.simulate(expiryRow, dt, rng);
        const Eigen::RowVectorXd curve = FRC.row(expiryRow);
        const double sl = parSwap(mats, curve, spec.longTenor, spec.freq).rate;
        const double ss = parSwap(mats, curve, spec.shortTenor, spec.freq).rate;
        const double spread = sl - ss;
        const double intrinsic = spec.call ? std::max(spread - spec.strike, 0.0)
                                           : std::max(spec.strike - spread, 0.0);
        const double df = std::exp(-FRC.col(0).head(expiryRow).sum() * dt);
        const double pv = df * intrinsic * spec.notional;
        sum += pv;
        sumSq += pv * pv;
    }
    const MeanSE m = meanSE(sum, sumSq, nSims);
    res.price = m.mean;
    res.stderr = m.se;
    return res;
}

CmsGrid cmsSpreadGrid(const McEngine& engine, double expiry, double shortTenor,
                      const std::vector<double>& longTenors,
                      const std::vector<double>& strikes, double freq, bool call,
                      double notional, int nSims, double dt, Rng& rng) {
    CmsGrid g;
    g.expiry = expiry;
    g.shortTenor = shortTenor;
    g.freq = freq;
    g.call = call;
    g.longTenors = longTenors;
    g.strikes = strikes;
    g.price.assign(longTenors.size(),
                   std::vector<double>(strikes.size(), 0.0));

    const Eigen::Index expiryRow = steps(expiry, dt);
    const Eigen::VectorXd& mats = engine.maturities();

    for (int s = 0; s < nSims; ++s) {
        const Eigen::MatrixXd FRC = engine.simulate(expiryRow, dt, rng);
        const Eigen::RowVectorXd curve = FRC.row(expiryRow);
        const double df = std::exp(-FRC.col(0).head(expiryRow).sum() * dt);
        const double sShort = parSwap(mats, curve, shortTenor, freq).rate;
        // One pass: every (tenor, strike) cell reuses this path's spread.
        for (std::size_t ti = 0; ti < longTenors.size(); ++ti) {
            const double sLong = parSwap(mats, curve, longTenors[ti], freq).rate;
            const double spread = sLong - sShort;
            for (std::size_t ki = 0; ki < strikes.size(); ++ki) {
                const double K = strikes[ki];
                const double intr = call ? std::max(spread - K, 0.0)
                                         : std::max(K - spread, 0.0);
                g.price[ti][ki] += df * intr * notional;
            }
        }
    }
    for (auto& row : g.price)
        for (double& v : row) v /= nSims;
    return g;
}

// ---- Bermudan swaption (Longstaff-Schwartz) -----------------------------

namespace {
// Least-squares fit of y ~ [1, x, x^2] and prediction at the same x's.
Eigen::VectorXd regressQuadratic(const std::vector<double>& x,
                                 const std::vector<double>& y) {
    const Eigen::Index n = static_cast<Eigen::Index>(x.size());
    Eigen::MatrixXd A(n, 3);
    Eigen::VectorXd b(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        A(i, 0) = 1.0;
        A(i, 1) = x[i];
        A(i, 2) = x[i] * x[i];
        b(i) = y[i];
    }
    return A.colPivHouseholderQr().solve(b);  // 3 coefficients
}
}  // namespace

BermudanResult valueBermudan(const McEngine& engine, const BermudanSpec& spec,
                             int nSims, double dt, Rng& rng) {
    const Eigen::VectorXd& mats = engine.maturities();
    const std::size_t nE = spec.exerciseDates.size();
    const Eigen::Index lastRow = steps(spec.exerciseDates.back(), dt);

    std::vector<Eigen::Index> exRows(nE);
    for (std::size_t k = 0; k < nE; ++k)
        exRows[k] = steps(spec.exerciseDates[k], dt);

    // Per exercise date, extract the exercise value, the discount factor back to
    // today, and the regression state (the co-terminal swap rate) for one path.
    auto pathState = [&](const Eigen::MatrixXd& FRC, std::vector<double>& ev,
                         std::vector<double>& d, std::vector<double>& s) {
        for (std::size_t k = 0; k < nE; ++k) {
            const Eigen::RowVectorXd curve = FRC.row(exRows[k]);
            const double tenor = spec.swapEnd - spec.exerciseDates[k];
            const SwapQuote q = parSwap(mats, curve, tenor, spec.freq);
            const double evPayer = q.annuity * (q.rate - spec.strike);
            ev[k] = (spec.payer ? evPayer : -evPayer) * spec.notional;
            d[k] = std::exp(-FRC.col(0).head(exRows[k]).sum() * dt);
            s[k] = q.rate;
        }
    };

    // --- Training pass: build the state, then backward-induct to learn both the
    //     in-sample price and the exercise policy (continuation regressions). ---
    std::vector<std::vector<double>> EV(nE, std::vector<double>(nSims)),
        D(nE, std::vector<double>(nSims)), S(nE, std::vector<double>(nSims));
    {
        std::vector<double> ev(nE), d(nE), s(nE);
        for (int p = 0; p < nSims; ++p) {
            const Eigen::MatrixXd FRC = engine.simulate(lastRow, dt, rng);
            pathState(FRC, ev, d, s);
            for (std::size_t k = 0; k < nE; ++k) {
                EV[k][p] = ev[k];
                D[k][p] = d[k];
                S[k][p] = s[k];
            }
        }
    }

    std::vector<Eigen::Vector3d> coeffs(nE, Eigen::Vector3d::Zero());
    std::vector<bool> hasCoeffs(nE, false);

    std::vector<double> value(nSims);
    for (int p = 0; p < nSims; ++p)
        value[p] = std::max(EV[nE - 1][p], 0.0) * D[nE - 1][p];

    for (int k = static_cast<int>(nE) - 2; k >= 0; --k) {
        // Regress continuation (PV to today) on swap rate, in-the-money only.
        std::vector<double> xs, ys;
        std::vector<int> idx;
        for (int p = 0; p < nSims; ++p) {
            if (EV[k][p] > 0.0) {
                xs.push_back(S[k][p]);
                ys.push_back(value[p]);
                idx.push_back(p);
            }
        }
        if (idx.size() > 3) {
            const Eigen::VectorXd c = regressQuadratic(xs, ys);
            coeffs[k] = c;
            hasCoeffs[k] = true;
            for (std::size_t m = 0; m < idx.size(); ++m) {
                const int p = idx[m];
                const double x = xs[m];
                const double cont = c(0) + c(1) * x + c(2) * x * x;
                const double immediate = EV[k][p] * D[k][p];
                if (immediate > cont) value[p] = immediate;  // exercise now
            }
        }
    }

    BermudanResult res;
    {
        double sum = 0.0, sumSq = 0.0;
        for (int p = 0; p < nSims; ++p) {
            sum += value[p];
            sumSq += value[p] * value[p];
        }
        const MeanSE m = meanSE(sum, sumSq, nSims);
        res.price = m.mean;
        res.stderr = m.se;
    }

    // Best single-exercise-date European value (a lower bound on the Bermudan).
    for (std::size_t k = 0; k < nE; ++k) {
        double es = 0.0;
        for (int p = 0; p < nSims; ++p) es += std::max(EV[k][p], 0.0) * D[k][p];
        res.europeanBest = std::max(res.europeanBest, es / nSims);
    }

    // --- Out-of-sample pass: apply the fitted policy forward on fresh paths.
    //     This removes the in-sample look-ahead (foresight) bias. ---
    {
        std::vector<double> ev(nE), d(nE), s(nE);
        double sum = 0.0, sumSq = 0.0;
        for (int p = 0; p < nSims; ++p) {
            const Eigen::MatrixXd FRC = engine.simulate(lastRow, dt, rng);
            pathState(FRC, ev, d, s);
            double payoff = 0.0;
            for (std::size_t k = 0; k < nE; ++k) {
                if (ev[k] <= 0.0) continue;  // never exercise out of the money
                double cont;
                if (k == nE - 1) {
                    cont = 0.0;  // no continuation beyond the final date
                } else if (hasCoeffs[k]) {
                    const double x = s[k];
                    cont = coeffs[k](0) + coeffs[k](1) * x + coeffs[k](2) * x * x;
                } else {
                    continue;  // no policy learned here -> hold
                }
                const double immediate = ev[k] * d[k];
                if (immediate > cont) { payoff = immediate; break; }
            }
            sum += payoff;
            sumSq += payoff * payoff;
        }
        const MeanSE m = meanSE(sum, sumSq, nSims);
        res.priceOOS = m.mean;
        res.stderrOOS = m.se;
    }
    return res;
}

}  // namespace hjm
