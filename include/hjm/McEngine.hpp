#pragma once

#include <Eigen/Dense>
#include "hjm/Calibration.hpp"
#include "hjm/Rng.hpp"

namespace hjm {

// Monte Carlo propagation of the multi-factor forward-rate curve under the
// Musiela parameterisation (== MCSimEngine2.m, eq 1.15).
//
// Returns FRC, an (nSteps+1) x nMat matrix (decimal units). Row 0 is today's
// curve (last historical row / 100); volatility factors are evaluated from the
// fitted polynomials p1/p2/p3 (not the raw PCA volMat), matching MCSimEngine2.
class McEngine {
public:
    explicit McEngine(const Calibration& cal);

    Eigen::MatrixXd simulate(Eigen::Index nSteps, double dt, Rng& rng) const;

    // Today's (deterministic) forward curve: last historical row / 100.
    Eigen::RowVectorXd todayCurve() const {
        return cal_.historical.row(cal_.historical.rows() - 1) / 100.0;
    }

    const Eigen::VectorXd& maturities() const { return cal_.maturities; }

private:
    const Calibration& cal_;
    Eigen::VectorXd dTau_;     // spacing between adjacent maturities
    Eigen::MatrixXd polyVol_;  // nMat x 3, vol factors from polynomials
};

}  // namespace hjm
