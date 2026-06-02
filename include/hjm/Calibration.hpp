#pragma once

#include <Eigen/Dense>
#include "hjm/Csv.hpp"
#include "hjm/Polynomial.hpp"

namespace hjm {

// Result of the HJM.m calibration step: PCA of the differenced forward-rate
// series, the volatility factors, their polynomial fits, and the risk-neutral
// drift M.
struct Calibration {
    Eigen::VectorXd maturities;        // nMat
    Eigen::MatrixXd historical;        // nObs x nMat (percent), passed through

    Eigen::Vector3d eigenvalues;       // 3 largest, descending (DD)
    Eigen::MatrixXd pcs;               // nMat x 3 eigenvectors (VV), PC2 sign-flipped
    Eigen::MatrixXd volMat;            // nMat x 3 volatility factors (eq 1.21)

    Polynomial p1, p2, p3;             // fitted volatility polynomials
    Eigen::VectorXd drift;             // M, length nMat (eq 1.10)

    // v_hat(tau) = p1+p2+p3 evaluated at tau (total instantaneous volatility sum).
    double volSum(double tau) const {
        return p1.eval(tau) + p2.eval(tau) + p3.eval(tau);
    }
};

// Runs the full calibration (== HJM.m).
Calibration calibrate(const RawData& raw);

// Least-squares polynomial fit of degree `deg` (== MATLAB polyfit), returning
// coefficients highest-degree-first.
Polynomial polyfit(const Eigen::VectorXd& x, const Eigen::VectorXd& y, int deg);

}  // namespace hjm
