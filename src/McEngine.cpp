#include "hjm/McEngine.hpp"

namespace hjm {

McEngine::McEngine(const Calibration& cal) : cal_(cal) {
    const Eigen::Index nMat = cal_.maturities.size();

    // Precompute maturity spacing (non-uniform: first gap 0.08->0.5 = 0.42).
    dTau_.resize(nMat);
    for (Eigen::Index j = 0; j < nMat; ++j) {
        if (j < nMat - 1)
            dTau_(j) = cal_.maturities(j + 1) - cal_.maturities(j);
        else
            dTau_(j) = cal_.maturities(j) - cal_.maturities(j - 1);
    }

    // Volatility factors from the fitted polynomials, per maturity.
    polyVol_.resize(nMat, 3);
    for (Eigen::Index j = 0; j < nMat; ++j) {
        polyVol_(j, 0) = cal_.p1.eval(cal_.maturities(j));
        polyVol_(j, 1) = cal_.p2.eval(cal_.maturities(j));
        polyVol_(j, 2) = cal_.p3.eval(cal_.maturities(j));
    }
}

Eigen::MatrixXd McEngine::simulate(Eigen::Index nSteps, double dt, Rng& rng) const {
    const Eigen::Index nMat = cal_.maturities.size();

    Eigen::MatrixXd FRC(nSteps + 1, nMat);
    // Row 0 = today's curve = last historical row / 100 (percent -> decimal).
    FRC.row(0) = cal_.historical.row(cal_.historical.rows() - 1) / 100.0;

    const Eigen::MatrixXd dX = rng.normalIncrements(nSteps, dt);

    for (Eigen::Index i = 0; i < nSteps; ++i) {
        for (Eigen::Index j = 0; j < nMat; ++j) {
            // dF/dtau: forward difference, backward for the last column.
            double dFdTau;
            if (j < nMat - 1)
                dFdTau = (FRC(i, j + 1) - FRC(i, j)) / dTau_(j);
            else
                dFdTau = (FRC(i, j) - FRC(i, j - 1)) / dTau_(j);

            const double drift = (cal_.drift(j) + dFdTau) * dt;
            const double diffusion = polyVol_(j, 0) * dX(i, 0) +
                                     polyVol_(j, 1) * dX(i, 1) +
                                     polyVol_(j, 2) * dX(i, 2);
            FRC(i + 1, j) = FRC(i, j) + drift + diffusion;
        }
    }
    return FRC;
}

}  // namespace hjm
