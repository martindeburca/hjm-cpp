#include "hjm/Calibration.hpp"

#include <algorithm>
#include <vector>

namespace hjm {

namespace {

// MATLAB cov(X): columns are variables, rows observations, normalised by (n-1).
Eigen::MatrixXd covariance(const Eigen::MatrixXd& X) {
    const Eigen::RowVectorXd mean = X.colwise().mean();
    const Eigen::MatrixXd centered = X.rowwise() - mean;
    const double denom = static_cast<double>(X.rows() - 1);
    return (centered.transpose() * centered) / denom;
}

// MATLAB median of a vector.
double median(Eigen::VectorXd v) {
    std::vector<double> s(v.data(), v.data() + v.size());
    std::sort(s.begin(), s.end());
    const std::size_t n = s.size();
    if (n == 0) return 0.0;
    if (n % 2 == 1) return s[n / 2];
    return 0.5 * (s[n / 2 - 1] + s[n / 2]);
}

}  // namespace

Polynomial polyfit(const Eigen::VectorXd& x, const Eigen::VectorXd& y, int deg) {
    // Vandermonde with columns x^deg, x^(deg-1), ..., x^0 (matches polyval order).
    const Eigen::Index n = x.size();
    Eigen::MatrixXd V(n, deg + 1);
    for (Eigen::Index i = 0; i < n; ++i) {
        double p = 1.0;
        for (int c = deg; c >= 0; --c) {
            V(i, c) = p;   // column c holds x^(deg-c)?  fill from the right below
            p *= x(i);
        }
    }
    // The loop above filled column `deg` with x^0, ..., column 0 with x^deg,
    // i.e. column c holds x^(deg-c): exactly highest-first ordering.
    Eigen::VectorXd coeffs = V.colPivHouseholderQr().solve(y);
    return Polynomial(std::vector<double>(coeffs.data(), coeffs.data() + coeffs.size()));
}

Calibration calibrate(const RawData& raw) {
    Calibration cal;
    cal.maturities = raw.maturities;
    cal.historical = raw.historical;

    const Eigen::Index nObs = raw.historical.rows();
    const Eigen::Index nMat = raw.historical.cols();

    // DiffData = diff(HistoricalData) along time (rows).
    Eigen::MatrixXd diffData =
        raw.historical.bottomRows(nObs - 1) - raw.historical.topRows(nObs - 1);

    // covMat = cov(DiffData) * 252 / 10000  (annualise; percent^2 -> decimal^2).
    Eigen::MatrixXd covMat = covariance(diffData) * (252.0 / 10000.0);

    // PCA: symmetric eigendecomposition (ascending eigenvalues).
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(covMat);
    const Eigen::VectorXd evals = es.eigenvalues();      // ascending
    const Eigen::MatrixXd evecs = es.eigenvectors();

    // Take the three largest. DD(1)=end, DD(2)=end-1, DD(3)=end-2.
    cal.eigenvalues << evals(nMat - 1), evals(nMat - 2), evals(nMat - 3);

    cal.pcs.resize(nMat, 3);
    cal.pcs.col(0) = evecs.col(nMat - 1);
    cal.pcs.col(1) = evecs.col(nMat - 2);
    cal.pcs.col(2) = evecs.col(nMat - 3);

    // PC1 is a parallel shift; pin it positive (robust: all entries same sign).
    if (cal.pcs.col(0).sum() < 0.0) cal.pcs.col(0) *= -1.0;

    // volMat(:,i) = sqrt(DD(i)) * VV(:,i)   (eq 1.21).
    cal.volMat.resize(nMat, 3);
    for (int k = 0; k < 3; ++k)
        cal.volMat.col(k) = std::sqrt(cal.eigenvalues(k)) * cal.pcs.col(k);

    // Polynomial fits. p1 = [0, median(volMat(:,1))]; p2,p3 = polyfit deg 3.
    cal.p1 = Polynomial({0.0, median(cal.volMat.col(0))});
    cal.p2 = polyfit(cal.maturities, cal.volMat.col(1), 3);
    cal.p3 = polyfit(cal.maturities, cal.volMat.col(2), 3);

    // The remaining eigenvector signs are arbitrary, so pin PC2/PC3 to the
    // report's orientation using the *smoothed* fitted constant term (the value
    // the volatility polynomial extrapolates to at tau=0), which is negative for
    // both in the report. This is robust to the noisy raw short-end data point.
    if (cal.p2.coeffs().back() > 0.0) {
        cal.pcs.col(1) *= -1.0;
        cal.volMat.col(1) *= -1.0;
        cal.p2 = polyfit(cal.maturities, cal.volMat.col(1), 3);
    }
    if (cal.p3.coeffs().back() > 0.0) {
        cal.pcs.col(2) *= -1.0;
        cal.volMat.col(2) *= -1.0;
        cal.p3 = polyfit(cal.maturities, cal.volMat.col(2), 3);
    }

    // Risk-neutral drift, per factor (eq 1.10 / 1.14):
    //   M(i) = sum_k [ integral_0^tau v_k ] * v_k(tau)
    cal.drift.resize(nMat);
    for (Eigen::Index i = 0; i < nMat; ++i) {
        const double tau = cal.maturities(i);
        const double m1 = cal.p1.integral0(tau) * cal.p1.eval(tau);
        const double m2 = cal.p2.integral0(tau) * cal.p2.eval(tau);
        const double m3 = cal.p3.integral0(tau) * cal.p3.eval(tau);
        cal.drift(i) = m1 + m2 + m3;
    }

    return cal;
}

}  // namespace hjm
