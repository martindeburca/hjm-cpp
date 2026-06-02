#pragma once

#include <vector>
#include <cstddef>

namespace hjm {

// Polynomial with coefficients stored highest-degree-first, matching the
// MATLAB convention used by polyfit / polyval (P*Fun.m).
//   coeffs = {a_n, ..., a_1, a_0}  represents  a_n x^n + ... + a_1 x + a_0
class Polynomial {
public:
    Polynomial() = default;
    explicit Polynomial(std::vector<double> coeffs) : coeffs_(std::move(coeffs)) {}

    // Horner evaluation (== polyval).
    double eval(double x) const {
        double y = 0.0;
        for (double c : coeffs_) y = y * x + c;
        return y;
    }

    // Definite integral over [0, x] of the polynomial (exact, analytic).
    double integral0(double x) const {
        // Integrate term by term. With coeffs highest-first of degree n,
        // term k (0-based from the front) has power (n-k).
        const std::size_t n = coeffs_.size();
        double acc = 0.0;
        for (std::size_t k = 0; k < n; ++k) {
            const int power = static_cast<int>(n - 1 - k);   // x^power
            const double c = coeffs_[k];
            // integral of c*x^power = c/(power+1) * x^(power+1)
            double term = c / (power + 1);
            double xp = 1.0;
            for (int p = 0; p < power + 1; ++p) xp *= x;
            acc += term * xp;
        }
        return acc;
    }

    const std::vector<double>& coeffs() const { return coeffs_; }

    // Sum of two polynomials (coefficients aligned at the constant term).
    Polynomial operator+(const Polynomial& o) const {
        const std::size_t n = std::max(coeffs_.size(), o.coeffs_.size());
        std::vector<double> out(n, 0.0);
        for (std::size_t i = 0; i < coeffs_.size(); ++i)
            out[n - coeffs_.size() + i] += coeffs_[i];
        for (std::size_t i = 0; i < o.coeffs_.size(); ++i)
            out[n - o.coeffs_.size() + i] += o.coeffs_[i];
        return Polynomial(std::move(out));
    }

private:
    std::vector<double> coeffs_;
};

}  // namespace hjm
