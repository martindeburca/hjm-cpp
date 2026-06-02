#pragma once

#include <random>
#include <Eigen/Dense>

namespace hjm {

// Thin wrapper over a seeded Mersenne-Twister + standard normal generator,
// the C++ analogue of MATLAB's randn. Exact MATLAB reproduction is not
// possible; seeding makes our own runs reproducible.
class Rng {
public:
    explicit Rng(std::uint64_t seed) : gen_(seed) {}

    double normal() { return dist_(gen_); }

    // nSteps x 3 matrix of standard-normal draws, scaled by sqrt(dt):
    //   dX = randn(nSteps, 3) * sqrt(dt)
    Eigen::MatrixXd normalIncrements(Eigen::Index nSteps, double dt) {
        const double s = std::sqrt(dt);
        Eigen::MatrixXd dX(nSteps, 3);
        for (Eigen::Index i = 0; i < nSteps; ++i)
            for (int k = 0; k < 3; ++k)
                dX(i, k) = dist_(gen_) * s;
        return dX;
    }

private:
    std::mt19937_64 gen_;
    std::normal_distribution<double> dist_{0.0, 1.0};
};

}  // namespace hjm
