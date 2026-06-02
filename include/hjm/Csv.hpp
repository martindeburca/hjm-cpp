#pragma once

#include <string>
#include <Eigen/Dense>

namespace hjm {

// Parsed raw_data.csv. Mirrors the MATLAB load in HJM.m:
//   Maturities     = RawData(1, 2:end)'      (51 maturities, in years)
//   HistoricalData = RawData(2:end, 2:end)   (1264 x 51 forward curves, in percent)
struct RawData {
    Eigen::VectorXd maturities;      // length nMat
    Eigen::MatrixXd historical;      // nObs x nMat, percent units
};

// Reads a numeric CSV with a header row of maturities and a leading index column.
// Throws std::runtime_error on failure.
RawData loadRawData(const std::string& path);

}  // namespace hjm
