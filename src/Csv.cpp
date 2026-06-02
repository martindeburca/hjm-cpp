#include "hjm/Csv.hpp"

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace hjm {

namespace {

std::vector<double> parseLine(const std::string& line) {
    std::vector<double> row;
    std::stringstream ss(line);
    std::string cell;
    while (std::getline(ss, cell, ',')) {
        if (cell.empty()) continue;
        row.push_back(std::stod(cell));
    }
    return row;
}

}  // namespace

RawData loadRawData(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open CSV: " + path);

    std::string line;
    if (!std::getline(in, line))
        throw std::runtime_error("Empty CSV: " + path);

    // Header: first cell is the corner (0), remaining cells are maturities.
    std::vector<double> header = parseLine(line);
    if (header.size() < 2)
        throw std::runtime_error("CSV header too short: " + path);
    const std::size_t nMat = header.size() - 1;

    std::vector<std::vector<double>> rows;
    while (std::getline(in, line)) {
        if (line.find_first_not_of(" \t\r\n") == std::string::npos) continue;
        std::vector<double> row = parseLine(line);
        if (row.size() != nMat + 1)
            throw std::runtime_error("CSV row width mismatch in " + path);
        rows.push_back(std::move(row));
    }
    if (rows.empty())
        throw std::runtime_error("CSV has no data rows: " + path);

    RawData data;
    data.maturities.resize(static_cast<Eigen::Index>(nMat));
    for (std::size_t j = 0; j < nMat; ++j)
        data.maturities(static_cast<Eigen::Index>(j)) = header[j + 1];

    data.historical.resize(static_cast<Eigen::Index>(rows.size()),
                           static_cast<Eigen::Index>(nMat));
    for (std::size_t i = 0; i < rows.size(); ++i)
        for (std::size_t j = 0; j < nMat; ++j)
            data.historical(static_cast<Eigen::Index>(i),
                            static_cast<Eigen::Index>(j)) = rows[i][j + 1];

    return data;
}

}  // namespace hjm
