#pragma once

#include <string>
#include "hjm/Figures.hpp"

namespace hjm {

// Emits the LaTeX reproduction of the HJM report section:
//   <out>/hjm.tex          assembled document (preamble + section)
//   <out>/preamble.tex     copied from template
//   <out>/figN.dat         gnuplot data for each figure
//   <out>/figN.gnu         gnuplot script producing figN.pdf
// The static theory/prose comes from <templateDir>/hjm_section.tex.in with
// %%TOKEN%% placeholders replaced by computed figures and the results table.
class LatexWriter {
public:
    LatexWriter(std::string outDir, std::string templateDir)
        : outDir_(std::move(outDir)), templateDir_(std::move(templateDir)) {}

    void write(const ReportData& data) const;

private:
    std::string outDir_;
    std::string templateDir_;
};

}  // namespace hjm
