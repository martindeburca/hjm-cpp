#pragma once

#include "hjm/Calibration.hpp"
#include "hjm/Pricing.hpp"

namespace hjm {

// Everything the LaTeX writer needs: the calibration (curves, PCA, vols,
// polynomials) plus the computed pricing results for the figures and table.
struct ReportData {
    const Calibration& cal;
    const CapResult& cap;
    const CapSpec& capSpec;
    const ZcbCurves& zcb;
    const Convergence& convergence;
    // Exotics.
    const SwaptionSpec& swnSpec;
    const SwaptionResult& swn;
    const CmsSpreadSpec& cmsSpec;
    const CmsSpreadResult& cms;
    const CmsGrid& cmsGrid;
    const BermudanSpec& bermSpec;
    const BermudanResult& berm;
};

}  // namespace hjm
