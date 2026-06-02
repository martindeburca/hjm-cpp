#include <cstdlib>
#include <iostream>
#include <string>

#include "hjm/Calibration.hpp"
#include "hjm/Csv.hpp"
#include "hjm/Figures.hpp"
#include "hjm/LatexWriter.hpp"
#include "hjm/McEngine.hpp"
#include "hjm/Pricing.hpp"
#include "hjm/Rng.hpp"

#ifndef HJM_SOURCE_DIR
#define HJM_SOURCE_DIR "."
#endif

namespace {

struct Args {
    std::string data = std::string(HJM_SOURCE_DIR) + "/data/raw_data.csv";
    std::string out = std::string(HJM_SOURCE_DIR) + "/output";
    std::string templates = std::string(HJM_SOURCE_DIR) + "/templates";
    std::uint64_t seed = 12345;
    int capletSims = 1000;
    int zcbSims = 2500;
    int convSims = 5000;
    bool render = true;
    bool selftest = false;
};

Args parse(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (k == "--data") a.data = next();
        else if (k == "--out") a.out = next();
        else if (k == "--templates") a.templates = next();
        else if (k == "--seed") a.seed = std::stoull(next());
        else if (k == "--caplet-sims") a.capletSims = std::stoi(next());
        else if (k == "--zcb-sims") a.zcbSims = std::stoi(next());
        else if (k == "--conv-sims") a.convSims = std::stoi(next());
        else if (k == "--no-render") a.render = false;
        else if (k == "--selftest") a.selftest = true;
        else { std::cerr << "Unknown argument: " << k << "\n"; std::exit(2); }
    }
    return a;
}

void printCoeffs(const char* name, const hjm::Polynomial& p) {
    std::cout << "  " << name << " =";
    std::cout.precision(14);
    for (double c : p.coeffs()) std::cout << ' ' << c;
    std::cout << "\n";
}

}  // namespace

int main(int argc, char** argv) try {
    const Args args = parse(argc, argv);

    std::cout << "Loading " << args.data << "\n";
    const hjm::RawData raw = hjm::loadRawData(args.data);
    std::cout << "  historical: " << raw.historical.rows() << " x "
              << raw.historical.cols() << ", maturities: "
              << raw.maturities.size() << "\n";

    std::cout << "Calibrating (PCA, vol matrix, polynomial fit, drift)...\n";
    const hjm::Calibration cal = hjm::calibrate(raw);

    std::cout << "  3 largest eigenvalues (DD): " << cal.eigenvalues.transpose()
              << "\n";
    printCoeffs("p1", cal.p1);
    printCoeffs("p2", cal.p2);
    printCoeffs("p3", cal.p3);

    if (args.selftest) {
        // Deterministic gates: p1 constant should match 0.00643320166115.
        std::cout << "[selftest] p1 constant = " << cal.p1.coeffs().back()
                  << " (expected ~0.00643320166115)\n";
    }

    const hjm::McEngine engine(cal);
    hjm::Rng rng(args.seed);
    const double dt = 0.01;

    // --- Cap pricing ---
    hjm::CapSpec spec;  // cap, notional 1, maturity 5, strike 0.03, tenor 0.5
    std::cout << "Pricing cap (" << spec.nCaplets() << " caplets, "
              << args.capletSims << " sims each)...\n";
    const hjm::CapResult cap =
        hjm::priceCapFloor(engine, spec, args.capletSims, dt, rng);
    for (std::size_t i = 0; i < cap.capletPrices.size(); ++i)
        std::cout << "  caplet " << (i + 1) << " PV = " << cap.capletPrices[i]
                  << "\n";
    std::cout << "  Cap price = " << cap.capPrice << " (report ~0.13483)\n";

    // --- ZCB ---
    std::cout << "Pricing ZCB (MC counts 200/1000/" << args.zcbSims << ")...\n";
    const hjm::ZcbCurves zcb =
        hjm::priceZcb(engine, dt, 25.0, {200, 1000, args.zcbSims}, rng);

    // --- Convergence ---
    std::cout << "Running caplet convergence test (" << args.convSims
              << " sims)...\n";
    const hjm::Convergence conv = hjm::convergenceTest(
        engine, spec, /*expiry=*/0.5, /*maturity=*/1.0, args.convSims, dt, rng);

    // --- Exotics: European swaption then CMS spread option ---
    std::cout << "Pricing European swaption (5y into 5y, K=3%, payer, "
              << args.capletSims << " sims)...\n";
    hjm::SwaptionSpec swn;  // payer, 5y expiry, 5y tenor, semiannual, K=3%
    const hjm::SwaptionResult swap =
        hjm::valueSwaption(engine, swn, args.capletSims, dt, rng);
    std::cout << "  forward swap rate (today) = " << swap.fwdSwapRate << "\n"
              << "  swaption price = " << swap.price << " +/- " << swap.stderr
              << "\n";

    std::cout << "Pricing CMS spread option (10y-2y, K=0, call, "
              << args.capletSims << " sims)...\n";
    hjm::CmsSpreadSpec cms;  // 5y expiry, 10y vs 2y, K=0, call
    const hjm::CmsSpreadResult spread =
        hjm::valueCmsSpread(engine, cms, args.capletSims, dt, rng);
    std::cout << "  forward 10y-2y spread (today) = " << spread.fwdSpread << "\n"
              << "  CMS spread option price = " << spread.price << " +/- "
              << spread.stderr << "\n";

    std::cout << "Building CMS spread sensitivity grid (strike x long tenor)...\n";
    const std::vector<double> longTenors = {5.0, 10.0, 15.0, 20.0};
    std::vector<double> strikes;
    for (int b = -50; b <= 150; b += 25) strikes.push_back(b / 10000.0);
    const hjm::CmsGrid grid =
        hjm::cmsSpreadGrid(engine, /*expiry=*/5.0, /*shortTenor=*/2.0, longTenors,
                           strikes, /*freq=*/0.5, /*call=*/true,
                           /*notional=*/1.0, args.capletSims, dt, rng);

    std::cout << "Pricing Bermudan swaption (co-terminal, exercise yrs 1-5, "
              << "swap end 6y, K=3%, " << args.capletSims << " sims)...\n";
    hjm::BermudanSpec berm;
    berm.swapEnd = 6.0;
    berm.exerciseDates = {1.0, 2.0, 3.0, 4.0, 5.0};
    berm.strike = 0.03;
    const hjm::BermudanResult bermuda =
        hjm::valueBermudan(engine, berm, args.capletSims, dt, rng);
    std::cout << "  Bermudan price (in-sample)     = " << bermuda.price
              << " +/- " << bermuda.stderr << "\n"
              << "  Bermudan price (out-of-sample) = " << bermuda.priceOOS
              << " +/- " << bermuda.stderrOOS << "\n"
              << "  best European (lower bound)    = " << bermuda.europeanBest
              << "\n";

    // --- LaTeX ---
    std::cout << "Writing LaTeX + gnuplot to " << args.out << "\n";
    const hjm::ReportData report{cal,  cap,    spec, zcb,  conv, swn,  swap,
                                 cms,  spread, grid, berm, bermuda};
    hjm::LatexWriter(args.out, args.templates).write(report);

    if (args.render) {
        std::cout << "Rendering figures (gnuplot) and PDF (pdflatex)...\n";
        const std::string cd = "cd '" + args.out + "' && ";
        for (int n = 1; n <= 8; ++n) {
            const std::string cmd =
                cd + "gnuplot fig" + std::to_string(n) + ".gnu";
            if (std::system(cmd.c_str()) != 0)
                std::cerr << "  gnuplot failed for fig" << n << "\n";
        }
        const std::string tex =
            cd + "pdflatex -interaction=nonstopmode hjm.tex > pdflatex.log 2>&1";
        std::system(tex.c_str());
        std::system(tex.c_str());  // twice for references
        std::cout << "  -> " << args.out << "/hjm.pdf\n";
    } else {
        std::cout << "Skipping render. To build the PDF:\n"
                  << "  cd " << args.out
                  << " && for f in fig*.gnu; do gnuplot $f; done"
                  << " && pdflatex hjm.tex && pdflatex hjm.tex\n";
    }

    return 0;
} catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
}
