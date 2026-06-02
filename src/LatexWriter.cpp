#include "hjm/LatexWriter.hpp"

#include <cstdio>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace hjm {

namespace {

void writeFile(const std::string& path, const std::string& content) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Cannot write file: " + path);
    out << content;
}

std::string readFile(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot read template: " + path);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

void replaceToken(std::string& s, const std::string& token,
                  const std::string& value) {
    const std::size_t pos = s.find(token);
    if (pos == std::string::npos)
        throw std::runtime_error("Template missing token: " + token);
    s.replace(pos, token.size(), value);
}

// Index of the maturity equal to `target` (nearest match).
Eigen::Index maturityIndex(const Eigen::VectorXd& mats, double target) {
    Eigen::Index best = 0;
    double bestErr = std::abs(mats(0) - target);
    for (Eigen::Index i = 1; i < mats.size(); ++i) {
        const double e = std::abs(mats(i) - target);
        if (e < bestErr) { bestErr = e; best = i; }
    }
    return best;
}

// A standard gnuplot preamble producing a PDF figure of the given size.
std::string gnuHeader(const std::string& pdf, double wIn, double hIn) {
    std::ostringstream g;
    g << "set terminal pdfcairo size " << wIn << "in," << hIn
      << "in font 'Helvetica,10'\n"
      << "set output '" << pdf << "'\n"
      << "set datafile separator whitespace\n";
    return g.str();
}

// LaTeX \begin{figure}...\end{figure} wrapper around an included PDF.
std::string figureBlock(const std::string& pdf, const std::string& caption,
                        const std::string& label, double widthFrac = 0.8) {
    std::ostringstream f;
    f << "\\begin{figure}[H]\n\\centering\n"
      << "\\includegraphics[width=" << widthFrac << "\\textwidth]{" << pdf << "}\n"
      << "\\caption{" << caption << "}\n\\label{" << label << "}\n"
      << "\\end{figure}\n";
    return f.str();
}

}  // namespace

void LatexWriter::write(const ReportData& data) const {
    const Calibration& cal = data.cal;
    const Eigen::VectorXd& mats = cal.maturities;
    const Eigen::Index nMat = mats.size();
    const Eigen::Index nObs = cal.historical.rows();
    auto path = [&](const std::string& f) { return outDir_ + "/" + f; };

    std::ostringstream dat;
    dat << std::setprecision(10);

    // ---- Figure 1: Forward Rate Term Structure (rows 1, 500, 1000) ------
    {
        const Eigen::Index r0 = 0, r1 = 499, r2 = 999;  // 1-based 1/500/1000
        std::ostringstream d;
        d << std::setprecision(10);
        d << "# maturity  row1  row500  row1000\n";
        for (Eigen::Index j = 0; j < nMat; ++j)
            d << mats(j) << ' ' << cal.historical(r0, j) << ' '
              << cal.historical(r1, j) << ' ' << cal.historical(r2, j) << '\n';
        writeFile(path("fig1.dat"), d.str());

        std::ostringstream g;
        g << gnuHeader("fig1.pdf", 5.0, 3.3)
          << "set title 'Forward Rate Term Structure'\n"
          << "set xlabel 'Maturity'\nset ylabel 'Rate (%)'\n"
          << "set xrange [0:25]\nset yrange [0:8]\nset key top right\n"
          << "plot 'fig1.dat' u 1:2 w l lw 2 lc rgb 'red' t '1st', "
          << "'' u 1:3 w l lw 2 lc rgb 'forest-green' t '500th', "
          << "'' u 1:4 w l lw 2 lc rgb 'blue' t '1000th'\n";
        writeFile(path("fig1.gnu"), g.str());
    }

    // ---- Figure 2: Historic Forward Rate at 5/10/25yr ------------------
    {
        const Eigen::Index c5 = maturityIndex(mats, 5.0);
        const Eigen::Index c10 = maturityIndex(mats, 10.0);
        const Eigen::Index c25 = maturityIndex(mats, 25.0);
        std::ostringstream d;
        d << std::setprecision(10);
        d << "# date  5yr  10yr  25yr\n";
        for (Eigen::Index i = 0; i < nObs; ++i)
            d << (i + 1) << ' ' << cal.historical(i, c5) << ' '
              << cal.historical(i, c10) << ' ' << cal.historical(i, c25) << '\n';
        writeFile(path("fig2.dat"), d.str());

        std::ostringstream g;
        g << gnuHeader("fig2.pdf", 5.0, 3.3)
          << "set title 'Historic Forward Rate'\n"
          << "set xlabel 'Date'\nset ylabel 'Rate (%)'\n"
          << "set xrange [1:" << nObs << "]\nset yrange [0:7]\nset key top right\n"
          << "plot 'fig2.dat' u 1:2 w l lw 1 lc rgb 'red' t '5 year', "
          << "'' u 1:3 w l lw 1 lc rgb 'forest-green' t '10 year', "
          << "'' u 1:4 w l lw 1 lc rgb 'blue' t '25 year'\n";
        writeFile(path("fig2.gnu"), g.str());
    }

    // ---- Figure 3: Principal components --------------------------------
    {
        std::ostringstream d;
        d << std::setprecision(10);
        d << "# maturity  PC1  PC2  PC3\n";
        for (Eigen::Index j = 0; j < nMat; ++j)
            d << mats(j) << ' ' << cal.pcs(j, 0) << ' ' << cal.pcs(j, 1) << ' '
              << cal.pcs(j, 2) << '\n';
        writeFile(path("fig3.dat"), d.str());

        std::ostringstream g;
        g << gnuHeader("fig3.pdf", 5.0, 3.3)
          << "set title 'PCA'\nset xlabel 'Maturity'\nset ylabel 'Rate (%)'\n"
          << "set key top right\n"
          << "plot 'fig3.dat' u 1:2 w l lw 2 lc rgb 'red' t 'PC1', "
          << "'' u 1:3 w l lw 2 lc rgb 'forest-green' t 'PC2', "
          << "'' u 1:4 w l lw 2 lc rgb 'blue' t 'PC3'\n";
        writeFile(path("fig3.gnu"), g.str());
    }

    // ---- Figure 4: PCA volatilities ------------------------------------
    {
        std::ostringstream d;
        d << std::setprecision(10);
        d << "# maturity  vol1  vol2  vol3\n";
        for (Eigen::Index j = 0; j < nMat; ++j)
            d << mats(j) << ' ' << cal.volMat(j, 0) << ' ' << cal.volMat(j, 1)
              << ' ' << cal.volMat(j, 2) << '\n';
        writeFile(path("fig4.dat"), d.str());

        std::ostringstream g;
        g << gnuHeader("fig4.pdf", 5.0, 3.3)
          << "set title 'PCA Volatilities'\nset xlabel 'Maturity'\n"
          << "set ylabel 'Rate (%)'\nset key top right\n"
          << "plot 'fig4.dat' u 1:2 w l lw 2 lc rgb 'red' t 'PC1', "
          << "'' u 1:3 w l lw 2 lc rgb 'forest-green' t 'PC2', "
          << "'' u 1:4 w l lw 2 lc rgb 'blue' t 'PC3'\n";
        writeFile(path("fig4.gnu"), g.str());
    }

    // ---- Figure 5: polynomial fits (1x3) -------------------------------
    {
        // Data points (volMat) and a fine grid for the polynomial lines.
        std::ostringstream dp;
        dp << std::setprecision(10) << "# maturity  vol1  vol2  vol3\n";
        for (Eigen::Index j = 0; j < nMat; ++j)
            dp << mats(j) << ' ' << cal.volMat(j, 0) << ' ' << cal.volMat(j, 1)
               << ' ' << cal.volMat(j, 2) << '\n';
        writeFile(path("fig5_pts.dat"), dp.str());

        std::ostringstream dl;
        dl << std::setprecision(10) << "# x  p1  p2  p3\n";
        const double xmin = mats(0), xmax = mats(nMat - 1);
        const int N = 300;
        for (int k = 0; k <= N; ++k) {
            const double x = xmin + (xmax - xmin) * k / N;
            dl << x << ' ' << cal.p1.eval(x) << ' ' << cal.p2.eval(x) << ' '
               << cal.p3.eval(x) << '\n';
        }
        writeFile(path("fig5_line.dat"), dl.str());

        std::ostringstream g;
        g << gnuHeader("fig5.pdf", 7.5, 2.7)
          << "set multiplot layout 1,3 title 'Polynomial Fits'\n"
          << "set xlabel 'Maturity'\nset ylabel 'Rate'\nunset key\n";
        const char* col[3] = {"red", "forest-green", "blue"};
        const char* ttl[3] = {"PC1", "PC2", "PC3"};
        for (int k = 0; k < 3; ++k) {
            g << "set title '" << ttl[k] << "'\n"
              << "plot 'fig5_pts.dat' u 1:" << (k + 2)
              << " w p pt 7 ps 0.4 lc rgb '" << col[k] << "' notitle, "
              << "'fig5_line.dat' u 1:" << (k + 2) << " w l lw 2 lc rgb '"
              << col[k] << "' notitle\n";
        }
        g << "unset multiplot\n";
        writeFile(path("fig5.gnu"), g.str());
    }

    // ---- Figure 6: ZCB comparison (3 panels for the MC counts) ---------
    {
        std::ostringstream dn;
        dn << std::setprecision(10) << "# tau  Z\n";
        for (std::size_t i = 0; i < data.zcb.numTau.size(); ++i)
            dn << data.zcb.numTau[i] << ' ' << data.zcb.numPrice[i] << '\n';
        writeFile(path("fig6_num.dat"), dn.str());

        std::ostringstream dm;
        dm << std::setprecision(10) << "# time";
        for (int c : data.zcb.mcCounts) dm << "  n" << c;
        dm << '\n';
        for (std::size_t i = 0; i < data.zcb.mcTime.size(); ++i) {
            dm << data.zcb.mcTime[i];
            for (std::size_t c = 0; c < data.zcb.mcCounts.size(); ++c)
                dm << ' ' << data.zcb.mcPrice[c][i];
            dm << '\n';
        }
        writeFile(path("fig6_mc.dat"), dm.str());

        std::ostringstream g;
        g << gnuHeader("fig6.pdf", 7.5, 5.0)
          << "set multiplot layout 2,2 title "
             "'ZCB: numerical integration vs MC simulation'\n"
          << "set xlabel 'Time to Maturity'\nset ylabel 'ZCB'\n"
          << "set xrange [0:25]\nset key bottom left\n";
        for (std::size_t c = 0; c < data.zcb.mcCounts.size(); ++c) {
            g << "set title 'n = " << data.zcb.mcCounts[c] << "'\n"
              << "plot 'fig6_num.dat' u 1:2 w p pt 6 ps 0.4 lc rgb 'red' "
                 "t 'Num Int', "
              << "'fig6_mc.dat' u 1:" << (c + 2)
              << " w l lw 1.5 lc rgb 'blue' t 'MC Sim'\n";
        }
        g << "unset multiplot\n";
        writeFile(path("fig6.gnu"), g.str());
    }

    // ---- Figure 7: caplet price convergence ----------------------------
    {
        std::ostringstream d;
        d << std::setprecision(10) << "# iterations  relErrorPct\n";
        const std::size_t n = data.convergence.relErrorPct.size();
        for (std::size_t i = 0; i < n; ++i)
            d << data.convergence.iterations[i] << ' '
              << data.convergence.relErrorPct[i] << '\n';
        writeFile(path("fig7.dat"), d.str());

        std::ostringstream g;
        g << gnuHeader("fig7.pdf", 5.0, 3.3)
          << "set title 'Convergence Diagram'\nset xlabel 'MC iterations'\n"
          << "set ylabel 'Relative Error (%)'\nunset key\n"
          << "plot 'fig7.dat' u 1:2 w l lw 1.5 lc rgb 'blue'\n";
        writeFile(path("fig7.gnu"), g.str());
    }

    // ---- Figure 8: CMS spread strike x tenor sensitivity ---------------
    {
        const CmsGrid& gr = data.cmsGrid;
        std::ostringstream d;
        d << std::setprecision(10) << "# strike_bp";
        for (double t : gr.longTenors) d << "  t" << t;
        d << '\n';
        for (std::size_t ki = 0; ki < gr.strikes.size(); ++ki) {
            d << gr.strikes[ki] * 10000.0;  // basis points
            for (std::size_t ti = 0; ti < gr.longTenors.size(); ++ti)
                d << ' ' << gr.price[ti][ki];
            d << '\n';
        }
        writeFile(path("fig8.dat"), d.str());

        const char* col[4] = {"red", "forest-green", "blue", "dark-orange"};
        std::ostringstream g;
        g << gnuHeader("fig8.pdf", 5.5, 3.5)
          << "set title 'CMS spread option: strike sensitivity (short leg = "
          << gr.shortTenor << "y)'\n"
          << "set xlabel 'Strike (basis points)'\nset ylabel 'Price (per unit "
             "notional)'\nset key top right\nset grid\n"
          << "plot ";
        for (std::size_t ti = 0; ti < gr.longTenors.size(); ++ti) {
            if (ti) g << ", ";
            g << "'fig8.dat' u 1:" << (ti + 2) << " w lp lw 2 pt 7 ps 0.4 lc rgb '"
              << col[ti % 4] << "' t '" << gr.longTenors[ti] << "y-"
              << gr.shortTenor << "y'";
        }
        g << '\n';
        writeFile(path("fig8.gnu"), g.str());
    }

    // ---- Table 1: PriceCapFloor sample output --------------------------
    std::ostringstream tbl;
    {
        const CapSpec& s = data.capSpec;
        tbl << "\\begin{verbatim}\n";
        tbl << "************************************************************\n";
        tbl << "               PriceCapFloor Version 1.0\n";
        tbl << "************************************************************\n";
        tbl << "This program calculates prices for caps and floors using HJM\n";
        tbl << "Specification of option to be priced:\n\n";
        tbl << "Option to be priced : " << (s.cap ? "Cap" : "Floor") << "\n";
        tbl << "Notional            : " << s.notional << "\n";
        tbl << "Maturity of Option  : " << s.capMaturity << " years\n";
        tbl << "Strike              : " << s.strike << "\n";
        tbl << "Tenor               : " << s.tenor << " years\n\n";
        tbl << "Therefore " << s.nCaplets()
            << " caplets / floorlets are required\n\n";
        const char* word = s.cap ? "Caplet" : "Floorlet";
        for (std::size_t i = 0; i < data.cap.capletPrices.size(); ++i) {
            char line[128];
            std::snprintf(line, sizeof(line),
                          "Pricing %s %zu of %zu   %s PV price: %12.8f\n",
                          (s.cap ? "caplet" : "floorlet"), i + 1,
                          data.cap.capletPrices.size(), word,
                          data.cap.capletPrices[i]);
            tbl << line;
        }
        char total[128];
        std::snprintf(total, sizeof(total), "\nThe price of the %s is: %.5g\n",
                      (s.cap ? "Cap" : "Floor"), data.cap.capPrice);
        tbl << total;
        tbl << "\\end{verbatim}\n";
    }

    // ---- Exotic results table ------------------------------------------
    std::ostringstream exotic;
    {
        const SwaptionSpec& sw = data.swnSpec;
        const CmsSpreadSpec& cm = data.cmsSpec;
        char buf[512];
        exotic << "\\begin{tabular}{lll}\n\\hline\n"
               << "Instrument & Specification & Price (per unit notional)"
                  " \\\\\n\\hline\n";
        std::snprintf(buf, sizeof(buf),
                      "European swaption & %gy into %gy %s, $K=%g\\%%$ & "
                      "$%.5f \\pm %.5f$ \\\\\n",
                      sw.expiry, sw.tenor, (sw.payer ? "payer" : "receiver"),
                      sw.strike * 100.0, data.swn.price, data.swn.stderr);
        exotic << buf;
        std::snprintf(buf, sizeof(buf),
                      "CMS spread option & %gy: %gy$-$%gy %s, $K=%g$ & "
                      "$%.5f \\pm %.5f$ \\\\\n",
                      cm.expiry, cm.longTenor, cm.shortTenor,
                      (cm.call ? "call" : "put"), cm.strike, data.cms.price,
                      data.cms.stderr);
        exotic << buf;
        const BermudanSpec& bm = data.bermSpec;
        std::snprintf(buf, sizeof(buf),
                      "Bermudan swaption (in-sample) & %s into %gy, ex.\\ %zu "
                      "dates, $K=%g\\%%$ & $%.5f \\pm %.5f$ \\\\\n",
                      (bm.payer ? "payer" : "receiver"), bm.swapEnd,
                      bm.exerciseDates.size(), bm.strike * 100.0, data.berm.price,
                      data.berm.stderr);
        exotic << buf;
        std::snprintf(buf, sizeof(buf),
                      "Bermudan swaption (out-of-sample) & fitted policy, fresh "
                      "paths & $%.5f \\pm %.5f$ \\\\\n",
                      data.berm.priceOOS, data.berm.stderrOOS);
        exotic << buf << "\\hline\n\\end{tabular}\n";
    }

    char bermEuro[64], bermOOS[64];
    std::snprintf(bermEuro, sizeof(bermEuro), "%.5f", data.berm.europeanBest);
    std::snprintf(bermOOS, sizeof(bermOOS), "%.5f", data.berm.priceOOS);

    char fwdSwap[64], fwdSpr[64];
    std::snprintf(fwdSwap, sizeof(fwdSwap), "%.4f", data.swn.fwdSwapRate);
    std::snprintf(fwdSpr, sizeof(fwdSpr), "%.1f",
                  data.cms.fwdSpread * 10000.0);  // in basis points

    // ---- Assemble the document -----------------------------------------
    // Copy the preamble verbatim.
    writeFile(path("preamble.tex"), readFile(templateDir_ + "/preamble.tex.in"));

    std::string section = readFile(templateDir_ + "/hjm_section.tex.in");
    replaceToken(section, "%%FIG1%%",
                 figureBlock("fig1.pdf",
                             "Forward Rate Term Structure for Raw Data",
                             "fig:fwd"));
    replaceToken(section, "%%FIG2%%",
                 figureBlock("fig2.pdf",
                             "Forward rate time series for raw data shown at 5, "
                             "10 and 25 years",
                             "fig:hist"));
    replaceToken(section, "%%FIG3%%",
                 figureBlock("fig3.pdf", "Principal component analysis",
                             "fig:pca"));
    replaceToken(section, "%%FIG4%%",
                 figureBlock("fig4.pdf",
                             "Volatilities for the 3 largest principal components",
                             "fig:vol"));
    replaceToken(section, "%%FIG5%%",
                 figureBlock("fig5.pdf",
                             "Polynomial fits for principal components. The "
                             "polynomials are shown as continuous lines.",
                             "fig:poly", 0.95));
    replaceToken(section, "%%FIG6%%",
                 figureBlock("fig6.pdf",
                             "Comparison of ZCB price using integration of the "
                             "forward rate curve and MC simulation techniques for "
                             "different numbers of MC iterations. As $n$ increases "
                             "the agreement between the two techniques improves.",
                             "fig:zcb", 0.95));
    replaceToken(section, "%%FIG7%%",
                 figureBlock("fig7.pdf", "Convergence diagram for a caplet price.",
                             "fig:conv"));
    replaceToken(section, "%%TABLE_CAP%%", tbl.str());
    replaceToken(section, "%%TABLE_EXOTIC%%", exotic.str());
    replaceToken(section, "%%FWD_SWAP_RATE%%", fwdSwap);
    replaceToken(section, "%%FWD_SPREAD_BP%%", fwdSpr);
    replaceToken(section, "%%BERM_EURO%%", bermEuro);
    replaceToken(section, "%%BERM_OOS%%", bermOOS);
    replaceToken(section, "%%FIG8%%",
                 figureBlock("fig8.pdf",
                             "CMS spread option price vs strike for a range of "
                             "long-leg tenors (short leg fixed at 2 years, 5 year "
                             "expiry). The value at high strikes is carried "
                             "entirely by the de-correlation between the two swap "
                             "rates.",
                             "fig:cmsgrid", 0.85));

    char capStr[64];
    std::snprintf(capStr, sizeof(capStr), "%.5g", data.cap.capPrice);
    // CAP_PRICE token is optional in the template.
    {
        const std::string tok = "%%CAP_PRICE%%";
        std::size_t pos;
        while ((pos = section.find(tok)) != std::string::npos)
            section.replace(pos, tok.size(), capStr);
    }

    std::ostringstream doc;
    doc << "\\input{preamble.tex}\n\\begin{document}\n" << section
        << "\n\\end{document}\n";
    writeFile(path("hjm.tex"), doc.str());
}

}  // namespace hjm
