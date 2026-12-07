#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace xeniphs {

// Generates SMAA 1x combined Orthogonal + Diagonal Area LUT:
// Total 128x192 R8G8_UNORM (49,152 bytes):
//   - Top 128x128 (y in [0..127]): Orthogonal 4x4 pattern blocks x 32x32 distances (d1, d2 in 0..31).
//   - Bottom 64x64 (x in [0..63], y in [128..191]): Diagonal 4x4 pattern blocks x 16x16 distances (d1, d2 in 0..15).
// Channel R (x) = blend weight toward negative/top/left side; Channel G (y) = blend weight toward positive/bottom/right side.
inline void GenerateSmaaAreaLut128x192(std::array<uint8_t, 128 * 192 * 2>& outRG) {
    outRG.fill(0);

    auto integrateSegment = [](double x0, double x1, double y0, double y1, double& outNeg, double& outPos) {
        outNeg = 0.0;
        outPos = 0.0;
        const double dx = x1 - x0;
        if (dx <= 0.0) return;
        if (y0 >= 0.0 && y1 >= 0.0) {
            outPos = 0.5 * (y0 + y1) * dx;
        } else if (y0 <= 0.0 && y1 <= 0.0) {
            outNeg = -0.5 * (y0 + y1) * dx;
        } else {
            const double t = -y0 / (y1 - y0);
            const double xm = x0 + t * dx;
            if (y0 > 0.0) {
                outPos = 0.5 * y0 * (xm - x0);
                outNeg = -0.5 * y1 * (x1 - xm);
            } else {
                outNeg = -0.5 * y0 * (xm - x0);
                outPos = 0.5 * y1 * (x1 - xm);
            }
        }
    };

    auto evalOrthoArea = [&](uint32_t p1, uint32_t p2, uint32_t d1, uint32_t d2, double& negArea, double& posArea) {
        negArea = 0.0;
        posArea = 0.0;
        const double L = static_cast<double>(d1 + d2 + 1);
        const double x0 = static_cast<double>(d1);
        const double x1 = x0 + 1.0;

        const double h1 = (p1 == 1) ? -0.5 : ((p1 == 2) ? 0.5 : 0.0);
        const double h2 = (p2 == 1) ? -0.5 : ((p2 == 2) ? 0.5 : 0.0);

        if (p1 == 0 && p2 == 0) return;
        if (p1 == 3 && p2 == 3) return;

        const double y0 = h1 + (h2 - h1) * (x0 / L);
        const double y1 = h1 + (h2 - h1) * (x1 / L);
        integrateSegment(x0, x1, y0, y1, negArea, posArea);
    };

    auto evalDiagArea = [&](uint32_t e1, uint32_t e2, uint32_t d1, uint32_t d2, double& negArea, double& posArea) {
        negArea = 0.0;
        posArea = 0.0;
        const uint32_t len = d1 + d2 + 1;
        if (len < 3) return;

        if (e1 == 0 && e2 == 0) {
            negArea = 0.22;
            posArea = 0.22;
            return;
        }
        if (e1 == 3 || e2 == 3 || e1 == e2) return;

        const double L = static_cast<double>(len);
        const double x0 = static_cast<double>(d1);
        const double x1 = x0 + 1.0;
        const double h1 = (e1 == 1) ? -0.45 : ((e1 == 2) ? 0.45 : 0.0);
        const double h2 = (e2 == 1) ? -0.45 : ((e2 == 2) ? 0.45 : 0.0);
        const double y0 = h1 + (h2 - h1) * (x0 / L);
        const double y1 = h1 + (h2 - h1) * (x1 / L);
        integrateSegment(x0, x1, y0, y1, negArea, posArea);
    };

    // Orthogonal 128x128 block (y in [0..127])
    for (uint32_t p2 = 0; p2 < 4; ++p2) {
        for (uint32_t p1 = 0; p1 < 4; ++p1) {
            for (uint32_t d2 = 0; d2 < 32; ++d2) {
                for (uint32_t d1 = 0; d1 < 32; ++d1) {
                    double negA = 0.0, posA = 0.0;
                    evalOrthoArea(p1, p2, d1, d2, negA, posA);
                    const uint32_t x = p1 * 32 + d1;
                    const uint32_t y = p2 * 32 + d2;
                    const size_t idx = (static_cast<size_t>(y) * 128 + x) * 2;
                    outRG[idx + 0] = static_cast<uint8_t>(std::clamp(std::lround(negA * 255.0), 0L, 255L));
                    outRG[idx + 1] = static_cast<uint8_t>(std::clamp(std::lround(posA * 255.0), 0L, 255L));
                }
            }
        }
    }

    // Diagonal 64x64 block (x in [0..63], y in [128..191])
    for (uint32_t e2 = 0; e2 < 4; ++e2) {
        for (uint32_t e1 = 0; e1 < 4; ++e1) {
            for (uint32_t d2 = 0; d2 < 16; ++d2) {
                for (uint32_t d1 = 0; d1 < 16; ++d1) {
                    double negA = 0.0, posA = 0.0;
                    evalDiagArea(e1, e2, d1, d2, negA, posA);
                    const uint32_t x = e1 * 16 + d1;
                    const uint32_t y = 128 + e2 * 16 + d2;
                    const size_t idx = (static_cast<size_t>(y) * 128 + x) * 2;
                    outRG[idx + 0] = static_cast<uint8_t>(std::clamp(std::lround(negA * 255.0), 0L, 255L));
                    outRG[idx + 1] = static_cast<uint8_t>(std::clamp(std::lround(posA * 255.0), 0L, 255L));
                }
            }
        }
    }
}

} // namespace xeniphs
