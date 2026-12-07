#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace xeniphs {

// Generates Jimenez SMAA 1x orthogonal Area LUT:
// 4x4 pattern blocks of 16x16 pixels = 64x64 R8G8_UNORM (8,192 bytes).
// Pattern index p in {0..3}: bit 0 = upper/left crossing edge, bit 1 = lower/right crossing edge.
// Channel R (x) = blend weight toward negative/top/left side; Channel G (y) = blend weight toward positive/bottom/right side.
inline void GenerateSmaaAreaLut64x64(std::array<uint8_t, 64 * 64 * 2>& outRG) {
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

    auto evalArea = [&](uint32_t p1, uint32_t p2, uint32_t d1, uint32_t d2, double& negArea, double& posArea) {
        negArea = 0.0;
        posArea = 0.0;
        const double L = static_cast<double>(d1 + d2 + 1);
        const double x0 = static_cast<double>(d1);
        const double x1 = x0 + 1.0;

        // Pattern meanings:
        // 0: closed/no crossing (0,0)
        // 1: upper/left crossing (-0.5)
        // 2: lower/right crossing (+0.5)
        // 3: T-junction / both crossing (0)
        double h1 = (p1 == 1) ? -0.5 : ((p1 == 2) ? 0.5 : 0.0);
        double h2 = (p2 == 1) ? -0.5 : ((p2 == 2) ? 0.5 : 0.0);

        if (p1 == 0 && p2 == 0) return;
        if (p1 == 3 && p2 == 3) return;

        // If opposite crossing (Z-step) or same-side U-step: linear interpolation across [0, L]
        const double y0 = h1 + (h2 - h1) * (x0 / L);
        const double y1 = h1 + (h2 - h1) * (x1 / L);
        integrateSegment(x0, x1, y0, y1, negArea, posArea);
    };

    for (uint32_t p2 = 0; p2 < 4; ++p2) {
        for (uint32_t p1 = 0; p1 < 4; ++p1) {
            for (uint32_t d2 = 0; d2 < 16; ++d2) {
                for (uint32_t d1 = 0; d1 < 16; ++d1) {
                    double negA = 0.0, posA = 0.0;
                    evalArea(p1, p2, d1, d2, negA, posA);
                    const uint32_t x = p1 * 16 + d1;
                    const uint32_t y = p2 * 16 + d2;
                    const size_t idx = (static_cast<size_t>(y) * 64 + x) * 2;
                    outRG[idx + 0] = static_cast<uint8_t>(std::clamp(std::lround(negA * 255.0), 0L, 255L));
                    outRG[idx + 1] = static_cast<uint8_t>(std::clamp(std::lround(posA * 255.0), 0L, 255L));
                }
            }
        }
    }
}

} // namespace xeniphs
