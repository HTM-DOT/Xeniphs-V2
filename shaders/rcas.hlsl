// Xeniphs V2 - Robust Contrast-Adaptive Sharpening (RCAS) with Anti-Aliasing & Ringing Guard
// Compiled in SM 6.2 with both FP16 (-enable-16bit-types -D USE_FP16=1) and FP32 (-D USE_FP16=0).

#if defined(USE_FP16) && USE_FP16
typedef float16_t  F1;
typedef float16_t2 F2;
typedef float16_t3 F3;
typedef float16_t4 F4;
#else
typedef float  F1;
typedef float2 F2;
typedef float3 F3;
typedef float4 F4;
#endif

cbuffer RcasConstants : register(b0)
{
    int2  gDstOffset;
    int2  gDstSize;
    uint2 gSrcSize;
    float gSharpness;
    float gMaxLobe;
    float gHighContrastGuard;
    float gNoiseSuppression;
    uint  gCompareMode;     // 0 = Off, 1 = Split Bilinear, 2 = Split Nearest, 3 = Full Bypass Bilinear
    float gSplitPos;        // [0.05, 0.95]
    uint2 gRawSrcSize;
    float2 gPad;
};

Texture2D<float4> gInputTex    : register(t0);
Texture2D<float4> gRawInputTex : register(t1);
SamplerState      gLinearClamp : register(s0);

struct VSOut
{
    float4 pos : SV_Position;
};

VSOut VSMain(uint vid : SV_VertexID)
{
    VSOut o;
    float2 uv = float2((vid << 1) & 2, vid & 2);
    o.pos = float4(uv * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f), 0.0f, 1.0f);
    return o;
}

F1 FastLuma(F3 c)
{
    return c.r * F1(0.5) + c.g + c.b * F1(0.5);
}

F3 LoadClamp(int2 p, int2 maxCoord)
{
    int2 cp = clamp(p, int2(0, 0), maxCoord);
    return F3(gInputTex.Load(int3(cp, 0)).rgb);
}

float4 PSMain(VSOut input) : SV_Target
{
    int2 outPos = int2(input.pos.xy);
    int2 localPos = outPos - gDstOffset;

    if (localPos.x < 0 || localPos.y < 0 || localPos.x >= gDstSize.x || localPos.y >= gDstSize.y)
    {
        return float4(0.0f, 0.0f, 0.0f, 1.0f);
    }

    // Live Bypass / A-B Split-Screen comparison
    [branch]
    if (gCompareMode != 0u)
    {
        float2 uv = (float2(localPos) + 0.5f) / max(float2(gDstSize), float2(1.0f, 1.0f));
        int splitX = int(round(saturate(gSplitPos) * float(gDstSize.x)));
        if (gCompareMode == 1u || gCompareMode == 2u)
        {
            if (abs(localPos.x - splitX) <= 1)
            {
                return float4(0.20f, 0.95f, 1.0f, 1.0f);
            }
        }
        bool showRaw = (gCompareMode == 3u) || (localPos.x < splitX);
        if (showRaw)
        {
            if (gCompareMode == 2u)
            {
                int2 rawMax = int2(gRawSrcSize) - 1;
                int2 rawPos = clamp(int2(floor(uv * float2(gRawSrcSize))), int2(0, 0), rawMax);
                return float4(gRawInputTex.Load(int3(rawPos, 0)).rgb, 1.0f);
            }
            return float4(gRawInputTex.SampleLevel(gLinearClamp, uv, 0).rgb, 1.0f);
        }
    }

    int2 maxCoord = int2(gSrcSize) - 1;
    F3 e = LoadClamp(localPos, maxCoord);

    if (gSharpness <= 0.001f)
    {
        return float4(saturate(float3(e)), 1.0f);
    }

    F3 b = LoadClamp(localPos + int2( 0, -1), maxCoord);
    F3 d = LoadClamp(localPos + int2(-1,  0), maxCoord);
    F3 f = LoadClamp(localPos + int2( 1,  0), maxCoord);
    F3 h = LoadClamp(localPos + int2( 0,  1), maxCoord);

    // 4 diagonal taps for 3x3 high-contrast edge & corner anti-ringing guard
    F3 a = LoadClamp(localPos + int2(-1, -1), maxCoord);
    F3 c = LoadClamp(localPos + int2( 1, -1), maxCoord);
    F3 g = LoadClamp(localPos + int2(-1,  1), maxCoord);
    F3 i = LoadClamp(localPos + int2( 1,  1), maxCoord);

    F1 bL = FastLuma(b);
    F1 dL = FastLuma(d);
    F1 eL = FastLuma(e);
    F1 fL = FastLuma(f);
    F1 hL = FastLuma(h);
    F1 aL = FastLuma(a);
    F1 cL = FastLuma(c);
    F1 gL = FastLuma(g);
    F1 iL = FastLuma(i);

    F1 minL = min(min(min(bL, dL), min(fL, hL)), eL);
    F1 maxL = max(max(max(bL, dL), max(fL, hL)), eL);
    F1 min3L = min(minL, min(min(aL, cL), min(gL, iL)));
    F1 max3L = max(maxL, max(max(aL, cL), max(gL, iL)));

    // Local 5-tap min/max bounds for zero-haloing anti-ringing
    F3 min4 = min(min(b, d), min(f, h));
    F3 max4 = max(max(b, d), max(f, h));
    F3 min5 = min(min4, e);
    F3 max5 = max(max4, e);

    // Safe FidelityFX RCAS lobe limits keeping output strictly within [0, 1]
    F3 four = F3(4.0, 4.0, 4.0);
    F3 one3 = F3(1.0, 1.0, 1.0);
    F3 eps3 = F3(1e-3, 1e-3, 1e-3);
    F3 hitMin = min5 / max(four * max4, eps3);
    F3 hitMax = (one3 - max5) / max(four * (one3 - min4), eps3);
    F3 lobeRGB = min(hitMin, hitMax);
    F1 lobeLimit = max(F1(0.0), min(lobeRGB.r, min(lobeRGB.g, lobeRGB.b)));

    // Noise suppression + high-contrast edge ringing guard:
    // preserves full micro-contrast on medium-contrast foliage/textures while dampening halos on binary text/edges
    F1 nz = F1(0.25) * (bL + dL + fL + hL) - eL;
    nz = saturate(abs(nz) / max(maxL - minL, F1(1e-3)));
    nz = F1(1.0) - F1(saturate(gNoiseSuppression)) * nz;

    F1 contrast3x3 = (max3L - min3L) * F1(0.5); // normalized luma range in [0, 1]
    F1 highContrastGuard = F1(1.0) - F1(saturate(gHighContrastGuard)) * saturate((contrast3x3 - F1(0.50)) * F1(2.5));

    F1 maxSharp = F1(clamp(gMaxLobe, 0.01f, 0.25f)) * F1(saturate(gSharpness)) * highContrastGuard;
    F1 w = -min(lobeLimit, maxSharp) * nz;

    F3 sharp = (w * (b + d + f + h) + e) / max(F1(1.0) + F1(4.0) * w, F1(0.1));
    F3 clamped = clamp(sharp, min5, max5);

    return float4(saturate(float3(clamped)), 1.0f);
}
