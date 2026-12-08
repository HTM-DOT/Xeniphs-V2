// Xeniphs V2 - SMAA Pass 1: Color Edge Detection + Local Contrast Adaptation (SM 6.2 FP16/FP32)

#if defined(USE_FP16) && USE_FP16
typedef float16_t  F1;
typedef float16_t2 F2;
typedef float16_t3 F3;
#else
typedef float  F1;
typedef float2 F2;
typedef float3 F3;
#endif

cbuffer SmaaConstants : register(b0)
{
    uint2  gSrcSize;
    float2 gInvSrcSize;
    float  gThreshold;
    float  gCornerRounding;
    uint   gMaxSearchSteps;
    uint   gFlagsAndDiag;
    float  gAaGuard;
    float  gUiProtect;
};

Texture2D<float4>   gInputTex : register(t0);
RWTexture2D<float2> gEdgesTex : register(u0);

F3 LoadRgb(int2 p, int2 maxC)
{
    int2 cp = clamp(p, int2(0, 0), maxC);
    return F3(gInputTex.Load(int3(cp, 0)).rgb);
}

F1 ColorDelta(F3 a, F3 b)
{
    F3 d = abs(a - b);
    return max(d.r, max(d.g, d.b));
}

[numthreads(8, 8, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID)
{
    if (dtid.x >= gSrcSize.x || dtid.y >= gSrcSize.y)
        return;

    int2 p = int2(dtid.xy);
    int2 maxC = int2(gSrcSize) - 1;

    F3 C     = LoadRgb(p, maxC);
    F3 Cleft = LoadRgb(p + int2(-1, 0), maxC);
    F3 Ctop  = LoadRgb(p + int2(0, -1), maxC);

    F2 delta = F2(ColorDelta(C, Cleft), ColorDelta(C, Ctop));
    F1 thresh = F1(gThreshold);
    F2 edges = step(F2(thresh, thresh), delta);

    if (edges.x + edges.y < F1(0.5))
    {
        gEdgesTex[dtid.xy] = float2(0.0f, 0.0f);
        return;
    }

    F3 Cright  = LoadRgb(p + int2(1, 0), maxC);
    F3 Cbottom = LoadRgb(p + int2(0, 1), maxC);
    F3 Cleft2  = LoadRgb(p + int2(-2, 0), maxC);
    F3 Ctop2   = LoadRgb(p + int2(0, -2), maxC);

    F1 dRight  = ColorDelta(C, Cright);
    F1 dBottom = ColorDelta(C, Cbottom);
    F1 dLeft2  = ColorDelta(Cleft, Cleft2);
    F1 dTop2   = ColorDelta(Ctop, Ctop2);

    // SMAA_LOCAL_CONTRAST_ADAPTATION_FACTOR = 2.0 across full 6-neighbor cross
    F1 maxDelta = max(max(delta.x, delta.y), max(max(dRight, dBottom), max(dLeft2, dTop2)));
    edges *= step(maxDelta * F1(0.5), delta);

    // Preserve already-antialiased monotone color ramps (2x2 SSAA / DirectWrite) and moderate-contrast
    // 1px periodic texture spikes (fence mesh, mullions, foliage), while keeping aliased game edges
    F3 vCurX  = C - Cleft;
    F3 vNextX = Cright - C;
    F3 vPrevX = Cleft - Cleft2;
    F1 invNX  = rcp(max(dot(vCurX, vCurX), F1(1e-4)));
    F1 pNextX = dot(vCurX, vNextX) * invNX;
    F1 pPrevX = dot(vCurX, vPrevX) * invNX;

    F3 vCurY  = C - Ctop;
    F3 vNextY = Cbottom - C;
    F3 vPrevY = Ctop - Ctop2;
    F1 invNY  = rcp(max(dot(vCurY, vCurY), F1(1e-4)));
    F1 pNextY = dot(vCurY, vNextY) * invNY;
    F1 pPrevY = dot(vCurY, vPrevY) * invNY;

    if (gAaGuard > 0.001f)
    {
        F1 invGuard = F1(rcp(max(gAaGuard, 0.05f)));
        F1 aaLimX = ((delta.x >= F1(0.60)) ? F1(0.22) : F1(0.10)) * invGuard;
        F1 aaLimY = ((delta.y >= F1(0.60)) ? F1(0.22) : F1(0.10)) * invGuard;
        F1 spikeLim = F1(-0.30) * invGuard;
        bool aaX = (pNextX > aaLimX) || (pPrevX > aaLimX);
        bool aaY = (pNextY > aaLimY) || (pPrevY > aaLimY);
        bool spikeX = (delta.x < F1(0.55)) && ((pNextX < spikeLim) || (pPrevX < spikeLim));
        bool spikeY = (delta.y < F1(0.55)) && ((pNextY < spikeLim) || (pPrevY < spikeLim));

        if (aaX || spikeX) edges.x = F1(0.0);
        if (aaY || spikeY) edges.y = F1(0.0);
    }

    gEdgesTex[dtid.xy] = float2(edges);
}
