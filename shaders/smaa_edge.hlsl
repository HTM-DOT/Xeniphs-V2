// Xeniphs V2 - SMAA 1x Pass 1: Luma Edge Detection (SM 6.2 FP16/FP32)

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
    float2 gPad;
};

Texture2D<float4>   gInputTex : register(t0);
RWTexture2D<float2> gEdgesTex : register(u0);

F1 Luma(int2 p, int2 maxC)
{
    int2 cp = clamp(p, int2(0, 0), maxC);
    F3 c = F3(gInputTex.Load(int3(cp, 0)).rgb);
    return dot(c, F3(F1(0.2126), F1(0.7152), F1(0.0722)));
}

[numthreads(8, 8, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID)
{
    if (dtid.x >= gSrcSize.x || dtid.y >= gSrcSize.y)
        return;

    int2 p = int2(dtid.xy);
    int2 maxC = int2(gSrcSize) - 1;

    F1 L = Luma(p, maxC);
    F1 Lleft = Luma(p + int2(-1, 0), maxC);
    F1 Ltop  = Luma(p + int2(0, -1), maxC);

    F2 delta = abs(F2(L - Lleft, L - Ltop));
    F1 thresh = F1(gThreshold);
    F2 edges = step(F2(thresh, thresh), delta);

    if (edges.x + edges.y < F1(0.5))
    {
        gEdgesTex[dtid.xy] = float2(0.0f, 0.0f);
        return;
    }

    F1 Lright  = Luma(p + int2(1, 0), maxC);
    F1 Lbottom = Luma(p + int2(0, 1), maxC);
    F1 Lleft2  = Luma(p + int2(-2, 0), maxC);
    F1 Ltop2   = Luma(p + int2(0, -2), maxC);

    F2 dNext = abs(F2(L - Lright, L - Lbottom));
    F2 dPrev = abs(F2(Lleft - Lleft2, Ltop - Ltop2));
    F2 maxD = max(delta, max(dNext, dPrev));

    // Local contrast adaptation factor = 2.0
    edges *= step(maxD * F1(0.5), delta);

    // Suppress already-antialiased monotone ramps (2x2 SSAA / DirectWrite) and moderate-contrast
    // 1px periodic texture spikes (fence mesh, mullions, foliage), while keeping binary 1x edges
    F2 sCur  = F2(L - Lleft, L - Ltop);
    F2 sNext = F2(Lright - L, Lbottom - L);
    F2 sPrev = F2(Lleft - Lleft2, Ltop - Ltop2);
    bool aaX = ((sCur.x * sNext.x > F1(0.0)) && (abs(sNext.x) > delta.x * F1(0.22))) ||
               ((sCur.x * sPrev.x > F1(0.0)) && (abs(sPrev.x) > delta.x * F1(0.22)));
    bool aaY = ((sCur.y * sNext.y > F1(0.0)) && (abs(sNext.y) > delta.y * F1(0.22))) ||
               ((sCur.y * sPrev.y > F1(0.0)) && (abs(sPrev.y) > delta.y * F1(0.22)));
    bool spikeX = (delta.x < F1(0.55)) &&
                  (((sCur.x * sNext.x < F1(0.0)) && (abs(sNext.x) > delta.x * F1(0.65))) ||
                   ((sCur.x * sPrev.x < F1(0.0)) && (abs(sPrev.x) > delta.x * F1(0.65))));
    bool spikeY = (delta.y < F1(0.55)) &&
                  (((sCur.y * sNext.y < F1(0.0)) && (abs(sNext.y) > delta.y * F1(0.65))) ||
                   ((sCur.y * sPrev.y < F1(0.0)) && (abs(sPrev.y) > delta.y * F1(0.65))));
    if (aaX || spikeX) edges.x = F1(0.0);
    if (aaY || spikeY) edges.y = F1(0.0);

    gEdgesTex[dtid.xy] = float2(edges);
}
