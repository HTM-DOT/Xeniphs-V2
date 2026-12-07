// Xeniphs V2 - SMAA 1x Pass 2: Blending Weight Calculation (SM 6.2 FP16/FP32)

#if defined(USE_FP16) && USE_FP16
typedef float16_t  F1;
typedef float16_t2 F2;
typedef float16_t4 F4;
#else
typedef float  F1;
typedef float2 F2;
typedef float4 F4;
#endif

cbuffer SmaaConstants : register(b0)
{
    uint2  gSrcSize;
    float2 gInvSrcSize;
    float  gThreshold;
    float  gCornerRounding; // e.g. 0.25 (25% rounding, preserves 75% sharp text corners)
    float2 gPad;
};

Texture2D<float2>   gEdgesTex   : register(t0);
Texture2D<float2>   gAreaTex    : register(t1);
RWTexture2D<float4> gWeightsTex : register(u0);

static const int kMaxSearchSteps = 15;

float2 LoadEdge(int2 p, int2 maxC)
{
    if (p.x < 0 || p.y < 0 || p.x > maxC.x || p.y > maxC.y)
        return float2(0.0f, 0.0f);
    return gEdgesTex.Load(int3(p, 0));
}

uint SearchLeft(int2 p, int2 maxC)
{
    uint d = 0;
    [unroll]
    for (int i = 1; i <= kMaxSearchSteps; ++i)
    {
        float2 e = LoadEdge(p + int2(-i, 0), maxC);
        if (e.y < 0.5f) break;
        d = uint(i);
    }
    return d;
}

uint SearchRight(int2 p, int2 maxC)
{
    uint d = 0;
    [unroll]
    for (int i = 1; i <= kMaxSearchSteps; ++i)
    {
        float2 e = LoadEdge(p + int2(i, 0), maxC);
        if (e.y < 0.5f) break;
        d = uint(i);
    }
    return d;
}

uint SearchUp(int2 p, int2 maxC)
{
    uint d = 0;
    [unroll]
    for (int i = 1; i <= kMaxSearchSteps; ++i)
    {
        float2 e = LoadEdge(p + int2(0, -i), maxC);
        if (e.x < 0.5f) break;
        d = uint(i);
    }
    return d;
}

uint SearchDown(int2 p, int2 maxC)
{
    uint d = 0;
    [unroll]
    for (int i = 1; i <= kMaxSearchSteps; ++i)
    {
        float2 e = LoadEdge(p + int2(0, i), maxC);
        if (e.x < 0.5f) break;
        d = uint(i);
    }
    return d;
}

F2 LookupArea(uint p1, uint p2, uint d1, uint d2)
{
    uint x = p1 * 16 + min(d1, 15u);
    uint y = p2 * 16 + min(d2, 15u);
    return F2(gAreaTex.Load(int3(int(x), int(y), 0)));
}

[numthreads(8, 8, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID)
{
    if (dtid.x >= gSrcSize.x || dtid.y >= gSrcSize.y)
        return;

    int2 p = int2(dtid.xy);
    int2 maxC = int2(gSrcSize) - 1;
    float2 e = gEdgesTex.Load(int3(p, 0));

    if (e.x < 0.5f && e.y < 0.5f)
    {
        gWeightsTex[dtid.xy] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    F4 weights = F4(0.0, 0.0, 0.0, 0.0);

    // Horizontal edge (e.y > 0): top-bottom boundary between (p) and (p.y - 1)
    if (e.y >= 0.5f)
    {
        uint dL = SearchLeft(p, maxC);
        uint dR = SearchRight(p, maxC);
        int xL = p.x - int(dL);
        int xR = p.x + int(dR) + 1;

        float e1Top = LoadEdge(int2(xL, p.y - 1), maxC).x;
        float e1Bot = LoadEdge(int2(xL, p.y), maxC).x;
        float e2Top = LoadEdge(int2(xR, p.y - 1), maxC).x;
        float e2Bot = LoadEdge(int2(xR, p.y), maxC).x;

        uint p1 = (e1Top >= 0.5f ? 1u : 0u) | (e1Bot >= 0.5f ? 2u : 0u);
        uint p2 = (e2Top >= 0.5f ? 1u : 0u) | (e2Bot >= 0.5f ? 2u : 0u);
        bool isDiagStep = ((dL + dR) >= 2u) && (p1 < 3u) && (p2 < 3u) && (p1 != p2);
        F2 area = isDiagStep ? LookupArea(p1, p2, dL, dR) : F2(0.0, 0.0);

        // Preserve sharp 90-degree corners (crucial for UI letters & digits)
        if (dL == 0u)
        {
            float cTop = LoadEdge(int2(xL + 1, p.y - 1), maxC).x;
            float cBot = LoadEdge(int2(xL + 1, p.y + 1), maxC).x;
            F1 factor = (e1Top >= 0.5f && cTop >= 0.5f) || (e1Bot >= 0.5f && cBot >= 0.5f)
                ? F1(gCornerRounding) : F1(1.0);
            area *= factor;
        }
        if (dR == 0u)
        {
            float cTop = LoadEdge(int2(xR - 1, p.y - 1), maxC).x;
            float cBot = LoadEdge(int2(xR - 1, p.y + 1), maxC).x;
            F1 factor = (e2Top >= 0.5f && cTop >= 0.5f) || (e2Bot >= 0.5f && cBot >= 0.5f)
                ? F1(gCornerRounding) : F1(1.0);
            area *= factor;
        }
        weights.rg = area;
    }

    // Vertical edge (e.x > 0): left-right boundary between (p) and (p.x - 1)
    if (e.x >= 0.5f)
    {
        uint dU = SearchUp(p, maxC);
        uint dD = SearchDown(p, maxC);
        int yU = p.y - int(dU);
        int yD = p.y + int(dD) + 1;

        float e1Left  = LoadEdge(int2(p.x - 1, yU), maxC).y;
        float e1Right = LoadEdge(int2(p.x,     yU), maxC).y;
        float e2Left  = LoadEdge(int2(p.x - 1, yD), maxC).y;
        float e2Right = LoadEdge(int2(p.x,     yD), maxC).y;

        uint p1 = (e1Left >= 0.5f ? 1u : 0u) | (e1Right >= 0.5f ? 2u : 0u);
        uint p2 = (e2Left >= 0.5f ? 1u : 0u) | (e2Right >= 0.5f ? 2u : 0u);
        bool isDiagStep = ((dU + dD) >= 2u) && (p1 < 3u) && (p2 < 3u) && (p1 != p2);
        F2 area = isDiagStep ? LookupArea(p1, p2, dU, dD) : F2(0.0, 0.0);

        if (dU == 0u)
        {
            float cL = LoadEdge(int2(p.x - 1, yU + 1), maxC).y;
            float cR = LoadEdge(int2(p.x + 1, yU + 1), maxC).y;
            F1 factor = (e1Left >= 0.5f && cL >= 0.5f) || (e1Right >= 0.5f && cR >= 0.5f)
                ? F1(gCornerRounding) : F1(1.0);
            area *= factor;
        }
        if (dD == 0u)
        {
            float cL = LoadEdge(int2(p.x - 1, yD - 1), maxC).y;
            float cR = LoadEdge(int2(p.x + 1, yD - 1), maxC).y;
            F1 factor = (e2Left >= 0.5f && cL >= 0.5f) || (e2Right >= 0.5f && cR >= 0.5f)
                ? F1(gCornerRounding) : F1(1.0);
            area *= factor;
        }
        weights.ba = area;
    }

    gWeightsTex[dtid.xy] = float4(weights);
}
