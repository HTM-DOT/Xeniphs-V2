// Xeniphs V2 - SMAA Pass 2: Orthogonal + Diagonal Blending Weights & Corner Detection (SM 6.2 FP16/FP32)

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
    float  gCornerRounding;
    uint   gMaxSearchSteps; // 32 Ultra-Safe, 16 Fast
    uint   gFlagsAndDiag;   // low 16 bits: maxDiagSteps (16 / 8), bit 16: uiProtectionMask
};

Texture2D<float2>   gEdgesTex   : register(t0);
Texture2D<float2>   gAreaTex    : register(t1);
RWTexture2D<float4> gWeightsTex : register(u0);

float2 LoadEdge(int2 p, int2 maxC)
{
    if (p.x < 0 || p.y < 0 || p.x > maxC.x || p.y > maxC.y)
        return float2(0.0f, 0.0f);
    return gEdgesTex.Load(int3(p, 0));
}

uint SearchLeft(int2 p, int2 maxC, int maxSteps)
{
    uint d = 0;
    [loop]
    for (int i = 1; i <= maxSteps; ++i)
    {
        if (LoadEdge(p + int2(-i, 0), maxC).y < 0.5f) break;
        d = uint(i);
    }
    return d;
}

uint SearchRight(int2 p, int2 maxC, int maxSteps)
{
    uint d = 0;
    [loop]
    for (int i = 1; i <= maxSteps; ++i)
    {
        if (LoadEdge(p + int2(i, 0), maxC).y < 0.5f) break;
        d = uint(i);
    }
    return d;
}

uint SearchUp(int2 p, int2 maxC, int maxSteps)
{
    uint d = 0;
    [loop]
    for (int i = 1; i <= maxSteps; ++i)
    {
        if (LoadEdge(p + int2(0, -i), maxC).x < 0.5f) break;
        d = uint(i);
    }
    return d;
}

uint SearchDown(int2 p, int2 maxC, int maxSteps)
{
    uint d = 0;
    [loop]
    for (int i = 1; i <= maxSteps; ++i)
    {
        if (LoadEdge(p + int2(0, i), maxC).x < 0.5f) break;
        d = uint(i);
    }
    return d;
}

F2 LookupAreaOrtho(uint p1, uint p2, uint d1, uint d2)
{
    uint x = p1 * 32u + min(d1, 31u);
    uint y = p2 * 32u + min(d2, 31u);
    return F2(gAreaTex.Load(int3(int(x), int(y), 0)));
}

F2 LookupAreaDiag(uint e1, uint e2, uint d1, uint d2)
{
    uint x = e1 * 16u + min(d1, 15u);
    uint y = 128u + e2 * 16u + min(d2, 15u);
    return F2(gAreaTex.Load(int3(int(x), int(y), 0)));
}

void DetectHorizontalCornerPattern(int2 p, int2 maxC, int xL, int xR, uint dL, uint dR, inout F2 weights)
{
    if (dL <= 1u)
    {
        float eTop = LoadEdge(int2(xL, p.y - 1), maxC).x;
        float eBot = LoadEdge(int2(xL, p.y), maxC).x;
        float cTop = LoadEdge(int2(xL, p.y - 2), maxC).x;
        float cBot = LoadEdge(int2(xL, p.y + 1), maxC).x;
        bool cornerTop = (eTop >= 0.5f && cTop >= 0.5f);
        bool cornerBot = (eBot >= 0.5f && cBot >= 0.5f);
        if (cornerTop || cornerBot)
        {
            F1 factor = (dL == 0u) ? F1(gCornerRounding) : F1(0.5f + 0.5f * gCornerRounding);
            weights *= factor;
        }
    }
    if (dR <= 1u)
    {
        float eTop = LoadEdge(int2(xR, p.y - 1), maxC).x;
        float eBot = LoadEdge(int2(xR, p.y), maxC).x;
        float cTop = LoadEdge(int2(xR, p.y - 2), maxC).x;
        float cBot = LoadEdge(int2(xR, p.y + 1), maxC).x;
        bool cornerTop = (eTop >= 0.5f && cTop >= 0.5f);
        bool cornerBot = (eBot >= 0.5f && cBot >= 0.5f);
        if (cornerTop || cornerBot)
        {
            F1 factor = (dR == 0u) ? F1(gCornerRounding) : F1(0.5f + 0.5f * gCornerRounding);
            weights *= factor;
        }
    }
}

void DetectVerticalCornerPattern(int2 p, int2 maxC, int yU, int yD, uint dU, uint dD, inout F2 weights)
{
    if (dU <= 1u)
    {
        float eLeft  = LoadEdge(int2(p.x - 1, yU), maxC).y;
        float eRight = LoadEdge(int2(p.x,     yU), maxC).y;
        float cL = LoadEdge(int2(p.x - 2, yU), maxC).y;
        float cR = LoadEdge(int2(p.x + 1, yU), maxC).y;
        bool cornerL = (eLeft  >= 0.5f && cL >= 0.5f);
        bool cornerR = (eRight >= 0.5f && cR >= 0.5f);
        if (cornerL || cornerR)
        {
            F1 factor = (dU == 0u) ? F1(gCornerRounding) : F1(0.5f + 0.5f * gCornerRounding);
            weights *= factor;
        }
    }
    if (dD <= 1u)
    {
        float eLeft  = LoadEdge(int2(p.x - 1, yD), maxC).y;
        float eRight = LoadEdge(int2(p.x,     yD), maxC).y;
        float cL = LoadEdge(int2(p.x - 2, yD), maxC).y;
        float cR = LoadEdge(int2(p.x + 1, yD), maxC).y;
        bool cornerL = (eLeft  >= 0.5f && cL >= 0.5f);
        bool cornerR = (eRight >= 0.5f && cR >= 0.5f);
        if (cornerL || cornerR)
        {
            F1 factor = (dD == 0u) ? F1(gCornerRounding) : F1(0.5f + 0.5f * gCornerRounding);
            weights *= factor;
        }
    }
}

F2 CalculateDiagWeights(int2 p, float2 e, int2 maxC, int maxDiag)
{
    if (maxDiag <= 0 || e.y < 0.5f)
        return F2(0.0, 0.0);

    // Diag1 (/ slope: (-1,+1) <-> (+1,-1))
    if (e.x >= 0.5f)
    {
        uint d1 = 0u, d2 = 0u;

        [loop]
        for (int i = 1; i <= maxDiag; ++i)
        {
            int2 q = p + int2(-i, i);
            if (LoadEdge(q, maxC).y < 0.5f || LoadEdge(q, maxC).x < 0.5f) break;
            d1 = uint(i);
        }
        [loop]
        for (int j = 1; j <= maxDiag; ++j)
        {
            int2 q = p + int2(j, -j);
            if (LoadEdge(q, maxC).y < 0.5f || LoadEdge(q, maxC).x < 0.5f) break;
            d2 = uint(j);
        }

        if ((d1 + d2) >= 3u)
        {
            int2 end1 = p + int2(-int(d1), int(d1));
            int2 end2 = p + int2(int(d2), -int(d2));
            bool ext1H = LoadEdge(end1 + int2(-1, 0), maxC).y >= 0.5f;
            bool ext1V = LoadEdge(end1 + int2( 0, 1), maxC).x >= 0.5f;
            bool ext2H = LoadEdge(end2 + int2( 1, 0), maxC).y >= 0.5f;
            bool ext2V = LoadEdge(end2 + int2( 0,-1), maxC).x >= 0.5f;
            uint e1 = (ext1H ? 1u : 0u) | (ext1V ? 2u : 0u);
            uint e2 = (ext2V ? 1u : 0u) | (ext2H ? 2u : 0u);
            return LookupAreaDiag(e1, e2, d1, d2);
        }
    }

    // Diag2 (\ slope: (-1,-1) <-> (+1,+1))
    if (LoadEdge(p + int2(1, 0), maxC).x >= 0.5f)
    {
        uint d1 = 0u, d2 = 0u;

        [loop]
        for (int i = 1; i <= maxDiag; ++i)
        {
            int2 q = p + int2(-i, -i);
            if (LoadEdge(q, maxC).y < 0.5f || LoadEdge(q + int2(1, 0), maxC).x < 0.5f) break;
            d1 = uint(i);
        }
        [loop]
        for (int j = 1; j <= maxDiag; ++j)
        {
            int2 q = p + int2(j, j);
            if (LoadEdge(q, maxC).y < 0.5f || LoadEdge(q + int2(1, 0), maxC).x < 0.5f) break;
            d2 = uint(j);
        }

        if ((d1 + d2) >= 3u)
        {
            int2 end1 = p + int2(-int(d1), -int(d1));
            int2 end2 = p + int2(int(d2), int(d2));
            bool ext1H = LoadEdge(end1 + int2(-1, 0), maxC).y >= 0.5f;
            bool ext1V = LoadEdge(end1 + int2( 1,-1), maxC).x >= 0.5f;
            bool ext2H = LoadEdge(end2 + int2( 1, 0), maxC).y >= 0.5f;
            bool ext2V = LoadEdge(end2 + int2( 1, 1), maxC).x >= 0.5f;
            uint e1 = (ext1V ? 1u : 0u) | (ext1H ? 2u : 0u);
            uint e2 = (ext2H ? 1u : 0u) | (ext2V ? 2u : 0u);
            return LookupAreaDiag(e1, e2, d1, d2);
        }
    }

    return F2(0.0, 0.0);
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
    int maxOrtho = int(clamp(gMaxSearchSteps, 1u, 32u));
    int maxDiag  = int(clamp(gFlagsAndDiag & 0xFFFFu, 0u, 16u));

    // Horizontal & diagonal edges (e.y > 0)
    if (e.y >= 0.5f)
    {
        weights.rg = CalculateDiagWeights(p, e, maxC, maxDiag);

        if ((weights.r + weights.g) < F1(1e-4))
        {
            uint dL = SearchLeft(p, maxC, maxOrtho);
            uint dR = SearchRight(p, maxC, maxOrtho);
            int xL = p.x - int(dL);
            int xR = p.x + int(dR) + 1;

            float e1Top = LoadEdge(int2(xL, p.y - 1), maxC).x;
            float e1Bot = LoadEdge(int2(xL, p.y), maxC).x;
            float e2Top = LoadEdge(int2(xR, p.y - 1), maxC).x;
            float e2Bot = LoadEdge(int2(xR, p.y), maxC).x;

            uint p1 = (e1Top >= 0.5f ? 1u : 0u) | (e1Bot >= 0.5f ? 2u : 0u);
            uint p2 = (e2Top >= 0.5f ? 1u : 0u) | (e2Bot >= 0.5f ? 2u : 0u);
            bool isDiagStep = ((dL + dR) >= 2u) && (p1 < 3u) && (p2 < 3u) && (p1 != p2);
            F2 area = isDiagStep ? LookupAreaOrtho(p1, p2, dL, dR) : F2(0.0, 0.0);

            if ((area.x + area.y) > F1(0.0))
            {
                DetectHorizontalCornerPattern(p, maxC, xL, xR, dL, dR, area);
            }
            weights.rg = area;
        }
    }

    // Vertical edge (e.x > 0)
    if (e.x >= 0.5f && (weights.r + weights.g) < F1(1e-4))
    {
        uint dU = SearchUp(p, maxC, maxOrtho);
        uint dD = SearchDown(p, maxC, maxOrtho);
        int yU = p.y - int(dU);
        int yD = p.y + int(dD) + 1;

        float e1Left  = LoadEdge(int2(p.x - 1, yU), maxC).y;
        float e1Right = LoadEdge(int2(p.x,     yU), maxC).y;
        float e2Left  = LoadEdge(int2(p.x - 1, yD), maxC).y;
        float e2Right = LoadEdge(int2(p.x,     yD), maxC).y;

        uint p1 = (e1Left >= 0.5f ? 1u : 0u) | (e1Right >= 0.5f ? 2u : 0u);
        uint p2 = (e2Left >= 0.5f ? 1u : 0u) | (e2Right >= 0.5f ? 2u : 0u);
        bool isDiagStep = ((dU + dD) >= 2u) && (p1 < 3u) && (p2 < 3u) && (p1 != p2);
        F2 area = isDiagStep ? LookupAreaOrtho(p1, p2, dU, dD) : F2(0.0, 0.0);

        if ((area.x + area.y) > F1(0.0))
        {
            DetectVerticalCornerPattern(p, maxC, yU, yD, dU, dD, area);
        }
        weights.ba = area;
    }

    gWeightsTex[dtid.xy] = float4(weights);
}
