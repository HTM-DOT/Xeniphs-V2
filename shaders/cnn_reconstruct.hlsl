// Xeniphs V2 - Game Detail CNN Reconstruction (1080p groupshared Catmull-Rom + 12->3 Phase-Aware Residual)
#include "cnn_common.hlsli"

Texture2D<float4>   gSrcTex    : register(t0);
Texture2D<float4>   gFeat      : register(t1);
RWTexture2D<float4> gOutputTex : register(u0);

groupshared F3 sSrc[20][20];
groupshared F4 sFeat[18][18];

void CatmullRomWeights(float t, out float w0, out float w1, out float w2, out float w3)
{
    float t2 = t * t;
    float t3 = t2 * t;
    w0 = -0.5f * t3 + 1.0f * t2 - 0.5f * t;
    w1 =  1.5f * t3 - 2.5f * t2 + 1.0f;
    w2 = -1.5f * t3 + 2.0f * t2 + 0.5f * t;
    w3 =  0.5f * t3 - 0.5f * t2;
}

F3 LoadSrcDirect(int2 p, int2 maxSrc)
{
    return F3(gSrcTex.Load(int3(clamp(p, int2(0, 0), maxSrc), 0)).rgb);
}

F4 LoadFeatDirect(int2 p, int2 maxSrc)
{
    return F4(gFeat.Load(int3(clamp(p, int2(0, 0), maxSrc), 0)));
}

[numthreads(16, 16, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
    int2 maxSrc = int2(gSrcSize) - 1;
    uint localIdx = gtid.y * 16 + gtid.x;

    int2 baseMin = int2(floor((float2(gid.xy * 16u) + 0.5f) * gSrcOverDst - 0.5f));
    int2 baseMax = int2(floor((float2(gid.xy * 16u + 15u) + 0.5f) * gSrcOverDst - 0.5f));
    int2 srcOrigin = baseMin - 1;
    int2 srcSpan = (baseMax - baseMin) + 4;
    int2 featOrigin = baseMin;
    int2 featSpan = (baseMax - baseMin) + 2;

    bool useSlm = (srcSpan.x <= 20 && srcSpan.y <= 20 && featSpan.x <= 18 && featSpan.y <= 18);
    if (useSlm)
    {
        uint totalSrc = uint(srcSpan.x * srcSpan.y);
        for (uint i = localIdx; i < totalSrc; i += 256u)
        {
            uint ty = i / uint(srcSpan.x);
            uint tx = i % uint(srcSpan.x);
            sSrc[ty][tx] = LoadSrcDirect(srcOrigin + int2(tx, ty), maxSrc);
        }

        uint totalFeat = uint(featSpan.x * featSpan.y);
        for (uint j = localIdx; j < totalFeat; j += 256u)
        {
            uint ty = j / uint(featSpan.x);
            uint tx = j % uint(featSpan.x);
            sFeat[ty][tx] = LoadFeatDirect(featOrigin + int2(tx, ty), maxSrc);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (dtid.x >= gDstSize.x || dtid.y >= gDstSize.y)
        return;

    float2 srcCoord = (float2(dtid.xy) + 0.5f) * gSrcOverDst - 0.5f;
    int2 base = int2(floor(srcCoord));
    float2 f = srcCoord - float2(base);

    float wx0, wx1, wx2, wx3;
    float wy0, wy1, wy2, wy3;
    CatmullRomWeights(f.x, wx0, wx1, wx2, wx3);
    CatmullRomWeights(f.y, wy0, wy1, wy2, wy3);

    float3 c00, c10, c01, c11, catmull;
    float4 f00, f10, f01, f11;

    if (useSlm)
    {
        int2 ls = base - srcOrigin;
        c00 = float3(sSrc[ls.y + 0][ls.x + 0]);
        c10 = float3(sSrc[ls.y + 0][ls.x + 1]);
        c01 = float3(sSrc[ls.y + 1][ls.x + 0]);
        c11 = float3(sSrc[ls.y + 1][ls.x + 1]);

        float3 rM1 = float3(sSrc[ls.y - 1][ls.x - 1]) * wx0 + float3(sSrc[ls.y - 1][ls.x + 0]) * wx1
                   + float3(sSrc[ls.y - 1][ls.x + 1]) * wx2 + float3(sSrc[ls.y - 1][ls.x + 2]) * wx3;
        float3 r0  = float3(sSrc[ls.y + 0][ls.x - 1]) * wx0 + c00 * wx1 + c10 * wx2 + float3(sSrc[ls.y + 0][ls.x + 2]) * wx3;
        float3 r1  = float3(sSrc[ls.y + 1][ls.x - 1]) * wx0 + c01 * wx1 + c11 * wx2 + float3(sSrc[ls.y + 1][ls.x + 2]) * wx3;
        float3 r2  = float3(sSrc[ls.y + 2][ls.x - 1]) * wx0 + float3(sSrc[ls.y + 2][ls.x + 0]) * wx1
                   + float3(sSrc[ls.y + 2][ls.x + 1]) * wx2 + float3(sSrc[ls.y + 2][ls.x + 2]) * wx3;
        catmull = rM1 * wy0 + r0 * wy1 + r1 * wy2 + r2 * wy3;

        int2 lf = base - featOrigin;
        f00 = float4(sFeat[lf.y + 0][lf.x + 0]);
        f10 = float4(sFeat[lf.y + 0][lf.x + 1]);
        f01 = float4(sFeat[lf.y + 1][lf.x + 0]);
        f11 = float4(sFeat[lf.y + 1][lf.x + 1]);
    }
    else
    {
        c00 = float3(LoadSrcDirect(base + int2(0, 0), maxSrc));
        c10 = float3(LoadSrcDirect(base + int2(1, 0), maxSrc));
        c01 = float3(LoadSrcDirect(base + int2(0, 1), maxSrc));
        c11 = float3(LoadSrcDirect(base + int2(1, 1), maxSrc));

        float3 rM1 = float3(LoadSrcDirect(base + int2(-1, -1), maxSrc)) * wx0 + float3(LoadSrcDirect(base + int2(0, -1), maxSrc)) * wx1
                   + float3(LoadSrcDirect(base + int2(1, -1),  maxSrc)) * wx2 + float3(LoadSrcDirect(base + int2(2, -1), maxSrc)) * wx3;
        float3 r0  = float3(LoadSrcDirect(base + int2(-1, 0),  maxSrc)) * wx0 + c00 * wx1 + c10 * wx2 + float3(LoadSrcDirect(base + int2(2, 0), maxSrc)) * wx3;
        float3 r1  = float3(LoadSrcDirect(base + int2(-1, 1),  maxSrc)) * wx0 + c01 * wx1 + c11 * wx2 + float3(LoadSrcDirect(base + int2(2, 1), maxSrc)) * wx3;
        float3 r2  = float3(LoadSrcDirect(base + int2(-1, 2),  maxSrc)) * wx0 + float3(LoadSrcDirect(base + int2(0, 2), maxSrc)) * wx1
                   + float3(LoadSrcDirect(base + int2(1, 2),   maxSrc)) * wx2 + float3(LoadSrcDirect(base + int2(2, 2), maxSrc)) * wx3;
        catmull = rM1 * wy0 + r0 * wy1 + r1 * wy2 + r2 * wy3;

        f00 = float4(LoadFeatDirect(base + int2(0, 0), maxSrc));
        f10 = float4(LoadFeatDirect(base + int2(1, 0), maxSrc));
        f01 = float4(LoadFeatDirect(base + int2(0, 1), maxSrc));
        f11 = float4(LoadFeatDirect(base + int2(1, 1), maxSrc));
    }

    // Sub-pixel phase-aware feature interpolation (12 -> 3 residual in FP32 accumulators)
    float4 featBi = lerp(lerp(f00, f10, f.x), lerp(f01, f11, f.x), f.y);
    float4 featDx = lerp(f10 - f00, f11 - f01, f.y) * (f.x - 0.5f);
    float4 featDy = lerp(f01 - f00, f11 - f10, f.x) * (f.y - 0.5f);

    float3 res = b4[0].xyz
               + featBi.x * w4[0].xyz + featBi.y * w4[1].xyz + featBi.z * w4[2].xyz + featBi.w * w4[3].xyz
               + featDx.x * w4[4].xyz + featDx.y * w4[5].xyz + featDx.z * w4[6].xyz + featDx.w * w4[7].xyz
               + featDy.x * w4[8].xyz + featDy.y * w4[9].xyz + featDy.z * w4[10].xyz + featDy.w * w4[11].xyz;

    float3 min4 = min(min(c00, c10), min(c01, c11));
    float3 max4 = max(max(c00, c10), max(c01, c11));
    float3 diff4 = max4 - min4;
    float margin = (max(diff4.r, max(diff4.g, diff4.b)) < 0.01f) ? 0.002f : 0.06f;
    float3 outRgb = clamp(catmull + res, min4 - margin, max4 + margin);

    gOutputTex[dtid.xy] = float4(saturate(outRgb), 1.0f);
}
