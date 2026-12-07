// Xeniphs V2 - Game Detail CNN Reconstruction (1080p groupshared 4x4 Lanczos2 Base + C^0 8->3 Residual)
#include "cnn_common.hlsli"

Texture2D<float4>   gSrcTex    : register(t0);
Texture2D<float4>   gFeat      : register(t1);
RWTexture2D<float4> gOutputTex : register(u0);

groupshared F3 sSrc[20][20];
groupshared F4 sFeat[18][18];

float Lanczos2Weight(float x)
{
    float ax = abs(x);
    if (ax < 1e-5f) return 1.0f;
    if (ax >= 2.0f) return 0.0f;
    float pix = 3.14159265f * ax;
    return (sin(pix) * sin(0.5f * pix)) / (0.5f * pix * pix);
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
    float2 pp = srcCoord - float2(base);

    float4 wx = float4(
        Lanczos2Weight(pp.x + 1.0f),
        Lanczos2Weight(pp.x),
        Lanczos2Weight(1.0f - pp.x),
        Lanczos2Weight(2.0f - pp.x));
    wx /= max(wx.x + wx.y + wx.z + wx.w, 1e-5f);

    float4 wy = float4(
        Lanczos2Weight(pp.y + 1.0f),
        Lanczos2Weight(pp.y),
        Lanczos2Weight(1.0f - pp.y),
        Lanczos2Weight(2.0f - pp.y));
    wy /= max(wy.x + wy.y + wy.z + wy.w, 1e-5f);

    float3 lanczosBase = float3(0.0f, 0.0f, 0.0f);
    float3 f = float3(0.0f, 0.0f, 0.0f);
    float3 g = float3(0.0f, 0.0f, 0.0f);
    float3 j = float3(0.0f, 0.0f, 0.0f);
    float3 k = float3(0.0f, 0.0f, 0.0f);
    float4 f00, f10, f01, f11;

    if (useSlm)
    {
        int2 ls = base - srcOrigin;
        [unroll]
        for (int ry = 0; ry < 4; ++ry)
        {
            float3 rowSum = float3(0.0f, 0.0f, 0.0f);
            float wArr[4] = { wx.x, wx.y, wx.z, wx.w };
            [unroll]
            for (int rx = 0; rx < 4; ++rx)
            {
                float3 tapCol = float3(sSrc[ls.y + ry - 1][ls.x + rx - 1]);
                rowSum += tapCol * wArr[rx];
                if (ry == 1 && rx == 1) f = tapCol;
                if (ry == 1 && rx == 2) g = tapCol;
                if (ry == 2 && rx == 1) j = tapCol;
                if (ry == 2 && rx == 2) k = tapCol;
            }
            float wyArr[4] = { wy.x, wy.y, wy.z, wy.w };
            lanczosBase += rowSum * wyArr[ry];
        }

        int2 lf = base - featOrigin;
        f00 = float4(sFeat[lf.y + 0][lf.x + 0]);
        f10 = float4(sFeat[lf.y + 0][lf.x + 1]);
        f01 = float4(sFeat[lf.y + 1][lf.x + 0]);
        f11 = float4(sFeat[lf.y + 1][lf.x + 1]);
    }
    else
    {
        [unroll]
        for (int ry = 0; ry < 4; ++ry)
        {
            float3 rowSum = float3(0.0f, 0.0f, 0.0f);
            float wArr[4] = { wx.x, wx.y, wx.z, wx.w };
            [unroll]
            for (int rx = 0; rx < 4; ++rx)
            {
                float3 tapCol = float3(LoadSrcDirect(base + int2(rx - 1, ry - 1), maxSrc));
                rowSum += tapCol * wArr[rx];
                if (ry == 1 && rx == 1) f = tapCol;
                if (ry == 1 && rx == 2) g = tapCol;
                if (ry == 2 && rx == 1) j = tapCol;
                if (ry == 2 && rx == 2) k = tapCol;
            }
            float wyArr[4] = { wy.x, wy.y, wy.z, wy.w };
            lanczosBase += rowSum * wyArr[ry];
        }

        f00 = float4(LoadFeatDirect(base + int2(0, 0), maxSrc));
        f10 = float4(LoadFeatDirect(base + int2(1, 0), maxSrc));
        f01 = float4(LoadFeatDirect(base + int2(0, 1), maxSrc));
        f11 = float4(LoadFeatDirect(base + int2(1, 1), maxSrc));
    }

    float3 min4 = min(min(f, g), min(j, k));
    float3 max4 = max(max(f, g), max(j, k));
    float3 baseRgb = clamp(lanczosBase, min4, max4);

    // C^0-continuous 8 -> 3 CNN residual (strictly bounded within [min4, max4])
    float4 featBi = lerp(lerp(f00, f10, pp.x), lerp(f01, f11, pp.x), pp.y);
    float subW = 2.0f * pp.x * (1.0f - pp.x) + 2.0f * pp.y * (1.0f - pp.y);
    float4 featSub = featBi * subW;

    float3 res = b4[0].xyz
               + featBi.x  * w4[0].xyz + featBi.y  * w4[1].xyz + featBi.z  * w4[2].xyz + featBi.w  * w4[3].xyz
               + featSub.x * w4[4].xyz + featSub.y * w4[5].xyz + featSub.z * w4[6].xyz + featSub.w * w4[7].xyz;

    float3 diff4 = max4 - min4;
    float lrange = max(diff4.r, max(diff4.g, diff4.b));
    float textGuard = 1.0f - 0.70f * saturate((lrange - 0.55f) * 4.0f);
    float3 outRgb = clamp(baseRgb + res * textGuard, min4, max4);

    gOutputTex[dtid.xy] = float4(saturate(outRgb), 1.0f);
}
