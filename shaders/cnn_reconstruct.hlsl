// Xeniphs V2 - Game Detail CNN Reconstruction (1080p groupshared 4x4 Lanczos2 Base + C^0 8->3 Residual)
#include "cnn_common.hlsli"

Texture2D<float4>   gSrcTex    : register(t0);
Texture2D<float4>   gFeat      : register(t1);
RWTexture2D<float4> gOutputTex : register(u0);

groupshared F3 sSrc[20][20];
groupshared F4 sFeat[18][18];

float4 Lanczos2Weights4(float t)
{
    if (t < 1e-4f) return float4(0.0f, 1.0f, 0.0f, 0.0f);
    if (t > 0.9999f) return float4(0.0f, 0.0f, 1.0f, 0.0f);
    float s, c;
    sincos(1.57079633f * t, s, c);
    float scc = s * c * c;
    float ssc = s * s * c;
    float x0 = 1.0f + t;
    float x1 = t;
    float x2 = 1.0f - t;
    float x3 = 2.0f - t;
    float4 w = float4(-scc / (x0 * x0), ssc / (x1 * x1), scc / (x2 * x2), -ssc / (x3 * x3));
    return w * rcp(w.x + w.y + w.z + w.w);
}

F3 LoadSrcDirect(int2 p, int2 maxSrc)
{
    return F3(gSrcTex.Load(int3(clamp(p, int2(0, 0), maxSrc), 0)).rgb);
}

F4 LoadFeatDirect(int2 p, int2 maxSrc)
{
    return F4(gFeat.Load(int3(clamp(p, int2(0, 0), maxSrc), 0)));
}

F1 FastLumaCnn(F3 c)
{
    return c.r * F1(0.5) + c.g + c.b * F1(0.5);
}

void AccumulateDirCnn(
    inout F2 dir,
    inout F1 len,
    F1 weight,
    F1 lA, F1 lB, F1 lC, F1 lD, F1 lE)
{
    F1 lenX = max(abs(lD - lC), abs(lC - lB));
    F1 dirX = lD - lB;
    dir.x += dirX * weight;
    lenX = clamp(abs(dirX) / max(lenX, F1(1e-3)), F1(0.0), F1(1.0));
    lenX *= lenX;
    len += lenX * weight;

    F1 lenY = max(abs(lE - lC), abs(lC - lA));
    F1 dirY = lE - lA;
    dir.y += dirY * weight;
    lenY = clamp(abs(dirY) / max(lenY, F1(1e-3)), F1(0.0), F1(1.0));
    lenY *= lenY;
    len += lenY * weight;
}

void EasuTapCnn(
    inout F3 accumColor,
    inout F1 accumWeight,
    F2 off,
    F2 dir,
    F2 scale,
    F1 lob,
    F1 clp,
    F3 c)
{
    F2 v;
    v.x = (off.x * dir.x) + (off.y * dir.y);
    v.y = (off.x * (-dir.y)) + (off.y * dir.x);
    v *= scale;
    F1 d2 = min(dot(v, v), clp);
    F1 wB = F1(0.4) * d2 - F1(1.0);
    F1 wA = lob * d2 - F1(1.0);
    wB *= wB;
    wA *= wA;
    wB = F1(1.5625) * wB - F1(0.5625);
    F1 w = wB * wA;
    accumColor += c * w;
    accumWeight += w;
}

bool HasReversal(float a, float b, float c, float d, float minAmp)
{
    float d0 = b - a;
    float d1 = c - b;
    float d2 = d - c;
    bool r01 = (d0 * d1 < 0.0f) && (min(abs(d0), abs(d1)) > minAmp);
    bool r12 = (d1 * d2 < 0.0f) && (min(abs(d1), abs(d2)) > minAmp);
    bool r02 = (d0 * d2 < 0.0f) && (min(abs(d0), abs(d2)) > minAmp);
    return r01 || r12 || r02;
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

    float4 wx = Lanczos2Weights4(pp.x);
    float4 wy = Lanczos2Weights4(pp.y);

    float3 lanczosBase = float3(0.0f, 0.0f, 0.0f);
    float3 f = float3(0.0f, 0.0f, 0.0f);
    float3 g = float3(0.0f, 0.0f, 0.0f);
    float3 j = float3(0.0f, 0.0f, 0.0f);
    float3 k = float3(0.0f, 0.0f, 0.0f);
    float4 f00, f10, f01, f11;

    if (useSlm)
    {
        int2 ls = base - srcOrigin;
        float3 r0 = float3(sSrc[ls.y - 1][ls.x - 1]) * wx.x + float3(sSrc[ls.y - 1][ls.x + 0]) * wx.y
                  + float3(sSrc[ls.y - 1][ls.x + 1]) * wx.z + float3(sSrc[ls.y - 1][ls.x + 2]) * wx.w;

        float3 t10 = float3(sSrc[ls.y + 0][ls.x - 1]);
        f          = float3(sSrc[ls.y + 0][ls.x + 0]);
        g          = float3(sSrc[ls.y + 0][ls.x + 1]);
        float3 t13 = float3(sSrc[ls.y + 0][ls.x + 2]);
        float3 r1 = t10 * wx.x + f * wx.y + g * wx.z + t13 * wx.w;

        float3 t20 = float3(sSrc[ls.y + 1][ls.x - 1]);
        j          = float3(sSrc[ls.y + 1][ls.x + 0]);
        k          = float3(sSrc[ls.y + 1][ls.x + 1]);
        float3 t23 = float3(sSrc[ls.y + 1][ls.x + 2]);
        float3 r2 = t20 * wx.x + j * wx.y + k * wx.z + t23 * wx.w;

        float3 r3 = float3(sSrc[ls.y + 2][ls.x - 1]) * wx.x + float3(sSrc[ls.y + 2][ls.x + 0]) * wx.y
                  + float3(sSrc[ls.y + 2][ls.x + 1]) * wx.z + float3(sSrc[ls.y + 2][ls.x + 2]) * wx.w;

        lanczosBase = r0 * wy.x + r1 * wy.y + r2 * wy.z + r3 * wy.w;

        int2 lf = base - featOrigin;
        f00 = float4(sFeat[lf.y + 0][lf.x + 0]);
        f10 = float4(sFeat[lf.y + 0][lf.x + 1]);
        f01 = float4(sFeat[lf.y + 1][lf.x + 0]);
        f11 = float4(sFeat[lf.y + 1][lf.x + 1]);
    }
    else
    {
        float3 r0 = float3(LoadSrcDirect(base + int2(-1, -1), maxSrc)) * wx.x + float3(LoadSrcDirect(base + int2(0, -1), maxSrc)) * wx.y
                  + float3(LoadSrcDirect(base + int2( 1, -1), maxSrc)) * wx.z + float3(LoadSrcDirect(base + int2(2, -1), maxSrc)) * wx.w;

        float3 t10 = float3(LoadSrcDirect(base + int2(-1, 0), maxSrc));
        f          = float3(LoadSrcDirect(base + int2( 0, 0), maxSrc));
        g          = float3(LoadSrcDirect(base + int2( 1, 0), maxSrc));
        float3 t13 = float3(LoadSrcDirect(base + int2( 2, 0), maxSrc));
        float3 r1 = t10 * wx.x + f * wx.y + g * wx.z + t13 * wx.w;

        float3 t20 = float3(LoadSrcDirect(base + int2(-1, 1), maxSrc));
        j          = float3(LoadSrcDirect(base + int2( 0, 1), maxSrc));
        k          = float3(LoadSrcDirect(base + int2( 1, 1), maxSrc));
        float3 t23 = float3(LoadSrcDirect(base + int2( 2, 1), maxSrc));
        float3 r2 = t20 * wx.x + j * wx.y + k * wx.z + t23 * wx.w;

        float3 r3 = float3(LoadSrcDirect(base + int2(-1, 2), maxSrc)) * wx.x + float3(LoadSrcDirect(base + int2(0, 2), maxSrc)) * wx.y
                  + float3(LoadSrcDirect(base + int2( 1, 2), maxSrc)) * wx.z + float3(LoadSrcDirect(base + int2(2, 2), maxSrc)) * wx.w;

        lanczosBase = r0 * wy.x + r1 * wy.y + r2 * wy.z + r3 * wy.w;

        f00 = float4(LoadFeatDirect(base + int2(0, 0), maxSrc));
        f10 = float4(LoadFeatDirect(base + int2(1, 0), maxSrc));
        f01 = float4(LoadFeatDirect(base + int2(0, 1), maxSrc));
        f11 = float4(LoadFeatDirect(base + int2(1, 1), maxSrc));
    }

    float3 min4 = min(min(f, g), min(j, k));
    float3 max4 = max(max(f, g), max(j, k));
    float3 baseRgb = lerp(lanczosBase, clamp(lanczosBase, min4, max4), saturate(gAntiRinging));

    // C^0-continuous 8 -> 3 CNN residual (strictly bounded within [min4, max4])
    float4 featBi = lerp(lerp(f00, f10, pp.x), lerp(f01, f11, pp.x), pp.y);
    float subW = 2.0f * pp.x * (1.0f - pp.x) + 2.0f * pp.y * (1.0f - pp.y);
    float4 featSub = featBi * subW;

    float3 res = b4[0].xyz
               + featBi.x  * w4[0].xyz + featBi.y  * w4[1].xyz + featBi.z  * w4[2].xyz + featBi.w  * w4[3].xyz
               + featSub.x * w4[4].xyz + featSub.y * w4[5].xyz + featSub.z * w4[6].xyz + featSub.w * w4[7].xyz;

    float3 diff4 = max4 - min4;
    float lrange = max(diff4.r, max(diff4.g, diff4.b));

    // Refined SLM-cached 12-tap EASU hybrid:
    //   Condition A: high-contrast 1D/solid step edges (lrange >= 0.65, smoothPairs >= 8)
    //   Condition B: smooth slanted Phong 3D silhouettes (0.18 < lrange < 0.65, smoothPairs >= 7)
    float easuBlend = 0.0f;
    [branch]
    if (lrange > 0.18f && gEasuBlendScale > 0.001f)
    {
        F3 eb, ec, ee, eh, ei, el, en, eo;
        if (useSlm)
        {
            int2 ls = base - srcOrigin;
            eb = sSrc[ls.y - 1][ls.x + 0];
            ec = sSrc[ls.y - 1][ls.x + 1];
            ee = sSrc[ls.y + 0][ls.x - 1];
            eh = sSrc[ls.y + 0][ls.x + 2];
            ei = sSrc[ls.y + 1][ls.x - 1];
            el = sSrc[ls.y + 1][ls.x + 2];
            en = sSrc[ls.y + 2][ls.x + 0];
            eo = sSrc[ls.y + 2][ls.x + 1];
        }
        else
        {
            eb = LoadSrcDirect(base + int2( 0, -1), maxSrc);
            ec = LoadSrcDirect(base + int2( 1, -1), maxSrc);
            ee = LoadSrcDirect(base + int2(-1,  0), maxSrc);
            eh = LoadSrcDirect(base + int2( 2,  0), maxSrc);
            ei = LoadSrcDirect(base + int2(-1,  1), maxSrc);
            el = LoadSrcDirect(base + int2( 2,  1), maxSrc);
            en = LoadSrcDirect(base + int2( 0,  2), maxSrc);
            eo = LoadSrcDirect(base + int2( 1,  2), maxSrc);
        }

        F3 ef = F3(f);
        F3 eg = F3(g);
        F3 ej = F3(j);
        F3 ek = F3(k);

        F1 bL = FastLumaCnn(eb); F1 cL = FastLumaCnn(ec);
        F1 eL = FastLumaCnn(ee); F1 fL = FastLumaCnn(ef);
        F1 gL = FastLumaCnn(eg); F1 hL = FastLumaCnn(eh);
        F1 iL = FastLumaCnn(ei); F1 jL = FastLumaCnn(ej);
        F1 kL = FastLumaCnn(ek); F1 lL = FastLumaCnn(el);
        F1 nL = FastLumaCnn(en); F1 oL = FastLumaCnn(eo);

        F1 min12 = min(min(min(bL, cL), min(eL, fL)), min(min(min(gL, hL), min(iL, jL)), min(min(kL, lL), min(nL, oL))));
        F1 max12 = max(max(max(bL, cL), max(eL, fL)), max(max(max(gL, hL), max(iL, jL)), max(max(kL, lL), max(nL, oL))));
        float range12 = float(max12 - min12) * 0.5f;

        float lumaMin2 = min(min(float(fL), float(gL)), min(float(jL), float(kL)));
        float lumaMax2 = max(max(float(fL), float(gL)), max(float(jL), float(kL)));
        float lumaRng = max(lumaMax2 - lumaMin2, 1e-3f);
        float revMinAmp = 0.22f * lumaRng;
        bool isThinStroke = HasReversal(float(eL), float(fL), float(gL), float(hL), revMinAmp)
                         || HasReversal(float(iL), float(jL), float(kL), float(lL), revMinAmp)
                         || HasReversal(float(bL), float(fL), float(jL), float(nL), revMinAmp)
                         || HasReversal(float(cL), float(gL), float(kL), float(oL), revMinAmp);

        uint smoothPairs =
              (abs(float(bL - cL)) < 0.075f ? 1u : 0u)
            + (abs(float(eL - fL)) < 0.075f ? 1u : 0u)
            + (abs(float(fL - gL)) < 0.075f ? 1u : 0u)
            + (abs(float(gL - hL)) < 0.075f ? 1u : 0u)
            + (abs(float(iL - jL)) < 0.075f ? 1u : 0u)
            + (abs(float(jL - kL)) < 0.075f ? 1u : 0u)
            + (abs(float(kL - lL)) < 0.075f ? 1u : 0u)
            + (abs(float(nL - oL)) < 0.075f ? 1u : 0u)
            + (abs(float(bL - fL)) < 0.075f ? 1u : 0u)
            + (abs(float(cL - gL)) < 0.075f ? 1u : 0u)
            + (abs(float(eL - iL)) < 0.075f ? 1u : 0u)
            + (abs(float(fL - jL)) < 0.075f ? 1u : 0u)
            + (abs(float(gL - kL)) < 0.075f ? 1u : 0u)
            + (abs(float(hL - lL)) < 0.075f ? 1u : 0u)
            + (abs(float(jL - nL)) < 0.075f ? 1u : 0u)
            + (abs(float(kL - oL)) < 0.075f ? 1u : 0u);

        bool isFlatAxisStep = (lrange >= 0.65f) && !isThinStroke && (smoothPairs >= 10u);
        bool isSmoothSil    = (lrange <  0.65f) && (range12 < 0.42f) && !isThinStroke && (smoothPairs >= 7u);

        [branch]
        if (isFlatAxisStep || isSmoothSil)
        {
            F2 pH = F2(pp);
            F1 w00 = (F1(1.0) - pH.x) * (F1(1.0) - pH.y);
            F1 w10 = pH.x * (F1(1.0) - pH.y);
            F1 w01 = (F1(1.0) - pH.x) * pH.y;
            F1 w11 = pH.x * pH.y;

            F2 dir = F2(0.0, 0.0);
            F1 len = F1(0.0);
            AccumulateDirCnn(dir, len, w00, bL, eL, fL, gL, jL);
            AccumulateDirCnn(dir, len, w10, cL, fL, gL, hL, kL);
            AccumulateDirCnn(dir, len, w01, fL, iL, jL, kL, nL);
            AccumulateDirCnn(dir, len, w11, gL, jL, kL, lL, oL);

            F1 dirR = dot(dir, dir);
            bool zro = dirR < F1(1.0 / 32768.0);
            F1 invDirLen = zro ? F1(1.0) : rsqrt(max(dirR, F1(1e-4)));
            dir = zro ? F2(1.0, 0.0) : dir * invDirLen;

            float diagness = 2.0f * abs(float(dir.x) * float(dir.y));
            if (isFlatAxisStep)
            {
                easuBlend = saturate((0.10f - diagness) * 20.0f);
            }
            else
            {
                float dirGate   = saturate((diagness - 0.12f) * 3.5f);
                float rangeGate = saturate((lrange - 0.18f) * 6.0f);
                easuBlend = rangeGate * saturate((float(len) * 0.5f - 0.20f) * 3.5f) * dirGate;
            }
            easuBlend = saturate(easuBlend * gEasuBlendScale);
            [branch]
            if (easuBlend > 0.01f)
            {
                len = len * F1(0.5);
                len *= len;
                F1 stretch = (dir.x * dir.x + dir.y * dir.y) / max(abs(dir.x), abs(dir.y));
                stretch = clamp(stretch, F1(1.0), F1(2.0));
                F2 scale = F2(F1(1.0) + (stretch - F1(1.0)) * len, F1(1.0) - F1(0.5) * len);
                F1 lob = F1(0.5) + ((F1(0.25) - F1(0.04)) - F1(0.5)) * len;
                F1 clp = F1(1.0) / max(lob, F1(0.15));

                F3 accumColor = F3(0.0, 0.0, 0.0);
                F1 accumWeight = F1(0.0);
                EasuTapCnn(accumColor, accumWeight, F2( 0.0, -1.0) - pH, dir, scale, lob, clp, eb);
                EasuTapCnn(accumColor, accumWeight, F2( 1.0, -1.0) - pH, dir, scale, lob, clp, ec);
                EasuTapCnn(accumColor, accumWeight, F2(-1.0,  0.0) - pH, dir, scale, lob, clp, ee);
                EasuTapCnn(accumColor, accumWeight, F2( 0.0,  0.0) - pH, dir, scale, lob, clp, ef);
                EasuTapCnn(accumColor, accumWeight, F2( 1.0,  0.0) - pH, dir, scale, lob, clp, eg);
                EasuTapCnn(accumColor, accumWeight, F2( 2.0,  0.0) - pH, dir, scale, lob, clp, eh);
                EasuTapCnn(accumColor, accumWeight, F2(-1.0,  1.0) - pH, dir, scale, lob, clp, ei);
                EasuTapCnn(accumColor, accumWeight, F2( 0.0,  1.0) - pH, dir, scale, lob, clp, ej);
                EasuTapCnn(accumColor, accumWeight, F2( 1.0,  1.0) - pH, dir, scale, lob, clp, ek);
                EasuTapCnn(accumColor, accumWeight, F2( 2.0,  1.0) - pH, dir, scale, lob, clp, el);
                EasuTapCnn(accumColor, accumWeight, F2( 0.0,  2.0) - pH, dir, scale, lob, clp, en);
                EasuTapCnn(accumColor, accumWeight, F2( 1.0,  2.0) - pH, dir, scale, lob, clp, eo);

                if (abs(accumWeight) > F1(1e-3))
                {
                    float3 rawEasu = float3(accumColor) / float(accumWeight);
                    float3 easuRgb = lerp(rawEasu, clamp(rawEasu, min4, max4), saturate(gAntiRinging));
                    baseRgb = lerp(baseRgb, easuRgb, easuBlend);
                }
            }
        }
    }

    float textGuard = (1.0f - saturate(gTextGuardStrength) * saturate((lrange - 0.55f) * 4.0f)) * (1.0f - easuBlend);
    float3 rawOut = baseRgb + res * (gResidualStrength * textGuard);
    float3 outRgb = lerp(rawOut, clamp(rawOut, min4, max4), saturate(gAntiRinging));

    gOutputTex[dtid.xy] = float4(saturate(outRgb), 1.0f);
}
