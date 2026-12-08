// Xeniphs V2 - Edge-Directed Spatial Upscaler (EASU-style 12-tap Anisotropic Lanczos2)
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

cbuffer EasuConstants : register(b0)
{
    uint2  gSrcSize;
    uint2  gDstSize;
    float2 gInvSrcSize;
    float2 gSrcOverDst;
    float  gResidualStrength;
    float  gEasuBlendScale;
    float  gTextGuardStrength;
    float  gAntiRinging;
};

Texture2D<float4>   gInputTex  : register(t0);
RWTexture2D<float4> gOutputTex : register(u0);

F3 LoadClamped(int2 p, int2 maxCoord)
{
    int2 cp = clamp(p, int2(0, 0), maxCoord);
    return F3(gInputTex.Load(int3(cp, 0)).rgb);
}

F1 FastLuma(F3 c)
{
    return c.r * F1(0.5) + c.g + c.b * F1(0.5);
}

void AccumulateDir(
    F2 off,
    inout F2 dir,
    inout F1 len,
    F1 weight,
    F1 lA, F1 lB, F1 lC, F1 lD, F1 lE)
{
    // lB = top, lD = left, lC = center, lE = right, lA = bottom (Wait: passed as center, up, right, down, left)
    // Using standard 4-neighbor gradient around sample:
    // lA=top, lB=left, lC=center, lD=right, lE=bottom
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

void EasuTap(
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
    // Lanczos2-like rational polynomial approximation:
    // w(d2) = (25/16 * (2/5 * d2 - 1)^2 - 9/16) * (lob * d2 - 1)^2
    F1 wB = F1(0.4) * d2 - F1(1.0);
    F1 wA = lob * d2 - F1(1.0);
    wB *= wB;
    wA *= wA;
    wB = F1(1.5625) * wB - F1(0.5625);
    F1 w = wB * wA;
    accumColor += c * w;
    accumWeight += w;
}

[numthreads(8, 8, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID)
{
    if (dtid.x >= gDstSize.x || dtid.y >= gDstSize.y)
        return;

    // 32-bit exact texel-center mapping (zero half-texel shift)
    float2 srcCoord = (float2(dtid.xy) + 0.5f) * gSrcOverDst - 0.5f;
    int2 base = int2(floor(srcCoord));
    F2 pp = F2(srcCoord - float2(base));
    int2 maxCoord = int2(gSrcSize) - 1;

    // 12-tap cross around base:
    //       b  c
    //    e  f  g  h
    //    i  j  k  l
    //       n  o
    F3 b = LoadClamped(base + int2( 0, -1), maxCoord);
    F3 c = LoadClamped(base + int2( 1, -1), maxCoord);
    F3 e = LoadClamped(base + int2(-1,  0), maxCoord);
    F3 f = LoadClamped(base + int2( 0,  0), maxCoord);
    F3 g = LoadClamped(base + int2( 1,  0), maxCoord);
    F3 h = LoadClamped(base + int2( 2,  0), maxCoord);
    F3 i = LoadClamped(base + int2(-1,  1), maxCoord);
    F3 j = LoadClamped(base + int2( 0,  1), maxCoord);
    F3 k = LoadClamped(base + int2( 1,  1), maxCoord);
    F3 l = LoadClamped(base + int2( 2,  1), maxCoord);
    F3 n = LoadClamped(base + int2( 0,  2), maxCoord);
    F3 o = LoadClamped(base + int2( 1,  2), maxCoord);

    F1 bL = FastLuma(b);
    F1 cL = FastLuma(c);
    F1 eL = FastLuma(e);
    F1 fL = FastLuma(f);
    F1 gL = FastLuma(g);
    F1 hL = FastLuma(h);
    F1 iL = FastLuma(i);
    F1 jL = FastLuma(j);
    F1 kL = FastLuma(k);
    F1 lL = FastLuma(l);
    F1 nL = FastLuma(n);
    F1 oL = FastLuma(o);

    F2 dir = F2(0.0, 0.0);
    F1 len = F1(0.0);

    F1 w00 = (F1(1.0) - pp.x) * (F1(1.0) - pp.y);
    F1 w10 = pp.x * (F1(1.0) - pp.y);
    F1 w01 = (F1(1.0) - pp.x) * pp.y;
    F1 w11 = pp.x * pp.y;

    AccumulateDir(pp, dir, len, w00, bL, eL, fL, gL, jL);
    AccumulateDir(pp, dir, len, w10, cL, fL, gL, hL, kL);
    AccumulateDir(pp, dir, len, w01, fL, iL, jL, kL, nL);
    AccumulateDir(pp, dir, len, w11, gL, jL, kL, lL, oL);

    F1 dirR = dot(dir, dir);
    bool zro = dirR < F1(1.0 / 32768.0);
    F1 invDirLen = zro ? F1(1.0) : rsqrt(max(dirR, F1(1e-4)));
    dir = zro ? F2(1.0, 0.0) : dir * invDirLen;

    len = len * F1(0.5);
    len *= len;
    F1 stretch = (dir.x * dir.x + dir.y * dir.y) / max(abs(dir.x), abs(dir.y));
    stretch = clamp(stretch, F1(1.0), F1(2.0));
    F2 scale = F2(
        F1(1.0) + (stretch - F1(1.0)) * len,
        F1(1.0) - F1(0.5) * len
    );

    F1 lob = F1(0.5) + ((F1(0.25) - F1(0.04)) - F1(0.5)) * len;
    F1 clp = F1(1.0) / max(lob, F1(0.15));

    // Anti-ringing bounds from central 2x2 neighborhood
    F3 min4 = min(min(f, g), min(j, k));
    F3 max4 = max(max(f, g), max(j, k));

    F3 accumColor = F3(0.0, 0.0, 0.0);
    F1 accumWeight = F1(0.0);

    EasuTap(accumColor, accumWeight, F2( 0.0, -1.0) - pp, dir, scale, lob, clp, b);
    EasuTap(accumColor, accumWeight, F2( 1.0, -1.0) - pp, dir, scale, lob, clp, c);
    EasuTap(accumColor, accumWeight, F2(-1.0,  0.0) - pp, dir, scale, lob, clp, e);
    EasuTap(accumColor, accumWeight, F2( 0.0,  0.0) - pp, dir, scale, lob, clp, f);
    EasuTap(accumColor, accumWeight, F2( 1.0,  0.0) - pp, dir, scale, lob, clp, g);
    EasuTap(accumColor, accumWeight, F2( 2.0,  0.0) - pp, dir, scale, lob, clp, h);
    EasuTap(accumColor, accumWeight, F2(-1.0,  1.0) - pp, dir, scale, lob, clp, i);
    EasuTap(accumColor, accumWeight, F2( 0.0,  1.0) - pp, dir, scale, lob, clp, j);
    EasuTap(accumColor, accumWeight, F2( 1.0,  1.0) - pp, dir, scale, lob, clp, k);
    EasuTap(accumColor, accumWeight, F2( 2.0,  1.0) - pp, dir, scale, lob, clp, l);
    EasuTap(accumColor, accumWeight, F2( 0.0,  2.0) - pp, dir, scale, lob, clp, n);
    EasuTap(accumColor, accumWeight, F2( 1.0,  2.0) - pp, dir, scale, lob, clp, o);

    F3 bilinear = f * w00 + g * w10 + j * w01 + k * w11;
    F3 rawEasu = (abs(accumWeight) > F1(1e-3)) ? (accumColor / accumWeight) : bilinear;
    F3 outRgb = (abs(accumWeight) > F1(1e-3))
        ? lerp(rawEasu, clamp(rawEasu, min4, max4), F1(saturate(gAntiRinging)))
        : bilinear;

    gOutputTex[dtid.xy] = float4(saturate(float3(outRgb)), 1.0f);
}
