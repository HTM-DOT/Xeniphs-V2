// Xeniphs V2 - Robust Contrast-Adaptive Sharpening (RCAS) with Anti-Ringing Clamp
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
    float gPad;
};

Texture2D<float4> gInputTex : register(t0);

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

    F1 bL = FastLuma(b);
    F1 dL = FastLuma(d);
    F1 eL = FastLuma(e);
    F1 fL = FastLuma(f);
    F1 hL = FastLuma(h);

    F1 minL = min(min(bL, dL), min(fL, hL));
    F1 maxL = max(max(bL, dL), max(fL, hL));
    minL = min(minL, eL);
    maxL = max(maxL, eL);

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

    // Noise suppression: avoid amplifying 1-px noise or tiny flat variations
    F1 nz = F1(0.25) * (bL + dL + fL + hL) - eL;
    nz = saturate(abs(nz) / max(maxL - minL, F1(1e-3)));
    nz = F1(1.0) - F1(0.5) * nz;

    F1 maxSharp = F1(0.1875) * F1(saturate(gSharpness));
    F1 w = -min(lobeLimit, maxSharp) * nz;

    F3 sharp = (w * (b + d + f + h) + e) / max(F1(1.0) + F1(4.0) * w, F1(0.1));
    F3 clamped = clamp(sharp, min5, max5);

    return float4(saturate(float3(clamped)), 1.0f);
}
