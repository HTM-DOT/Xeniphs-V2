// Xeniphs V2 - SMAA 1x Pass 3: Neighborhood Blending (SM 6.2 FP16/FP32)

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

cbuffer SmaaConstants : register(b0)
{
    uint2  gSrcSize;
    float2 gInvSrcSize;
    float  gThreshold;
    float  gCornerRounding;
    float2 gPad;
};

Texture2D<float4>   gInputTex   : register(t0);
Texture2D<float4>   gWeightsTex : register(t1);
RWTexture2D<float4> gOutputTex  : register(u0);
SamplerState        gLinearSamp : register(s0);

[numthreads(8, 8, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID)
{
    if (dtid.x >= gSrcSize.x || dtid.y >= gSrcSize.y)
        return;

    int2 p = int2(dtid.xy);
    int2 maxC = int2(gSrcSize) - 1;

    F4 wSelf  = F4(gWeightsTex.Load(int3(p, 0)));
    F1 wRight = (p.x < maxC.x) ? F1(gWeightsTex.Load(int3(p + int2(1, 0), 0)).b) : F1(0.0);
    F1 wBot   = (p.y < maxC.y) ? F1(gWeightsTex.Load(int3(p + int2(0, 1), 0)).r) : F1(0.0);
    // a = (right, bottom, left, top) matching negA in (.r, .b) and posA in (.g, .a)
    F4 a = F4(wRight, wBot, wSelf.a, wSelf.g);

    if (dot(a, F4(1.0, 1.0, 1.0, 1.0)) < F1(1e-4))
    {
        gOutputTex[dtid.xy] = float4(gInputTex.Load(int3(p, 0)).rgb, 1.0f);
        return;
    }

    float2 uv = (float2(dtid.xy) + 0.5f) * gInvSrcSize;
    bool horiz = max(a.x, a.z) > max(a.y, a.w);

    F4 blendOffset = horiz ? F4(a.x, 0.0, a.z, 0.0) : F4(0.0, a.y, 0.0, a.w);
    F2 blendWeight = horiz ? a.xz : a.yw;
    F1 sumW = max(blendWeight.x + blendWeight.y, F1(1e-4));
    blendWeight /= sumW;

    float2 off1 = float2(blendOffset.x, blendOffset.y) * gInvSrcSize;
    float2 off2 = float2(-blendOffset.z, -blendOffset.w) * gInvSrcSize;

    F3 c1 = F3(gInputTex.SampleLevel(gLinearSamp, uv + off1, 0).rgb);
    F3 c2 = F3(gInputTex.SampleLevel(gLinearSamp, uv + off2, 0).rgb);
    F3 outRgb = c1 * blendWeight.x + c2 * blendWeight.y;

    gOutputTex[dtid.xy] = float4(saturate(float3(outRgb)), 1.0f);
}
