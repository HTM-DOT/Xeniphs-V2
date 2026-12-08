// Xeniphs V2 - SMAA Pass 3: Neighborhood Blending + UI/Text/Texture Protection (SM 6.2 FP16/FP32)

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
    uint   gMaxSearchSteps;
    uint   gFlagsAndDiag;
    float  gAaGuard;
    float  gUiProtect;
};

Texture2D<float4>   gInputTex   : register(t0);
Texture2D<float4>   gWeightsTex : register(t1);
Texture2D<float2>   gEdgesTex   : register(t2);
RWTexture2D<float4> gOutputTex  : register(u0);
SamplerState        gLinearSamp : register(s0);

float2 LoadEdgeSafe(int2 p, int2 maxC)
{
    return gEdgesTex.Load(int3(clamp(p, int2(0, 0), maxC), 0));
}

float3 LoadRgbSafe(int2 p, int2 maxC)
{
    return gInputTex.Load(int3(clamp(p, int2(0, 0), maxC), 0)).rgb;
}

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

    // UI / Text / Micro-Texture Protection Mask: 9-load 3x3 edge density, parallel pairs & checkerboard
    if (((gFlagsAndDiag & 0x10000u) != 0u) && (gUiProtect > 0.001f))
    {
        float2 e00 = LoadEdgeSafe(p + int2(-1, -1), maxC);
        float2 e10 = LoadEdgeSafe(p + int2( 0, -1), maxC);
        float2 e20 = LoadEdgeSafe(p + int2( 1, -1), maxC);
        float2 e01 = LoadEdgeSafe(p + int2(-1,  0), maxC);
        float2 e11 = LoadEdgeSafe(p + int2( 0,  0), maxC);
        float2 e21 = LoadEdgeSafe(p + int2( 1,  0), maxC);
        float2 e02 = LoadEdgeSafe(p + int2(-1,  1), maxC);
        float2 e12 = LoadEdgeSafe(p + int2( 0,  1), maxC);
        float2 e22 = LoadEdgeSafe(p + int2( 1,  1), maxC);

        float sumEx3 = e00.x + e10.x + e20.x + e01.x + e11.x + e21.x + e02.x + e12.x + e22.x;
        float sumEy3 = e00.y + e10.y + e20.y + e01.y + e11.y + e21.y + e02.y + e12.y + e22.y;

        float pair3 =
              (e00.x * e10.x) + (e10.x * e20.x)
            + (e01.x * e11.x) + (e11.x * e21.x)
            + (e02.x * e12.x) + (e12.x * e22.x)
            + (e00.y * e01.y) + (e01.y * e02.y)
            + (e10.y * e11.y) + (e11.y * e12.y)
            + (e20.y * e21.y) + (e21.y * e22.y);

        float3 C  = LoadRgbSafe(p, maxC);
        float3 CL = LoadRgbSafe(p + int2(-1, 0), maxC);
        float3 CR = LoadRgbSafe(p + int2( 1, 0), maxC);
        float3 CT = LoadRgbSafe(p + int2( 0,-1), maxC);
        float3 CB = LoadRgbSafe(p + int2( 0, 1), maxC);
        float revX = dot(C - CL, CR - C);
        float revY = dot(C - CT, CB - C);
        bool altX = revX < -0.015f;
        bool altY = revY < -0.015f;
        bool strongRev = (min(revX, revY) < -0.25f);

        float minAxis3       = min(sumEx3, sumEy3);
        float total3         = sumEx3 + sumEy3;
        float clusterMask    = saturate((minAxis3 - 1.5f) * 0.85f) * saturate((total3 - 6.0f) * 0.65f);
        float pairMask       = saturate((pair3 - 1.0f) * 0.65f);
        float thinStrokeMask = (strongRev || ((altX || altY) && (pair3 >= 1.0f || total3 >= 5.0f))) ? 1.0f : 0.0f;
        float checkerMask    = (altX && altY) ? 0.95f : 0.0f;
        float protect        = saturate(max(max(clusterMask, pairMask), max(thinStrokeMask, checkerMask))) * saturate(gUiProtect);
        a *= F1(1.0f - protect);

        if (dot(a, F4(1.0, 1.0, 1.0, 1.0)) < F1(1e-4))
        {
            gOutputTex[dtid.xy] = float4(C, 1.0f);
            return;
        }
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
