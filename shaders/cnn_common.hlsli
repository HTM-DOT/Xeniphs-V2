#pragma once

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

cbuffer CnnParamsCB : register(b0)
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

cbuffer CnnWeightsCB : register(b1)
{
    float4 w1[27];
    float4 b1[1];
    float4 w2[36];
    float4 b2[1];
    float4 w3[36];
    float4 b3[1];
    float4 w4[8];
    float4 b4[1];
    float4 _pad[17];
};

F4 LeakyRelu4(F4 x)
{
    return max(x, x * F1(0.1));
}
