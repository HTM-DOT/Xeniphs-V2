// Xeniphs V2 - Fused Game Detail CNN Layer 2 + Layer 3 + Skip (4 -> 4 -> 4 at 720p, groupshared SLM)
#include "cnn_common.hlsli"

Texture2D<float4>   gIn  : register(t0);
RWTexture2D<float4> gOut : register(u0);

groupshared F4 sL1[20][20];
groupshared F4 sL2[18][18];

[numthreads(16, 16, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
    int2 maxC = int2(gSrcSize) - 1;
    int2 dstBase = int2(gid.xy) * 16;
    int2 l1Origin = dstBase - 2;
    uint localIdx = gtid.y * 16 + gtid.x;

    // Stage 1: Load 20x20 L1 neighborhood (16x16 + 2px halo for L2 -> L3) into groupshared
    for (uint i = localIdx; i < 400u; i += 256u)
    {
        uint sy = i / 20u;
        uint sx = i % 20u;
        int2 sp = clamp(l1Origin + int2(sx, sy), int2(0, 0), maxC);
        sL1[sy][sx] = F4(gIn.Load(int3(sp, 0)));
    }
    GroupMemoryBarrierWithGroupSync();

    // Stage 2: Compute 18x18 L2 activations into groupshared sL2 with border-exact clamp semantics
    for (uint j = localIdx; j < 324u; j += 256u)
    {
        uint ty = j / 18u;
        uint tx = j % 18u;
        int2 w2Pos = clamp(dstBase + int2(tx, ty) - 1, int2(0, 0), maxC);
        int2 l1Center = w2Pos - l1Origin;
        F4 acc2 = F4(b2[0]);

        [unroll]
        for (uint ky = 0; ky < 3; ++ky)
        {
            [unroll]
            for (uint kx = 0; kx < 3; ++kx)
            {
                uint tap = ky * 3 + kx;
                F4 v = sL1[uint(l1Center.y) + ky - 1u][uint(l1Center.x) + kx - 1u];
                uint baseIdx = tap * 4u;
                acc2 += v.x * F4(w2[baseIdx + 0]) + v.y * F4(w2[baseIdx + 1]) + v.z * F4(w2[baseIdx + 2]) + v.w * F4(w2[baseIdx + 3]);
            }
        }
        sL2[ty][tx] = LeakyRelu4(acc2);
    }
    GroupMemoryBarrierWithGroupSync();

    if (dtid.x >= gSrcSize.x || dtid.y >= gSrcSize.y)
        return;

    // Stage 3: Compute L3 (3x3 over sL2) + L1 residual skip directly from SLM
    F4 acc3 = F4(b3[0]);

    [unroll]
    for (uint ky = 0; ky < 3; ++ky)
    {
        [unroll]
        for (uint kx = 0; kx < 3; ++kx)
        {
            uint tap = ky * 3 + kx;
            F4 v = sL2[gtid.y + ky][gtid.x + kx];
            uint baseIdx = tap * 4u;
            acc3 += v.x * F4(w3[baseIdx + 0]) + v.y * F4(w3[baseIdx + 1]) + v.z * F4(w3[baseIdx + 2]) + v.w * F4(w3[baseIdx + 3]);
        }
    }

    F4 skip = sL1[gtid.y + 2][gtid.x + 2];
    gOut[dtid.xy] = float4(LeakyRelu4(acc3) + skip);
}
