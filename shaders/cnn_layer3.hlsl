// Xeniphs V2 - Game Detail CNN Layer 3 (4 -> 4 channels + L1 residual skip, groupshared 16x16+halo tile)
#include "cnn_common.hlsli"

Texture2D<float4>   gIn   : register(t0);
RWTexture2D<float4> gSkip : register(u0); // read L1 skip & write L3 output in-place

groupshared F4 sTile[18][18];

[numthreads(16, 16, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
    int2 maxC = int2(gSrcSize) - 1;
    uint localIdx = gtid.y * 16 + gtid.x;
    for (uint i = localIdx; i < 324u; i += 256u)
    {
        uint ty = i / 18u;
        uint tx = i % 18u;
        int2 sp = clamp(int2(gid.xy) * 16 + int2(tx, ty) - 1, int2(0, 0), maxC);
        sTile[ty][tx] = F4(gIn.Load(int3(sp, 0)));
    }
    GroupMemoryBarrierWithGroupSync();

    if (dtid.x >= gSrcSize.x || dtid.y >= gSrcSize.y)
        return;

    F4 acc = F4(b3[0]);

    [unroll]
    for (uint ky = 0; ky < 3; ++ky)
    {
        [unroll]
        for (uint kx = 0; kx < 3; ++kx)
        {
            uint tap = ky * 3 + kx;
            F4 v = sTile[gtid.y + ky][gtid.x + kx];
            uint baseIdx = tap * 4u;
            acc += v.x * F4(w3[baseIdx + 0]) + v.y * F4(w3[baseIdx + 1]) + v.z * F4(w3[baseIdx + 2]) + v.w * F4(w3[baseIdx + 3]);
        }
    }

    F4 skip = F4(gSkip[dtid.xy]);
    gSkip[dtid.xy] = float4(LeakyRelu4(acc) + skip);
}
