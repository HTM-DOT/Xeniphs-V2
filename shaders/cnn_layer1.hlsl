// Xeniphs V2 - Game Detail CNN Layer 1 (3 -> 4 channels at 720p, groupshared 16x16+halo tile)
#include "cnn_common.hlsli"

Texture2D<float4>   gInputTex : register(t0);
RWTexture2D<float4> gFeat1    : register(u0);

groupshared F3 sTile[18][18];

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
        sTile[ty][tx] = F3(gInputTex.Load(int3(sp, 0)).rgb);
    }
    GroupMemoryBarrierWithGroupSync();

    if (dtid.x >= gSrcSize.x || dtid.y >= gSrcSize.y)
        return;

    F4 acc = F4(b1[0]);

    [unroll]
    for (uint ky = 0; ky < 3; ++ky)
    {
        [unroll]
        for (uint kx = 0; kx < 3; ++kx)
        {
            uint tap = ky * 3 + kx;
            F3 px = sTile[gtid.y + ky][gtid.x + kx];
            uint baseIdx = tap * 3u;
            acc += px.x * F4(w1[baseIdx + 0]) + px.y * F4(w1[baseIdx + 1]) + px.z * F4(w1[baseIdx + 2]);
        }
    }

    gFeat1[dtid.xy] = float4(LeakyRelu4(acc));
}
