// Xeniphs V2 - Lightweight Preallocated HUD Shader (SM 6.2)

cbuffer HudConstants : register(b0)
{
    float2 gInvViewportSize; // (1 / 1920, 1 / 1080)
    float2 gPad;
};

Texture2D<float> gFontTex : register(t0);
SamplerState gPointSampler : register(s0);

struct VSIn
{
    float2 posPx : POSITION;
    float2 uv    : TEXCOORD0;
    float4 color : COLOR0;
};

struct VSOut
{
    float4 pos   : SV_Position;
    float2 uv    : TEXCOORD0;
    float4 color : COLOR0;
};

VSOut VSMain(VSIn input)
{
    VSOut o;
    float2 ndc;
    ndc.x = input.posPx.x * gInvViewportSize.x * 2.0f - 1.0f;
    ndc.y = 1.0f - input.posPx.y * gInvViewportSize.y * 2.0f;
    o.pos = float4(ndc, 0.0f, 1.0f);
    o.uv = input.uv;
    o.color = input.color;
    return o;
}

float4 PSMain(VSOut input) : SV_Target
{
    // If uv.x < 0, draw solid color quad (HUD backdrop)
    if (input.uv.x < 0.0f)
    {
        return float4(input.color.rgb * input.color.a, input.color.a);
    }
    float alpha = gFontTex.SampleLevel(gPointSampler, input.uv, 0);
    float a = alpha * input.color.a;
    return float4(input.color.rgb * a, a);
}
