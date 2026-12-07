// Xeniphs V2 - Deterministic 60 Hz Benchmark Scenarios 0 (Motion) & 1 (3D Shapes)
// Uses 2x2 analytic supersampling in normalized coordinates so 720p and 1080p render clean references.

cbuffer BenchSceneCB : register(b0)
{
    uint  gWidth;
    uint  gHeight;
    uint  gFrameIdx;
    uint  gScenarioId;
};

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

// ---------- Scenario 0: Motion ----------
float3 EvalMotionSample(float2 px, float2 res, float t)
{
    float2 uv = px / res;
    float aspect = res.x / res.y;
    float2 p = (uv - 0.5f) * float2(aspect, 1.0f);

    // Smooth diagonal panning background grid + subtle slate gradient
    float2 pan = uv + float2(t * 0.14f, t * 0.08f);
    float3 bg = lerp(float3(0.08f, 0.10f, 0.14f), float3(0.14f, 0.18f, 0.25f), uv.y);
    float gx = abs(frac(pan.x * 16.0f) - 0.5f);
    float gy = abs(frac(pan.y * 9.0f) - 0.5f);
    float gridLine = 1.0f - smoothstep(0.015f, 0.035f, min(gx, gy));
    bg = lerp(bg, float3(0.24f, 0.30f, 0.40f), gridLine * 0.65f);

    // Diagonal pan stripes band in top-left quadrant
    if (uv.x < 0.48f && uv.y < 0.48f)
    {
        float diag = frac((p.x * 0.866f + p.y * 0.5f) * 14.0f - t * 1.8f);
        float stripe = smoothstep(0.42f, 0.46f, diag) - smoothstep(0.92f, 0.96f, diag);
        float3 cA = float3(0.12f, 0.14f, 0.18f);
        float3 cB = float3(0.86f, 0.90f, 0.96f);
        bg = lerp(cA, cB, stripe);
    }

    // Fast-moving high-contrast geometric blocks & fine bars (bottom-left)
    if (uv.x < 0.52f && uv.y >= 0.48f && uv.y < 0.82f)
    {
        float cx = frac(0.25f + t * 0.45f) * 0.44f + 0.04f;
        float cy = 0.65f + 0.09f * sin(t * 4.2f);
        float2 d = abs(uv - float2(cx, cy));
        if (d.x < 0.06f && d.y < 0.09f)
        {
            float inner = (d.x < 0.03f && d.y < 0.045f) ? 1.0f : 0.0f;
            bg = lerp(float3(0.96f, 0.78f, 0.18f), float3(0.06f, 0.08f, 0.11f), inner);
        }
        // Fast moving vertical bar triplet
        float bx = frac(t * 0.65f) * 0.46f + 0.02f;
        if (abs(uv.x - bx) < 0.006f || abs(uv.x - (bx + 0.018f)) < 0.004f)
        {
            bg = float3(0.95f, 0.97f, 1.0f);
        }
    }

    // Rotating 24-spoke Siemens star & concentric rings (right half)
    float2 starCenter = float2(0.45f, 0.02f);
    float2 sp = p - starCenter;
    float r = length(sp);
    if (r < 0.36f)
    {
        float ang = atan2(sp.y, sp.x) + t * 1.4f;
        float spoke = smoothstep(-0.12f, 0.12f, sin(ang * 24.0f));
        float ring = smoothstep(0.008f, 0.014f, abs(r - 0.24f));
        float3 sc = lerp(float3(0.05f, 0.06f, 0.08f), float3(0.94f, 0.96f, 0.99f), spoke);
        sc = lerp(float3(0.15f, 0.78f, 0.95f), sc, ring);
        float mask = 1.0f - smoothstep(0.352f, 0.360f, r);
        bg = lerp(bg, sc, mask);
    }

    // Scrolling high-contrast checkerboard & sine-wave strip at bottom
    if (uv.y >= 0.84f)
    {
        float sx = (uv.x + t * 0.32f) * 48.0f;
        float sy = (uv.y - 0.84f) * 32.0f;
        float chk = (frac(sx * 0.5f) < 0.5f) ^ (frac(sy * 0.5f) < 0.5f) ? 0.92f : 0.10f;
        if (uv.x > 0.5f)
        {
            float wave = 0.5f + 0.45f * sin(sx * 3.14159f + sin(sy * 2.0f));
            chk = wave;
        }
        bg = float3(chk, chk * 0.98f, chk * 0.95f);
    }

    return bg;
}

// ---------- Scenario 1: 3D Shapes ----------
float SdSphere(float3 p, float r) { return length(p) - r; }

float SdRoundBox(float3 p, float3 b, float r)
{
    float3 q = abs(p) - b;
    return length(max(q, 0.0f)) + min(max(q.x, max(q.y, q.z)), 0.0f) - r;
}

float SdTorus(float3 p, float2 t)
{
    float2 q = float2(length(p.xz) - t.x, p.y);
    return length(q) - t.y;
}

float3 RotateY(float3 p, float a)
{
    float c = cos(a), s = sin(a);
    return float3(c * p.x + s * p.z, p.y, -s * p.x + c * p.z);
}

float3 RotateX(float3 p, float a)
{
    float c = cos(a), s = sin(a);
    return float3(p.x, c * p.y - s * p.z, s * p.y + c * p.z);
}

float2 MapScene(float3 p, float t)
{
    // Returns (distance, materialId)
    float dFloor = p.y + 0.85f;
    float2 res = float2(dFloor, 0.0f);

    // Sphere on left
    float dSph = SdSphere(p - float3(-1.45f, 0.05f + 0.15f * sin(t * 1.3f), 0.15f), 0.72f);
    if (dSph < res.x) res = float2(dSph, 1.0f);

    // Beveled rotating cube in center
    float3 pc = RotateX(RotateY(p - float3(0.0f, 0.08f, -0.1f), t * 0.85f), 0.45f);
    float dBox = SdRoundBox(pc, float3(0.48f, 0.48f, 0.48f), 0.08f);
    if (dBox < res.x) res = float2(dBox, 2.0f);

    // Tilted rotating torus on right
    float3 pt = RotateY(RotateX(p - float3(1.48f, 0.08f, 0.15f), 0.95f + 0.3f * sin(t)), t * 1.1f);
    float dTor = SdTorus(pt, float2(0.56f, 0.20f));
    if (dTor < res.x) res = float2(dTor, 3.0f);

    return res;
}

float3 CalcNormal(float3 p, float t)
{
    const float h = 0.0015f;
    float2 k = float2(1.0f, -1.0f);
    return normalize(
        k.xyy * MapScene(p + k.xyy * h, t).x +
        k.yyx * MapScene(p + k.yyx * h, t).x +
        k.yxy * MapScene(p + k.yxy * h, t).x +
        k.xxx * MapScene(p + k.xxx * h, t).x);
}

float SoftShadow(float3 ro, float3 rd, float t)
{
    float res = 1.0f;
    float dist = 0.04f;
    [loop]
    for (int i = 0; i < 20; ++i)
    {
        float h = MapScene(ro + rd * dist, t).x;
        res = min(res, 8.0f * h / dist);
        dist += clamp(h, 0.03f, 0.25f);
        if (res < 0.005f || dist > 6.0f) break;
    }
    return saturate(res);
}

float3 Eval3DShapesSample(float2 px, float2 res, float t)
{
    float2 uv = (px - 0.5f * res) / res.y;
    float3 ro = float3(0.0f, 0.72f, -3.55f);
    float3 rd = normalize(float3(uv.x, uv.y - 0.12f, 1.65f));

    // Smooth sky depth gradient (tests banding)
    float3 col = lerp(float3(0.09f, 0.13f, 0.20f), float3(0.24f, 0.34f, 0.48f), saturate(rd.y * 1.8f + 0.35f));

    float dist = 0.0f;
    float matId = -1.0f;
    [loop]
    for (int i = 0; i < 64; ++i)
    {
        float3 p = ro + rd * dist;
        float2 hit = MapScene(p, t);
        if (hit.x < 0.002f)
        {
            matId = hit.y;
            break;
        }
        dist += hit.x;
        if (dist > 14.0f) break;
    }

    if (matId >= 0.0f)
    {
        float3 p = ro + rd * dist;
        float3 n = CalcNormal(p, t);
        float3 lightDir = normalize(float3(0.65f * cos(t * 0.5f) + 0.4f, 0.85f, -0.55f));
        float3 halfVec = normalize(lightDir - rd);

        float3 albedo = float3(0.75f, 0.75f, 0.75f);
        float shininess = 48.0f;
        float specStrength = 0.55f;

        if (matId < 0.5f)
        {
            // Glossy checkerboard floor with smooth distance attenuation
            float2 fp = floor(p.xz * 1.25f);
            float chk = frac((fp.x + fp.y) * 0.5f) * 2.0f;
            albedo = lerp(float3(0.14f, 0.16f, 0.20f), float3(0.55f, 0.58f, 0.64f), chk);
            shininess = 24.0f;
            specStrength = 0.20f;
        }
        else if (matId < 1.5f)
        {
            albedo = float3(0.18f, 0.58f, 0.92f);
            shininess = 96.0f;
            specStrength = 0.85f;
        }
        else if (matId < 2.5f)
        {
            albedo = float3(0.92f, 0.52f, 0.18f);
            shininess = 72.0f;
            specStrength = 0.75f;
        }
        else
        {
            albedo = float3(0.22f, 0.86f, 0.54f);
            shininess = 84.0f;
            specStrength = 0.80f;
        }

        float diff = saturate(dot(n, lightDir));
        float sh = SoftShadow(p + n * 0.01f, lightDir, t);
        float spec = pow(saturate(dot(n, halfVec)), shininess) * specStrength;
        float fresnel = pow(1.0f - saturate(dot(n, -rd)), 4.0f) * 0.25f;

        float3 lit = albedo * (0.18f + 0.85f * diff * sh) + float3(1.0f, 0.98f, 0.94f) * (spec * sh) + float3(0.45f, 0.65f, 0.95f) * fresnel;
        float fog = exp(-0.025f * dist * dist);
        col = lerp(col, lit, fog);
    }

    // Tone-map & gamma
    col = col / (col + 0.35f) * 1.25f;
    return saturate(col);
}

float4 PSMain(VSOut input) : SV_Target
{
    float2 res = float2((float)gWidth, (float)gHeight);
    float2 px = input.pos.xy;
    float3 sum = float3(0.0f, 0.0f, 0.0f);

    if (gScenarioId == 0)
    {
        float t = (float)gFrameIdx / 60.0f;
        sum += EvalMotionSample(px + float2(-0.25f, -0.25f), res, t);
        sum += EvalMotionSample(px + float2( 0.25f, -0.25f), res, t);
        sum += EvalMotionSample(px + float2(-0.25f,  0.25f), res, t);
        sum += EvalMotionSample(px + float2( 0.25f,  0.25f), res, t);
    }
    else
    {
        float t = (float)(gFrameIdx >= 900 ? gFrameIdx - 900 : gFrameIdx) / 60.0f;
        sum += Eval3DShapesSample(px + float2(-0.25f, -0.25f), res, t);
        sum += Eval3DShapesSample(px + float2( 0.25f, -0.25f), res, t);
        sum += Eval3DShapesSample(px + float2(-0.25f,  0.25f), res, t);
        sum += Eval3DShapesSample(px + float2( 0.25f,  0.25f), res, t);
    }

    return float4(saturate(sum * 0.25f), 1.0f);
}
