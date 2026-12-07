// Xeniphs V2 - Deterministic 60 Hz Benchmark Scenarios:
// 0 = Motion, 1 = 3D Shapes, 4 = Distant Detail, 5 = Aliasing Stress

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
    float dist = 0.05f;
    [loop]
    for (int i = 0; i < 12; ++i)
    {
        float h = MapScene(ro + rd * dist, t).x;
        res = min(res, 8.0f * h / dist);
        dist += clamp(h, 0.05f, 0.35f);
        if (res < 0.01f || dist > 5.0f) break;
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
    for (int i = 0; i < 36; ++i)
    {
        float3 p = ro + rd * dist;
        float2 hit = MapScene(p, t);
        if (hit.x < 0.004f)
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
            // Filtered checkerboard floor (analytical AA to avoid aliasing without 4x SSAA)
            float2 coord = p.xz * 1.25f;
            float2 w = max(abs(ddx(coord)) + abs(ddy(coord)), 0.001f);
            float2 i2 = 2.0f * (abs(frac((coord - 0.5f * w) * 0.5f) - 0.5f) - abs(frac((coord + 0.5f * w) * 0.5f) - 0.5f)) / w;
            float chk = 0.5f - 0.5f * i2.x * i2.y;
            albedo = lerp(float3(0.14f, 0.16f, 0.20f), float3(0.55f, 0.58f, 0.64f), saturate(chk));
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

// ---------- Scenario 4: Distant Detail ----------
float Hash21(float2 p)
{
    p = frac(p * float2(123.34f, 456.21f));
    p += dot(p, p + 45.32f);
    return frac(p.x * p.y);
}

float ValueNoise(float2 p)
{
    float2 i = floor(p);
    float2 f = frac(p);
    f = f * f * (3.0f - 2.0f * f);
    float a = Hash21(i);
    float b = Hash21(i + float2(1.0f, 0.0f));
    float c = Hash21(i + float2(0.0f, 1.0f));
    float d = Hash21(i + float2(1.0f, 1.0f));
    return lerp(lerp(a, b, f.x), lerp(c, d, f.x), f.y);
}

float3 EvalDistantDetailSample(float2 px, float2 res, float t)
{
    float2 uv = px / res;
    float pan = t * 0.035f;
    float xPan = uv.x + pan;

    // Atmosphere & sunlit horizon haze
    float3 skyTop = float3(0.16f, 0.33f, 0.56f);
    float3 skyBot = float3(0.68f, 0.78f, 0.88f);
    float3 col = lerp(skyTop, skyBot, saturate(uv.y * 1.55f));

    // Distant textured sunlit buildings with crisp micro-windows & mullions (y in [0.16, 0.56])
    float bldIdx = floor(xPan * 9.0f);
    float bx = frac(xPan * 9.0f);
    float bldH = 0.20f + 0.16f * Hash21(float2(bldIdx, 3.1f));
    float roofY = 0.56f - bldH;
    if (bx > 0.04f && bx < 0.96f && uv.y >= roofY && uv.y < 0.58f)
    {
        float sunSide = (bx < 0.72f) ? 1.0f : 0.62f;
        float3 facade = lerp(float3(0.42f, 0.44f, 0.47f), float3(0.56f, 0.52f, 0.48f), Hash21(float2(bldIdx, 7.3f))) * sunSide;
        // Concrete micro-grain & horizontal cornice ledges
        facade *= 0.92f + 0.14f * ValueNoise(float2(xPan * 220.0f, uv.y * 220.0f));
        float ledge = step(0.86f, frac((uv.y - roofY) * 26.0f));
        facade = lerp(facade, facade * 0.65f, ledge * 0.6f);
        // Fine window grid & 1-2px mullions
        float wx = frac((bx - 0.04f) * 14.0f);
        float wy = frac((uv.y - roofY) * 42.0f);
        if (wx > 0.22f && wx < 0.78f && wy > 0.22f && wy < 0.76f)
        {
            float3 glass = lerp(float3(0.12f, 0.20f, 0.30f), float3(0.45f, 0.62f, 0.78f), 0.35f + 0.65f * (1.0f - wy));
            // Inner crisp cross mullion
            if (abs(wx - 0.50f) < 0.055f || abs(wy - 0.49f) < 0.065f)
                glass = float3(0.24f, 0.26f, 0.29f);
            facade = glass;
        }
        col = lerp(col, facade, 0.88f); // slight aerial perspective haze
    }

    // 4 thin catenary overhead power wires across sky & buildings (1.3 - 2.0 px @ 1080p)
    float spanX = frac(xPan * 1.5f) - 0.5f;
    float sag = spanX * spanX;
    float wireYs[4] = { 0.14f + 0.08f * sag, 0.19f + 0.10f * sag, 0.25f + 0.09f * sag, 0.31f + 0.11f * sag };
    [unroll]
    for (int w = 0; w < 4; ++w)
    {
        float distPx = abs(uv.y - wireYs[w]) * 1080.0f;
        float wireMask = 1.0f - smoothstep(0.55f, 1.35f, distPx);
        col = lerp(col, float3(0.07f, 0.08f, 0.10f), wireMask * 0.92f);
    }
    // Thin distant utility poles every span
    float poleDist = abs(frac(xPan * 1.5f + 0.5f) - 0.5f) * (1920.0f / 1.5f);
    if (uv.y >= 0.11f && uv.y < 0.62f && poleDist < 2.2f)
    {
        col = float3(0.18f, 0.16f, 0.15f);
    }

    // Multi-octave high-frequency layered foliage hills & canopy (y in [0.54, 1.0])
    float hillTop = 0.56f + 0.035f * sin(xPan * 11.0f) + 0.015f * cos(xPan * 29.0f);
    if (uv.y >= hillTop)
    {
        float n1 = ValueNoise(float2(xPan * 42.0f, uv.y * 42.0f));
        float n2 = ValueNoise(float2(xPan * 110.0f + 13.0f, uv.y * 110.0f));
        float n3 = ValueNoise(float2(xPan * 260.0f + 31.0f, uv.y * 260.0f));
        float leaves = 0.45f * n1 + 0.35f * n2 + 0.20f * n3;
        float leafLight = smoothstep(0.38f, 0.72f, leaves);
        float3 darkLeaf = float3(0.06f, 0.16f, 0.06f);
        float3 midLeaf  = float3(0.18f, 0.40f, 0.12f);
        float3 sunLeaf  = float3(0.46f, 0.68f, 0.22f);
        float3 foliage = lerp(darkLeaf, midLeaf, smoothstep(0.20f, 0.55f, leaves));
        foliage = lerp(foliage, sunLeaf, leafLight);
        // Fine dark twig veins
        float twig = 1.0f - smoothstep(0.02f, 0.08f, abs(ValueNoise(float2(xPan * 85.0f, uv.y * 95.0f)) - 0.5f));
        foliage = lerp(foliage, float3(0.10f, 0.09f, 0.07f), twig * 0.35f);
        float depthFade = saturate((uv.y - hillTop) * 2.5f);
        col = lerp(col * 0.35f + foliage * 0.65f, foliage, depthFade);
    }

    // Mid-distance thin chain-link / picket fence (y in [0.64, 0.84])
    if (uv.y >= 0.635f && uv.y <= 0.845f)
    {
        float picketDist = abs(frac(xPan * 72.0f) - 0.5f) * (1920.0f / 72.0f);
        float railTop = abs(uv.y - 0.675f) * 1080.0f;
        float railBot = abs(uv.y - 0.805f) * 1080.0f;
        // Diagonal mesh diamond wires inside fence band
        float diagA = abs(frac((xPan * 48.0f + (uv.y - 0.64f) * 28.0f)) - 0.5f);
        float diagB = abs(frac((xPan * 48.0f - (uv.y - 0.64f) * 28.0f)) - 0.5f);
        float meshPx = min(diagA, diagB) * 24.0f;
        float meshMask = (uv.y >= 0.65f && uv.y <= 0.83f) ? (1.0f - smoothstep(0.6f, 1.3f, meshPx)) : 0.0f;
        float postMask = 1.0f - smoothstep(1.2f, 2.1f, picketDist);
        float railMask = 1.0f - smoothstep(1.4f, 2.3f, min(railTop, railBot));
        float metal = saturate(max(max(postMask, railMask), meshMask * 0.72f));
        col = lerp(col, float3(0.76f, 0.79f, 0.83f), metal);
    }

    return saturate(col);
}

// ---------- Scenario 5: Aliasing Stress ----------
float DistPointToSeg(float2 p, float2 a, float2 b)
{
    float2 pa = p - a;
    float2 ba = b - a;
    float h = saturate(dot(pa, ba) / max(dot(ba, ba), 1e-6f));
    return length(pa - ba * h);
}

float2 ProjectPoint3D(float3 v, float aspect)
{
    float z = v.z + 3.4f;
    return float2((v.x / z) * 1.45f / aspect + 0.5f, (v.y / z) * 1.45f + 0.5f);
}

float3 EvalAliasingStressSample(float2 px, float2 res, float t, bool crispBinarySource)
{
    float2 uv = px / res;
    float aspect = res.x / res.y;
    float3 col = lerp(float3(0.06f, 0.08f, 0.12f), float3(0.11f, 0.15f, 0.22f), uv.y);

    // 1. Shallow-angle high-contrast diagonal silhouettes (7 deg, 14 deg, 22 deg)
    float angles[3] = { 0.122f, 0.244f, 0.384f }; // ~7, 14, 22 deg
    float bases[3]  = { 0.16f, 0.36f, 0.58f };
    float3 barCols[3] = { float3(0.95f, 0.96f, 0.98f), float3(0.96f, 0.76f, 0.22f), float3(0.28f, 0.85f, 0.96f) };
    [unroll]
    for (int k = 0; k < 3; ++k)
    {
        float yLine = bases[k] + (uv.x - 0.06f) * tan(angles[k]) + 0.018f * sin(t * 0.9f + (float)k);
        float dPx = abs(uv.y - yLine) * 1080.0f;
        float m = crispBinarySource ? (dPx < 1.35f ? 1.0f : 0.0f) : (1.0f - smoothstep(0.9f, 1.8f, dPx));
        if (uv.x >= 0.04f && uv.x <= 0.48f)
            col = lerp(col, barCols[k], m);

        // Filled sharp wedge silhouette directly below top band to test stair-step edge AA
        if (k == 0 && uv.x >= 0.04f && uv.x <= 0.48f)
        {
            float wedgeEdge = 0.72f + (uv.x - 0.04f) * 0.122f;
            float inside = crispBinarySource ? (uv.y >= wedgeEdge && uv.y < 0.88f ? 1.0f : 0.0f)
                                             : (smoothstep(wedgeEdge - 0.0012f, wedgeEdge + 0.0012f, uv.y) * (1.0f - smoothstep(0.878f, 0.882f, uv.y)));
            col = lerp(col, float3(0.90f, 0.92f, 0.96f), inside * 0.92f);
        }
    }

    // 2. Rotating thin 3D wireframe cube (analytical 12 edges in right half)
    float3 verts[8] = {
        float3(-0.62f, -0.62f, -0.62f), float3(0.62f, -0.62f, -0.62f),
        float3( 0.62f,  0.62f, -0.62f), float3(-0.62f, 0.62f, -0.62f),
        float3(-0.62f, -0.62f,  0.62f), float3(0.62f, -0.62f,  0.62f),
        float3( 0.62f,  0.62f,  0.62f), float3(-0.62f, 0.62f,  0.62f)
    };
    float2 p2[8];
    [unroll]
    for (int vi = 0; vi < 8; ++vi)
    {
        float3 vr = RotateX(RotateY(verts[vi], t * 0.75f), 0.48f + 0.18f * sin(t * 0.6f));
        p2[vi] = ProjectPoint3D(vr, aspect) + float2(0.22f, -0.04f);
    }
    int2 edges[12] = {
        int2(0,1), int2(1,2), int2(2,3), int2(3,0),
        int2(4,5), int2(5,6), int2(6,7), int2(7,4),
        int2(0,4), int2(1,5), int2(2,6), int2(3,7)
    };
    float minEdgePx = 100.0f;
    [unroll]
    for (int ei = 0; ei < 12; ++ei)
    {
        float2 a = p2[edges[ei].x] * float2(aspect, 1.0f);
        float2 b = p2[edges[ei].y] * float2(aspect, 1.0f);
        float d = DistPointToSeg(uv * float2(aspect, 1.0f), a, b) * 1080.0f;
        minEdgePx = min(minEdgePx, d);
    }
    // Thin inner octahedron edges
    float3 oct[6] = {
        float3(0.45f, 0, 0), float3(-0.45f, 0, 0),
        float3(0, 0.45f, 0), float3(0, -0.45f, 0),
        float3(0, 0, 0.45f), float3(0, 0, -0.45f)
    };
    float2 o2[6];
    [unroll]
    for (int oi = 0; oi < 6; ++oi)
    {
        float3 orot = RotateY(RotateX(oct[oi], t * 1.15f), -t * 0.8f);
        o2[oi] = ProjectPoint3D(orot, aspect) + float2(0.22f, -0.04f);
    }
    int2 oEdges[8] = {
        int2(0,2), int2(2,1), int2(1,3), int2(3,0),
        int2(4,2), int2(2,5), int2(5,3), int2(3,4)
    };
    float minOctPx = 100.0f;
    [unroll]
    for (int oe = 0; oe < 8; ++oe)
    {
        float d = DistPointToSeg(uv * float2(aspect, 1.0f), o2[oEdges[oe].x] * float2(aspect, 1.0f), o2[oEdges[oe].y] * float2(aspect, 1.0f)) * 1080.0f;
        minOctPx = min(minOctPx, d);
    }

    float wireCube = crispBinarySource ? (minEdgePx < 1.25f ? 1.0f : 0.0f) : (1.0f - smoothstep(0.85f, 1.65f, minEdgePx));
    float wireOct  = crispBinarySource ? (minOctPx < 1.15f ? 1.0f : 0.0f) : (1.0f - smoothstep(0.75f, 1.55f, minOctPx));
    col = lerp(col, float3(0.98f, 0.98f, 0.99f), wireCube);
    col = lerp(col, float3(0.32f, 0.92f, 0.62f), wireOct * 0.95f);

    // 3. Moving thin diagonal grating bottom-right
    if (uv.x >= 0.54f && uv.y >= 0.78f)
    {
        float phase = frac((uv.x * 26.0f + uv.y * 12.0f) - t * 0.85f);
        float bar = crispBinarySource ? (phase < 0.22f ? 1.0f : 0.0f) : (smoothstep(0.0f, 0.06f, phase) - smoothstep(0.18f, 0.24f, phase));
        col = lerp(float3(0.09f, 0.11f, 0.15f), float3(0.95f, 0.84f, 0.32f), bar);
    }

    return saturate(col);
}

float4 PSMain(VSOut input) : SV_Target
{
    float2 res = float2((float)gWidth, (float)gHeight);
    float2 px = input.pos.xy;
    float3 sum = float3(0.0f, 0.0f, 0.0f);
    float t = (float)(gFrameIdx % 600u) / 60.0f;

    if (gScenarioId == 0)
    {
        float tm = (float)gFrameIdx / 60.0f;
        sum += EvalMotionSample(px + float2(-0.25f, -0.25f), res, tm);
        sum += EvalMotionSample(px + float2( 0.25f, -0.25f), res, tm);
        sum += EvalMotionSample(px + float2(-0.25f,  0.25f), res, tm);
        sum += EvalMotionSample(px + float2( 0.25f,  0.25f), res, tm);
        sum *= 0.25f;
    }
    else if (gScenarioId == 1)
    {
        sum = Eval3DShapesSample(px, res, t);
    }
    else if (gScenarioId == 4)
    {
        sum += EvalDistantDetailSample(px + float2(-0.25f, -0.25f), res, t);
        sum += EvalDistantDetailSample(px + float2( 0.25f, -0.25f), res, t);
        sum += EvalDistantDetailSample(px + float2(-0.25f,  0.25f), res, t);
        sum += EvalDistantDetailSample(px + float2( 0.25f,  0.25f), res, t);
        sum *= 0.25f;
    }
    else
    {
        // Scenario 5: Aliasing Stress (2x2 SSAA at 1080p native, un-antialiased 1x point sample at 720p source)
        if (gWidth >= 1600u)
        {
            sum += EvalAliasingStressSample(px + float2(-0.25f, -0.25f), res, t, false);
            sum += EvalAliasingStressSample(px + float2( 0.25f, -0.25f), res, t, false);
            sum += EvalAliasingStressSample(px + float2(-0.25f,  0.25f), res, t, false);
            sum += EvalAliasingStressSample(px + float2( 0.25f,  0.25f), res, t, false);
            sum *= 0.25f;
        }
        else
        {
            sum = EvalAliasingStressSample(px, res, t, true);
        }
    }

    return float4(saturate(sum), 1.0f);
}
