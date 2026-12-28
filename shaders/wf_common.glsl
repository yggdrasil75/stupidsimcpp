#ifndef WF_COMMON_GLSL
#define WF_COMMON_GLSL

#define PI 3.14159265359
const float EPS  = 1e-8;
const float LARGE = 1e30;

const int MAX_TRANSPARENT_BOUNCES = 12;
const int MAX_VOLUMETRIC_BOUNCES  = 8;
const int MEDIUM_WALK_MAX = 256;
#define DDGI_RAYS 1024
const float DDGI_HYSTERESIS = 0.80;

///@brief A voxel or light box, in its frame
struct GPURenderData {
    vec3 position;
    float size;
    uint color;
    uint chromaticity;
    int  objectId;
    uint extent;
    uint frame;
};

vec3 unpackExtent(uint e) {
    return vec3(float((e & 0x3FFu) + 1u), float(((e >> 10) & 0x3FFu) + 1u), float(((e >> 20) & 0x3FFu) + 1u));
}

const uint EXTENT_STATIC_BIT = 1u << 30;
const uint EXTENT_REUSE_BIT  = 1u << 31;
bool extentIsStatic(uint e) { return (e & EXTENT_STATIC_BIT) != 0u; }
bool extentIsReusable(uint e) { return (e & EXTENT_REUSE_BIT) != 0u; }
vec3 ptBoundsMin(GPURenderData p) { return p.position - p.size * 0.5; }
vec3 ptBoundsMax(GPURenderData p) { return p.position + p.size * 0.5 + p.size * (unpackExtent(p.extent) - vec3(1.0)); }


struct PathHot {
    vec4 o_tmax;
    vec4 dir_rough;
    vec4 thp;
    vec4 rad;
    uvec4 u0;
    ivec4 i1;
};

struct PathHit {
    float t;
    uint  hitIndex;
    float misc;
    float pad;
    uint  neeSlot;
    float varLight;
    float varBsdf;
    float pad2;
};
const uint WF_NO_SLOT = 0xFFFFFFFFu;

#define PC_GET_BOUNCE(p) (int((p) & 0xFFu))
#define PC_GET_TRANS(p) (int(((p) >> 8u) & 0xFFu))
#define PC_GET_VOLUM(p) (int(((p) >> 16u) & 0xFFu))
#define PC_PACK(b,t,v) ((uint(b) & 0xFFu) | ((uint(t) & 0xFFu) << 8u) | ((uint(v) & 0xFFu) << 16u))

#define FLAG_SPECULAR 1
#define FLAG_HITFOUND 2
#define FLAG_ALIVE 4
#define HERO_SHIFT 5
#define HERO_MASK (3 << HERO_SHIFT)
#define HIT_CELL_SHIFT 8
#define GET_HIT_CELL(f) ((f) >> HIT_CELL_SHIFT)
#define SET_HIT_CELL(f, c) (((f) & 0xFF) | ((c) << HIT_CELL_SHIFT))
#define GET_HERO(f) (((f) & HERO_MASK) >> HERO_SHIFT)
#define SET_HERO(f, h) (((f) & ~HERO_MASK) | (((h) & 3) << HERO_SHIFT))

struct ShadowRay {
    vec4 o_tmax;
    vec3 dir;
    uint slot;
    vec3 contrib;
    uint lightIdx;
    vec3 thp;
    uint pad;
};

struct Counters {
    uint extendCount;
    uint shadeCount;
    uint shadowCount;
    uint nextExtendCount;
    uvec4 extendArgs;
    uvec4 shadeArgs;
    uvec4 shadowArgs;
};

layout(local_size_x = 64) in;

#define MAX_SKY_LIGHTS 2

layout(binding = 0) uniform CameraData {
    vec3 origin;
    float lodMinDist;
    vec3 dir;
    float invLodf;
    vec3 up;
    float minVisibility;
    vec3 right;
    float maxDist;
    vec3 skylight;
    float tanfovx;
    vec3 bgColor;
    float tanfovy;
    int width;
    int height;
    int maxBounces;
    int useLod;
    float invFogRange;
    uint frameCount;
    int skyWidth;
    int skyHeight;
    int currentSampleOffset;
    int dispatchSamples;
    int globalIllumination;
    uint nodeCount;
    uint pointCount;
    int tileOffsetX;
    int tileOffsetY;
    int emissiveCount;
    int targetSamples;
    int fogVolumeCount;
    int tileW;
    int tileH;
    int wcEnabled;
    uint wcCapacity;
    uint wcFrame;
    int wcMaxAge;
    int guideWidth;
    int guideHeight;
    vec3 viewOrigin;
    float pad0;
    vec3 ddgiOrigin;
    float ddgiEnabled;
    vec3 ddgiSpacing;
    float ddgiNormalBias;
    int ddgiProbesX;
    int ddgiProbesY;
    int ddgiProbesZ;
    int ddgiIrrRes;
    int ddgiDepthRes;
    float ddgiDepthSharpness;
    int ddgiScrollX;
    int ddgiScrollY;
    int ddgiScrollZ;
    int skyLightCount;
    int pixelListMode;
    int fogGridCells;
    vec4 skyLightDir[MAX_SKY_LIGHTS];
    vec4 skyLightE[MAX_SKY_LIGHTS];
    vec4 skyRotation;
    vec4 skyUp;
    vec4 skyEast;
    vec4 skyImpRotation;
    vec4 skyLightDisc[MAX_SKY_LIGHTS];
    vec3 ddgiFineOrigin;
    float ddgiFineEnabled;
    vec3 ddgiFineSpacing;
    float ddgiFineNormalBias;
    ivec3 ddgiFineScroll;
} cam;
bool adaptiveEnabled() { return cam.dispatchSamples >= cam.targetSamples; }

layout(std430, binding = 1) readonly buffer PointBuffer { GPURenderData points[]; };
layout(std430, binding = 3) readonly buffer SkyboxBuffer { vec4 skyPixels[]; };
layout(std430, binding = 4) readonly buffer LightBuffer { uint emissiveIndices[]; };

struct LightCluster {
    vec4 centerRadius;
    vec4 intensityReach;
    uint first;
    uint count;
    uint pad0;
    uint pad1;
};
layout(std430, binding = 32) readonly buffer LightClusterBuffer { LightCluster lightClusters[]; };
// Light grid: [0..2] origin, [3] cell size, [4..6] cells per axis (float bits / uints), then per
// cell (first, count) into the cluster lists that follow: the clusters whose reach touches the cell
layout(std430, binding = 33) readonly buffer LightGridBuffer { uint lightGrid[]; };
const uint LIGHT_GRID_HEADER = 8u;
const int LIGHT_GRID_SPLIT = 4;
const uint LIGHT_GRID_SPLIT_BIT = 0x80000000u;
layout(std430, binding = 34) readonly buffer LightClusterOfBuffer { uint lightClusterOf[]; };
layout(std430, binding = 28) readonly buffer SkyImportanceBuffer { float skyImp[]; };
const uint SKY_IMP_HEADER = 4u;
const float SKY_BOUNCE_LUM_CAP = 5.0;
layout(binding = 5) uniform accelerationStructureEXT tlas;
layout(std430, binding = 6) buffer OutputBuffer { float pixels[]; };
layout(std430, binding = 7) buffer AdaptiveBuffer { float adaptiveData[]; };
layout(std430, binding = 8) buffer PathHotBuffer { PathHot pathsHot[]; };
layout(std430, binding = 9)  buffer ExtendA { uint extendA[]; };
layout(std430, binding = 10) buffer ExtendB { uint extendB[]; };
layout(std430, binding = 11) buffer ShadeQ { uint shadeQueue[]; };
layout(std430, binding = 12) buffer ShadowQ { ShadowRay shadowQueue[]; };
layout(std430, binding = 13) buffer CounterBuf{ Counters ctr; };
layout(std430, binding = 14) buffer PathHitBuffer { PathHit pathsHit[]; };

layout(std430, binding = 30) readonly buffer GuideBuffer { float guide[]; };
const int GUIDE_STRIDE = 9;

bool guidedPaths() { return cam.pixelListMode == 0 && cam.guideWidth > 0; }

layout(std430, binding = 29) buffer ShadowLightBuffer { vec4 shadowLight[]; };

struct FogVolume {
    vec4 minB;
    vec4 maxB;
    vec4 scatter;
    vec4 absorb;
    vec4 shape;
    ivec4 grid;
};
layout(std430, binding = 16) readonly buffer FogVolumeBuffer { FogVolume fogVolumes[]; };

layout(std430, binding = 31) buffer FogLightBuffer { vec4 fogLight[]; };
const int FOG_GRID_VEC4S = 4;
const int FOG_GRID_HISTORY = 32;

layout(std430, binding = 18) buffer DDGIIrradianceBuffer { vec4 ddgiIrradiance[]; };
layout(std430, binding = 19) buffer DDGIDepthBuffer { vec2 ddgiDepth[]; };

#include "far_view.glsl"

struct ProbeGrid {
    vec3 origin;
    vec3 spacing;
    ivec3 scroll;
    float normalBias;
    int first;
};

ProbeGrid ddgiGrid(bool fine) {
    if (fine) return ProbeGrid(cam.ddgiFineOrigin, cam.ddgiFineSpacing, cam.ddgiFineScroll, cam.ddgiFineNormalBias, cam.ddgiProbesX * cam.ddgiProbesY * cam.ddgiProbesZ);
    return ProbeGrid(cam.ddgiOrigin, cam.ddgiSpacing, ivec3(cam.ddgiScrollX, cam.ddgiScrollY, cam.ddgiScrollZ), cam.ddgiNormalBias, 0);
}

int ddgiProbeIndex(ProbeGrid g, ivec3 c) {
    ivec3 n = ivec3(cam.ddgiProbesX, cam.ddgiProbesY, cam.ddgiProbesZ);
    ivec3 s = (((c + g.scroll) % n) + n) % n;
    return g.first + (s.z * cam.ddgiProbesY + s.y) * cam.ddgiProbesX + s.x;
}

float ddgiProbeKey(ProbeGrid g, ivec3 c) {
    ivec3 w = (c + g.scroll) & 255;
    return float(1 + (w.x | (w.y << 8) | (w.z << 16)));
}

vec3 ddgiProbePosition(ProbeGrid g, ivec3 c) {
    return g.origin + vec3(c) * g.spacing;
}

vec3 ddgiSampleIrradiance(int probe, vec3 dir) {
    vec2 uv = octEncode(dir) * float(cam.ddgiIrrRes - 1);
    ivec2 t = ivec2(clamp(uv, vec2(0.0), vec2(float(cam.ddgiIrrRes - 1))));
    int base = probe * cam.ddgiIrrRes * cam.ddgiIrrRes;
    return ddgiIrradiance[base + t.y * cam.ddgiIrrRes + t.x].rgb;
}

vec2 ddgiSampleDepth(int probe, vec3 dir) {
    vec2 uv = octEncode(dir) * float(cam.ddgiDepthRes - 1);
    ivec2 t = ivec2(clamp(uv, vec2(0.0), vec2(float(cam.ddgiDepthRes - 1))));
    int base = probe * cam.ddgiDepthRes * cam.ddgiDepthRes;
    return ddgiDepth[base + t.y * cam.ddgiDepthRes + t.x];
}

vec3 ddgiIrradianceIn(ProbeGrid g, vec3 p, vec3 n, vec3 viewDir) {
    if (cam.ddgiProbesX <= 0 || cam.ddgiProbesY <= 0 || cam.ddgiProbesZ <= 0) return vec3(0.0);

    vec3 biased = p + (-viewDir) * g.normalBias;

    vec3 grid = (biased - g.origin) / g.spacing;
    ivec3 baseCell = ivec3(floor(grid));
    vec3 frac = grid - vec3(baseCell);

    ivec3 maxCell = ivec3(cam.ddgiProbesX, cam.ddgiProbesY, cam.ddgiProbesZ) - 1;
    if (any(lessThan(baseCell, ivec3(-1))) || any(greaterThan(baseCell, maxCell))) return vec3(0.0);

    vec3 sum = vec3(0.0);
    float wSum = 0.0;

    for (int i = 0; i < 8; ++i) {
        ivec3 offs = ivec3(i & 1, (i >> 1) & 1, (i >> 2) & 1);
        ivec3 c = clamp(baseCell + offs, ivec3(0), maxCell);
        vec3 probePos = ddgiProbePosition(g, c);
        vec3 toProbe = probePos - biased;
        float dist = length(toProbe);
        vec3 dirToProbe = (dist > 1e-6) ? (toProbe / dist) : n;

        vec3 tri = mix(1.0 - frac, frac, vec3(offs));
        float w = tri.x * tri.y * tri.z;

        float ndl = dot(n, dirToProbe);
        w *= max(0.0, (ndl + 1.0) * 0.5);

        vec2 md = ddgiSampleDepth(ddgiProbeIndex(g, c), -dirToProbe);
        float mean = md.x;
        float variance = abs(md.x * md.x - md.y);
        if (dist > mean) {
            float d = dist - mean;
            float cheb = variance / (variance + d * d);
            cheb = max(cheb * cheb * cheb, 0.0);
            w *= cheb;
        }

        if (w < 1e-4) continue;
        if (ddgiIrradiance[ddgiProbeIndex(g, c) * cam.ddgiIrrRes * cam.ddgiIrrRes].a != ddgiProbeKey(g, c)) continue;
        sum += ddgiSampleIrradiance(ddgiProbeIndex(g, c), n) * w;
        wSum += w;
    }

    if (wSum <= 0.0) return vec3(0.0);
    return sum / wSum;
}

vec3 ddgiIrradianceAt(vec3 p, vec3 n, vec3 viewDir) {
    bool fine = false;
    if (cam.ddgiFineEnabled != 0.0) {
        vec3 at = (p - cam.ddgiFineOrigin) / cam.ddgiFineSpacing;
        fine = all(greaterThanEqual(at, vec3(0.0))) && all(lessThanEqual(at, vec3(cam.ddgiProbesX, cam.ddgiProbesY, cam.ddgiProbesZ) - 1.0));
    }
    return ddgiIrradianceIn(ddgiGrid(fine), p, n, viewDir);
}



layout(push_constant) uniform PC {
    int parity;
    int stage;
    int sampleIndex;
    int pad;
} pc;

vec3 unpackRGB8(uint c) {
    return vec3(float(c & 0xFF) / 255.0, float((c >> 8) & 0xFF) / 255.0, float((c >> 16) & 0xFF) / 255.0);
}

vec4 unpackRGBA8(uint c) {
    return vec4(float(c & 0xFF) / 255.0, float((c >> 8) & 0xFF) / 255.0, float((c >> 16) & 0xFF) / 255.0, float((c >> 24) & 0xFF) / 255.0);
}

vec3 srgbToLinear(vec3 c) {
    return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), greaterThan(c, vec3(0.04045)));
}

vec4 unpackAlbedo(uint c) {
    vec4 v = unpackRGBA8(c);
    return vec4(srgbToLinear(v.rgb), v.a);
}

vec3 unpackRGB9E5(uint c) {
    if (c == 0u) return vec3(0.0);
    int e = int(c >> 27) - 15;
    float scale = exp2(float(e - 9));
    float r = float(c & 0x1FFu) * scale;
    float g = float((c >> 9) & 0x1FFu) * scale;
    float b = float((c >> 18) & 0x1FFu) * scale;
    return vec3(r, g, b);
}


void unpackMaterial(uint m, out float roughness, out float metallic) {
    roughness = float(m & 0xFF) / 255.0;
    metallic  = float((m >> 8) & 0xFF) / 255.0;
}

vec3 translucentColor(uint props, vec3 albedo) {
    float strength = float(props >> 24u) / 255.0;
    if (strength == 0.0) return vec3(0.0);
    return strength * min(albedo * sqrt(albedo / max(1e-4, max(albedo.r, max(albedo.g, albedo.b)))), vec3(1.0) - albedo);
}

vec3 sheenAt(uint props, vec3 albedo, float VdotH) {
    return albedo * (float((props >> 16) & 0xFFu) / 255.0 * pow(1.0 - min(1.0, VdotH), 5.0) / max(1e-4, max(albedo.r, max(albedo.g, albedo.b))));
}

float heroIor(vec3 iors, int hero) { return hero == 1 ? iors.r : hero == 3 ? iors.b : iors.g; }

vec3 heroMask(int hero) {
    if (hero == 1) return vec3(1.0, 0.0, 0.0);
    if (hero == 2) return vec3(0.0, 1.0, 0.0);
    if (hero == 3) return vec3(0.0, 0.0, 1.0);
    return vec3(1.0, 1.0, 1.0);
}

bool isInvalid(float v) { return isnan(v) || isinf(v); }
bool isInvalid(vec3 v)  { return any(isnan(v)) || any(isinf(v)); }

vec3 safe_invDir(vec3 d) {
    return vec3(
        abs(d.x) < EPS ? (d.x < 0.0 ? -LARGE : LARGE) : 1.0 / d.x,
        abs(d.y) < EPS ? (d.y < 0.0 ? -LARGE : LARGE) : 1.0 / d.y,
        abs(d.z) < EPS ? (d.z < 0.0 ? -LARGE : LARGE) : 1.0 / d.z);
}

uint pcg_hash(uint seed) {
    uint state = seed * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float nextFloat(inout uint state) {
    if (state == 0u) state = 123456789u;
    state ^= state << 13u;
    state ^= state >> 17u;
    state ^= state << 5u;
    return float(pcg_hash(state) >> 8u) / 16777216.0;
}

// fog density and transmittance (needs pcg_hash, cam.frameCount, cam.fogVolumeCount, fogVolumes)
#include "fog_common.glsl"

float smith(float cost, float alpha2) {
    float cost2 = cost * cost;
    float tanT2 = (1.0 - cost2) / max(1e-5, cost2);
    if (tanT2 <= 0.0) return 1.0;
    return 2.0 / (1.0 + sqrt(1.0 + alpha2 * tanT2));
}

float ggxD(float NdotH, float alpha2) {
    float d = (NdotH * NdotH) * (alpha2 - 1.0) + 1.0;
    return alpha2 / max(1e-12, PI * d * d);
}

void branchlessONB(vec3 n, out vec3 t, out vec3 b) {
    float s = (n.z >= 0.0) ? 1.0 : -1.0;
    float a = -1.0 / (s + n.z);
    float ab = n.x * n.y * a;
    t = vec3(1.0 + s * n.x * n.x * a, s * ab, -s * n.x);
    b = vec3(ab, s + n.y * n.y * a, -n.y);
}

vec3 sampleGGXVNDFLocal(vec3 Ve, float alpha, float u1, float u2) {
    vec3 Vh = normalize(vec3(alpha * Ve.x, alpha * Ve.y, Ve.z));
    float phi = 2.0 * PI * u1;
    float z = fma(1.0 - u2, 1.0 + Vh.z, -Vh.z);
    float sinTheta = sqrt(clamp(1.0 - z * z, 0.0, 1.0));
    vec3 c = vec3(sinTheta * cos(phi), sinTheta * sin(phi), z);
    vec3 Nh = c + Vh;
    return normalize(vec3(alpha * Nh.x, alpha * Nh.y, Nh.z));
}

float vndfReflectPdf(float NdotV, float NdotH, float alpha2) {
    return smith(NdotV, alpha2) * ggxD(NdotH, alpha2) / max(1e-6, 4.0 * NdotV);
}

float bsdfPdfW(vec3 N, vec3 V, vec3 L, float alpha2, float pspec, float pdiff) {
    float NdotL = dot(N, L);
    if (NdotL <= 0.0) return 0.0;
    float NdotV = max(1e-4, dot(N, V));
    vec3 H = normalize(V + L);
    float NdotH = max(0.0, dot(N, H));
    float pdfSpec = vndfReflectPdf(NdotV, NdotH, alpha2);
    float pdfDiff = NdotL / PI;
    return pspec * pdfSpec + pdiff * pdfDiff;
}

float misWeight(float a, float b) {
    return (a <= 0.0) ? 0.0 : a / (a + b);
}

#define RESTIR_VARIANCE_AWARE_MIS 1

float misWeightVA(float pA, float vA, float pB, float vB) {
#if RESTIR_VARIANCE_AWARE_MIS
    if (pA <= 0.0) return 0.0;
    if (pB <= 0.0) return 1.0;
    float vFloor = max(max(vA, vB) * 1e-3, 1e-8);
    float a = pA / max(vA, vFloor);
    float b = pB / max(vB, vFloor);
    float wVA = a / (a + b);
    float wBal = misWeight(pA, pB);
    const float VA_TRUST = 0.5;
    return mix(wBal, wVA, VA_TRUST);
#else
    return misWeight(pA, pB);
#endif
}

#include "noise.glsl"
#include "sky.glsl"

///@brief Whether the sky's sampling distribution is there and the sky has any light
bool skyImpEnabled() {
    return cam.globalIllumination == 1 && skyImp.length() > int(SKY_IMP_HEADER) && skyImp[0] > 0.5;
}

///@brief Whether d lies inside the disc of a lit sky body (sampled as a sky light, not as sky)
bool inSkyLightDisc(vec3 d) {
    for (int i = 0; i < cam.skyLightCount; ++i)
        if (dot(d, cam.skyLightDir[i].xyz) >= cam.skyLightDir[i].w) return true;
    return false;
}

///@brief The sky's light along d as seen after a bounce: capped luminance, lit bodies' discs dark
vec3 skyRadiance(vec3 d) {
    if (inSkyLightDisc(d)) return vec3(0.0);
    vec3 c = sampleSkybox(d);
    float lum = dot(c, vec3(0.2126, 0.7152, 0.0722));
    return lum > SKY_BOUNCE_LUM_CAP ? c * (SKY_BOUNCE_LUM_CAP / lum) : c;
}

///@brief The chance a surface samples the sky bodies rather than the sky: both share one shadow
///       ray per hit, split by how much light each brings to an open surface
float skyBodyChance() {
    if (cam.skyLightCount <= 0) return 0.0;
    if (!skyImpEnabled()) return 1.0;
    float bodies = 0.0;
    for (int i = 0; i < cam.skyLightCount; ++i) bodies += dot(cam.skyLightE[i].rgb, vec3(0.2126, 0.7152, 0.0722));
    float sky = skyImp[3];
    return bodies + sky > 0.0 ? clamp(bodies / (bodies + sky), 0.05, 0.95) : 0.5;
}

///@brief The density (per solid angle) of skyImpSample drawing d
float skyImpPdf(vec3 d) {
    d = skyTurn(cam.skyImpRotation, d);
    int gw = int(skyImp[1]), gh = int(skyImp[2]);
    float u = clamp(0.5 + atan(d.z, d.x) / (2.0 * PI), 0.0, 0.99999);
    float v = clamp(0.5 - asin(clamp(d.y, -1.0, 1.0)) / PI, 0.0, 0.99999);
    int cx = int(u * float(gw)), cy = int(v * float(gh));
    uint row = SKY_IMP_HEADER + uint(cy);
    uint col = SKY_IMP_HEADER + uint(gh + 1) + uint(cy) * uint(gw + 1) + uint(cx);
    float pCell = (skyImp[row + 1u] - skyImp[row]) * (skyImp[col + 1u] - skyImp[col]);
    float cosLat = sqrt(max(0.0, 1.0 - d.y * d.y));
    // uniform in (u, v) inside the cell: density gw * gh per unit uv, 2 pi^2 cos(lat) sr per unit uv
    return pCell * float(gw * gh) / max(1e-6, 2.0 * PI * PI * cosLat);
}

///@brief Draws a sky direction in proportion to the sky's light (cell by its CDFs, then uniform in it)
///@param d Receives the direction
///@return Its density per solid angle
float skyImpSample(float u1, float u2, float u3, float u4, out vec3 d) {
    int gw = int(skyImp[1]), gh = int(skyImp[2]);
    // row: last entry of the row CDF at or below u1
    int lo = 0, hi = gh;
    while (hi - lo > 1) {
        int mid = (lo + hi) >> 1;
        if (skyImp[SKY_IMP_HEADER + uint(mid)] <= u1) lo = mid; else hi = mid;
    }
    int cy = lo;
    uint colBase = SKY_IMP_HEADER + uint(gh + 1) + uint(cy) * uint(gw + 1);
    lo = 0; hi = gw;
    while (hi - lo > 1) {
        int mid = (lo + hi) >> 1;
        if (skyImp[colBase + uint(mid)] <= u2) lo = mid; else hi = mid;
    }
    int cx = lo;
    float u = (float(cx) + u3) / float(gw);
    float v = (float(cy) + u4) / float(gh);
    float theta = (u - 0.5) * 2.0 * PI, phi = (0.5 - v) * PI;
    d = skyTurn(vec4(-cam.skyImpRotation.xyz, cam.skyImpRotation.w), vec3(cos(theta) * cos(phi), sin(phi), sin(theta) * cos(phi)));
    float pCell = (skyImp[SKY_IMP_HEADER + uint(cy) + 1u] - skyImp[SKY_IMP_HEADER + uint(cy)])
                * (skyImp[colBase + uint(cx) + 1u] - skyImp[colBase + uint(cx)]);
    return pCell * float(gw * gh) / max(1e-6, 2.0 * PI * PI * cos(phi));
}

///@brief Density of a sky sample at a surface with normal n: skyImpSample's draws below the surface
///       are mirrored above it (half of them would otherwise be wasted), so a direction can come
///       from itself or from its mirror image
float skyImpPdfAbove(vec3 d, vec3 n) {
    return skyImpPdf(d) + skyImpPdf(reflect(d, n));
}

///@brief Picks a sky light in proportion to its light
///@param chance Receives the chance it had
int pickSkyLight(float u, out float chance) {
    float total = 0.0;
    for (int i = 0; i < cam.skyLightCount; ++i) total += dot(cam.skyLightE[i].rgb, vec3(0.2126, 0.7152, 0.0722));
    int last = cam.skyLightCount - 1;
    for (int i = 0; i < last; ++i) {
        chance = dot(cam.skyLightE[i].rgb, vec3(0.2126, 0.7152, 0.0722)) / total;
        if (u < chance) return i;
        u -= chance;
    }
    chance = last == 0 ? 1.0 : dot(cam.skyLightE[last].rgb, vec3(0.2126, 0.7152, 0.0722)) / total;
    return last;
}

///@brief A direction toward sky light i, uniform over its disc
///@param L Receives the direction
///@return The light's irradiance: radiance over its pdf, which is the same for every point of a
///        uniformly bright disc, so a sample's contribution is E * BRDF * cos
vec3 sampleSkyLight(int i, float u1, float u2, out vec3 L) {
    vec4 d = cam.skyLightDir[i];
    float cosT = mix(1.0, d.w, u1);
    float sinT = sqrt(max(0.0, 1.0 - cosT * cosT));
    float phi = 2.0 * PI * u2;
    vec3 tang, bitang;
    branchlessONB(d.xyz, tang, bitang);
    L = normalize(tang * (sinT * cos(phi)) + bitang * (sinT * sin(phi)) + d.xyz * cosT);
    return cam.skyLightE[i].rgb;
}

///@brief Henyey-Greenstein phase function, per steradian
///@param cosT Cosine between the direction light travels in and the direction it leaves in
float phaseHG(float cosT, float g) {
    float d = 1.0 + g * g - 2.0 * g * cosT;
    return (1.0 - g * g) / (4.0 * PI * d * sqrt(max(d, 1e-6)));
}

///@brief Light grid cell of fog volume fv that holds x (clamped into the volume)
int fogCellAt(FogVolume fv, vec3 x) {
    ivec3 d = fv.grid.xyz;
    vec3 f = (x - fv.minB.xyz) / max(fv.maxB.xyz - fv.minB.xyz, vec3(1e-4)) * vec3(d);
    ivec3 c = clamp(ivec3(floor(f)), ivec3(0), d - 1);
    return fv.grid.w + (c.z * d.y + c.y) * d.x + c.x;
}

///@brief Light a light grid cell's fog scatters along rd, per unit of scattering coefficient: the
///       sky bodies through the cell's transmittance to them, weighted by the phase function, and
///       the cell's sky and bounced light (taken as arriving evenly from all sides)
///@param copy Which of the grid's two copies to read
vec3 fogInScatter(FogVolume fv, int cell, uint copy, vec3 rd) {
    uint b = (copy * uint(cam.fogGridCells) + uint(cell)) * uint(FOG_GRID_VEC4S);
    vec4 sun = fogLight[b];
    if (sun.w <= 0.0) return vec3(0.0);   // no sample yet (or the cell is inside geometry)
    vec3 L = fogLight[b + 2u].rgb;
    if (cam.skyLightCount > 0) L += cam.skyLightE[0].rgb * phaseHG(dot(rd, cam.skyLightDir[0].xyz), fv.maxB.w) * sun.rgb;
    if (cam.skyLightCount > 1) L += cam.skyLightE[1].rgb * phaseHG(dot(rd, cam.skyLightDir[1].xyz), fv.maxB.w) * fogLight[b + 1u].rgb;
    return L;
}

///@brief Marches the fog volumes along a segment through their light grids: the light they
///       scatter toward the segment's start, and their transmittance over it. Volumes are taken
///       nearest first (overlapping ones as if one followed the other). Each step reads one cell,
///       picked at a random offset of up to half a cell (on average, trilinear interpolation)
///@param tMax     Segment length
///@param seed     Varies the step jitter and cell offsets
///@param maxSteps Most steps per volume (at least one per cell otherwise)
///@param copy     Which of the grid's two copies to read
///@param gridDensity Take the density from the cells (their average) instead of evaluating the
///                   wisps' noise at every step: cheaper, softer wisps
///@param transmittance Transmittance over the segment
vec3 fogMarch(vec3 ro, vec3 rd, vec3 invD, float tMax, uint seed, int maxSteps, uint copy, bool gridDensity,
              out vec3 transmittance) {
    vec3 L = vec3(0.0);
    vec3 T = vec3(1.0);
    float lastT0 = -1.0;
    int lastI = -1;
    for (int pass = 0; pass < cam.fogVolumeCount; ++pass) {
        // next volume along the ray
        int vi = -1;
        float v0 = 0.0, v1 = 0.0;
        for (int i = 0; i < cam.fogVolumeCount; ++i) {
            float a, b;
            if (!fogClip(ro, invD, tMax, fogVolumes[i].minB, fogVolumes[i].maxB, a, b)) continue;
            bool after = a > lastT0 || (a == lastT0 && i > lastI);
            if (after && (vi < 0 || a < v0)) { vi = i; v0 = a; v1 = b; }
        }
        if (vi < 0) break;
        lastT0 = v0;
        lastI = vi;
        FogVolume fv = fogVolumes[vi];
        vec3 sigma_s = fv.minB.w * fv.scatter.rgb;
        vec3 sigma_t = fv.minB.w * (fv.scatter.rgb + fv.absorb.rgb);
        if (max(sigma_t.x, max(sigma_t.y, sigma_t.z)) <= 1e-6) continue;
        vec3 cellSize = (fv.maxB.xyz - fv.minB.xyz) / vec3(fv.grid.xyz);
        float cellLen = max(min(cellSize.x, min(cellSize.y, cellSize.z)), 1e-3);
        int n = clamp(int(ceil((v1 - v0) / cellLen)), 1, maxSteps);
        float h = (v1 - v0) / float(n);
        bool even = fogUniform(fv);
        uint js = pcg_hash(seed + uint(vi) * 7919u);
        float jitter = float(js >> 8) / 16777216.0;
        for (int k = 0; k < n; ++k) {
            vec3 x = ro + rd * (v0 + (float(k) + jitter) * h);
            js = pcg_hash(js);
            vec3 o = (vec3(float(js & 1023u), float((js >> 10) & 1023u), float((js >> 20) & 1023u)) / 1023.0 - 0.5) * cellSize;
            int cell = fogCellAt(fv, x + o);
            // a cell that holds nothing (inside geometry, or no sample yet): the point's own cell
            if (fogLight[(copy * uint(cam.fogGridCells) + uint(cell)) * uint(FOG_GRID_VEC4S)].w <= 0.0) cell = fogCellAt(fv, x);
            float s = 1.0;
            if (!even) {
                if (gridDensity) s = fogLight[(copy * uint(cam.fogGridCells) + uint(cell)) * uint(FOG_GRID_VEC4S) + 3u].w;
                else s = fogShape(fv, x);
            }
            if (s <= 0.0) continue;
            vec3 Lin = fogInScatter(fv, cell, copy, rd);
            vec3 st = sigma_t * s;
            vec3 a = exp(-st * h);
            // what the step scatters toward the start, as if the fog were even across it
            L += T * sigma_s * s * Lin * (vec3(1.0) - a) / max(st, vec3(1e-6));
            T *= a;
        }
    }
    transmittance = T;
    return L;
}

const int FOG_SHADOW_STEPS = 16;   // most cells read per shaped fog volume by fogTransmittanceGrid

///@brief Transmittance through the fog volumes along a segment, with shaped volumes' density read
///       from the light grid's cells (their average) instead of evaluating the wisps' noise: what
///       shadow rays use. Even volumes are exact; without a grid it falls back to fogTransmittance
vec3 fogTransmittanceGrid(vec3 ro, vec3 rd, vec3 invD, float dist, uint seed) {
    if (cam.fogGridCells <= 0) return fogTransmittance(ro, rd, invD, dist, seed);
    const uint copy = cam.frameCount & 1u;
    vec3 tau = vec3(0.0);
    for (int i = 0; i < cam.fogVolumeCount; ++i) {
        FogVolume fv = fogVolumes[i];
        float t0, t1;
        if (!fogClip(ro, invD, dist, fv.minB, fv.maxB, t0, t1)) continue;
        vec3 sigma_t = fv.minB.w * (fv.scatter.rgb + fv.absorb.rgb);
        if (fogUniform(fv)) {
            tau += sigma_t * (t1 - t0);
            continue;
        }
        vec3 cellSize = (fv.maxB.xyz - fv.minB.xyz) / vec3(fv.grid.xyz);
        float cellLen = max(min(cellSize.x, min(cellSize.y, cellSize.z)), 1e-3);
        int n = clamp(int(ceil((t1 - t0) / cellLen)), 1, FOG_SHADOW_STEPS);
        float h = (t1 - t0) / float(n);
        float jitter = float(pcg_hash(seed + uint(i) * 7919u) >> 8) / 16777216.0;
        float s = 0.0;
        for (int k = 0; k < n; ++k) {
            int cell = fogCellAt(fv, ro + rd * (t0 + (float(k) + jitter) * h));
            uint gb = (copy * uint(cam.fogGridCells) + uint(cell)) * uint(FOG_GRID_VEC4S);
            s += fogLight[gb].w > 0.0 ? fogLight[gb + 3u].w : 1.0;   // no sample yet: as if dense
        }
        tau += sigma_t * (s * h);
    }
    return exp(-tau);
}

const int FOG_GLOW_STEPS = 8;   // angle steps of the glow integral (within ~3% of the exact value)

///@brief Glow of the local lights in the fog: the light each cluster sends into the fog volumes
///       the segment crosses, scattered toward the segment's start. Per cluster whose reach
///       sphere the segment passes through, the single-scattering integral along the segment is
///       taken over the angle seen from the light (t = tc + h tan(angle), so dt / distance^2 =
///       d angle / h): smooth in that variable, so a few steps carry the phase function's forward
///       glow and the fog's absorption on both legs. Shadows come from the fog light grid (each
///       cell's visibility to its strongest cluster); the fog in front of a volume is left out
///@param tMax Segment length
vec3 fogLocalGlow(vec3 ro, vec3 rd, vec3 invD, float tMax) {
    vec3 L = vec3(0.0);
    if (cam.emissiveCount <= 0) return L;
    for (int v = 0; v < cam.fogVolumeCount; ++v) {
        FogVolume fv = fogVolumes[v];
        float a, b;
        if (!fogClip(ro, invD, tMax, fv.minB, fv.maxB, a, b)) continue;
        vec3 sigma_s = fv.minB.w * fv.scatter.rgb;
        vec3 sigma_t = fv.minB.w * (fv.scatter.rgb + fv.absorb.rgb);
        for (int c = 0; c < lightClusters.length(); ++c) {
            LightCluster lc = lightClusters[c];
            float reach = lc.intensityReach.w;
            if (lc.count == 0u || reach <= 0.0) continue;
            vec3 w = lc.centerRadius.xyz - ro;
            float tc = dot(w, rd);
            float h2 = max(dot(w, w) - tc * tc, 0.0);
            if (h2 >= reach * reach) continue;
            float halfChord = sqrt(reach * reach - h2);
            float s0 = max(a, tc - halfChord);
            float s1 = min(b, tc + halfChord);
            if (s1 <= s0) continue;
            float h = max(sqrt(h2), lc.centerRadius.w);   // off the light's own volume
            float th0 = atan((s0 - tc) / h);
            float th1 = atan((s1 - tc) / h);
            float dth = (th1 - th0) / float(FOG_GLOW_STEPS);
            vec3 sum = vec3(0.0);
            for (int k = 0; k < FOG_GLOW_STEPS; ++k) {
                float th = th0 + (float(k) + 0.5) * dth;
                float t = tc + h * tan(th);
                float toLight = h / cos(th);
                // light travelling toward the start scatters forward: cos = -sin(angle)
                float step = phaseHG(-sin(th), fv.maxB.w);
                // shadows: the fog light grid cell's visibility, where this is its strongest cluster
                if (cam.fogGridCells > 0) {
                    uint gb = ((cam.frameCount & 1u) * uint(cam.fogGridCells) + uint(fogCellAt(fv, ro + rd * t))) * uint(FOG_GRID_VEC4S);
                    vec4 lv = fogLight[gb + 3u];
                    if (fogLight[gb].w > 0.0 && uint(lv.y + 0.5) == uint(c) + 1u) step *= lv.x;
                }
                sum += exp(-sigma_t * (toLight + (t - a))) * step;
            }
            float shape = fogUniform(fv) ? 1.0 : fogShape(fv, ro + rd * clamp(tc, s0, s1));
            L += sigma_s * shape * lc.intensityReach.rgb * sum * (dth / h);
        }
    }
    return L;
}

///@brief A new travel direction from Henyey-Greenstein scattering about the incoming one
vec3 sampleHG(vec3 dirIn, float g, float u1, float u2) {
    float cosT;
    if (abs(g) < 1e-3) {
        cosT = 1.0 - 2.0 * u1;
    } else {
        float s = (1.0 - g * g) / (1.0 - g + 2.0 * g * u1);
        cosT = (1.0 + g * g - s * s) / (2.0 * g);
    }
    float sinT = sqrt(max(0.0, 1.0 - cosT * cosT));
    float phi = 2.0 * PI * u2;
    vec3 tang, bitang;
    branchlessONB(dirIn, tang, bitang);
    return normalize(tang * (sinT * cos(phi)) + bitang * (sinT * sin(phi)) + dirIn * cosT);
}

vec3 sampleCosHemisphere(vec3 N, float r1, float r2, out float pdfW) {
    float phi = 2.0 * PI * r1;
    float cosT = sqrt(max(0.0, 1.0 - r2));
    float sinT = sqrt(r2);
    vec3 up = abs(N.z) < 0.999 ? vec3(0, 0, 1) : vec3(1, 0, 0);
    vec3 tang = normalize(cross(up, N));
    vec3 bitang = cross(N, tang);
    vec3 d = tang * (sinT * cos(phi)) + bitang * (sinT * sin(phi)) + N * cosT;
    pdfW = cosT / PI;
    return normalize(d);
}

const uint WC_TICK_STRIDE = 1024u;
uint wcTick() {
    return cam.wcFrame * WC_TICK_STRIDE + uint(clamp(pc.sampleIndex, 0, int(WC_TICK_STRIDE) - 1));
}

#define BRICK_BINDING_BASE 22
#define BRICK_INFO_BINDING 35
#define FRAME_BINDING 36
#include "brick_common.glsl"

///@param refPoint In the light's frame
void lightDominantFace(GPURenderData lp, vec3 refPoint, out int axis, out float sgn) {
    vec3 bMin = ptBoundsMin(lp);
    vec3 bMax = ptBoundsMax(lp);
    vec3 ext  = max(bMax - bMin, vec3(1e-6));
    vec3 d    = refPoint - (bMin + bMax) * 0.5;
    vec3 ad = abs(d) / ext;
    axis = (ad.x >= ad.y && ad.x >= ad.z) ? 0 : ((ad.y >= ad.z) ? 1 : 2);
    sgn  = (d[axis] >= 0.0) ? 1.0 : -1.0;
}

void lightSampleFace(GPURenderData lp, vec3 refPoint, float u1, float u2,
                     out vec3 pos, out vec3 nrm, out float area) {
    refPoint = toLocal(lp.frame, refPoint);
    vec3 bMin = ptBoundsMin(lp);
    vec3 bMax = ptBoundsMax(lp);
    vec3 ext  = max(bMax - bMin, vec3(1e-6));
    int axis;
    float sgn;
    lightDominantFace(lp, refPoint, axis, sgn);
    int a1 = (axis + 1) % 3;
    int a2 = (axis + 2) % 3;

    nrm = vec3(0.0);
    nrm[axis] = sgn;
    pos = vec3(0.0);
    pos[axis] = (sgn > 0.0) ? bMax[axis] : bMin[axis];
    pos[a1] = bMin[a1] + u1 * ext[a1];
    pos[a2] = bMin[a2] + u2 * ext[a2];
    area = max(ext[a1] * ext[a2], 1e-12);
    pos = toView(lp.frame, pos);
    nrm = turnToView(lp.frame, nrm);
}

float lightFaceArea(GPURenderData lp, vec3 refPoint, out vec3 nrm) {
    refPoint = toLocal(lp.frame, refPoint);
    vec3 bMin = ptBoundsMin(lp);
    vec3 bMax = ptBoundsMax(lp);
    vec3 ext  = max(bMax - bMin, vec3(1e-6));
    int axis;
    float sgn;
    lightDominantFace(lp, refPoint, axis, sgn);
    nrm = vec3(0.0);
    nrm[axis] = sgn;
    nrm = turnToView(lp.frame, nrm);
    return max(ext[(axis + 1) % 3] * ext[(axis + 2) % 3], 1e-12);
}

uint lightProxyIndexAt(vec3 p, GPURenderData cell) {
    const float eps = cell.size * 0.01;
    uint frame = NO_FRAME;
    vec3 q = p;
    for (int c = 0; c < lightClusters.length(); ++c) {
        LightCluster lc = lightClusters[c];
        if (lc.count == 0u || distance(p, lc.centerRadius.xyz) > lc.centerRadius.w + cell.size) continue;
        for (uint m = 0u; m < lc.count; ++m) {
            uint idx = emissiveIndices[lc.first + m];
            GPURenderData lp = points[idx];
            if (lp.objectId != cell.objectId) continue;
            if (lp.frame != frame) {
                frame = lp.frame;
                q = toLocal(frame, p);
            }
            if (all(greaterThanEqual(q, ptBoundsMin(lp) - vec3(eps))) && all(lessThanEqual(q, ptBoundsMax(lp) + vec3(eps)))) return idx;
        }
    }
    return 0xFFFFFFFFu;
}

///@brief The light grid cell holding x: its first entry in lightGrid and how many clusters reach
///       it (0: none, so light sampling there is skipped)
uvec2 lightCellAt(vec3 x) {
    if (cam.emissiveCount <= 0 || lightGrid.length() <= int(LIGHT_GRID_HEADER)) return uvec2(0u);
    float cell = uintBitsToFloat(lightGrid[3]);
    if (cell <= 0.0) return uvec2(0u);
    vec3 o = vec3(uintBitsToFloat(lightGrid[0]), uintBitsToFloat(lightGrid[1]), uintBitsToFloat(lightGrid[2]));
    ivec3 d = ivec3(int(lightGrid[4]), int(lightGrid[5]), int(lightGrid[6]));
    ivec3 c = ivec3(floor((x - o) / cell));
    if (any(lessThan(c, ivec3(0))) || any(greaterThanEqual(c, d))) return uvec2(0u);
    uint i = LIGHT_GRID_HEADER + uint((c.z * d.y + c.y) * d.x + c.x) * 2u;
    while ((lightGrid[i + 1u] & LIGHT_GRID_SPLIT_BIT) != 0u) {
        o += vec3(c) * cell;
        cell /= float(LIGHT_GRID_SPLIT);
        c = clamp(ivec3(floor((x - o) / cell)), ivec3(0), ivec3(LIGHT_GRID_SPLIT - 1));
        i = lightGrid[i] + uint((c.z * LIGHT_GRID_SPLIT + c.y) * LIGHT_GRID_SPLIT + c.x) * 2u;
    }
    return uvec2(lightGrid[i], lightGrid[i + 1u]);
}

///@brief Probability that light sampling with cell list `cell` picks light proxy lightIdx: a
///       cluster uniformly from the list, then a member uniformly (0 when its cluster is not listed)
float lightSelectPdf(uvec2 cell, uint lightIdx) {
    if (cell.y == 0u || lightIdx >= uint(lightClusterOf.length())) return 0.0;
    uint cl = lightClusterOf[lightIdx];
    for (uint i = 0u; i < cell.y; ++i)
        if (lightGrid[cell.x + i] == cl) return 1.0 / (float(cell.y) * float(max(lightClusters[cl].count, 1u)));
    return 0.0;
}

///@brief Solid-angle pdf of light sampling for a point on a light face
///@param selectPdf Probability of having picked that light (lightSelectPdf)
float lightPdfW(float area, float distSq, float cosAtLight, float selectPdf) {
    if (cosAtLight <= 1e-6 || area <= 0.0 || selectPdf <= 0.0) return 0.0;
    return distSq * selectPdf / (cosAtLight * area);
}

const float RESTIR_G_MAX = 1e6;
float geometryTerm(float ndl, float cosAtLight, float distSq) {
    if (ndl <= 0.0 || cosAtLight <= 0.0) return 0.0;
    return min(ndl * cosAtLight / max(distSq, 1e-8), RESTIR_G_MAX);
}

struct Reservoir {
    uint key;
    uint lightIdx;
    float wSum;
    float M;
    float W;
    float targetPdf;
    uint frame;
    uint nrmPacked;

    float posX;
    float posY;
    float posZ;
    float roughness;

    uint albedoPacked;
    uint metalPacked;
    float varLight;
    float varBsdf;
};
layout(std430, binding = 20) buffer ReservoirBuffer { Reservoir reservoirs[]; };

const int GBUF_STRIDE = 8;
layout(std430, binding = 21) buffer GBufferBuffer { float gbuf[]; };

// Detail pass: [0] = entries in use, then one full-resolution pixel index per entry. A tile in list
// mode covers entries tileOffsetX .. tileOffsetX + tileW; pixels, adaptiveData and gbuf are then
// indexed by entry, not by pixel
layout(std430, binding = 27) readonly buffer PixelListBuffer { uint pixelList[]; };

const float RESTIR_M_CAP = 32.0;
const int RESTIR_CANDIDATES = 8;
const int RESTIR_SPATIAL_TAPS = 3;
const int RESTIR_MAX_SOURCES  = 2 + RESTIR_SPATIAL_TAPS;

uint packNormalOct(vec3 n) {
    vec2 e = octEncode(normalize(n));
    return (uint(clamp(e.x, 0.0, 1.0) * 65535.0) & 0xFFFFu)
         | ((uint(clamp(e.y, 0.0, 1.0) * 65535.0) & 0xFFFFu) << 16u);
}

vec3 unpackNormalOct(uint p) {
    vec2 e = vec2(float(p & 0xFFFFu), float((p >> 16u) & 0xFFFFu)) / 65535.0;
    return octDecode(e);
}

uint packRGBA8f(vec4 c) {
    uvec4 q = uvec4(clamp(c, vec4(0.0), vec4(1.0)) * 255.0 + 0.5);
    return q.x | (q.y << 8u) | (q.z << 16u) | (q.w << 24u);
}

struct SurfCtx {
    vec3  pos;
    vec3  n;
    vec3  V;
    vec3  albedo;
    vec3  F0;
    float alpha2;
    float opacity;
    float metallic;
    float valid;
};

SurfCtx surfFromReservoir(Reservoir r) {
    SurfCtx s;
    s.pos = vec3(r.posX, r.posY, r.posZ);
    s.n   = unpackNormalOct(r.nrmPacked);
    vec4 a = unpackRGBA8(r.albedoPacked);
    s.albedo   = a.rgb;
    s.opacity  = a.a;
    s.metallic = float(r.metalPacked & 0xFFu) / 255.0;
    s.F0 = mix(vec3(0.04), s.albedo, s.metallic);
    float alpha = max(1e-5, r.roughness * r.roughness);
    s.alpha2 = alpha * alpha;
    s.V = s.n;
    s.opacity = a.a;
    s.valid = 1.0;
    return s;
}

float reservoirTargetAt(SurfCtx s, uint lightIdx) {
    if (s.valid == 0.0) return 0.0;
    if (lightIdx >= uint(points.length())) return 0.0;
    GPURenderData lp = points[lightIdx];
    if (lp.chromaticity == 0u) return 0.0;

    vec3 lnrm, lpos;
    float area;
    lightSampleFace(lp, s.pos, 0.5, 0.5, lpos, lnrm, area);

    vec3 to = lpos - s.pos;
    float d2 = dot(to, to);
    if (d2 < 1e-12) return 0.0;
    float d = sqrt(d2);
    vec3 L = to / d;

    float ndl = dot(s.n, L);
    if (ndl <= 0.0) return 0.0;
    float cosAtLight = max(0.0, dot(lnrm, -L));
    float G = geometryTerm(ndl, cosAtLight, d2);
    if (G <= 0.0) return 0.0;

    vec4 la = unpackAlbedo(lp.color);
    vec3 Le = la.rgb * unpackRGB9E5(lp.chromaticity);

    float NdotV = max(1e-4, dot(s.n, s.V));
    vec3 H = normalize(s.V + L);
    float NdotH = max(0.0, dot(s.n, H));
    float VdotH = max(0.0, dot(s.V, H));
    vec3 F = s.F0 + (vec3(1.0) - s.F0) * pow(1.0 - min(1.0, VdotH), 5.0);
    vec3 diff = s.albedo * (vec3(1.0) - F) / PI * s.opacity * (1.0 - s.metallic);
    float D = ggxD(NdotH, s.alpha2);
    float Gs = smith(NdotV, s.alpha2) * smith(ndl, s.alpha2);
    vec3 spec = F * (D * Gs / max(1e-5, 4.0 * NdotV * ndl));

    return dot(Le * (diff + spec) * G, vec3(0.2126, 0.7152, 0.0722));
}

float reservoirTarget(vec3 c) {
    return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

bool reservoirUpdate(inout Reservoir r, uint lightIdx, float w, float pHat, inout uint rng) {
    r.M += 1.0;
    if (w <= 0.0) return false;
    r.wSum += w;
    if (nextFloat(rng) < w / r.wSum) {
        r.lightIdx = lightIdx;
        r.targetPdf = pHat;
        return true;
    }
    return false;
}

void reservoirFinalize(inout Reservoir r) {
    if (r.targetPdf <= 0.0 || r.M <= 0.0) {
        r.W = 0.0;
        return;
    }
    r.W = r.wSum / (r.M * r.targetPdf);
}

void reservoirInit(out Reservoir r) {
    r.key = 0u;
    r.lightIdx = 0u;
    r.wSum = 0.0;
    r.M = 0.0;
    r.W = 0.0;
    r.targetPdf = 0.0;
    r.frame = 0u;
    r.nrmPacked = 0u;
    r.posX = 0.0;
    r.posY = 0.0;
    r.posZ = 0.0;
    r.roughness = 0.0;
    r.albedoPacked = 0u;
    r.metalPacked = 0u;
    r.varLight = 0.0;
    r.varBsdf = 0.0;
}

// Reservoir table hashing: a world grid cell as large as the voxels there and the axis the
// surface faces, into cam.wcCapacity slots
uint wcQuantizeNormal(vec3 n) {
    vec3 a = abs(n);
    uint major = 0u;
    if (a.y > a.x && a.y >= a.z) major = 1u;
    else if (a.z > a.x && a.z > a.y) major = 2u;
    return major * 2u + (n[major] < 0.0 ? 1u : 0u);
}

ivec3 wcCell(vec3 p, int power) { return ivec3(floor(p * exp2(float(power)))); }

uint wcSlot(uint key) {
    return key & (cam.wcCapacity - 1u);
}

///@param corner Receives the corner of p's cell, which positions in reservoirs are measured from
uint reservoirSlot(vec3 p, vec3 n, int power, out uint outKey, out vec3 corner) {
    ivec3 c = wcCell(p, power);
    corner = vec3(c) * exp2(-float(power));
    outKey = lightCellKey(c + (ivec3(cam.viewOrigin / VIEW_CELL) << (power + 5)), power, wcQuantizeNormal(n));
    return wcSlot(outKey);
}

bool reservoirFetch(vec3 p, vec3 n, int power, vec3 planeP, vec3 planeN, float planeTol,
                    out Reservoir r) {
    reservoirInit(r);
    if (cam.wcCapacity == 0u) return false;
    uint key;
    vec3 corner;
    uint slot = reservoirSlot(p, n, power, key, corner);
    Reservoir e = reservoirs[slot];
    if (e.key != key) return false;
    if (e.M <= 0.0 || e.W <= 0.0 || e.targetPdf <= 0.0) return false;
    if (int((wcTick() - e.frame) / WC_TICK_STRIDE) > cam.wcMaxAge) return false;
    if (e.lightIdx >= uint(points.length())) return false;
    vec3 en = unpackNormalOct(e.nrmPacked);
    if (dot(en, planeN) < 0.906) return false;
    vec3 ep = vec3(e.posX, e.posY, e.posZ) + corner;
    e.posX = ep.x;
    e.posY = ep.y;
    e.posZ = ep.z;
    if (abs(dot(ep - planeP, planeN)) > planeTol) return false;
    r = e;
    return true;
}

void reservoirCombineGRIS(out Reservoir dst,
                          Reservoir srcR[RESTIR_MAX_SOURCES],
                          SurfCtx srcS[RESTIR_MAX_SOURCES],
                          int count, inout uint rng) {
    reservoirInit(dst);
    if (count <= 0) return;
    float mConf[RESTIR_MAX_SOURCES];
    float mCap = max(srcR[0].M, 1.0);
    for (int i = 0; i < count; ++i) {
        mConf[i] = min(srcR[i].M, mCap);
    }

    for (int j = 0; j < count; ++j) {
        if (srcR[j].M <= 0.0) continue;
        uint X = srcR[j].lightIdx;

        float pvals[RESTIR_MAX_SOURCES];
        float denom = 0.0;
        for (int i = 0; i < count; ++i) {
            pvals[i] = (srcR[i].M > 0.0) ? reservoirTargetAt(srcS[i], X) : 0.0;
            denom += mConf[i] * pvals[i];
        }

        dst.M += srcR[j].M;
        if (denom <= 0.0 || srcR[j].W <= 0.0) continue;

        float mj = mConf[j] * pvals[j] / denom;
        float w  = mj * pvals[0] * srcR[j].W;
        if (w <= 0.0) continue;

        dst.wSum += w;
        if (nextFloat(rng) < w / dst.wSum) {
            dst.lightIdx  = X;
            dst.targetPdf = pvals[0];
        }
    }

    dst.W = (dst.targetPdf > 0.0) ? dst.wSum / dst.targetPdf : 0.0;
}

const float VA_EMA = 0.25;
const float VA_FLOOR = 1e-6;

void vaUpdateLight(uint slot, float moment) {
    if (slot == WF_NO_SLOT || cam.wcCapacity == 0u) return;
    float prev = max(reservoirs[slot].varLight, VA_FLOOR);
    reservoirs[slot].varLight = mix(prev, max(moment, VA_FLOOR), VA_EMA);
}

void vaUpdateBsdf(uint slot, float moment) {
    if (slot == WF_NO_SLOT || cam.wcCapacity == 0u) return;
    float prev = max(reservoirs[slot].varBsdf, VA_FLOOR);
    reservoirs[slot].varBsdf = mix(prev, max(moment, VA_FLOOR), VA_EMA);
}

///@brief Distance from p to where direction d leaves a voxel
float leaveVoxel(GPURenderData v, vec3 p, vec3 d) {
    p = toLocal(v.frame, p);
    d = turnToLocal(v.frame, d);
    vec3 t = (mix(ptBoundsMin(v), ptBoundsMax(v), greaterThan(d, vec3(0.0))) - p) * safe_invDir(d);
    return max(0.0, min(t.x, min(t.y, t.z)));
}

bool rayCubeIntersect(vec3 origin, vec3 dir, vec3 invD, uint brick, GPURenderData pt,
                      out float t, out vec3 normal, out vec3 hitPoint, out float tExit) {
    vec3 ro = toLocal(pt.frame, origin), rd = turnToLocal(pt.frame, dir);
    if (frames[pt.frame].turned != 0.0) invD = safe_invDir(rd);
    vec3 lo, hi;
    brickOccupiedBox(BRICK(brick), lo, hi);
    vec3 bMin = max(ptBoundsMin(pt), lo);
    vec3 bMax = min(ptBoundsMax(pt), hi);
    vec3 t0 = (bMin - ro) * invD;
    vec3 t1 = (bMax - ro) * invD;
    vec3 tmin3 = min(t0, t1);
    vec3 tmax3 = max(t0, t1);
    float tMin = max(max(tmin3.x, tmin3.y), tmin3.z);
    float tMax = min(min(tmax3.x, tmax3.y), tmax3.z);
    tExit = tMax;
    if (tMax < max(0.0, tMin)) {
        t = 0.0;
        normal = vec3(0.0);
        hitPoint = origin;
        return false;
    }
    bool inside = tMin < 0.0;
    t = inside ? tMax : tMin;
    hitPoint = origin + dir * t;

    vec3 sgn = vec3(rd.x < 0.0 ? 1.0 : -1.0,
                    rd.y < 0.0 ? 1.0 : -1.0,
                    rd.z < 0.0 ? 1.0 : -1.0);
    vec3 slab = inside ? tmax3 : tmin3;
    float key = inside ? tMax : tMin;
    vec3 mask;
    if (key == slab.x) mask = vec3(1.0, 0.0, 0.0);
    else if (key == slab.y) mask = vec3(0.0, 1.0, 0.0);
    else mask = vec3(0.0, 0.0, 1.0);
    normal = turnToView(pt.frame, (inside ? -sgn : sgn) * mask);
    return true;
}

float pixelWidthAt(vec3 p) { return 2.0 * cam.tanfovy / float(max(cam.guideHeight, cam.height)) * distance(p, cam.origin); }

vec4 averageColor(uint b, VoxelLook v, vec3 p) {
    return vec4(srgbToLinear(surfaceColorAt(b, v, toLocal(BRICK_INFO(b).frame, p), NO_DETAIL)), opacityOf(v.color));
}

int voxelTraverse(vec3 ro, vec3 rd, vec3 invD, float maxDist,
                  out VoxelId hitId, out float outT) {
    BrickHit h;
    bool found = brickTrace(ro, rd, maxDist, -1, h);
    if (found) {
        hitId = brickVoxelId(h.brick, h.cell, h.level);
        outT = h.t;
        return 1;
    }
    hitId = VoxelId(0u, -1);
    return 0;
}

int mediumOf(VoxelLook v) { return int((v.at << 6u) | ((v.pal - v.at) >> 1u)); }

void mediumSegment(int medium, float dist, inout vec3 throughput, inout vec3 radiance) {
    if (medium < 0 || dist <= 0.0) return;
    uint at = (uint(medium) >> 8u) << 2u;
    VoxelLook v = paletteLook(at, at + 2u * (uint(medium) & 0xFFu));
    vec3 sigmaA = unpackRGB9E5(v.mat.absorption);
    vec3 segTrans = exp(-sigmaA * dist);
    if (v.mat.chromaticity != 0u) {
        vec3 emission = unpackAlbedo(v.color).rgb * unpackRGB9E5(v.mat.chromaticity);
        vec3 pathLen = mix(vec3(dist), (vec3(1.0) - segTrans) / max(sigmaA, vec3(1e-5)), greaterThan(sigmaA, vec3(1e-5)));
        radiance += throughput * emission * pathLen;
    }
    throughput *= segTrans;
}

vec3 cloudyDepth(VoxelId id, vec3 from, vec3 to) {
    return absorptionAt(id.brick, lookOf(id), toLocal(BRICK_INFO(id.brick).frame, 0.5 * (from + to))) * distance(from, to);
}

///@param voxel Size of the voxels across the face
VoxelId getMediumVoxelAt(vec3 hitPoint, vec3 normal, float voxel, int targetObjectId, VoxelId ignored) {
    if (targetObjectId == -1) return VoxelId(0u, -1);
    vec3 q = hitPoint + normal * (0.5 * voxel);
    rayQueryEXT rq;
    rayQueryInitializeEXT(rq, tlas, gl_RayFlagsNoneEXT, 0xFF, q, 0.0, normal, 0.1 * voxel);
    while (rayQueryProceedEXT(rq)) {
        if (rayQueryGetIntersectionTypeEXT(rq, false) != gl_RayQueryCandidateIntersectionAABBEXT) continue;
        uint b = brickCandidate(rq);
        GPUBrick g = BRICK(b);
        if (brickFarLevel(g) != 0u || int(BRICK_INFO(b).objectId) != targetObjectId) continue;
        ivec3 c = ivec3(floor((rayQueryGetIntersectionObjectRayOriginEXT(rq, false) - brickMin(g)) / g.pitch));
        if (any(lessThan(c, ivec3(0))) || any(greaterThanEqual(c, ivec3(BRICK_DIM)))) continue;
        if (!brickOccupied(g, c, 0)) continue;
        VoxelId id = brickVoxelId(b, c, 0);
        if (id != ignored) return id;
    }
    return VoxelId(0u, -1);
}

///@brief The medium voxel across face `normal` of voxel cur (or none). Inside the same brick
///       that is a look at its occupancy bits (a brick holds one object); only across a brick's
///       side does it take a ray query. Was a ray query for every voxel of the walk
VoxelId nextMediumVoxel(vec3 exitPoint, vec3 normal, int objId, VoxelId cur) {
    uint b = cur.brick;
    GPUBrick g = BRICK(b);
    uint frame = BRICK_INFO(b).frame;
    ivec3 c = ivec3(floor((toLocal(frame, exitPoint) + turnToLocal(frame, normal) * (0.5 * g.pitch) - brickMin(g)) / g.pitch));
    if (all(greaterThanEqual(c, ivec3(0))) && all(lessThan(c, ivec3(BRICK_DIM))))
        return brickOccupied(g, c, 0) ? brickVoxelId(b, c, 0) : VoxelId(0u, -1);
    return getMediumVoxelAt(exitPoint, normal, g.pitch, objId, cur);
}

///@brief Crosses a brick whose occupied box is solid medium in one step: from p (inside the box,
///       or on its side) straight to where the ray leaves the box
///@param p        In: where the ray is; out: where it leaves the brick
///@param exitNormal Out: the side it leaves through
///@param voxel    Out: the brick's voxel at the exit
///@return Distance covered
float crossUniformBrick(GPUBrick g, uint b, vec3 dir, inout vec3 p, out vec3 exitNormal, out VoxelId voxel) {
    float pitch = g.pitch;
    uint frame = BRICK_INFO(b).frame;
    vec3 q = toLocal(frame, p), d = turnToLocal(frame, dir), invD = safe_invDir(d);
    vec3 lo, hi;
    brickOccupiedBox(g, lo, hi);
    vec3 tFar = max((lo - q) * invD, (hi - q) * invD);
    float t = max(min(tFar.x, min(tFar.y, tFar.z)), 0.0);
    int axis = (tFar.x <= tFar.y && tFar.x <= tFar.z) ? 0 : (tFar.y <= tFar.z ? 1 : 2);
    exitNormal = vec3(0.0);
    exitNormal[axis] = d[axis] >= 0.0 ? 1.0 : -1.0;
    p += dir * t;
    ivec3 c = clamp(ivec3(floor((q + d * t - exitNormal * (0.5 * pitch) - brickMin(g)) / pitch)), ivec3(0), ivec3(BRICK_DIM - 1));
    voxel = brickVoxelId(b, c, 0);
    exitNormal = turnToView(frame, exitNormal);
    return t;
}

///@brief How much light gets through along a shadow ray: partly transparent voxels tint it, water
///       absorbs it. lightPtIdx is the light voxel the ray aims at (skipped), or negative for the
///       sky (sun, moon, sky samples). The distance fog applies to rays toward light voxels only:
///       applied over a ray into the sky (cam.maxDist long) it cut the sun to a quarter
vec3 shadowTransmit(vec3 ro, vec3 rd, float maxDist, int lightPtIdx) {
    vec3 transmittance = vec3(1.0);
    if (cam.invFogRange > 0.0 && lightPtIdx >= 0) transmittance *= exp(-vec3(cam.invFogRange) * maxDist);
    int lightObjId = -1;
    if (lightPtIdx >= 0 && lightPtIdx < points.length()) lightObjId = points[lightPtIdx].objectId;

    // Any opaque voxel between the point and the light blocks it completely, so the walk stops
    // at the first one found (candidates arrive in no particular order; a closer blocker would
    // give the same answer). Transparent voxels only attenuate, so they are walked through
    rayQueryEXT rq;
    rayQueryInitializeEXT(rq, tlas, gl_RayFlagsNoneEXT, 0xFF, ro, 0.0f, rd, maxDist);
    LocalRay r;
    r.frame = NO_FRAME;
    float tBest = maxDist;
    bool blocked = false;
    while (rayQueryProceedEXT(rq)) {
        if (rayQueryGetIntersectionTypeEXT(rq, false) != gl_RayQueryCandidateIntersectionAABBEXT) continue;
        uint b = brickCandidate(rq);
        GPUBrick g = BRICK(b);
        enterFrame(rq, r);
        float tIn, tOut;
        if (!brickBounds(g, r.ro, r.invD, tIn, tOut)) continue;
        if (tIn >= tBest) continue;
        if (lightObjId != -1 && int(BRICK_INFO(b).objectId) == lightObjId) continue;
        // a solid occupied box of one stuff: one step for the whole box
        uint solid = brickSolidPalette(g);
        BrickDDA dda;
        if (brickBlocks(g)) {
            if (solid == 0u) {
                brickDDAStart(g, r.ro, r.rd, r.invD, max(tIn, 0.0), dda);
                if (!brickDDABlocked(g, dda, min(tOut, tBest))) continue;
            }
            blocked = true;
            rayQueryTerminateEXT(rq);
            break;
        }
        if (solid != 0u) {
            uint at = BRICK_INFO(b).paletteOffset, up = at + 2u * (solid - 1u);
            if ((palette[up + 1u] & PALETTE_FLAG_GLOWS) != 0u) continue;
            if (1.0 - opacityOf(palette[up]) > 0.01) {
                float from = max(tIn, 0.0), to = min(min(tOut, tBest), maxDist);
                transmittance *= exp(-absorptionAt(b, paletteLook(at, up), r.ro + r.rd * (0.5 * (from + to))) * max(0.0, to - from));
                continue;
            }
            blocked = true;
            rayQueryTerminateEXT(rq);
            break;
        }
        brickDDAStart(g, r.ro, r.rd, r.invD, max(tIn, 0.0), dda);
        BrickHit h;
        // runs of voxels of one palette entry (water, glass) absorb as one: one material lookup
        // and one exp per run instead of per voxel
        uint runPal = 0xFFFFFFFFu;
        vec3 runAbs = vec3(0.0);
        float runLen = 0.0;
        while (brickDDANext(g, b, dda, min(tOut, tBest), h)) {
            float thickness = max(0.0, min(maxDist, h.tExit) - max(0.0, h.t));
            if (h.pal == runPal) {
                runLen += thickness;
                continue;
            }
            transmittance *= exp(-runAbs * runLen);
            runPal = 0xFFFFFFFFu;
            runAbs = vec3(0.0);
            runLen = 0.0;
            uint flags = palette[h.pal + 1u], at = BRICK_INFO(b).paletteOffset;
            if ((flags & PALETTE_FLAG_GLOWS) != 0u) continue;
            float ptTransmission = 1.0 - opacityOf(palette[h.pal]);
            if (ptTransmission > 0.01 && (flags & PALETTE_FLAG_CLOUDY) != 0u) {
                transmittance *= exp(-absorptionAt(b, paletteLook(at, h.pal), r.ro + r.rd * (max(0.0, h.t) + 0.5 * thickness)) * thickness);
            } else if (ptTransmission > 0.01) {
                runPal = h.pal;
                runAbs = unpackRGB9E5(paletteMaterial(at, flags).absorption);
                runLen = thickness;
            } else {
                blocked = true;
                break;
            }
        }
        transmittance *= exp(-runAbs * runLen);
        if (blocked) {
            rayQueryTerminateEXT(rq);
            break;
        }
    }
    return blocked ? vec3(0.0) : transmittance;
}

vec3 lightVoxelAt(vec3 at, vec3 n, float gap, inout uint rng) {
    if (cam.emissiveCount <= 0) return vec3(0.0);
    int li = int(nextFloat(rng) * float(cam.emissiveCount)) % cam.emissiveCount;
    uint lightIdx = emissiveIndices[li];
    if (lightIdx >= uint(points.length())) return vec3(0.0);
    GPURenderData lp = points[lightIdx];
    vec3 lpos, lnrm;
    float larea;
    lightSampleFace(lp, at, nextFloat(rng), nextFloat(rng), lpos, lnrm, larea);
    vec3 toL = lpos - at;
    float d2 = max(dot(toL, toL), 1e-8);
    float dL = sqrt(d2);
    vec3 L = toL / dL;
    float ndl = max(0.0, dot(n, L));
    float cosAtLight = max(0.0, dot(lnrm, -L));
    if (ndl <= 0.0 || cosAtLight <= 0.0) return vec3(0.0);
    VoxelId sIdx;
    float sT;
    if (voxelTraverse(at + n * gap, L, safe_invDir(L), dL - 2.0 * smallStep(lpos, lp.size), sIdx, sT) == 1) return vec3(0.0);
    vec3 Le = unpackAlbedo(lp.color).rgb * unpackRGB9E5(lp.chromaticity);
    return Le * geometryTerm(ndl, cosAtLight, d2) * (float(cam.emissiveCount) * larea) / PI;
}

#endif