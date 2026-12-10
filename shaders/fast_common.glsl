vec3 unpackRGB9E5(uint c) {
    if (c == 0u) return vec3(0.0);
    int e = int(c >> 27) - 15;
    float scale = exp2(float(e - 9));
    float r = float(c & 0x1FFu) * scale;
    float g = float((c >> 9) & 0x1FFu) * scale;
    float b = float((c >> 18) & 0x1FFu) * scale;
    return vec3(r, g, b);
}

#define PI 3.14159265359
const float EPS = 1e-8;
const float LARGE = 1e30;
#define MAX_HITS 64

struct GPUMaterial {
    uint chromaticity;   // RGB9E5
    uint materialProps;  // roughness (8) | metallic (8) | ior (8) | 8 spare
    uint absorption;     // RGB9E5
    uint albedo;         // RGB9E5
};

struct GPURenderData {
    vec3 position;
    float size;
    uint color;
    uint materialIdx;
    int objectId;
    uint extent;
};

vec3 unpackExtent(uint e) {
    return vec3(float((e & 0x3FFu) + 1u), float(((e >> 10) & 0x3FFu) + 1u), float(((e >> 20) & 0x3FFu) + 1u));
}

layout(std430, binding = 1) readonly buffer PointBuffer { GPURenderData points[]; };
layout(std430, binding = 2) writeonly buffer OutputBuffer { float pixels[]; };

layout(binding = 3) uniform CameraData {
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
} cam;

layout(std430, binding = 5) readonly buffer LightBuffer { uint emissiveIndices[]; };

layout(std430, binding = 4) readonly buffer SkyboxBuffer { vec4 skyPixels[]; };
layout(binding = 6) uniform accelerationStructureEXT tlas;
layout(std430, binding = 8) readonly buffer MaterialBuffer { GPUMaterial materials[]; };

#include "brick_common.glsl"

vec3 safe_invDir(vec3 d) {
    return vec3(
        abs(d.x) < EPS ? (d.x < 0.0 ? -LARGE : LARGE) : 1.0 / d.x,
        abs(d.y) < EPS ? (d.y < 0.0 ? -LARGE : LARGE) : 1.0 / d.y,
        abs(d.z) < EPS ? (d.z < 0.0 ? -LARGE : LARGE) : 1.0 / d.z
    );
}

struct Ray {
    vec3 origin;
    vec3 dir;
    vec3 invDir;
    ivec3 signMask;
};
Ray makeRay(vec3 o, vec3 d) {
    Ray r;
    r.origin = o;
    r.dir = d;
    r.invDir = safe_invDir(d);
    r.signMask = ivec3(r.invDir.x < 0.0 ? 1 : 0, r.invDir.y < 0.0 ? 1 : 0, r.invDir.z < 0.0 ? 1 : 0);
    return r;
}

vec4 unpackRGBA8(uint c) {
    return vec4(float(c & 0xFF) / 255.0, 
                float((c >> 8) & 0xFF) / 255.0, 
                float((c >> 16) & 0xFF) / 255.0, 
                float((c >> 24) & 0xFF) / 255.0);
}

vec3 srgbToLinear(vec3 c) {
    return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), greaterThan(c, vec3(0.04045)));
}

vec4 unpackAlbedo(uint c) {
    vec4 v = unpackRGBA8(c);
    return vec4(srgbToLinear(v.rgb), v.a);
}

vec3 sampleSkybox(vec3 d) {
    float u = 0.5 + (atan(d.z, d.x) / (2.0 * PI));
    float v = 0.5 - (asin(clamp(d.y, -1.0, 1.0)) / PI);
    u = clamp(u, 0.0, 0.9999);
    v = clamp(v, 0.0, 0.9999);
    
    int x = int(u * float(cam.skyWidth));
    int y = int(v * float(cam.skyHeight));
    int idx = y * cam.skyWidth + x;
    
    if (idx < 0 || idx >= cam.skyWidth * cam.skyHeight) return cam.bgColor;
    return skyPixels[idx].rgb;
}

struct HitData {
    int id;
    float t;
    float tExit;
    vec3 normal;
    GPURenderData pt;
};

int budgetFromAlpha(float a) {
    if (a >= 0.999) return 1;
    int b = int(ceil(1.0 / max(a, EPS)));
    return clamp(b, 1, MAX_HITS);
}


GPURenderData brickHitPoint(BrickHit h) {
    GPURenderData p;
    p.position = brickCellCenter(h.brick, h.cell, h.level);
    p.size = brickLevelCell(h.level);
    p.color = palette[h.pal].colorRGBA8;
    p.materialIdx = palette[h.pal].renderMatIdx;
    p.objectId = int(h.objectId);
    p.extent = brickPaletteExtent(h.pal);
    return p;
}

HitData hitFromBrick(BrickHit h) {
    HitData d;
    d.id = int(h.brick);
    d.t = h.t;
    d.tExit = h.tExit;
    d.normal = h.normal;
    d.pt = brickHitPoint(h);
    return d;
}

bool nearestVoxel(Ray ray, out HitData hit) {
    BrickHit h;
    if (!brickTrace(ray.origin, ray.dir, ray.invDir, cam.maxDist, -1, h)) return false;
    hit = hitFromBrick(h);
    return true;
}

// Insert every occupied voxel with tFirst < t < maxT into hits[1..budget), sorted by t.
// hits[0] must already hold the nearest hit. Returns the new hit count.
int collectBrickHits(Ray ray, float tFirst, float maxT, int skipObjId, int budget,
                     inout HitData hits[MAX_HITS], int hitCount) {
    rayQueryEXT rq;
    rayQueryInitializeEXT(rq, tlas, gl_RayFlagsNoneEXT, 0xFF, ray.origin, 0.0, ray.dir, maxT);
    while (rayQueryProceedEXT(rq)) {
        if (rayQueryGetIntersectionTypeEXT(rq, false) != gl_RayQueryCandidateIntersectionAABBEXT) continue;
        uint b = uint(rayQueryGetIntersectionPrimitiveIndexEXT(rq, false));
        if (int(bricks[b].objectId) == skipObjId) continue;
        float tIn, tOut;
        if (!brickBounds(b, ray.origin, ray.invDir, tIn, tOut)) continue;
        if (hitCount >= budget && tIn >= hits[budget - 1].t) continue;

        BrickDDA dda;
        brickDDAStart(b, ray.origin, ray.dir, ray.invDir, max(tIn, 0.0), dda);
        BrickHit h;
        while (brickDDANext(b, dda, min(tOut, maxT), h)) {
            if (h.t <= tFirst) continue;
            if (hitCount >= budget && h.t >= hits[budget - 1].t) break;
            int slot = min(hitCount, budget - 1);
            while (slot > 1 && hits[slot - 1].t > h.t) {
                hits[slot] = hits[slot - 1];
                slot--;
            }
            hits[slot] = hitFromBrick(h);
            if (hitCount < budget) hitCount++;
        }
    }
    return hitCount;
}

int voxelTraverse(Ray ray, out HitData hits[MAX_HITS]) {
    HitData first;
    if (!nearestVoxel(ray, first)) return 0;

    int budget = budgetFromAlpha(unpackRGBA8(first.pt.color).a);
    hits[0] = first;
    if (budget <= 1) return 1;
    return collectBrickHits(ray, first.t, cam.maxDist, -1, budget, hits, 1);
}
