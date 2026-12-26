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
#define MAX_LAYERS 64

struct GPURenderData {
    vec3 position;
    float size;
    uint color;
    uint chromaticity;
    int objectId;
    uint extent;
    uint frame;
};

vec3 unpackExtent(uint e) {
    return vec3(float((e & 0x3FFu) + 1u), float(((e >> 10) & 0x3FFu) + 1u), float(((e >> 20) & 0x3FFu) + 1u));
}

layout(std430, binding = 1) readonly buffer PointBuffer { GPURenderData points[]; };
layout(std430, binding = 2) writeonly buffer OutputBuffer { float pixels[]; };

#define MAX_SKY_LIGHTS 2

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
} cam;

layout(std430, binding = 5) readonly buffer LightBuffer { uint emissiveIndices[]; };

layout(std430, binding = 4) readonly buffer SkyboxBuffer { vec4 skyPixels[]; };
layout(binding = 6) uniform accelerationStructureEXT tlas;

#include "noise.glsl"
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

float pixelAngle() { return 2.0 * cam.tanfovy / float(cam.height); }

#include "sky.glsl"

struct HitData {
    int id;
    float t;
    float tExit;
    vec3 normal;
    VoxelLook look;
    GPURenderData pt;
};

int budgetFromAlpha(float a) {
    if (a >= 0.999) return 1;
    int b = int(ceil(1.0 / max(a, EPS)));
    return clamp(b, 1, MAX_LAYERS);
}


GPURenderData brickHitPoint(BrickHit h, VoxelLook v) {
    GPURenderData p;
    GPUBrick g = BRICK(h.brick);
    p.size = g.pitch * float(1 << h.level);
    p.position = brickMin(g) + (vec3(h.cell) + vec3(0.5)) * p.size;
    p.color = v.color;
    p.chromaticity = v.mat.chromaticity;
    p.objectId = int(BRICK_INFO(h.brick).objectId);
    p.extent = brickPaletteExtent(v.flags);
    p.frame = h.frame;
    return p;
}

HitData hitFromBrick(BrickHit h, vec3 dir) {
    HitData d;
    d.id = int(h.brick);
    d.t = h.t;
    d.tExit = h.tExit;
    d.normal = turnToView(h.frame, smoothNormal(h.brick, h.cell, h.level, h.normal, turnToLocal(h.frame, dir)));
    uint pal = h.pal == NO_PALETTE ? brickCellPalette(BRICK(h.brick), h.brick, h.level, brickCellSlot(h.cell, h.level)) : h.pal;
    d.look = paletteLook(BRICK_INFO(h.brick).paletteOffset, pal);
    d.pt = brickHitPoint(h, d.look);
    return d;
}

vec3 throughHit(Ray ray, HitData hit) {
    vec3 middle = toLocal(hit.pt.frame, ray.origin + ray.dir * (0.5 * (hit.t + hit.tExit)));
    return exp(-absorptionAt(uint(hit.id), hit.look, middle) * max(0.0, hit.tExit - hit.t));
}

vec4 surfaceColor(inout HitData hit, vec3 p) {
    p = toLocal(hit.pt.frame, p);
    vec3 color = surfaceColorAt(uint(hit.id), hit.look, p, hit.t * pixelAngle());
    hit.look.mat = surfaceMaterialAt(uint(hit.id), hit.look, p, hit.t * pixelAngle());
    return vec4(srgbToLinear(color), unpackRGBA8(hit.pt.color).a);
}

bool nearestVoxel(Ray ray, out HitData hit) {
    BrickHit h;
    if (!brickTrace(ray.origin, ray.dir, cam.maxDist, -1, h)) return false;
    hit = hitFromBrick(h, ray.dir);
    return true;
}

struct LayerWalk {
    HitData hit;
    int index;
    int budget;
    int bricks;
};

bool firstLayer(Ray ray, out LayerWalk w) {
    w.index = 0;
    w.budget = 1;
    w.bricks = 0;
    if (!nearestVoxel(ray, w.hit)) return false;
    w.budget = budgetFromAlpha(unpackRGBA8(w.hit.pt.color).a);
    return true;
}

bool nextLayer(Ray ray, inout LayerWalk w) {
    if (++w.bricks >= MAX_LAYERS) return false;
    vec3 exitPoint = ray.origin + ray.dir * w.hit.tExit;
    float after = max(w.hit.t, w.hit.tExit - smallStep(exitPoint, w.hit.pt.size));
    BrickHit h;
    if (!brickTraceAfter(ray.origin, ray.dir, after, cam.maxDist, -1, h)) return false;
    bool same = int(BRICK_INFO(h.brick).objectId) == w.hit.pt.objectId && touching(w.hit.tExit, h.t, exitPoint, w.hit.pt.size);
    if (!same && ++w.index >= w.budget) return false;
    w.hit = hitFromBrick(h, ray.dir);
    return true;
}
