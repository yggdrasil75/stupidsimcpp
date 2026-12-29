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
#define MAX_SKY_LIGHTS 2

layout(binding = 6) uniform accelerationStructureEXT tlas;

#include "noise.glsl"

struct GPURenderData {
    vec3 position;
    float size;
    uint color;
    uint chromaticity;
    int objectId;
    uint extent;
    uint frame;
};

#include "brick_common.glsl"

struct Ray {
    vec3 origin;
    vec3 dir;
    vec3 invDir;
    ivec3 signMask;
};

struct HitData {
    int id;
    float t;
    float tExit;
    vec3 normal;
    VoxelLook look;
    GPURenderData pt;
};

struct LayerWalk {
    HitData hit;
    int index;
    int budget;
    bool leaving;
    vec3 through;
    vec3 haze;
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


vec3 safe_invDir(vec3 d) {
    return vec3(
        abs(d.x) < EPS ? (d.x < 0.0 ? -LARGE : LARGE) : 1.0 / d.x,
        abs(d.y) < EPS ? (d.y < 0.0 ? -LARGE : LARGE) : 1.0 / d.y,
        abs(d.z) < EPS ? (d.z < 0.0 ? -LARGE : LARGE) : 1.0 / d.z
    );
}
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

vec4 surfaceColor(inout HitData hit, vec3 p) {
    p = toLocal(hit.pt.frame, p);
    vec3 color = surfaceColorAt(uint(hit.id), hit.look, p, hit.t * pixelAngle());
    hit.look.mat = surfaceMaterialAt(uint(hit.id), hit.look, p, hit.t * pixelAngle());
    return vec4(srgbToLinear(color), unpackRGBA8(hit.pt.color).a);
}

void startLayers(out LayerWalk w) {
    w.index = -1;
    w.budget = 1;
    w.leaving = false;
    w.through = vec3(1.0);
    w.haze = vec3(0.0);
}

bool nextLayer(Ray ray, inout LayerWalk w) {
    w.through = vec3(1.0);
    w.haze = vec3(0.0);
    BrickHit h;
    bool first = w.index < 0, inside = false;
    if (first) {
        if (!brickTrace(ray.origin, ray.dir, cam.maxDist, -1, h)) return false;
        w.hit = hitFromBrick(h, ray.dir);
        inside = h.t <= 0.0 && seesThrough(w.hit.look.pal);
        w.budget = budgetFromAlpha(opacityOf(w.hit.pt.color)) + int(inside);
    }
    if (!first || inside) {
        if (++w.index >= w.budget) return false;
        float after = w.hit.t;
        bool found = false;
        if (!w.leaving) {
            after = w.hit.tExit;
            if (seesThrough(w.hit.look.pal)) {
                MediumEnd end = mediumTrace(ray.origin, ray.dir, w.hit.t, cam.maxDist, w.hit.pt.objectId);
                if (end.what != MEDIUM_ABSENT) {
                    after = end.t;
                    w.through = end.what == MEDIUM_DARK ? vec3(0.0) : exp(-end.absorb - end.scatter);
                    w.haze = hazeColor(end.absorb, end.scatter);
                    if (end.what == MEDIUM_DARK) {
                        w.hit.t = end.t;
                        w.hit.normal = -ray.dir;
                        return true;
                    }
                    if (end.what == MEDIUM_MEETS || inside) {
                        h = end.hit;
                        found = true;
                        w.leaving = end.what == MEDIUM_LEFT;
                    }
                }
            }
        }
        if (!found) {
            float step = 3.0 * smallStep(ray.origin + ray.dir * after, w.hit.pt.size);
            if (!brickTraceAfter(ray.origin, ray.dir, after, cam.maxDist, step, h)) return false;
            w.leaving = false;
        }
        w.hit = hitFromBrick(h, ray.dir);
        if (w.leaving) {
            vec3 at = ray.origin + ray.dir * after, d = turnToLocal(h.frame, ray.dir);
            vec3 cell = (toLocal(h.frame, at) - w.hit.pt.position) / w.hit.pt.size * sign(d);
            float most = max(cell.x, max(cell.y, cell.z));
            w.hit.t = after;
            w.hit.normal = turnToView(h.frame, -sign(d) * (cell.x == most ? vec3(1.0, 0.0, 0.0) : cell.y == most ? vec3(0.0, 1.0, 0.0) : vec3(0.0, 0.0, 1.0)));
        }
    }
    w.index = max(w.index, 0);
    return true;
}

float layerCoverage(LayerWalk w, float alpha, vec3 dir) {
    float cosine = max(dot(-dir, w.hit.normal), 0.0);
    float fresnel = 0.04 + 0.96 * schlickAt(cosine, w.leaving ? unpackRefraction(w.hit.look.mat.refraction).g : 1.0);
    return clamp(mix(alpha, 1.0, fresnel) + 0.10 * (1.0 - alpha), 0.0, 1.0);
}
