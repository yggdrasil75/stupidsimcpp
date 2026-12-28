#include "light_cells.glsl"

struct WorldCacheEntry {
    uint key;        // WC_EMPTY_KEY: free
    uint frame;
    uint frames;
    uint sumN;
    uint sumR;
    uint sumG;
    uint sumB;
    uint pad;
    vec4 irradiance;
};

layout(std430, binding = WC_BINDING) buffer WorldCacheBuffer { WorldCacheEntry worldCache[]; };
layout(std430, binding = WC_TOUCHED_BINDING) buffer WorldCacheTouched { uint wcTouched[]; };
layout(std430, binding = WC_PARAMS_BINDING) readonly buffer WorldCacheParams {
    ivec4 wcViewCell;
    uvec4 wcInfo;           // capacity (power of two), frame, enabled, frames unseen before a slot can be taken
    uvec4 wcInfo2;          // touched list capacity, last frame the lights changed, -, -
    vec4 wcFog;
};

const uint WC_EMPTY_KEY = 0u;
const uint WC_TOUCHED_HEADER = 1u;
const float WC_FIXED = 256.0;
const float WC_MAX_IRRADIANCE = 4096.0;
const uint WC_MAX_FRAMES = 64u;

uint wcAxis(vec3 n) {
    vec3 a = abs(n);
    uint major = 0u;
    if (a.y > a.x && a.y >= a.z) major = 1u;
    else if (a.z > a.x && a.z > a.y) major = 2u;
    return major * 2u + (n[major] < 0.0 ? 1u : 0u);
}

uint wcKey(vec3 p, vec3 n, int power) {
    ivec3 c = ivec3(floor(p * exp2(float(power)) - n * 0.5)) + (wcViewCell.xyz << (power + 5));
    return lightCellKey(c, power, wcAxis(n));
}

uint wcSlot(uint key) { return key & (wcInfo.x - 1u); }

///@brief The cell's long-term irradiance, if the cache has it
///@param frames Receives how many frames it averages
///@param age Receives how many frames of changing light it has missed
bool wcLookup(vec3 p, vec3 n, int power, out vec3 irradiance, out float frames, out float age) {
    irradiance = vec3(0.0);
    frames = 0.0;
    age = 0.0;
    if (wcInfo.z == 0u || wcInfo.x == 0u) return false;
    uint key = wcKey(p, n, power);
    WorldCacheEntry e = worldCache[wcSlot(key)];
    if (e.key != key || e.frames == 0u) return false;
    irradiance = e.irradiance.rgb;
    frames = float(e.frames);
    age = float(max(wcInfo2.y, e.frame) - e.frame);
    return true;
}

///@brief Adds this frame's irradiance at a surface point to its cell
void wcAdd(vec3 p, vec3 n, int power, vec3 irradiance) {
    if (wcInfo.z == 0u || wcInfo.x == 0u) return;
    uint key = wcKey(p, n, power);
    uint slot = wcSlot(key);
    uint prev = atomicCompSwap(worldCache[slot].key, WC_EMPTY_KEY, key);
    if (prev != WC_EMPTY_KEY && prev != key) {
        // another cell holds the slot: take it only if that cell has gone unseen long enough
        if (wcInfo.y - worldCache[slot].frame <= wcInfo.w) return;
        if (atomicCompSwap(worldCache[slot].key, prev, key) == prev) {
            worldCache[slot].frames = 0u;
            worldCache[slot].irradiance = vec4(0.0);
        } else if (worldCache[slot].key != key) {
            return;   // another pixel took it for a third cell
        }
    }
    vec3 q = clamp(irradiance, vec3(0.0), vec3(WC_MAX_IRRADIANCE)) * WC_FIXED + 0.5;
    atomicAdd(worldCache[slot].sumR, uint(q.r));
    atomicAdd(worldCache[slot].sumG, uint(q.g));
    atomicAdd(worldCache[slot].sumB, uint(q.b));
    if (atomicAdd(worldCache[slot].sumN, 1u) == 0u) {
        // first pixel of the frame in this cell: list it for wc_resolve
        uint i = atomicAdd(wcTouched[0], 1u);
        if (i < wcInfo2.x) wcTouched[WC_TOUCHED_HEADER + i] = slot;
    }
    worldCache[slot].frame = wcInfo.y;
}
