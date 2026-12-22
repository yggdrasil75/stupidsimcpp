// World cache: long-term irradiance per surface cell, kept in world space so it outlives the
// screen. A surface that comes back into view (walking in a circle, a disocclusion, a camera cut)
// starts from what was seen there before instead of from one noisy frame.
//
// A hash table of cells (a cell of the world grid and the axis its surface faces). Each frame,
// output_temporal adds every pixel's irradiance to its cell's sums (atomics, fixed point) and
// lists the cells it touched; wc_resolve then folds each touched cell's frame mean into the cell's
// long-term average (at most WC_MAX_FRAMES frames, so lighting changes come through) and clears
// the sums. A cell's slot is taken over by another cell only once it has gone unseen for
// wcInfo.w frames.
//
// The includer defines WC_BINDING (cache), WC_TOUCHED_BINDING (touched list) and
// WC_PARAMS_BINDING (parameters) before including this file.

struct WorldCacheEntry {
    uint key;        // WC_EMPTY_KEY: free
    uint frame;      // last frame a pixel added to it
    uint frames;     // frames averaged into irradiance (up to WC_MAX_FRAMES)
    uint sumN;       // this frame: pixels added
    uint sumR;       // this frame: irradiance sums, fixed point (WC_FIXED)
    uint sumG;
    uint sumB;
    uint pad;
    vec4 irradiance; // long-term average (rgb)
};

layout(std430, binding = WC_BINDING) buffer WorldCacheBuffer { WorldCacheEntry worldCache[]; };
// [0]: cells touched this frame (the host clears it before output_temporal); then their slots.
// Holds as many as there are pixels: each pixel lists at most one cell
layout(std430, binding = WC_TOUCHED_BINDING) buffer WorldCacheTouched { uint wcTouched[]; };
layout(std430, binding = WC_PARAMS_BINDING) readonly buffer WorldCacheParams {
    vec4 wcOriginInvCell;   // grid origin, 1 / cell size
    uvec4 wcInfo;           // capacity (power of two), frame, enabled, frames unseen before a slot can be taken
    uvec4 wcInfo2;          // touched list capacity, -, -, -
};

const uint WC_EMPTY_KEY = 0u;
const uint WC_TOUCHED_HEADER = 1u;
const float WC_FIXED = 256.0;           // fixed-point scale of the per-frame sums
const float WC_MAX_IRRADIANCE = 4096.0; // keeps a frame's sums from overflowing
const uint WC_MAX_FRAMES = 64u;

uint wcAxis(vec3 n) {
    vec3 a = abs(n);
    uint major = 0u;
    if (a.y > a.x && a.y >= a.z) major = 1u;
    else if (a.z > a.x && a.z > a.y) major = 2u;
    return major * 2u + (n[major] < 0.0 ? 1u : 0u);
}

///@brief The cell a surface point belongs to, as a hash key (never WC_EMPTY_KEY). The point is
///       pulled half a cell into the surface, so a point on a voxel face lands in the voxel's cell
uint wcKey(vec3 p, vec3 n) {
    float invCell = wcOriginInvCell.w;
    ivec3 c = ivec3(floor((p - n * (0.5 / invCell) - wcOriginInvCell.xyz) * invCell));
    uint h = uint(c.x) * 73856093u;
    h ^= uint(c.y) * 19349663u;
    h ^= uint(c.z) * 83492791u;
    h ^= wcAxis(n) * 0x9e3779b9u;
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    return h == WC_EMPTY_KEY ? 1u : h;
}

uint wcSlot(uint key) { return key & (wcInfo.x - 1u); }

///@brief The cell's long-term irradiance, if the cache has it
///@param frames Receives how many frames it averages
///@param age Receives frames since it was last seen
bool wcLookup(vec3 p, vec3 n, out vec3 irradiance, out float frames, out float age) {
    irradiance = vec3(0.0);
    frames = 0.0;
    age = 0.0;
    if (wcInfo.z == 0u || wcInfo.x == 0u) return false;
    uint key = wcKey(p, n);
    WorldCacheEntry e = worldCache[wcSlot(key)];
    if (e.key != key || e.frames == 0u) return false;
    irradiance = e.irradiance.rgb;
    frames = float(e.frames);
    age = float(wcInfo.y - e.frame);
    return true;
}

///@brief Adds this frame's irradiance at a surface point to its cell
void wcAdd(vec3 p, vec3 n, vec3 irradiance) {
    if (wcInfo.z == 0u || wcInfo.x == 0u) return;
    uint key = wcKey(p, n);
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
