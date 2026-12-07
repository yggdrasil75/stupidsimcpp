// Brick world traversal.  Included by brick_*.comp.
// Layout must match util/grid/brick.hpp (GPUBrickHeader, GPUPaletteEntry, flatten order).

#define BRICK_DIM 8
#define BRICK_VOXELS 512
// Voxel ids are brick * BRICK_ID_STRIDE + slot; slots 0..511 are voxels, then the coarse cells
// of levels 1..3 (64 + 8 + 1). Must match BRICK_LOD_BYTE_BASE in structs.inl.
#define BRICK_ID_STRIDE 1024
#define BRICK_LOD_LEVELS 3
const uint BRICK_LOD_BASE[4] = uint[4](0u, 512u, 576u, 584u);
const int BRICK_OCC_FINE_WORDS = 16;

struct GPUBrickHeader {
    int bx;
    int by;
    int bz;
    uint objectId;
    uint matWordOffset;
    uint occWordOffset;
    uint paletteOffset;
    uint voxelCount;
    float originX;
    float originY;
    float originZ;
    uint pad;
};

struct GPUPaletteEntry {
    uint colorRGBA8;
    uint renderMatIdx;
    uint physMatIdx;
    uint flags;
};

const uint PALETTE_FLAG_STATIC = 1u << 0;
const uint PALETTE_FLAG_REUSE  = 1u << 1;
const uint BRICK_EXTENT_STATIC = 1u << 30;
const uint BRICK_EXTENT_REUSE  = 1u << 31;


// The five brick bindings sit at BRICK_BINDING_BASE .. +4; the fast pipeline uses 11..15,
// the wavefront pipeline (whose own buffers occupy 0..21) uses 22..26.
#ifndef BRICK_BINDING_BASE
#define BRICK_BINDING_BASE 11
#endif

layout(std430, binding = BRICK_BINDING_BASE + 0) readonly buffer BrickHeaders { GPUBrickHeader bricks[]; };
layout(std430, binding = BRICK_BINDING_BASE + 1) readonly buffer BrickMats { uint brickMatWords[]; };
layout(std430, binding = BRICK_BINDING_BASE + 2) readonly buffer BrickOcc { uint brickOccWords[]; };
layout(std430, binding = BRICK_BINDING_BASE + 3) readonly buffer BrickPalette { GPUPaletteEntry palette[]; };
layout(binding = BRICK_BINDING_BASE + 4) uniform BrickParams {
    float voxelSize;
    uint brickCount;
    float lodPixelAngle;
    uint lodMaxLevel;
} bp;

int brickLevelDim(int level) { return BRICK_DIM >> level; }
float brickLevelCell(int level) { return bp.voxelSize * float(1 << level); }

int brickLodLevel(float dist) {
    if (bp.lodMaxLevel == 0u) return 0;
    float voxelsPerPixel = dist * bp.lodPixelAngle / bp.voxelSize;
    return int(min(floor(log2(max(voxelsPerPixel, 1.0))), float(bp.lodMaxLevel)));
}

int brickCellSlot(ivec3 c, int level) {
    int dim = brickLevelDim(level);
    return c.x + c.y * dim + c.z * dim * dim;
}

bool brickOccupiedLod(uint b, ivec3 c, int level) {
    int i = brickCellSlot(c, level);
    uint base = bricks[b].occWordOffset;
    uint word;
    if (level == 0) word = brickOccWords[base + uint(i >> 5)];
    else if (level == 1) word = brickOccWords[base + uint(BRICK_OCC_FINE_WORDS + (i >> 5))];
    else {
        word = brickOccWords[base + uint(BRICK_OCC_FINE_WORDS + 2)];
        if (level == 3) i = 8;
    }
    return ((word >> uint(i & 31)) & 1u) != 0u;
}

uint brickPaletteIndexLod(uint b, ivec3 c, int level) {
    uint byteIdx = BRICK_LOD_BASE[level] + uint(brickCellSlot(c, level));
    uint word = brickMatWords[bricks[b].matWordOffset + (byteIdx >> 2)];
    return bricks[b].paletteOffset + ((word >> ((byteIdx & 3u) * 8u)) & 0xFFu);
}

bool brickOccupied(uint b, ivec3 c) { return brickOccupiedLod(b, c, 0); }
uint brickPaletteIndex(uint b, ivec3 c) { return brickPaletteIndexLod(b, c, 0); }

vec3 brickMinWorld(uint b) {
    vec3 origin = vec3(bricks[b].originX, bricks[b].originY, bricks[b].originZ);
    return origin + vec3(bricks[b].bx, bricks[b].by, bricks[b].bz) * (bp.voxelSize * float(BRICK_DIM));
}

vec3 brickVoxelCenter(uint b, ivec3 c) {
    return brickMinWorld(b) + (vec3(c) + vec3(0.5)) * bp.voxelSize;
}

vec3 brickCellCenter(uint b, ivec3 c, int level) {
    return brickMinWorld(b) + (vec3(c) + vec3(0.5)) * brickLevelCell(level);
}

struct BrickHit {
    float t;
    float tExit;
    vec3 normal;
    uint brick;
    ivec3 cell;
    uint pal;
    uint objectId;
    int level;
};

struct BrickDDA {
    ivec3 cell;
    ivec3 step;
    vec3 tDelta;
    vec3 tNext;
    float t;
    vec3 normal;
    bool consumed;
    int level;
};

///@brief Ray/box slab test against a brick. Returns false if the brick is missed entirely.
bool brickBounds(uint b, vec3 ro, vec3 invD, out float tIn, out float tOut) {
    vec3 bmin = brickMinWorld(b);
    vec3 bmax = bmin + vec3(float(BRICK_DIM) * bp.voxelSize);
    vec3 t0 = (bmin - ro) * invD;
    vec3 t1 = (bmax - ro) * invD;
    vec3 tmin3 = min(t0, t1);
    vec3 tmax3 = max(t0, t1);
    tIn = max(max(tmin3.x, tmin3.y), tmin3.z);
    tOut = min(min(tmax3.x, tmax3.y), tmax3.z);
    return tOut >= max(tIn, 0.0);
}

///@brief Position the iterator on the cell the ray enters at tEnter (>= 0)
void brickDDAStart(uint b, vec3 ro, vec3 rd, vec3 invD, float tEnter, out BrickDDA s) {
    s.level = brickLodLevel(tEnter);
    const float vs = brickLevelCell(s.level);
    const float dim = float(brickLevelDim(s.level));
    vec3 bmin = brickMinWorld(b);
    vec3 p = (ro + rd * tEnter - bmin) / vs;
    // Silhouette rays graze a brick's boundary plane: the entry point lands a hair outside
    // on some axis. Clamping it into the boundary cell would report a voxel the ray never
    // crosses and give it an exit distance before its entry. Treat a clear overshoot as a
    // miss (the iterator starts outside), and never let a boundary crossing precede tEnter.
    const float slack = 1e-3;
    if (any(lessThan(p, vec3(-slack))) || any(greaterThan(p, vec3(dim + slack)))) {
        s.cell = ivec3(-1);
        s.step = ivec3(0);
        s.tDelta = vec3(1e30);
        s.tNext = vec3(1e30);
        s.t = tEnter;
        s.normal = vec3(0.0);
        s.consumed = true;
        return;
    }
    p = clamp(p, vec3(1e-4), vec3(dim - 1e-4));

    s.cell = ivec3(floor(p));
    s.step = ivec3(sign(rd));
    s.tDelta = abs(invD) * vs;
    vec3 nextBoundary = (vec3(s.cell) + max(vec3(s.step), vec3(0.0))) * vs + bmin;
    s.tNext = max((nextBoundary - ro) * invD, vec3(tEnter));
    if (rd.x == 0.0) s.tNext.x = 1e30;
    if (rd.y == 0.0) s.tNext.y = 1e30;
    if (rd.z == 0.0) s.tNext.z = 1e30;
    s.t = tEnter;
    s.consumed = false;

    // normal of the brick face we came through; none if the ray started inside
    vec3 t0 = (bmin - ro) * invD;
    vec3 t1 = (bmin + vec3(dim * vs) - ro) * invD;
    vec3 tmin3 = min(t0, t1);
    float m = max(max(tmin3.x, tmin3.y), tmin3.z);
    if (tEnter <= 0.0) s.normal = vec3(0.0);
    else if (m == tmin3.x) s.normal = vec3(-float(s.step.x), 0.0, 0.0);
    else if (m == tmin3.y) s.normal = vec3(0.0, -float(s.step.y), 0.0);
    else s.normal = vec3(0.0, 0.0, -float(s.step.z));
}

///@brief Step the iterator into the next cell along the ray
void brickDDAStep(inout BrickDDA s) {
    if (s.tNext.x < s.tNext.y && s.tNext.x < s.tNext.z) {
        s.t = s.tNext.x;
        s.tNext.x += s.tDelta.x;
        s.cell.x += s.step.x;
        s.normal = vec3(-float(s.step.x), 0.0, 0.0);
    } else if (s.tNext.y < s.tNext.z) {
        s.t = s.tNext.y;
        s.tNext.y += s.tDelta.y;
        s.cell.y += s.step.y;
        s.normal = vec3(0.0, -float(s.step.y), 0.0);
    } else {
        s.t = s.tNext.z;
        s.tNext.z += s.tDelta.z;
        s.cell.z += s.step.z;
        s.normal = vec3(0.0, 0.0, -float(s.step.z));
    }
    s.consumed = false;
}

bool brickDDAInside(BrickDDA s) {
    return !(any(lessThan(s.cell, ivec3(0))) || any(greaterThanEqual(s.cell, ivec3(brickLevelDim(s.level)))));
}

bool brickDDANext(uint b, inout BrickDDA s, float tMax, out BrickHit hit) {
    if (!brickDDAInside(s)) return false;
    for (int iter = 0; iter < 3 * BRICK_DIM + 1; ++iter) {
        if (!s.consumed && brickOccupiedLod(b, s.cell, s.level)) {
            if (s.t >= tMax) return false;
            hit.t = s.t;
            hit.normal = s.normal;
            hit.brick = b;
            hit.cell = s.cell;
            hit.level = s.level;
            hit.pal = brickPaletteIndexLod(b, s.cell, s.level);
            hit.objectId = bricks[b].objectId;
            // extend over following cells of the same palette entry; opaque hits never
            // need their exit distance, so skip the walk for them
            bool opaque = (palette[hit.pal].colorRGBA8 >> 24) >= 254u;
            for (int run = 0; run < 3 * BRICK_DIM && !opaque; ++run) {
                BrickDDA peek = s;
                brickDDAStep(peek);
                if (!brickDDAInside(peek) || !brickOccupiedLod(b, peek.cell, s.level)) break;
                if (brickPaletteIndexLod(b, peek.cell, s.level) != hit.pal) break;
                s = peek;
            }
            hit.tExit = min(s.tNext.x, min(s.tNext.y, s.tNext.z));
            s.consumed = true;
            return true;
        }
        brickDDAStep(s);
        if (s.t >= tMax) return false;
        if (!brickDDAInside(s)) return false;
    }
    return false;
}

///@brief First occupied voxel in brick b along the ray, or false
bool brickDDAFirst(uint b, vec3 ro, vec3 rd, vec3 invD, float tEnter, float tMax, out BrickHit hit) {
    BrickDDA s;
    brickDDAStart(b, ro, rd, invD, tEnter, s);
    return brickDDANext(b, s, tMax, hit);
}

///@brief Closest occupied voxel over the whole scene. skipObjectId excludes one object (-1 = none).
bool brickTrace(vec3 ro, vec3 rd, vec3 invD, float tMax, int skipObjectId, out BrickHit best) {
    rayQueryEXT rq;
    rayQueryInitializeEXT(rq, tlas, gl_RayFlagsNoneEXT, 0xFF, ro, 0.0, rd, tMax);
    float tBest = tMax;
    bool found = false;
    while (rayQueryProceedEXT(rq)) {
        if (rayQueryGetIntersectionTypeEXT(rq, false) != gl_RayQueryCandidateIntersectionAABBEXT) continue;
        uint b = uint(rayQueryGetIntersectionPrimitiveIndexEXT(rq, false));
        if (int(bricks[b].objectId) == skipObjectId) continue;
        float tIn, tOut;
        if (!brickBounds(b, ro, invD, tIn, tOut)) continue;
        if (tIn >= tBest) continue;
        BrickHit h;
        if (brickDDAFirst(b, ro, rd, invD, max(tIn, 0.0), min(tOut, tBest), h) && h.t < tBest) {
            tBest = h.t;
            best = h;
            found = true;
            rayQueryGenerateIntersectionEXT(rq, h.t);
        }
    }
    return found;
}

///@brief Extent word for a palette entry: marks static and cache-reusable surfaces
uint brickPaletteExtent(uint pal) {
    uint f = palette[pal].flags;
    return ((f & PALETTE_FLAG_STATIC) != 0u ? BRICK_EXTENT_STATIC : 0u)
         | ((f & PALETTE_FLAG_REUSE)  != 0u ? BRICK_EXTENT_REUSE  : 0u);
}

vec4 brickPaletteColor(uint pal) {
    uint c = palette[pal].colorRGBA8;
    vec4 rgba = vec4(float(c & 0xFFu), float((c >> 8) & 0xFFu), float((c >> 16) & 0xFFu), float((c >> 24) & 0xFFu));
    return rgba / 255.0;
}

// A voxel or coarse cell is identified across pipeline stages as brick * BRICK_ID_STRIDE +
// slot, which fits the int slots that used to carry point-array indices (up to 2M bricks).
int brickVoxelId(uint b, ivec3 c, int level) {
    return int(b * uint(BRICK_ID_STRIDE) + BRICK_LOD_BASE[level] + uint(brickCellSlot(c, level)));
}

///@brief The voxel or coarse cell behind an id in the point-array format, so shading code
///       written against GPURenderData keeps working (extent is always one cell).
GPURenderData brickPoint(int id) {
    uint b = uint(id) / uint(BRICK_ID_STRIDE);
    uint slot = uint(id) % uint(BRICK_ID_STRIDE);
    int level = slot >= BRICK_LOD_BASE[3] ? 3 : slot >= BRICK_LOD_BASE[2] ? 2 : slot >= BRICK_LOD_BASE[1] ? 1 : 0;
    int i = int(slot - BRICK_LOD_BASE[level]);
    int dim = brickLevelDim(level);
    ivec3 c = ivec3(i % dim, (i / dim) % dim, i / (dim * dim));
    uint pal = brickPaletteIndexLod(b, c, level);
    GPURenderData p;
    p.position = brickCellCenter(b, c, level);
    p.size = brickLevelCell(level);
    p.color = palette[pal].colorRGBA8;
    p.materialIdx = palette[pal].renderMatIdx;
    p.objectId = int(bricks[b].objectId);
    p.extent = brickPaletteExtent(pal);
    return p;
}