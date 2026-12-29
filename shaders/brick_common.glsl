#define BRICK_LOD_LEVELS 3
const uint BRICK_LOD_BASE[4] = uint[4](0u, 512u, 576u, 584u);

const uint PALETTE_FLAG_STATIC = 1u << 0;
const uint PALETTE_FLAG_REUSE  = 1u << 1;
const uint BRICK_EXTENT_STATIC = 1u << 30;
const uint BRICK_EXTENT_REUSE  = 1u << 31;
const int MEDIUM_RUNS = 8;
const int MEDIUM_PARTS = 64;
const float MEDIUM_SPAN = 256.0;
const float TOUCHING = 100.0;
const float MEDIUM_DARK_DEPTH = 4.6;
const uint MEDIUM_ABSENT = 0u;
const uint MEDIUM_LEFT = 1u;
const uint MEDIUM_MEETS = 2u;
const uint MEDIUM_DARK = 3u;
const float SMOOTH_LIFT = 1.5;
const int NORMAL_STEPS = 63;
const int NORMAL_MIDDLES = 8;
const float NORMAL_FIRST_MIDDLE = -1.75;
const float NORMAL_STEP_FACE = 0.35;
const uint NO_PALETTE = 0xFFFFFFFFu;
const float HAZE_LEAST = 0.005;
const float HAZE_STEPS = 16.0;
const uint NO_FRAME = 0xFFFFFFFFu;

#ifndef BRICK_BINDING_BASE
#define BRICK_BINDING_BASE 11
#define BRICK_INFO_BINDING 18
#define FRAME_BINDING 19
#endif
#include "brick_decode.glsl"

struct BrickHit {
    float t;
    float tExit;
    vec3 normal;
    uint brick;
    ivec3 cell;
    uint pal;
    int level;
    uint frame;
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

struct LocalRay {
    uint frame;
    vec3 ro;
    vec3 rd;
    vec3 invD;
};

struct MediumRun {
    float from;
    float to;
    vec3 absorb;
    vec3 scatter;
    uint brick;
    uint cell;
};

struct MediumEnd {
    uint what;
    float t;
    BrickHit hit;
    vec3 absorb;
    vec3 scatter;
};

struct VoxelId {
    uint brick;
    int cell;
};

layout(binding = BRICK_BINDING_BASE + 4) uniform BrickParams {
    float voxelSize;
    uint brickCount;
    float lodPixelAngle;
    uint lodMaxLevel;
} bp;

int brickLevelDim(int level) { return BRICK_DIM >> level; }

int brickLodLevel(GPUBrick h, float dist) {
    if (bp.lodMaxLevel == 0u) return 0;
    float voxelsPerPixel = dist * bp.lodPixelAngle / h.pitch;
    return int(min(floor(log2(max(voxelsPerPixel, 1.0))), float(bp.lodMaxLevel)));
}

int brickCellSlot(ivec3 c, int level) {
    int dim = brickLevelDim(level);
    return c.x + c.y * dim + c.z * dim * dim;
}

///@brief Whether a cell holds anything. Fine cells look at the coarse cell around them first
bool brickOccupied(GPUBrick h, ivec3 c, int level) {
    if (level >= 2) return ((h.coarse[2] >> uint(level == 3 ? 8 : brickCellSlot(c, 2))) & 1u) != 0u;
    ivec2 at = level == 0 ? brickMaskAt(c) : ivec2(brickCellSlot(c, 1), 0);
    if ((((at.x < 32 ? h.coarse[0] : h.coarse[1]) >> uint(at.x & 31)) & 1u) == 0u) return false;
    return level == 1 || brickVoxelAt(h, at);
}

void brickOccupiedBox(GPUBrick h, out vec3 lo, out vec3 hi) {
    uint o = h.bounds;
    vec3 base = brickMin(h);
    lo = base + vec3(float(o & 7u), float((o >> 3) & 7u), float((o >> 6) & 7u)) * h.pitch;
    hi = base + vec3(float(((o >> 9) & 7u) + 1u), float(((o >> 12) & 7u) + 1u), float(((o >> 15) & 7u) + 1u)) * h.pitch;
}

int normalCellSlot(GPUBrick h, ivec3 c, int level) {
    if (level <= 1) return brickCellSlot(level == 0 ? c >> 1 : c, 1);
    int span = 1 << (level - 1);
    for (int i = 0; i < span * span * span; ++i) {
        int s = brickCellSlot(c * span + ivec3(i % span, (i / span) % span, i / (span * span)), 1);
        if (((h.coarse[s >> 5] >> uint(s & 31)) & 1u) != 0u) return s;
    }
    return 0;
}


///@param face, dir In the brick's frame, as is the result
vec3 smoothNormal(uint b, ivec3 c, int level, vec3 face, vec3 dir) {
    uint at = BRICK_INFO(b).detailOffset;
    if (at == BRICK_NO_DETAIL) return face;
    uint header = brickMatWord(at);
    if ((header & 0xFFu) == 0u) return face;
    GPUBrick h = BRICK(b);
    int slot = normalCellSlot(h, c, level);
    uint i = brickCoarseRank(h, slot);
    uint packed = (brickMatWord(brickNormalsAt(h, at) + (i >> 1u)) >> ((i & 1u) * 16u)) & 0xFFFFu;
    if (packed == 0xFFFFu) return face;
    bool unsure = (packed & 1u) != 0u;
    int middle = int(packed >> 1u) % NORMAL_MIDDLES, axis = int(packed >> 1u) / NORMAL_MIDDLES;
    vec2 e = vec2(axis / NORMAL_STEPS, axis % NORMAL_STEPS) * (2.0 / float(NORMAL_STEPS - 1)) - 1.0;
    e = vec2(e.x + e.y, e.x - e.y) * 0.5;
    vec3 n = normalize(vec3(e, 1.0 - abs(e.x) - abs(e.y)));

    float along = dot(n, face);
    if (abs(along) < NORMAL_STEP_FACE) {
        vec3 open = (vec3(c) + 0.5 + face) * float(1 << level) - vec3(ivec3(slot & 3, (slot >> 2) & 3, slot >> 4) * 2 + 1);
        along = unsure ? -dot(n, dir) : dot(open, n) - NORMAL_FIRST_MIDDLE - 0.5 * float(middle);
    }
    n = normalize(mix(face, along < 0.0 ? -n : n, float(header & 0xFFu) / 255.0));
    ivec3 above = ivec3(floor(vec3(c) + 0.5 + 0.5 * face + SMOOTH_LIFT * n));
    bool inBrick = above == clamp(above, ivec3(0), ivec3(brickLevelDim(level) - 1));
    if (inBrick ? brickOccupied(h, above, level) : unsure) return face;
    float toward = -dot(n, dir);
    return toward < 0.05 ? normalize(n - dir * (0.05 - toward)) : n;
}

///@brief A distance too small to see that still counts at p: a thousandth of a voxel, or more where floats are coarser
float smallStep(vec3 p, float voxel) {
    vec3 a = abs(p);
    return max(voxel * 1e-3, max(a.x, max(a.y, a.z)) * 5e-7);
}


///@brief Ray/box slab test against the occupied part of a brick. Returns false if it is missed.
bool brickBounds(GPUBrick h, vec3 ro, vec3 invD, out float tIn, out float tOut) {
    vec3 bmin, bmax;
    brickOccupiedBox(h, bmin, bmax);
    vec3 t0 = (bmin - ro) * invD;
    vec3 t1 = (bmax - ro) * invD;
    vec3 tmin3 = min(t0, t1);
    vec3 tmax3 = max(t0, t1);
    tIn = max(max(tmin3.x, tmin3.y), tmin3.z);
    tOut = min(min(tmax3.x, tmax3.y), tmax3.z);
    return tOut >= max(tIn, 0.0);
}

///@brief Position the iterator on the cell the ray enters at tEnter (>= 0)
void brickDDAStart(GPUBrick h, vec3 ro, vec3 rd, vec3 invD, float tEnter, out BrickDDA s) {
    s.level = brickLodLevel(h, tEnter);
    const float vs = h.pitch * float(1 << s.level);
    const float dim = float(brickLevelDim(s.level));
    vec3 bmin = brickMin(h);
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

    vec3 boxLo, boxHi;
    brickOccupiedBox(h, boxLo, boxHi);
    vec3 t0 = (boxLo - ro) * invD;
    vec3 t1 = (boxHi - ro) * invD;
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

bool brickDDANext(GPUBrick g, uint b, inout BrickDDA s, float tMax, out BrickHit hit) {
    if (!brickDDAInside(s)) return false;
    for (int iter = 0; iter < 3 * BRICK_DIM + 1; ++iter) {
        if (!s.consumed && brickOccupied(g, s.cell, s.level)) {
            if (s.t >= tMax) return false;
            hit.t = s.t;
            hit.normal = s.normal;
            hit.brick = b;
            hit.cell = s.cell;
            hit.level = s.level;
            hit.pal = brickBlocks(g) ? NO_PALETTE : brickCellPalette(g, b, s.level, brickCellSlot(s.cell, s.level));
            bool opaque = hit.pal == NO_PALETTE || (palette[hit.pal] >> 24u) >= 254u;
            for (int run = 0; run < 3 * BRICK_DIM && !opaque; ++run) {
                BrickDDA peek = s;
                brickDDAStep(peek);
                if (!brickDDAInside(peek) || !brickOccupied(g, peek.cell, s.level)) break;
                if (brickCellPalette(g, b, s.level, brickCellSlot(peek.cell, s.level)) != hit.pal) break;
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

bool brickDDABlocked(GPUBrick g, BrickDDA s, float tMax) {
    for (int iter = 0; iter < 3 * BRICK_DIM + 1 && s.t < tMax && brickDDAInside(s); ++iter) {
        if (brickOccupied(g, s.cell, s.level)) return true;
        brickDDAStep(s);
    }
    return false;
}

///@brief First occupied voxel in brick b along the ray, or false
bool brickDDAFirst(GPUBrick g, uint b, vec3 ro, vec3 rd, vec3 invD, float tEnter, float tMax, out BrickHit hit) {
    BrickDDA s;
    brickDDAStart(g, ro, rd, invD, tEnter, s);
    return brickDDANext(g, b, s, tMax, hit);
}

vec3 safe_invDir(vec3 d);

void enterFrame(rayQueryEXT rq, inout LocalRay r) {
    uint frame = uint(rayQueryGetIntersectionInstanceIdEXT(rq, false));
    if (frame == r.frame) return;
    r.frame = frame;
    r.ro = rayQueryGetIntersectionObjectRayOriginEXT(rq, false);
    r.rd = rayQueryGetIntersectionObjectRayDirectionEXT(rq, false);
    r.invD = safe_invDir(r.rd);
}

uint brickCandidate(rayQueryEXT rq) {
    return uint(rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false))
         + (rayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetEXT(rq, false) << 24u)
         + uint(rayQueryGetIntersectionPrimitiveIndexEXT(rq, false));
}

bool seesThrough(uint pal) { return pal != NO_PALETTE && opacityOf(palette[pal]) < 0.99; }

float headStart(BrickHit h, vec3 p, float voxel) { return seesThrough(h.pal) ? 2.0 * smallStep(p, voxel) : 0.0; }

///@brief Closest occupied voxel over the whole scene. skipObjectId excludes one object (-1 = none).
bool brickTrace(vec3 ro, vec3 rd, float tMax, int skipObjectId, out BrickHit best) {
    rayQueryEXT rq;
    rayQueryInitializeEXT(rq, tlas, gl_RayFlagsNoneEXT, 0xFF, ro, 0.0, rd, tMax);
    LocalRay r;
    r.frame = NO_FRAME;
    float tBest = tMax;
    float reach = tMax;
    bool found = false;
    while (rayQueryProceedEXT(rq)) {
        if (rayQueryGetIntersectionTypeEXT(rq, false) != gl_RayQueryCandidateIntersectionAABBEXT) continue;
        uint b = brickCandidate(rq);
        GPUBrick g = BRICK(b);
        enterFrame(rq, r);
        float tIn, tOut;
        if (!brickBounds(g, r.ro, r.invD, tIn, tOut)) continue;
        float tie = brickBlocks(g) ? 0.0 : 2.0 * smallStep(ro + rd * max(tIn, 0.0), g.pitch);
        if (tIn >= tBest + tie) continue;
        if (skipObjectId != -1 && int(BRICK_INFO(b).objectId) == skipObjectId) continue;
        BrickHit h;
        if (!brickDDAFirst(g, b, r.ro, r.rd, r.invD, max(tIn, 0.0), min(tOut, tBest + tie), h)) continue;
        float at = h.t - headStart(h, ro + rd * h.t, g.pitch);
        if (at >= tBest) continue;
        tBest = at;
        best = h;
        best.frame = r.frame;
        found = true;
        reach = min(reach, h.t + 2.0 * smallStep(ro + rd * h.t, g.pitch));
        rayQueryGenerateIntersectionEXT(rq, reach);
    }
    return found;
}

///@brief Nearest occupied voxel beyond tAfter
bool brickTraceAfter(vec3 ro, vec3 rd, float tAfter, float tMax, float step, out BrickHit best) {
    rayQueryEXT rq;
    rayQueryInitializeEXT(rq, tlas, gl_RayFlagsNoneEXT, 0xFF, ro, max(tAfter, 0.0), rd, tMax);
    LocalRay r;
    r.frame = NO_FRAME;
    float tBest = tMax;
    bool found = false;
    while (rayQueryProceedEXT(rq)) {
        if (rayQueryGetIntersectionTypeEXT(rq, false) != gl_RayQueryCandidateIntersectionAABBEXT) continue;
        uint b = brickCandidate(rq);
        GPUBrick g = BRICK(b);
        enterFrame(rq, r);
        float tIn, tOut;
        if (!brickBounds(g, r.ro, r.invD, tIn, tOut)) continue;
        if (tIn >= tBest || tOut <= tAfter) continue;
        BrickDDA dda;
        brickDDAStart(g, r.ro, r.rd, r.invD, max(tIn, 0.0), dda);
        BrickHit h;
        while (brickDDANext(g, b, dda, min(tOut, tBest), h)) {
            if (h.tExit <= tAfter + step) continue;
            h.t = max(h.t, tAfter);
            if (h.t < tBest) {
                tBest = h.t;
                best = h;
                best.frame = r.frame;
                found = true;
                rayQueryGenerateIntersectionEXT(rq, h.t);
            }
            break;
        }
    }
    return found;
}


vec3 srgbToLinear(vec3 c);

vec3 hazeAt(uint b, VoxelLook v, vec3 p) {
    if ((v.flags & PALETTE_FLAG_HAZE) == 0u) return vec3(0.0);
    float code = float(surfaceMaterialAt(b, v, p, NO_DETAIL).materialProps >> 24u);
    return min(code, 1.0) * HAZE_LEAST * exp2(max(code - 1.0, 0.0) / HAZE_STEPS) * srgbToLinear(surfaceColorAt(b, v, p, NO_DETAIL));
}

vec3 extinctionAt(uint b, VoxelLook v, vec3 p) { return absorptionAt(b, v, p) + hazeAt(b, v, p); }

float schlickAt(float cosine, float eta) {
    float c = min(cosine, 1.0);
    if (eta > 1.0) {
        float sine2 = eta * eta * (1.0 - c * c);
        if (sine2 >= 1.0) return 1.0;
        c = sqrt(1.0 - sine2);
    }
    return pow(1.0 - c, 5.0);
}

vec3 hazeColor(vec3 absorb, vec3 scatter) {
    vec3 depth = absorb + scatter;
    return scatter / max(depth, vec3(1e-6)) * (vec3(1.0) - exp(-depth));
}



uint packCell(ivec3 c, int level) { return uint(c.x | c.y << 3 | c.z << 6 | level << 9); }

ivec3 lastCell(GPUBrick g, LocalRay r, float tOut) {
    ivec3 low = ivec3(g.bounds & 7u, (g.bounds >> 3u) & 7u, (g.bounds >> 6u) & 7u), high = ivec3((g.bounds >> 9u) & 7u, (g.bounds >> 12u) & 7u, (g.bounds >> 15u) & 7u);
    vec3 lo, hi;
    brickOccupiedBox(g, lo, hi);
    vec3 ends = max((lo - r.ro) * r.invD, (hi - r.ro) * r.invD);
    ivec3 c = clamp(ivec3(floor((r.ro + r.rd * tOut - brickMin(g)) / g.pitch)), low, high);
    return ivec3(mix(vec3(c), mix(vec3(low), vec3(high), greaterThan(r.rd, vec3(0.0))), equal(ends, vec3(tOut))));
}

MediumRun joinRuns(MediumRun a, MediumRun b) {
    MediumRun last = b.to > a.to ? b : a;
    return MediumRun(min(a.from, b.from), last.to, a.absorb + b.absorb, a.scatter + b.scatter, last.brick, last.cell);
}

MediumEnd mediumTrace(vec3 ro, vec3 rd, float from, float tMax, int objectId) {
    MediumEnd end;
    end.what = MEDIUM_ABSENT;
    end.t = from;
    end.absorb = vec3(0.0);
    end.scatter = vec3(0.0);
    BrickHit around;
    around.tExit = -1.0;
    uint lastBrick = 0u, lastPlace = 0u, known = NO_PALETTE;
    vec3 absorb, scatter;
    float span = tMax, widest = tMax;
    bool sized = false;
    for (int part = 0; part < MEDIUM_PARTS && end.what == MEDIUM_ABSENT; ++part) {
        MediumRun runs[MEDIUM_RUNS];
        int waiting = 0;
        float limit = min(tMax, end.t + span), begin = end.t;
        bool meets = false;
        BrickHit other;
        rayQueryEXT rq;
        rayQueryInitializeEXT(rq, tlas, gl_RayFlagsNoneEXT, 0xFF, ro, begin, rd, limit);
        LocalRay r;
        r.frame = NO_FRAME;
        while (rayQueryProceedEXT(rq)) {
            if (rayQueryGetIntersectionTypeEXT(rq, false) != gl_RayQueryCandidateIntersectionAABBEXT) continue;
            uint b = brickCandidate(rq);
            GPUBrick g = BRICK(b);
            enterFrame(rq, r);
            float tIn, tOut;
            if (!brickBounds(g, r.ro, r.invD, tIn, tOut) || tIn >= limit || tOut <= begin) continue;
            GPUBrickInfo info = BRICK_INFO(b);
            bool own = int(info.objectId) == objectId;
            float thin = smallStep(ro + rd * max(tIn, begin), g.pitch), before = limit;
            uint solid = own ? brickSolidPalette(g) : 0u;
            BrickDDA dda;
            if (solid == 0u) brickDDAStart(g, r.ro, r.rd, r.invD, max(tIn, 0.0), dda);
            for (int k = 0; k < 3 * BRICK_DIM; ++k) {
                BrickHit h;
                uint place;
                if (solid != 0u) {
                    if (k > 0) break;
                    h.t = max(tIn, 0.0);
                    h.tExit = tOut;
                    h.pal = info.paletteOffset + 2u * (solid - 1u);
                    place = packCell(lastCell(g, r, tOut), 0);
                } else {
                    if (!brickDDANext(g, b, dda, min(tOut, limit), h)) break;
                    place = packCell(dda.cell, h.level);
                }
                if (h.tExit <= begin + thin) continue;
                if (!own) {
                    h.frame = r.frame;
                    if (h.t <= from + thin && seesThrough(h.pal)) {
                        if (h.tExit > around.tExit) around = h;
                        continue;
                    }
                    h.t = max(h.t, begin);
                    if (h.t < limit) {
                        limit = h.t;
                        other = h;
                        meets = true;
                    }
                    break;
                }
                if (!sized && h.t <= from + TOUCHING * thin) {
                    sized = true;
                    widest = MEDIUM_SPAN * g.pitch;
                    span = 0.25 * widest;
                    if (from + span < limit) {
                        limit = from + span;
                        meets = false;
                    }
                }
                if (h.pal != known) {
                    VoxelLook look = paletteLook(info.paletteOffset, h.pal);
                    vec3 middle = r.ro + r.rd * (0.5 * (h.t + h.tExit));
                    absorb = absorptionAt(b, look, middle);
                    scatter = hazeAt(b, look, middle);
                    bool varies = colorRole(look.flags) == ROLE_BLENDED || materialRole(look.flags).x == ROLE_BLENDED;
                    known = varies ? NO_PALETTE : h.pal;
                }
                MediumRun run = MediumRun(h.t, h.tExit, absorb * (h.tExit - h.t), scatter * (h.tExit - h.t), b, place);
                float gap = TOUCHING * thin;
                for (int i = 0; i < waiting; ) {
                    if (run.from <= runs[i].to + gap && runs[i].from <= run.to + gap) {
                        run = joinRuns(run, runs[i]);
                        runs[i] = runs[--waiting];
                        i = 0;
                    } else {
                        ++i;
                    }
                }
                if (run.from <= end.t + gap) {
                    if (run.to <= end.t) continue;
                    float share = min((run.to - end.t) / (run.to - run.from), 1.0);
                    end.absorb += run.absorb * share;
                    end.scatter += run.scatter * share;
                    end.t = run.to;
                    lastBrick = run.brick;
                    lastPlace = run.cell;
                } else if (waiting < MEDIUM_RUNS) {
                    runs[waiting++] = run;
                } else {
                    for (int i = 0; i < MEDIUM_RUNS; ++i) {
                        if (runs[i].from <= run.from) continue;
                        MediumRun nearer = run;
                        run = runs[i];
                        runs[i] = nearer;
                    }
                    if (run.from < limit) {
                        limit = run.from;
                        meets = false;
                    }
                }
            }
            if (limit < before) rayQueryGenerateIntersectionEXT(rq, limit);
        }

        if (end.t <= from) return end;
        float gap = TOUCHING * smallStep(ro + rd * end.t, BRICK(lastBrick).pitch);
        if (end.t < limit - gap) {
            end.what = around.tExit > end.t + gap ? MEDIUM_MEETS : MEDIUM_LEFT;
            if (end.what == MEDIUM_MEETS) end.hit = around;
            break;
        }
        if (meets || limit >= tMax) {
            float share = clamp((limit - from) / (end.t - from), 0.0, 1.0);
            end.absorb *= share;
            end.scatter *= share;
            end.t = limit;
            end.what = meets ? MEDIUM_MEETS : MEDIUM_DARK;
            if (meets) end.hit = other;
            break;
        }
        vec3 depth = end.absorb + end.scatter;
        float least = min(depth.x, min(depth.y, depth.z));
        if (least >= MEDIUM_DARK_DEPTH) end.what = MEDIUM_DARK;
        span = min(widest, 1.01 * (MEDIUM_DARK_DEPTH / max(least, 1e-6) - 1.0) * (end.t - from) + gap);
    }
    if (end.what == MEDIUM_ABSENT) end.what = MEDIUM_DARK;
    if (end.what == MEDIUM_MEETS) return end;
    end.hit.t = from;
    end.hit.tExit = end.t;
    end.hit.normal = vec3(0.0);
    end.hit.brick = lastBrick;
    end.hit.cell = ivec3(lastPlace & 7u, (lastPlace >> 3u) & 7u, (lastPlace >> 6u) & 7u);
    end.hit.level = int(lastPlace >> 9u);
    end.hit.pal = NO_PALETTE;
    end.hit.frame = BRICK_INFO(lastBrick).frame;
    return end;
}

uint brickPaletteExtent(uint flags) {
    return ((flags & PALETTE_FLAG_STATIC) != 0u ? BRICK_EXTENT_STATIC : 0u)
         | ((flags & PALETTE_FLAG_REUSE)  != 0u ? BRICK_EXTENT_REUSE  : 0u);
}

VoxelId brickVoxelId(uint b, ivec3 c, int level) {
    return VoxelId(b, int(BRICK_LOD_BASE[level]) + brickCellSlot(c, level));
}

void brickIdCell(VoxelId id, out ivec3 c, out int level) {
    uint slot = uint(id.cell);
    level = slot >= BRICK_LOD_BASE[3] ? 3 : slot >= BRICK_LOD_BASE[2] ? 2 : slot >= BRICK_LOD_BASE[1] ? 1 : 0;
    int i = int(slot - BRICK_LOD_BASE[level]);
    int dim = brickLevelDim(level);
    c = ivec3(i % dim, (i / dim) % dim, i / (dim * dim));
}

VoxelLook lookOf(VoxelId id) {
    ivec3 c;
    int level;
    brickIdCell(id, c, level);
    return paletteLook(BRICK_INFO(id.brick).paletteOffset, brickCellPalette(BRICK(id.brick), id.brick, level, brickCellSlot(c, level)));
}

GPURenderData brickCellBox(GPUBrick h, GPUBrickInfo info, ivec3 c, int level) {
    GPURenderData p;
    p.size = h.pitch * float(1 << level);
    p.position = brickMin(h) + (vec3(c) + vec3(0.5)) * p.size;
    p.frame = info.frame;
    p.objectId = int(info.objectId);
    p.color = 0u;
    p.chromaticity = 0u;
    p.extent = 0u;
    return p;
}

GPURenderData brickBox(VoxelId id) {
    ivec3 c;
    int level;
    brickIdCell(id, c, level);
    return brickCellBox(BRICK(id.brick), BRICK_INFO(id.brick), c, level);
}

GPURenderData brickPoint(VoxelId id, out VoxelLook look) {
    ivec3 c;
    int level;
    brickIdCell(id, c, level);
    GPUBrick h = BRICK(id.brick);
    GPUBrickInfo info = BRICK_INFO(id.brick);
    look = paletteLook(info.paletteOffset, brickCellPalette(h, id.brick, level, brickCellSlot(c, level)));
    GPURenderData p = brickCellBox(h, info, c, level);
    p.color = look.color;
    p.chromaticity = look.mat.chromaticity;
    p.extent = brickPaletteExtent(look.flags);
    return p;
}
