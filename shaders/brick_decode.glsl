#include "frames.glsl"

#define BRICK_DIM 8
#define BRICK_VOXELS 512

const uint BRICK_NO_DETAIL = 0xFFFFFFFFu;
const uint ROLE_BLENDED = 2u;
const uint GROUPS = 8u;
const uint KIND_PROPS = GROUPS;
const uint KIND_ABSORPTION = 2u * GROUPS;
const uint KIND_REFRACTION = 3u * GROUPS;
const float STRETCH_STEPS = 32.0;
const float WIDEST_HIGHLIGHT = 1.2;
const uint PALETTE_FLAG_CLOUDY = 1u << 13;
const uint PALETTE_FLAG_GLOWS = 1u << 14;
const uint PALETTE_FLAG_NOISE = 1u << 15;
const uint PALETTE_FLAG_MATERIAL_NOISE = 1u << 16;
const uint PALETTE_FLAG_HAZE = 1u << 17;
const float NO_DETAIL = 1e30;

struct GPUBrick {
    float x;
    float y;
    float z;
    float pitch;
    uint bounds;
    uint coarse[3];
    uint data;
};

struct GPUBrickInfo {
    uint objectId;
    uint paletteOffset;
    uint detailOffset;
    uint frame;
};

struct GPUMaterial {
    uint chromaticity;
    uint materialProps;
    uint absorption;
    uint refraction;
};

struct VoxelLook {
    uint at;
    uint pal;
    uint color;
    uint flags;
    GPUMaterial mat;
};

layout(constant_id = 0) const uint BRICK_BANKS = 1u;
layout(constant_id = 1) const uint BRICK_BANK_BITS = 25u;
layout(constant_id = 2) const uint BRICK_MAT_BANK_BITS = 29u;
const uint BRICK_MAX_BANKS = 16u;
layout(std430, binding = BRICK_BINDING_BASE + 0) readonly buffer BrickBuffer { GPUBrick bricks[]; } brickBanks[BRICK_MAX_BANKS];
layout(std430, binding = BRICK_BINDING_BASE + 1) readonly buffer BrickMats { uint words[]; } matBanks[BRICK_MAX_BANKS];
layout(std430, binding = BRICK_INFO_BINDING) readonly buffer BrickInfos { GPUBrickInfo infos[]; } infoBanks[BRICK_MAX_BANKS];
layout(std430, binding = BRICK_BINDING_BASE + 3) readonly buffer BrickPalette { uint palette[]; };

uint brickBank(uint b) { return BRICK_BANKS == 1u ? 0u : b >> BRICK_BANK_BITS; }
uint brickInBank(uint b) { return BRICK_BANKS == 1u ? b : b & ((1u << BRICK_BANK_BITS) - 1u); }

bool inFirstBank(uint b) { return BRICK_BANKS == 1u || b < (1u << BRICK_BANK_BITS); }

GPUBrick BRICK(uint b) {
    if (inFirstBank(b)) return brickBanks[0].bricks[b];
    return brickBanks[nonuniformEXT(brickBank(b))].bricks[brickInBank(b)];
}

GPUBrickInfo BRICK_INFO(uint b) {
    GPUBrickInfo info;
    if (inFirstBank(b)) info = infoBanks[0].infos[b];
    else info = infoBanks[nonuniformEXT(brickBank(b))].infos[brickInBank(b)];
    info.frame &= 0xFFFFFFu;
    return info;
}

uint brickGrain(uint b) {
    if (inFirstBank(b)) return infoBanks[0].infos[b].frame >> 24u;
    return infoBanks[nonuniformEXT(brickBank(b))].infos[brickInBank(b)].frame >> 24u;
}

uint brickMatWord(uint i) {
    if (BRICK_BANKS == 1u || i < (1u << BRICK_MAT_BANK_BITS)) return matBanks[0].words[i];
    return matBanks[nonuniformEXT(i >> BRICK_MAT_BANK_BITS)].words[i & ((1u << BRICK_MAT_BANK_BITS) - 1u)];
}

vec3 brickMin(GPUBrick h) { return vec3(h.x, h.y, h.z); }
uint brickSolidPalette(GPUBrick h) { return (h.bounds >> 18u) & 0x1FFu; }
bool brickBlocks(GPUBrick h) { return (h.bounds & (1u << 27u)) != 0u; }
uint brickFarLevel(GPUBrick h) { return (h.coarse[2] >> 22u) & 3u; }

uint brickLowBits(uint word, int n) { return n <= 0 ? 0u : bitCount(word & (0xFFFFFFFFu >> uint(32 - n))); }

uint brickCoarseRank(GPUBrick h, int slot) {
    return slot < 32 ? brickLowBits(h.coarse[0], slot) : bitCount(h.coarse[0]) + brickLowBits(h.coarse[1], slot - 32);
}

ivec2 brickMaskAt(ivec3 c) {
    ivec3 cell = c >> 1;
    ivec3 odd = c & 1;
    return ivec2(cell.x + cell.y * 4 + cell.z * 16, odd.x + odd.y * 2 + odd.z * 4);
}

bool brickVoxelAt(GPUBrick h, ivec2 at) {
    uint r = brickCoarseRank(h, at.x);
    return ((brickMatWord(h.data + (r >> 2u)) >> ((r & 3u) * 8u + uint(at.y))) & 1u) != 0u;
}

uint brickRank(GPUBrick h, int level, int slot) {
    if (level == 0) {
        ivec2 at = brickMaskAt(ivec3(slot & 7, (slot >> 3) & 7, slot >> 6));
        uint bytes = brickCoarseRank(h, at.x), r = 0u;
        for (uint k = 0u; k < bytes >> 2u; ++k) r += bitCount(brickMatWord(h.data + k));
        return r + brickLowBits(brickMatWord(h.data + (bytes >> 2u)), int(bytes & 3u) * 8 + at.y);
    }
    uint r = (h.coarse[2] >> 9u) & 0x3FFu;
    if (level == 1) return r + brickCoarseRank(h, slot);
    r += bitCount(h.coarse[0]) + bitCount(h.coarse[1]);
    uint l23 = h.coarse[2] & 0xFFu;
    if (level == 2) return r + brickLowBits(l23, slot);
    return r + bitCount(l23);
}

uint brickCellPalette(GPUBrick h, uint b, int level, int slot) {
    uint code = (h.coarse[2] >> 19u) & 7u;
    GPUBrickInfo info = BRICK_INFO(b);
    if (code == 0u) return info.paletteOffset + 2u * (h.coarse[2] >> 24u);
    uint off = h.data + ((bitCount(h.coarse[0]) + bitCount(h.coarse[1]) + 3u) >> 2u);
    uint bits = 1u << (code - 1u);
    uint paletteWords = max(1u, (1u << bits) >> 2u);
    uint bit = brickRank(h, level, slot) * bits;
    uint idx = (brickMatWord(off + paletteWords + (bit >> 5u)) >> (bit & 31u)) & ((1u << bits) - 1u);
    return info.paletteOffset + 2u * ((brickMatWord(off + (idx >> 2u)) >> ((idx & 3u) * 8u)) & 0xFFu);
}

GPUMaterial paletteMaterial(uint at, uint flags) {
    uint i = at - 3u * GROUPS - 4u * ((flags >> 24u) + 1u);
    return GPUMaterial(palette[i], palette[i + 1u], palette[i + 2u], palette[i + 3u]);
}

VoxelLook paletteLook(uint at, uint pal) {
    uint flags = palette[pal + 1u];
    return VoxelLook(at, pal, palette[pal], flags, paletteMaterial(at, flags));
}

float opacityOf(uint color) { return float(color >> 24u) / 255.0; }
uint colorRole(uint flags) { return (flags >> 2u) & 3u; }
uint colorGroup(uint flags) { return (flags >> 4u) & 7u; }

uvec2 materialRole(uint flags) {
    uint apart = (flags >> 8u) & 3u;
    return apart == 0u ? uvec2((flags >> 2u) & 3u, colorGroup(flags)) : uvec2(apart - 1u, (flags >> 10u) & 7u);
}

vec3 unpackRefraction(uint v) { return 1.0 + 2.0 * vec3(float(v & 0x7FFu) / 2047.0, float((v >> 11u) & 0x7FFu) / 2047.0, float(v >> 22u) / 1023.0); }

int brickBlendCells(GPUBrick h) { return min(1 << brickFarLevel(h), 4); }

uint brickBlendWords(GPUBrick h) {
    int side = brickBlendCells(h) + 1;
    return uint(side * side * side);
}

uint brickBlendKinds(inout uint at) {
    uint header = brickMatWord(at);
    uint kinds = (header >> 8u) & 0xFFFFu;
    bool more = (header & (1u << 24u)) != 0u;
    if (more) kinds |= brickMatWord(at + 1u) << 16u;
    at += more ? 2u : 1u;
    return kinds;
}

uint brickNormalsAt(GPUBrick h, uint at) {
    uint kinds = brickBlendKinds(at);
    return at + uint(bitCount(kinds)) * brickBlendWords(h);
}

vec4 brickCorner(uint i, uint kind) {
    uint v = brickMatWord(i);
    if (kind < KIND_ABSORPTION) return unpackUnorm4x8(v);
    return vec4(kind < KIND_REFRACTION ? unpackRGB9E5(v) : unpackRefraction(v), 0.0);
}

vec4 brickBlend(uint b, uint kind, vec3 p, vec4 own) {
    uint at = BRICK_INFO(b).detailOffset;
    if (at == BRICK_NO_DETAIL) return own;
    uint kinds = brickBlendKinds(at);
    uint bit = 1u << kind;
    if ((kinds & bit) == 0u) return own;
    GPUBrick h = BRICK(b);
    int cells = brickBlendCells(h);
    at += uint(bitCount(kinds & (bit - 1u))) * brickBlendWords(h);
    vec3 q = clamp((p - brickMin(h)) / (h.pitch * float(BRICK_DIM)), 0.0, 1.0) * float(cells);
    ivec3 c = min(ivec3(q), ivec3(cells - 1));
    vec3 f = q - vec3(c);
    uint y = uint(cells + 1);
    uint z = y * y;
    at += uint(c.x) + uint(c.y) * y + uint(c.z) * z;
    vec4 low = mix(mix(brickCorner(at, kind), brickCorner(at + 1u, kind), f.x), mix(brickCorner(at + y, kind), brickCorner(at + y + 1u, kind), f.x), f.y);
    at += z;
    vec4 high = mix(mix(brickCorner(at, kind), brickCorner(at + 1u, kind), f.x), mix(brickCorner(at + y, kind), brickCorner(at + y + 1u, kind), f.x), f.y);
    return mix(low, high, f.z);
}

vec3 absorptionAt(uint b, VoxelLook v, vec3 p) {
    vec3 own = unpackRGB9E5(v.mat.absorption);
    if ((v.flags & PALETTE_FLAG_CLOUDY) == 0u) return own;
    return brickBlend(b, KIND_ABSORPTION + materialRole(v.flags).y, p, vec4(own, 0.0)).rgb;
}

vec3 refractionAt(uint b, VoxelLook v, vec3 p) {
    vec3 own = unpackRefraction(v.mat.refraction);
    uvec2 role = materialRole(v.flags);
    return role.x == ROLE_BLENDED ? brickBlend(b, KIND_REFRACTION + role.y, p, vec4(own, 0.0)).rgb : own;
}

uint groupNoise(uint at, uint kind) { return palette[at - 3u * GROUPS + kind]; }

uint groupEffects(uint at, uint group) { return groupNoise(at, 2u * GROUPS + group); }

float surfaceNoise(uint b, vec3 p, uint step, uint seed, float footprint, uint stretch) {
    float wave = 0.0005 * exp2(float(step) / 12.0);
    if (wave <= footprint) return 0.0;
    GPUBrickInfo info = BRICK_INFO(b);
    p += frames[info.frame].offset;
    uint grain = stretch == 0u ? 0u : brickGrain(b);
    if (grain != 0u) {
        vec3 along = unpackGrain(grain);
        p -= along * (dot(p, along) * (1.0 - exp2(-float(stretch) / STRETCH_STEPS)));
    }
    return detailNoise(p, info.objectId * 0x9e3779b9u + seed, wave, footprint);
}

vec3 surfaceColorAt(uint b, VoxelLook v, vec3 p, float footprint) {
    vec3 color = unpackUnorm4x8(v.color).rgb;
    if (colorRole(v.flags) == ROLE_BLENDED) color = brickBlend(b, colorGroup(v.flags), p, vec4(color, 1.0)).rgb;
    if (footprint >= NO_DETAIL || (v.flags & PALETTE_FLAG_NOISE) == 0u) return color;
    uint noise = groupNoise(v.at, colorGroup(v.flags));
    return color * (vec3(1.0) + unpackUnorm4x8(noise).rgb * surfaceNoise(b, p, noise >> 24u, 0u, footprint, groupEffects(v.at, colorGroup(v.flags)) & 0xFFu));
}

GPUMaterial surfaceMaterialAt(uint b, VoxelLook v, vec3 p, float footprint) {
    uvec2 role = materialRole(v.flags);
    bool varies = footprint < NO_DETAIL && (v.flags & PALETTE_FLAG_MATERIAL_NOISE) != 0u;
    if (role.x != ROLE_BLENDED && !varies) return v.mat;
    vec4 props = unpackUnorm4x8(v.mat.materialProps);
    if (role.x == ROLE_BLENDED) props = brickBlend(b, KIND_PROPS + role.y, p, props);
    if (varies) {
        uint noise = groupNoise(v.at, GROUPS + role.y), step = noise >> 24u;
        uint stretch = groupEffects(v.at, role.y) & 0xFFu;
        float n = step == 0u ? surfaceNoise(b, p, groupNoise(v.at, colorGroup(v.flags)) >> 24u, 0u, footprint, stretch) : surfaceNoise(b, p, step, 17u, footprint, stretch);
        props.xyz = clamp(props.xyz + unpackSnorm4x8(noise).xyz * n, 0.0, 1.0);
    }
    v.mat.materialProps = packUnorm4x8(props);
    return v.mat;
}

float highlightSpread(uint b, VoxelLook v) {
    uint amount = (groupEffects(v.at, materialRole(v.flags).y) >> 8u) & 0xFFu;
    return amount == 0u || brickGrain(b) == 0u ? 0.0 : float(amount) / 255.0 * WIDEST_HIGHLIGHT;
}

bool isMetal(GPUMaterial m) { return ((m.materialProps >> 8u) & 0xFFu) > 127u; }

int surfaceId(int objectId, GPUMaterial m) { return objectId * 2 + int(isMetal(m)); }
