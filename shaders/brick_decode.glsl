#define BRICK_DIM 8
#define BRICK_VOXELS 512

struct GPUBrick {
    float x;
    float y;
    float z;
    float pitch;
    uint bounds;
    uint coarse[3];
};

struct GPUBrickInfo {
    uint objectId;
    uint paletteOffset;
    uint matWordOffset;
    uint detailOffset;
};

struct GPUPaletteEntry {
    uint colorRGBA8;
    uint renderMatIdx;
    uint noise;
    uint flags;
};

layout(constant_id = 0) const uint BRICK_BANKS = 1u;
layout(constant_id = 1) const uint BRICK_BANK_BITS = 25u;
layout(constant_id = 2) const uint BRICK_MAT_BANK_BITS = 29u;
const uint BRICK_MAX_BANKS = 16u;
const uint BRICK_OCC_STRIDE = 16u;
layout(std430, binding = BRICK_BINDING_BASE + 0) readonly buffer BrickBuffer { GPUBrick bricks[]; } brickBanks[BRICK_MAX_BANKS];
layout(std430, binding = BRICK_BINDING_BASE + 1) readonly buffer BrickMats { uint words[]; } matBanks[BRICK_MAX_BANKS];
layout(std430, binding = BRICK_BINDING_BASE + 2) readonly buffer BrickOcc { uint occ[]; } occBanks[BRICK_MAX_BANKS];
layout(std430, binding = BRICK_INFO_BINDING) readonly buffer BrickInfos { GPUBrickInfo infos[]; } infoBanks[BRICK_MAX_BANKS];
layout(std430, binding = BRICK_BINDING_BASE + 3) readonly buffer BrickPalette { GPUPaletteEntry palette[]; };

uint brickBank(uint b) { return BRICK_BANKS == 1u ? 0u : b >> BRICK_BANK_BITS; }
uint brickInBank(uint b) { return BRICK_BANKS == 1u ? b : b & ((1u << BRICK_BANK_BITS) - 1u); }

#define BRICK(b) brickBanks[nonuniformEXT(brickBank(b))].bricks[brickInBank(b)]
#define BRICK_INFO(b) infoBanks[nonuniformEXT(brickBank(b))].infos[brickInBank(b)]

uint brickOccWord(uint b, uint word) {
    return occBanks[nonuniformEXT(brickBank(b))].occ[brickInBank(b) * BRICK_OCC_STRIDE + word];
}
uint brickMatWord(uint i) {
    if (BRICK_BANKS == 1u) return matBanks[0].words[i];
    return matBanks[nonuniformEXT(i >> BRICK_MAT_BANK_BITS)].words[i & ((1u << BRICK_MAT_BANK_BITS) - 1u)];
}

vec3 brickMin(GPUBrick h) { return vec3(h.x, h.y, h.z); }
uint brickSolidPalette(GPUBrick h) { return (h.bounds >> 18u) & 0x1FFu; }
uint brickFarLevel(GPUBrick h) { return (h.coarse[2] >> 22u) & 3u; }

uint brickLowBits(uint word, int n) { return n <= 0 ? 0u : bitCount(word & (0xFFFFFFFFu >> uint(32 - n))); }

uint brickRank(GPUBrick h, uint b, int level, int slot) {
    if (level == 0) {
        uint r = 0u;
        int w = slot >> 5;
        for (int k = 0; k < w; ++k) r += bitCount(brickOccWord(b, uint(k)));
        return r + brickLowBits(brickOccWord(b, uint(w)), slot & 31);
    }
    uint r = (h.coarse[2] >> 9u) & 0x3FFu;
    if (level == 1) return slot < 32 ? r + brickLowBits(h.coarse[0], slot) : r + bitCount(h.coarse[0]) + brickLowBits(h.coarse[1], slot - 32);
    r += bitCount(h.coarse[0]) + bitCount(h.coarse[1]);
    uint l23 = h.coarse[2] & 0xFFu;
    if (level == 2) return r + brickLowBits(l23, slot);
    return r + bitCount(l23);
}

uint brickCellPalette(GPUBrick h, uint b, int level, int slot) {
    uint code = (h.coarse[2] >> 19u) & 7u;
    GPUBrickInfo info = BRICK_INFO(b);
    if (code == 0u) return info.paletteOffset + info.matWordOffset;
    uint off = info.matWordOffset;
    uint bits = 1u << (code - 1u);
    uint paletteWords = max(1u, (1u << bits) >> 2u);
    uint bit = brickRank(h, b, level, slot) * bits;
    uint idx = (brickMatWord(off + paletteWords + (bit >> 5u)) >> (bit & 31u)) & ((1u << bits) - 1u);
    return info.paletteOffset + ((brickMatWord(off + (idx >> 2u)) >> ((idx & 3u) * 8u)) & 0xFFu);
}

const uint BRICK_NO_DETAIL = 0xFFFFFFFFu;
const uint COLOR_BLENDED = 2u;
const int BLEND_FAR_CELLS = 4;

uint brickColorWords(GPUBrick h) { return brickFarLevel(h) > 0u ? 125u : 8u; }
uint brickNormalsAt(GPUBrick h, uint at, uint header) { return at + 1u + uint(bitCount(header & 0xFF00u)) * brickColorWords(h); }

vec3 brickCornerColor(uint i) { return unpackUnorm4x8(brickMatWord(i)).rgb; }

vec3 blendedColor(uint b, uint pal, vec3 p) {
    vec3 own = unpackUnorm4x8(palette[pal].colorRGBA8).rgb;
    uint flags = palette[pal].flags;
    if (((flags >> 2u) & 3u) != COLOR_BLENDED) return own;
    uint at = BRICK_INFO(b).detailOffset;
    if (at == BRICK_NO_DETAIL) return own;
    uint header = brickMatWord(at), group = 1u << (8u + ((flags >> 4u) & 7u));
    if ((header & group) == 0u) return own;
    GPUBrick h = BRICK(b);
    int cells = brickFarLevel(h) > 0u ? BLEND_FAR_CELLS : 1;
    at += 1u + uint(bitCount(header & 0xFF00u & (group - 1u))) * brickColorWords(h);
    vec3 q = clamp((p - brickMin(h)) / (h.pitch * float(BRICK_DIM)), 0.0, 1.0) * float(cells);
    ivec3 c = min(ivec3(q), ivec3(cells - 1));
    vec3 f = q - vec3(c);
    uint y = uint(cells + 1), z = y * y;
    at += uint(c.x) + uint(c.y) * y + uint(c.z) * z;
    vec3 low = mix(mix(brickCornerColor(at), brickCornerColor(at + 1u), f.x), mix(brickCornerColor(at + y), brickCornerColor(at + y + 1u), f.x), f.y);
    at += z;
    vec3 high = mix(mix(brickCornerColor(at), brickCornerColor(at + 1u), f.x), mix(brickCornerColor(at + y), brickCornerColor(at + y + 1u), f.x), f.y);
    return mix(low, high, f.z);
}

vec3 colorNoise(uint b, uint pal, vec3 p, float footprint) {
    uint noise = palette[pal].noise;
    if ((noise & 0xFFFFFFu) == 0u) return vec3(1.0);
    float wave = 0.0005 * exp2(float(noise >> 24) / 12.0);
    if (wave <= footprint) return vec3(1.0);
    GPUBrickInfo info = BRICK_INFO(b);
    GPUPaletteEntry frame = palette[info.paletteOffset];
    p -= uintBitsToFloat(uvec3(frame.colorRGBA8, frame.renderMatIdx, frame.noise));
    vec3 turn = (vec3(uvec3(frame.flags, frame.flags >> 10u, frame.flags >> 20u) & 1023u) - 511.0) / 511.0;
    if (turn != vec3(0.0)) {
        float w = sqrt(max(0.0, 1.0 - dot(turn, turn)));
        p += 2.0 * cross(turn, cross(turn, p) - w * p);
    }
    return vec3(1.0) + unpackUnorm4x8(noise).rgb * detailNoise(p, info.objectId * 0x9e3779b9u, wave, footprint);
}
