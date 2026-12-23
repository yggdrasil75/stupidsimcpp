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
    uint normalOffset;
};

struct GPUPaletteEntry {
    uint colorRGBA8;
    uint renderMatIdx;
    uint physMatIdx;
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

///@brief Index in palette of the entry a cell uses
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
