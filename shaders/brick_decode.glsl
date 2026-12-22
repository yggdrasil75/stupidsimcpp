const uint BRICK_OCC_STRIDE = 19u;

uint brickObject(uint b) { return bricks[b].object & 0xFFFFFFu; }
uint brickFarLevel(uint b) { return bricks[b].object >> 24u; }
uint brickObjectId(uint b) { return objectHeaders[brickObject(b)].objectId; }
uint brickPaletteBase(uint b) { return objectHeaders[brickObject(b)].paletteOffset; }
float brickPitch(uint b) { return objectHeaders[brickObject(b)].voxelSize * float(1u << (3u * brickFarLevel(b))); }
vec3 brickOrigin(uint b) {
    uint o = brickObject(b);
    return vec3(objectHeaders[o].originX, objectHeaders[o].originY, objectHeaders[o].originZ);
}
uint brickOccBase(uint b) { return b * BRICK_OCC_STRIDE; }

uint brickLowBits(uint word, int n) { return n <= 0 ? 0u : bitCount(word & (0xFFFFFFFFu >> uint(32 - n))); }

uint brickRank(uint b, int level, int slot) {
    uint base = brickOccBase(b);
    if (level == 0) {
        uint r = 0u;
        int w = slot >> 5;
        for (int k = 0; k < w; ++k) r += bitCount(brickOccWords[base + uint(k)]);
        return r + brickLowBits(brickOccWords[base + uint(w)], slot & 31);
    }
    uint r = bricks[b].voxelCount;
    uint l1lo = brickOccWords[base + 16u];
    uint l1hi = brickOccWords[base + 17u];
    if (level == 1) return slot < 32 ? r + brickLowBits(l1lo, slot) : r + bitCount(l1lo) + brickLowBits(l1hi, slot - 32);
    r += bitCount(l1lo) + bitCount(l1hi);
    uint l23 = brickOccWords[base + 18u] & 0xFFu;
    if (level == 2) return r + brickLowBits(l23, slot);
    return r + bitCount(l23);
}

uint brickLocalEntry(uint b, int level, int slot) {
    uint code = (bricks[b].occBounds >> 18u) & 7u;
    uint off = bricks[b].matWordOffset;
    if (code == 0u) return off;
    uint bits = 1u << (code - 1u);
    uint paletteWords = max(1u, (1u << bits) >> 2u);
    uint bit = brickRank(b, level, slot) * bits;
    uint idx = (brickMatWords[off + paletteWords + (bit >> 5u)] >> (bit & 31u)) & ((1u << bits) - 1u);
    return (brickMatWords[off + (idx >> 2u)] >> ((idx & 3u) * 8u)) & 0xFFu;
}
