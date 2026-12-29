#ifndef BRICK_DETAIL_GLSL
#define BRICK_DETAIL_GLSL

#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require

layout(buffer_reference, std430, buffer_reference_align = 4) buffer Words { uint at[]; };

layout(push_constant) uniform PC {
    uvec2 jobAddress;
    uvec2 scratchAddress;
    uvec2 outAddress;
    uint outBase;
    uint outUnits;
    uint mode;
    uint first;
    uint count;
    uint table;
    uint tableMask;
    uint nodes;
    uint nodeCount;
    uint items;
    uint stride;
    uint kind;
    uint look;
    uint links;
    uint near;
    uint nearNext;
} pc;

const uint NONE = 0xFFFFFFFFu;

uint job(uint i) { return Words(pc.jobAddress).at[i]; }

void writeDetail(uint i, uint value) {
    if (i - pc.outBase < pc.outUnits) Words(pc.outAddress).at[i - pc.outBase] = value;
}

uint findNode(ivec3 brick) {
    if (any(lessThan(brick, ivec3(0))) || any(greaterThan(brick, ivec3(1022)))) return NONE;
    uint key = uint(brick.x) | uint(brick.y) << 10u | uint(brick.z) << 20u;
    uint h = key * 0x9E3779B1u;
    for (h ^= h >> 16u;; ++h) {
        uint slot = pc.table + 2u * (h & pc.tableMask);
        uint there = job(slot);
        if (there == key) return job(slot + 1u);
        if (there == NONE) return NONE;
    }
}

#endif
