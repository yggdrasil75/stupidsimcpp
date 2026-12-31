#ifndef LIGHT_GRID_GLSL
#define LIGHT_GRID_GLSL

struct LightCluster {
    vec4 centerRadius;
    vec4 intensityReach;
    uint first;
    uint count;
    uint flicker;
    uint pad;
};

const uint LIGHT_GRID_HEADER = 8u;
const int LIGHT_GRID_SPLIT = 4;
const uint LIGHT_GRID_SPLIT_BIT = 0x80000000u;

layout(std430, binding = LIGHT_CLUSTER_BINDING) readonly buffer LightClusterBuffer { LightCluster lightClusters[]; };
layout(std430, binding = LIGHT_GRID_BINDING) readonly buffer LightGridBuffer { uint lightGrid[]; };

uvec2 gridCellAt(vec3 x) {
    if (lightGrid.length() <= int(LIGHT_GRID_HEADER)) return uvec2(0u);
    float cell = uintBitsToFloat(lightGrid[3]);
    if (cell <= 0.0) return uvec2(0u);
    vec3 o = vec3(uintBitsToFloat(lightGrid[0]), uintBitsToFloat(lightGrid[1]), uintBitsToFloat(lightGrid[2]));
    ivec3 d = ivec3(int(lightGrid[4]), int(lightGrid[5]), int(lightGrid[6]));
    ivec3 c = ivec3(floor((x - o) / cell));
    if (any(lessThan(c, ivec3(0))) || any(greaterThanEqual(c, d))) return uvec2(0u);
    uint i = LIGHT_GRID_HEADER + uint((c.z * d.y + c.y) * d.x + c.x) * 2u;
    while ((lightGrid[i + 1u] & LIGHT_GRID_SPLIT_BIT) != 0u) {
        o += vec3(c) * cell;
        cell /= float(LIGHT_GRID_SPLIT);
        c = clamp(ivec3(floor((x - o) / cell)), ivec3(0), ivec3(LIGHT_GRID_SPLIT - 1));
        i = lightGrid[i] + uint((c.z * LIGHT_GRID_SPLIT + c.y) * LIGHT_GRID_SPLIT + c.x) * 2u;
    }
    return uvec2(lightGrid[i], lightGrid[i + 1u]);
}

#endif
