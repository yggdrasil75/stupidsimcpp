#ifndef LIGHT_CELLS_GLSL
#define LIGHT_CELLS_GLSL

///@property Meters between the view cells that everything on the GPU is relative to
const float VIEW_CELL = 32.0;

///@brief Power of two nearest to a voxel's size, as -log2: the cells its lighting is remembered in
int lightCellPower(float voxel) { return clamp(int(round(-log2(voxel))), -5, 30); }

///@brief Hash of a light cell and the side its surface faces, never 0
uint lightCellKey(ivec3 c, int power, uint side) {
    uint h = (side + uint(power + 5) * 6u + 1u) * 0x9e3779b9u;
    h = (h ^ (h >> 16) ^ uint(c.x)) * 0x85ebca6bu;
    h = (h ^ (h >> 16) ^ uint(c.y)) * 0x85ebca6bu;
    h = (h ^ (h >> 16) ^ uint(c.z)) * 0x85ebca6bu;
    h = (h ^ (h >> 13)) * 0xc2b2ae35u;
    return max(h ^ (h >> 16), 1u);
}

#endif
