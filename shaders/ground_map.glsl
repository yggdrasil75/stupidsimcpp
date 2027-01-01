#ifndef GROUND_MAP_GLSL
#define GROUND_MAP_GLSL

const int GROUND_SIZE = 64;
const int GROUND_LEVELS = 7;
const float GROUND_CELL = 160.0;

int groundLevel(int level) {
    int at = 32 * 32;
    for (int i = 0; i < level; ++i) at += (GROUND_SIZE >> i) * (GROUND_SIZE >> i);
    return at;
}

int groundCell(ivec2 c, int level) {
    int size = GROUND_SIZE >> level;
    c = ((c % size) + size) % size;
    return groundLevel(level) + c.y * size + c.x;
}

#endif
