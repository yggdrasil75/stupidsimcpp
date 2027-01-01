#ifndef AIR_MAP_GLSL
#define AIR_MAP_GLSL

const int AIR_WIDTH = 256;
const int AIR_HEIGHT = 256;
const int AIR_ROWS = AIR_HEIGHT / 2;

float airElevation(int row, float horizon) {
    float x = (float(row % AIR_ROWS) + 0.5) / float(AIR_ROWS);
    return row < AIR_ROWS ? horizon + (0.5 * PI - horizon) * x * x : horizon - (0.5 * PI + horizon) * x * x;
}

vec4 airFrom(vec3 d, vec4 up, vec3 east, int first) {
    float elevation = asin(clamp(dot(d, up.xyz), -1.0, 1.0));
    bool sky = elevation >= up.w;
    float part = sky ? (elevation - up.w) / (0.5 * PI - up.w) : (up.w - elevation) / (0.5 * PI + up.w);
    float fy = clamp(sqrt(part) * float(AIR_ROWS) - 0.5, 0.0, float(AIR_ROWS - 1));
    float fx = fract(atan(dot(d, cross(up.xyz, east)), dot(d, east)) / (2.0 * PI)) * float(AIR_WIDTH) - 0.5;
    if (!sky) first += AIR_ROWS * AIR_WIDTH;
    int x0 = (int(floor(fx)) + AIR_WIDTH) % AIR_WIDTH;
    int x1 = (x0 + 1) % AIR_WIDTH;
    int y0 = first + int(fy) * AIR_WIDTH;
    int y1 = first + min(int(fy) + 1, AIR_ROWS - 1) * AIR_WIDTH;
    return mix(mix(skyPixels[y0 + x0], skyPixels[y0 + x1], fract(fx)), mix(skyPixels[y1 + x0], skyPixels[y1 + x1], fract(fx)), fract(fy));
}

#endif
