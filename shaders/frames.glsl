#include "light_cells.glsl"

struct GPUFrame {
    vec4 rows[3];
    vec3 offset;
    float turned;
};
layout(std430, binding = FRAME_BINDING) readonly buffer FrameBuffer { GPUFrame frames[]; };

///@brief From a frame's own coordinates to those relative to the view cell, and back
vec3 toView(uint f, vec3 p) { return vec3(dot(frames[f].rows[0], vec4(p, 1.0)), dot(frames[f].rows[1], vec4(p, 1.0)), dot(frames[f].rows[2], vec4(p, 1.0))); }
vec3 toLocal(uint f, vec3 p) {
    vec4 x = frames[f].rows[0], y = frames[f].rows[1], z = frames[f].rows[2];
    p -= vec3(x.w, y.w, z.w);
    return frames[f].turned == 0.0 ? p : x.xyz * p.x + y.xyz * p.y + z.xyz * p.z;
}

vec3 turnToView(uint f, vec3 d) {
    if (frames[f].turned == 0.0) return d;
    return vec3(dot(frames[f].rows[0].xyz, d), dot(frames[f].rows[1].xyz, d), dot(frames[f].rows[2].xyz, d));
}
vec3 turnToLocal(uint f, vec3 d) {
    if (frames[f].turned == 0.0) return d;
    return frames[f].rows[0].xyz * d.x + frames[f].rows[1].xyz * d.y + frames[f].rows[2].xyz * d.z;
}
