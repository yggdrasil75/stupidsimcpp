vec2 octEncode(vec3 d) {
    d /= (abs(d.x) + abs(d.y) + abs(d.z));
    vec2 o = d.xy;
    if (d.z < 0.0) {
        o = (1.0 - abs(d.yx)) * vec2(d.x >= 0.0 ? 1.0 : -1.0, d.y >= 0.0 ? 1.0 : -1.0);
    }
    return o * 0.5 + 0.5;
}

vec3 octDecode(vec2 f) {
    f = f * 2.0 - 1.0;
    vec3 d = vec3(f.x, f.y, 1.0 - abs(f.x) - abs(f.y));
    float t = max(-d.z, 0.0);
    d.x += (d.x >= 0.0) ? -t : t;
    d.y += (d.y >= 0.0) ? -t : t;
    return normalize(d);
}

const int FAR_VIEW_RES = 32;

float fogAmount(float t, vec3 fog) { return clamp((t - fog.x) * fog.y, 0.0, fog.z); }

#ifdef FAR_VIEW_BINDING
layout(std430, binding = FAR_VIEW_BINDING) buffer FarViewBuffer { vec4 farView[]; };

vec4 farViewTexel(ivec2 c) {
    ivec2 inside = clamp(c, ivec2(0), ivec2(FAR_VIEW_RES - 1));
    if (c.x != inside.x) inside.y = FAR_VIEW_RES - 1 - inside.y;
    if (c.y != inside.y && c.x == inside.x) inside.x = FAR_VIEW_RES - 1 - inside.x;
    return farView[inside.y * FAR_VIEW_RES + inside.x];
}

vec3 addFog(vec3 color, vec3 dir, float amount) {
    if (amount <= 0.0) return color;
    vec2 at = octEncode(dir) * float(FAR_VIEW_RES) - 0.5;
    ivec2 c = ivec2(floor(at));
    vec2 f = at - vec2(c);
    vec4 far = mix(mix(farViewTexel(c), farViewTexel(c + ivec2(1, 0)), f.x),
                   mix(farViewTexel(c + ivec2(0, 1)), farViewTexel(c + ivec2(1, 1)), f.x), f.y);
    return far.a > 0.0 ? mix(color, far.rgb / far.a, amount) : color;
}

const int FAR_VIEW_FRAMES = 64;
const int FAR_VIEW_RAYS = 4;
const int FAR_VIEW_FIRST_RAYS = 16 * FAR_VIEW_RAYS;
const float FAR_VIEW_BLUR = 0.15;

vec3 farViewRay(ivec2 texel, float u1, float u2) {
    vec3 d = octDecode((vec2(texel) + 0.5) / float(FAR_VIEW_RES));
    vec3 side = normalize(cross(abs(d.z) < 0.9 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0), d));
    float phi = 6.2831853 * u2;
    return normalize(d + FAR_VIEW_BLUR * sqrt(u1) * (cos(phi) * side + sin(phi) * cross(d, side)));
}

bool isFinite(vec4 v) { return !any(isnan(v)) && !any(isinf(v)); }

void addToFarView(ivec2 texel, vec4 sum, int frames) {
    int i = texel.y * FAR_VIEW_RES + texel.x;
    vec4 before = frames == 0 ? vec4(0.0) : farView[i];
    if (!isFinite(before)) before = sum;
    farView[i] = mix(before, sum, 1.0 / float(min(frames + 1, FAR_VIEW_FRAMES)));
}
#endif
