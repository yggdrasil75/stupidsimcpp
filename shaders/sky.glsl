#include "air_map.glsl"

const float SQUASHED = 0.19;
const float SQUASHED_BELOW = 28.6;
const vec3 LIMB_DARKENING = vec3(0.397, 0.503, 0.652);

vec3 skyTurn(vec4 q, vec3 d) { return d + 2.0 * cross(q.xyz, cross(q.xyz, d) + q.w * d); }

vec4 airAt(vec3 d) { return airFrom(d, cam.skyUp, cam.skyEast.xyz, cam.skyWidth * cam.skyHeight); }

vec3 acrossBody(vec3 d, vec4 body) {
    vec3 across = (d - body.xyz * dot(d, body.xyz)) / sqrt(max(1e-10, 1.0 - body.w * body.w));
    float height = dot(body.xyz, cam.skyUp.xyz);
    vec3 up = cam.skyUp.xyz - body.xyz * height;
    float squashed = 1.0 - SQUASHED * exp(-max(height, 0.0) * SQUASHED_BELOW);
    return across + up * (dot(across, up) / max(dot(up, up), 1e-6) * (1.0 / squashed - 1.0));
}

float bodyFace(vec3 across, vec3 body, float contrast) {
    if (contrast <= 0.0) return 1.0;
    vec3 n = skyTurn(cam.skyRotation, across - body * sqrt(max(0.0, 1.0 - dot(across, across))));
    float plains = 0.65 * valueNoise(n * 1.9 + 3.7) + 0.35 * valueNoise(n * 4.3 + 9.1);
    float craters = valueNoise(n * 11.0) * valueNoise(n * 23.0 + 5.0);
    return 1.0 - contrast * smoothstep(0.42, 0.62, plains) + contrast * 0.5 * (craters - 0.25);
}

vec3 skyBehindBodies(vec3 d) {
    vec4 air = cam.skyUp.xyz == vec3(0.0) ? vec4(0.0, 0.0, 0.0, 1.0) : airAt(d);
    for (int i = 0; i < cam.skyLightCount; ++i)
        if (dot(d, cam.skyLightDir[i].xyz) >= cam.skyLightDir[i].w) return air.rgb;
    d = skyTurn(cam.skyRotation, d);
    float u = clamp(0.5 + atan(d.z, d.x) / (2.0 * PI), 0.0, 0.9999);
    float v = clamp(0.5 - asin(clamp(d.y, -1.0, 1.0)) / PI, 0.0, 0.9999);
    int idx = int(v * float(cam.skyHeight)) * cam.skyWidth + int(u * float(cam.skyWidth));
    return skyPixels[idx].rgb * air.a + air.rgb;
}

vec3 bodyDiscs(vec3 d, float pixel) {
    vec3 light = vec3(0.0);
    for (int i = 0; i < cam.skyLightCount; ++i) {
        vec4 body = cam.skyLightDir[i];
        vec4 disc = cam.skyLightDisc[i];
        if (dot(d, body.xyz) <= 0.0) continue;
        vec3 across = acrossBody(d, body);
        float off = length(across);
        float covered = clamp((1.0 - off) * sqrt(max(1e-10, 1.0 - body.w * body.w)) / max(pixel, 1e-6) + 0.5, 0.0, 1.0);
        if (covered <= 0.0) continue;
        vec3 look = vec3(bodyFace(across, body.xyz, disc.w));
        if (disc.w < 0.0) look = pow(vec3(sqrt(max(1.0 - off * off, 1e-4))), LIMB_DARKENING) * (LIMB_DARKENING + 2.0) * 0.5;
        light += disc.rgb * look * covered;
    }
    return light;
}

vec3 sampleSkybox(vec3 d) { return skyBehindBodies(d) + bodyDiscs(d, 0.0); }

vec3 starlight(vec3 d, float pixel) {
    const float WIDTH = 0.0007, FADE_AT = 0.08;
    vec3 s = skyTurn(cam.skyRotation, d);
    vec2 size = vec2(cam.skyWidth, cam.skyHeight);
    vec2 uv = vec2(0.5 + atan(s.z, s.x) / (2.0 * PI), 0.5 - asin(clamp(s.y, -1.0, 1.0)) / PI);
    ivec2 texel = min(ivec2(uv * size), ivec2(size) - 1);
    float light = skyPixels[texel.y * cam.skyWidth + texel.x].a;
    if (light <= 0.0) return vec3(0.0);
    for (int i = 0; i < cam.skyLightCount; ++i)
        if (dot(d, cam.skyLightDir[i].xyz) >= cam.skyLightDir[i].w) return vec3(0.0);
    vec2 at = (vec2(texel) + 0.25 + 0.5 * vec2(latticeValue(ivec3(texel, 11)), latticeValue(ivec3(texel, 23)))) / size;
    vec2 angle = vec2((at.x - 0.5) * 2.0, 0.5 - at.y) * PI;
    vec3 star = vec3(cos(angle.x) * cos(angle.y), sin(angle.y), sin(angle.x) * cos(angle.y));
    float width = max(WIDTH, 0.6 * pixel), off = length(cross(star, s)) / width;
    float through = cam.skyUp.xyz == vec3(0.0) ? 1.0 : airAt(d).a;
    float dark = clamp(1.0 - dot(skyBehindBodies(d), vec3(0.2126, 0.7152, 0.0722)) / FADE_AT, 0.0, 1.0);
    vec3 hue = mix(vec3(1.0, 0.82, 0.62), vec3(0.72, 0.84, 1.0), latticeValue(ivec3(texel, 37)));
    return hue * (light * through * dark * exp(-2.0 * off * off) * WIDTH / width);
}
