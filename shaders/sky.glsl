const int AIR_WIDTH = 256;
const int AIR_HEIGHT = 128;

vec3 skyTurn(vec4 q, vec3 d) { return d + 2.0 * cross(q.xyz, cross(q.xyz, d) + q.w * d); }

///@brief What the air adds along d (rgb) and lets through from beyond (a), from the map after the sky texture
vec4 airAt(vec3 d) {
    const float quarter = 0.5 * PI, horizon = cam.skyUp.w;
    float elevation = asin(clamp(dot(d, cam.skyUp.xyz), -1.0, 1.0));
    bool sky = elevation >= horizon;
    float part = sky ? (elevation - horizon) / (quarter - horizon) : (horizon - elevation) / (quarter + horizon);
    const int rows = AIR_HEIGHT / 2;
    float fy = clamp(sqrt(part) * float(rows) - 0.5, 0.0, float(rows - 1));
    float fx = fract(atan(dot(d, cross(cam.skyUp.xyz, cam.skyEast.xyz)), dot(d, cam.skyEast.xyz)) / (2.0 * PI)) * float(AIR_WIDTH) - 0.5;
    int first = cam.skyWidth * cam.skyHeight + (sky ? 0 : rows * AIR_WIDTH);
    int x0 = (int(floor(fx)) + AIR_WIDTH) % AIR_WIDTH, x1 = (x0 + 1) % AIR_WIDTH;
    int y0 = first + int(fy) * AIR_WIDTH, y1 = first + min(int(fy) + 1, rows - 1) * AIR_WIDTH;
    return mix(mix(skyPixels[y0 + x0], skyPixels[y0 + x1], fract(fx)), mix(skyPixels[y1 + x0], skyPixels[y1 + x1], fract(fx)), fract(fy));
}


float bodyFace(vec3 d, vec4 body, float contrast) {
    if (contrast <= 0.0) return 1.0;
    vec3 across = (d - body.xyz * dot(d, body.xyz)) / sqrt(max(1e-8, 1.0 - body.w * body.w));
    vec3 n = skyTurn(cam.skyRotation, across - body.xyz * sqrt(max(0.0, 1.0 - dot(across, across))));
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

vec3 bodyDiscs(vec3 d) {
    for (int i = 0; i < cam.skyLightCount; ++i)
        if (dot(d, cam.skyLightDir[i].xyz) >= cam.skyLightDir[i].w) return cam.skyLightDisc[i].rgb * bodyFace(d, cam.skyLightDir[i], cam.skyLightDisc[i].w);
    return vec3(0.0);
}

vec3 sampleSkybox(vec3 d) { return skyBehindBodies(d) + bodyDiscs(d); }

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
