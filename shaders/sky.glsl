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

///@brief The sky's light from world direction d: a lit body's disc or the texture, seen through the air
vec3 sampleSkybox(vec3 d) {
    vec4 air = cam.skyUp.xyz == vec3(0.0) ? vec4(0.0, 0.0, 0.0, 1.0) : airAt(d);
    for (int i = 0; i < cam.skyLightCount; ++i)
        if (dot(d, cam.skyLightDir[i].xyz) >= cam.skyLightDir[i].w) return cam.skyLightDisc[i].rgb + air.rgb;
    d = skyTurn(cam.skyRotation, d);
    float u = clamp(0.5 + atan(d.z, d.x) / (2.0 * PI), 0.0, 0.9999);
    float v = clamp(0.5 - asin(clamp(d.y, -1.0, 1.0)) / PI, 0.0, 0.9999);
    int idx = int(v * float(cam.skyHeight)) * cam.skyWidth + int(u * float(cam.skyWidth));
    return skyPixels[idx].rgb * air.a + air.rgb;
}
