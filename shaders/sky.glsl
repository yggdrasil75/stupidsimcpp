vec3 skyTurn(vec4 q, vec3 d) { return d + 2.0 * cross(q.xyz, cross(q.xyz, d) + q.w * d); }
vec3 worldToSky(vec3 d) { return skyTurn(cam.skyRotation, d); }
vec3 skyToWorld(vec3 d) { return skyTurn(vec4(-cam.skyRotation.xyz, cam.skyRotation.w), d); }

///@brief The sky's light from world direction d: a lit body's disc, or the tinted texture
vec3 sampleSkybox(vec3 d) {
    for (int i = 0; i < cam.skyLightCount; ++i)
        if (dot(d, cam.skyLightDir[i].xyz) >= cam.skyLightDir[i].w) return cam.skyLightDisc[i].rgb;
    d = worldToSky(d);
    float u = 0.5 + (atan(d.z, d.x) / (2.0 * PI));
    float v = 0.5 - (asin(clamp(d.y, -1.0, 1.0)) / PI);
    u = clamp(u, 0.0, 0.9999);
    v = clamp(v, 0.0, 0.9999);
    int x = int(u * float(cam.skyWidth));
    int y = int(v * float(cam.skyHeight));
    int idx = y * cam.skyWidth + x;
    if (idx < 0 || idx >= cam.skyWidth * cam.skyHeight) return cam.bgColor;
    return skyPixels[idx].rgb * cam.skyTint.rgb;
}
