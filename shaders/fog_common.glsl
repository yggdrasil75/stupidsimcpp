
bool fogClip(vec3 ro, vec3 invD, float tMax, vec4 minB, vec4 maxB, out float t0, out float t1) {
    vec3 tA = (minB.xyz - ro) * invD;
    vec3 tB = (maxB.xyz - ro) * invD;
    vec3 tMin3 = min(tA, tB);
    vec3 tMax3 = max(tA, tB);
    t0 = max(0.0, max(tMin3.x, max(tMin3.y, tMin3.z)));
    t1 = min(tMax, min(tMax3.x, min(tMax3.y, tMax3.z)));
    return t1 > t0;
}

float fogNoise(vec3 p) {
    vec3 i = floor(p);
    vec3 f = p - i;
    f = f * f * (3.0 - 2.0 * f);
    uvec3 c = uvec3(ivec3(i) + ivec3(1 << 20));
    float n000 = float(pcg_hash(c.x ^ pcg_hash(c.y ^ pcg_hash(c.z)))) / 4294967295.0;
    float n100 = float(pcg_hash((c.x + 1u) ^ pcg_hash(c.y ^ pcg_hash(c.z)))) / 4294967295.0;
    float n010 = float(pcg_hash(c.x ^ pcg_hash((c.y + 1u) ^ pcg_hash(c.z)))) / 4294967295.0;
    float n110 = float(pcg_hash((c.x + 1u) ^ pcg_hash((c.y + 1u) ^ pcg_hash(c.z)))) / 4294967295.0;
    float n001 = float(pcg_hash(c.x ^ pcg_hash(c.y ^ pcg_hash(c.z + 1u)))) / 4294967295.0;
    float n101 = float(pcg_hash((c.x + 1u) ^ pcg_hash(c.y ^ pcg_hash(c.z + 1u)))) / 4294967295.0;
    float n011 = float(pcg_hash(c.x ^ pcg_hash((c.y + 1u) ^ pcg_hash(c.z + 1u)))) / 4294967295.0;
    float n111 = float(pcg_hash((c.x + 1u) ^ pcg_hash((c.y + 1u) ^ pcg_hash(c.z + 1u)))) / 4294967295.0;
    return mix(mix(mix(n000, n100, f.x), mix(n010, n110, f.x), f.y),
               mix(mix(n001, n101, f.x), mix(n011, n111, f.x), f.y), f.z);
}

bool fogUniform(FogVolume fv) {
    return fv.shape.w <= 0.0 && (fv.scatter.w <= 0.0 || fv.absorb.w <= 0.0);
}

float fogShape(FogVolume fv, vec3 x) {
    float s = 1.0;
    if (fv.shape.w > 0.0) s *= exp(-max(0.0, x.z - fv.minB.z) / fv.shape.w);
    if (fv.scatter.w > 0.0 && fv.absorb.w > 0.0) {
        vec3 q = (x + cam.viewOrigin - fv.shape.xyz * float(cam.frameCount)) * fv.scatter.w * vec3(1.0, 1.0, 2.5);
        q += 0.6 * vec3(fogNoise(q * 0.5 + 17.0), fogNoise(q * 0.5 + 41.0), 0.0);
        float n = 0.5 * fogNoise(q) + 0.25 * fogNoise(q * 2.03) + 0.125 * fogNoise(q * 4.01) + 0.0625 * fogNoise(q * 8.07);
        n = smoothstep(0.3, 0.75, n / 0.9375);
        s *= mix(1.0, n, fv.absorb.w);
    }
    return s;
}

vec3 fogTransmittanceSteps(vec3 ro, vec3 rd, vec3 invD, float dist, uint seed, int steps) {
    vec3 tau = vec3(0.0);
    for (int i = 0; i < cam.fogVolumeCount; ++i) {
        FogVolume fv = fogVolumes[i];
        float t0, t1;
        if (!fogClip(ro, invD, dist, fv.minB, fv.maxB, t0, t1)) continue;
        vec3 sigma_t = fv.minB.w * (fv.scatter.rgb + fv.absorb.rgb);
        if (fogUniform(fv)) {
            tau += sigma_t * (t1 - t0);
            continue;
        }
        float h = (t1 - t0) / float(steps);
        float jitter = float(pcg_hash(seed + uint(i) * 7919u) >> 8) / 16777216.0;
        float sum = 0.0;
        for (int k = 0; k < steps; ++k) sum += fogShape(fv, ro + rd * (t0 + (float(k) + jitter) * h));
        tau += sigma_t * sum * h;
    }
    return exp(-tau);
}

vec3 fogTransmittance(vec3 ro, vec3 rd, vec3 invD, float dist, uint seed) {
    return fogTransmittanceSteps(ro, rd, invD, dist, seed, 8);
}
