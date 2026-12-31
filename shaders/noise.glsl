const int NOISE_OCTAVES = 3;
const float NOISE_STEP = 3.0;
const float NOISE_GAIN = 0.7;
const float NOISE_CONTRAST = 3.0;

float latticeValue(ivec3 c, uint seed) {
    uint h = seed ^ uint(c.x) * 0x8da6b343u ^ uint(c.y) * 0xd8163841u ^ uint(c.z) * 0xcb1ab31fu;
    h = (h ^ (h >> 15)) * 0x2c1b3c6du;
    h = (h ^ (h >> 12)) * 0x297a2d39u;
    return float((h ^ (h >> 15)) >> 8) / 16777216.0;
}

float latticeValue(ivec3 c) { return latticeValue(c, 0u); }

///@brief Smooth random values, 0 to 1, about one unit apart
float valueNoise(vec3 p, uint seed) {
    ivec3 c = ivec3(floor(p));
    vec3 f = p - vec3(c);
    f = f * f * (3.0 - 2.0 * f);
    vec4 low = vec4(latticeValue(c, seed), latticeValue(c + ivec3(1, 0, 0), seed), latticeValue(c + ivec3(0, 1, 0), seed), latticeValue(c + ivec3(1, 1, 0), seed));
    vec4 high = vec4(latticeValue(c + ivec3(0, 0, 1), seed), latticeValue(c + ivec3(1, 0, 1), seed), latticeValue(c + ivec3(0, 1, 1), seed), latticeValue(c + ivec3(1, 1, 1), seed));
    vec4 v = mix(low, high, f.z);
    return mix(mix(v.x, v.y, f.x), mix(v.z, v.w, f.x), f.y);
}

float valueNoise(vec3 p) { return valueNoise(p, 0u); }

///@brief Random values, -1 to 1, with detail down to a ninth of `wave`
///@param footprint Width of a pixel at p; detail finer than it averages out
float detailNoise(vec3 p, uint seed, float wave, float footprint) {
    float sum = 0.0, total = 0.0, amount = 1.0;
    for (int i = 0; i < NOISE_OCTAVES; ++i) {
        float seen = clamp(wave / footprint - 1.0, 0.0, 1.0);
        if (seen > 0.0) sum += amount * seen * (valueNoise(p / wave, seed + uint(i)) - 0.5);
        total += amount;
        amount *= NOISE_GAIN;
        wave /= NOISE_STEP;
    }
    return clamp(NOISE_CONTRAST * sum / total, -1.0, 1.0);
}

vec3 unpackGrain(uint grain) {
    uint c = grain - 1u;
    vec2 e = vec2(float(c % 15u), float(c / 15u)) / 7.0 - 1.0;
    e = vec2(e.x + e.y, e.x - e.y) * 0.5;
    return normalize(vec3(e, 1.0 - abs(e.x) - abs(e.y)));
}
