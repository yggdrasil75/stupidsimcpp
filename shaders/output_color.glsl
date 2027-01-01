#ifndef OUTPUT_COLOR_GLSL
#define OUTPUT_COLOR_GLSL

const mat3 AGX_IN = mat3(0.842479062253094, 0.0423282422610123, 0.0423756549057051,
                         0.0784335999999992, 0.878468636469772, 0.0784336,
                         0.0792237451477643, 0.0791661274605434, 0.879142973793104);
const mat3 AGX_OUT = mat3(1.19687900512017, -0.0528968517574562, -0.0529716355144438,
                          -0.0980208811401368, 1.15190312990417, -0.0980434501171241,
                          -0.0990297440797205, -0.0989611768448433, 1.15107367264116);
const float AGX_DARKEST = -12.47393;
const float AGX_BRIGHTEST = 4.026069;

vec3 agx(vec3 color, float saturation, float contrast) {
    vec3 x = log2(max(AGX_IN * max(color, vec3(0.0)), vec3(1e-10)));
    x = clamp((x - AGX_DARKEST) / (AGX_BRIGHTEST - AGX_DARKEST), 0.0, 1.0);
    vec3 x2 = x * x;
    vec3 x4 = x2 * x2;
    x = 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
    x = clamp(x, 0.0, 1.0);
    x = mix(0.5 * pow(2.0 * x, vec3(contrast)), 1.0 - 0.5 * pow(2.0 - 2.0 * x, vec3(contrast)), greaterThan(x, vec3(0.5)));
    x = max(mix(vec3(dot(x, vec3(0.2126, 0.7152, 0.0722))), x, saturation), vec3(0.0));
    return clamp(AGX_OUT * x, 0.0, 1.0);
}

vec3 encodeColor(vec3 color, float exposure, float saturation, float contrast) {
    if (exposure > 0.0) return agx(color * exposure, saturation, contrast);
    color = clamp(color, 0.0, 1.0);
    return mix(1.055 * pow(color, vec3(1.0 / 2.4)) - 0.055, color * 12.92, lessThanEqual(color, vec3(0.0031308)));
}

#endif
