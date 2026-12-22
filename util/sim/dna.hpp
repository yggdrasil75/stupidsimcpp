#pragma once

#include <algorithm>
#include <random>

#include "../../eigen/Eigen/Dense"

using v3 = Eigen::Vector3f;

inline float mixFloat(float a, float b, float weight) {
    return a * (1.0f - weight) + b * weight;
}

inline void mutateFloat(float& val, float min, float max, float rate, float variance, std::mt19937& rng) {
    std::uniform_real_distribution<float> chance(0.0f, 1.0f);
    if (chance(rng) < rate) {
        std::normal_distribution<float> dist(0.0f, variance);
        val = std::clamp(val + dist(rng), min, max);
    }
}

inline void mutateBool(bool& val, float rate, std::mt19937& rng) {
    std::uniform_real_distribution<float> chance(0.0f, 1.0f);
    if (chance(rng) < rate) {
        val = !val;
    }
}

inline v3 mixColor(v3 c1, v3 c2, float weight) {
    return (c1 * (1.0f - weight) + c2 * weight).cwiseMin(1.0f).cwiseMax(0.0f);
}

inline void mutateColor(v3& color, float rate, float variance, std::mt19937& rng) {
    mutateFloat(color.x(), 0.0f, 1.0f, rate, variance, rng);
    mutateFloat(color.y(), 0.0f, 1.0f, rate, variance, rng);
    mutateFloat(color.z(), 0.0f, 1.0f, rate, variance, rng);
}
