#pragma once

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include "../eigen/Eigen/Dense"
#include "../util/grid/grid3eigen.hpp"
#include "../util/noise/pnoise2.hpp"

using Vec3 = Eigen::Vector3f;
using Octree = Grid::Octree<int>;
using Grid::VoxelMat;
using Grid::ColorRole;

class Bonsai {
public:
    enum Part { WOOD, LEAF, SOIL, MOSS, POT, PARTS };

    static constexpr float STEP = 0.001f;

    Bonsai(Octree& octree, const Vec3& at, int firstOid) : octree(octree), at(at), firstOid(firstOid) {}

    void build() {
        taken.assign(size_t(2 * HALF) * (2 * HALF) * HEIGHT, false);
        buildTray();
        buildTree();
        buildGround();
        taken = std::vector<bool>();
        octree.setObjectSmoothness(oid(WOOD), 1.0f);
        octree.setObjectSmoothness(oid(POT), 1.0f);
    }

    int oid(Part part) const { return firstOid + part; }

private:
    static constexpr int HALF = 320, HEIGHT = 720;

    Octree& octree;
    const Vec3 at;
    const int firstOid;
    std::vector<bool> taken;
    std::mt19937 rng{77};
    PNoise2 noise{4242};

    float random(float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng); }
    Vec3 randomDirection() { return Vec3(random(-1, 1), random(-1, 1), random(-1, 1)).normalized(); }

    static float chance(const Eigen::Vector3i& c, uint32_t salt = 0u) {
        uint32_t h = salt ^ uint32_t(c.x()) * 0x8da6b343u ^ uint32_t(c.y()) * 0xd8163841u ^ uint32_t(c.z()) * 0xcb1ab31fu;
        h = (h ^ (h >> 15)) * 0x2c1b3c6du;
        h = (h ^ (h >> 12)) * 0x297a2d39u;
        return float((h ^ (h >> 15)) >> 8) / 16777216.0f;
    }

    static VoxelMat make(const Vec3& albedo, float rough) {
        VoxelMat m;
        m.albedo = albedo;
        m.roughness = rough;
        m.ior = 1.45f;
        return m;
    }

    static VoxelMat plant(const Vec3& albedo, float rough, float translucency, float sheen) {
        VoxelMat m = make(albedo, rough);
        m.translucency = translucency;
        m.sheen = sheen;
        return m;
    }

    static void tint(VoxelMat& m, const Vec3& a, const Vec3& b, const Eigen::Vector3i& cell, float share) {
        constexpr float SHADES = 8.0f;
        const bool own = chance(cell) < share;
        m.role = own ? ColorRole::SPREADS : ColorRole::BLENDED;
        m.albedo = own ? Vec3(a + (b - a) * (std::floor(chance(cell, 7u) * SHADES) / (SHADES - 1.0f))) : Vec3(0.5f * (a + b));
    }

    void put(const Eigen::Vector3i& cell, Part part, const VoxelMat& m) {
        const Eigen::Vector3i c = cell + Eigen::Vector3i(HALF, HALF, 0);
        if ((c.array() < 0).any() || c.x() >= 2 * HALF || c.y() >= 2 * HALF || c.z() >= HEIGHT) return;
        const size_t i = (size_t(c.z()) * 2 * HALF + c.y()) * 2 * HALF + c.x();
        if (taken[i]) return;
        taken[i] = true;
        octree.addVoxel(at + (cell.cast<float>() + Vec3::Constant(0.5f)) * STEP, oid(part), STEP, m);
    }

    void wood(const Vec3& a, const Vec3& b, float ra, float rb) {
        const Vec3 along = b - a;
        const float r = std::max(ra, rb) * 1.2f + 1.0f;
        const Eigen::Vector3i lo = (a.cwiseMin(b).array() - r).floor().cast<int>(), hi = (a.cwiseMax(b).array() + r).ceil().cast<int>();
        VoxelMat m = make(Vec3(0.3f, 0.22f, 0.15f), 0.9f);
        for (int z = std::max(lo.z(), 0); z <= hi.z(); ++z)
            for (int y = lo.y(); y <= hi.y(); ++y)
                for (int x = lo.x(); x <= hi.x(); ++x) {
                    const Vec3 p(x + 0.5f, y + 0.5f, z + 0.5f);
                    const float t = std::clamp((p - a).dot(along) / along.squaredNorm(), 0.0f, 1.0f), radius = ra + (rb - ra) * t;
                    const float d = (p - a - along * t).norm();
                    if (d > radius * 1.2f + 1.0f) continue;
                    const float ridge = noise.normalizedNoise(Vec3(x * 0.22f, y * 0.22f, z * 0.035f)) - 0.5f;
                    if (d > radius + ridge * std::min(radius * 0.4f, 5.0f)) continue;
                    tint(m, Vec3(0.21f, 0.15f, 0.10f), Vec3(0.47f, 0.37f, 0.27f), {x, y, z}, 0.02f);
                    put({x, y, z}, WOOD, m);
                }
    }

    void leaf(const Vec3& base, const Vec3& up, float length, const VoxelMat& m) {
        const Vec3 along = up.cross(randomDirection()).normalized(), across = up.cross(along);
        for (float u = 0.0f; u <= length; u += 0.6f) {
            const float t = u / length, half = length * 0.32f * std::sin(3.1416f * std::pow(t, 0.8f));
            for (float v = -half; v <= half; v += 0.6f) {
                const Vec3 p = base + along * u + across * v - up * (length * 0.25f * t * t - std::abs(v) * 0.25f);
                put(p.array().floor().cast<int>(), LEAF, m);
            }
        }
    }

    void cushion(const Vec3& from, const Vec3& center, float width, float height) {
        for (int i = 0; i < int(width * 0.5f); ++i) {
            const float turn = random(0.0f, 6.2832f), out = std::sqrt(random(0.0f, 1.0f));
            const Vec3 side(std::cos(turn) * out * width, std::sin(turn) * out * width * 0.85f, 0.0f);
            const Vec3 tip = center + side + Vec3(0, 0, height * (0.8f * std::sqrt(1.0f - out * out) - 0.15f));
            const Vec3 joint = from + (tip - from) * 0.5f - Vec3(0, 0, height * 0.2f);
            wood(from, joint, 1.9f, 1.2f);
            wood(joint, tip, 1.2f, 0.7f);
            const int leaves = int(random(16.0f, 26.0f));
            for (int k = 0; k < leaves; ++k) {
                const Vec3 spot = tip + randomDirection().cwiseProduct(Vec3(17.0f, 17.0f, 8.0f)) * random(0.3f, 1.0f);
                const float shade = std::floor(random(0.0f, 6.0f)) / 5.0f;
                leaf(spot, (Vec3(0, 0, 1.3f) + side / width * 0.7f + randomDirection() * 0.6f).normalized(), random(8.0f, 12.0f),
                     plant(Vec3(0.10f, 0.30f, 0.06f) + shade * Vec3(0.17f, 0.22f, 0.05f), 0.85f, 0.8f, 0.15f));
            }
        }
    }

    static float outsideTray(float x, float y, float halfX, float halfY, float corner) {
        const Eigen::Vector2f q(std::abs(x) - halfX + corner, std::abs(y) - halfY + corner);
        return q.cwiseMax(0.0f).norm() + std::min(q.maxCoeff(), 0.0f) - corner;
    }

    void buildTray() {
        constexpr int TRAY = 85, FEET = 12;
        const VoxelMat glaze = make(Vec3(0.05f, 0.13f, 0.20f), 0.12f), clay = make(Vec3(0.36f, 0.20f, 0.13f), 0.8f);
        for (int z = 0; z < TRAY; ++z) {
            const float flare = 12.0f * float(z) / TRAY + (z > TRAY - 9 ? 5.0f : 0.0f), halfX = 172.0f + flare, halfY = 112.0f + flare;
            for (int y = -145; y < 145; ++y)
                for (int x = -205; x < 205; ++x) {
                    const float out = outsideTray(x + 0.5f, y + 0.5f, halfX, halfY, 34.0f);
                    if (out > 0.0f) continue;
                    if (z < FEET ? std::abs(x) < 115 || std::abs(y) < 60 || out < -26.0f : z > FEET + 8 && out < -9.0f - (z > TRAY - 9 ? 5.0f : 0.0f)) continue;
                    put({x, y, z}, POT, z < FEET || out < -5.0f ? clay : glaze);
                }
        }
    }

    void buildTree() {
        const std::vector<Vec3> trunk = {{-38, 6, 84}, {-26, 2, 128}, {8, -10, 178}, {34, -4, 232}, {22, 12, 288}, {-10, 14, 338}, {-20, 2, 392}, {-2, -6, 440}, {8, -2, 480}};
        const std::vector<float> thick = {36, 29, 25, 21, 17, 14, 11, 8, 5};
        for (size_t i = 0; i + 1 < trunk.size(); ++i) wood(trunk[i], trunk[i + 1], thick[i], thick[i + 1]);
        for (int i = 0; i < 7; ++i) {
            const float turn = 0.4f + i * 0.9f, reach = random(55.0f, 85.0f);
            const Vec3 way(std::cos(turn), std::sin(turn), 0.0f), start = trunk[0] + way * 18.0f + Vec3(0, 0, 16), knee = trunk[0] + way * (reach * 0.6f) + Vec3(0, 0, 7);
            wood(start, knee, 13.0f, 8.0f);
            wood(knee, trunk[0] + way * reach - Vec3(0, 0, 4), 8.0f, 3.5f);
        }
        struct Limb { int from; Vec3 elbow, end; float thick, width, height; };
        const Limb limbs[] = {
            {3, {95, -18, 238}, {150, -30, 246}, 11, 82, 32},
            {4, {-45, 28, 296}, {-118, 38, 292}, 10, 78, 30},
            {4, {30, 78, 306}, {42, 104, 316}, 8, 62, 28},
            {5, {-14, -45, 344}, {-30, -84, 350}, 8, 60, 26},
            {6, {40, 4, 398}, {88, 8, 406}, 7, 62, 28},
            {6, {-62, 6, 408}, {-92, 0, 416}, 6, 50, 25},
            {8, {8, -2, 496}, {6, 0, 506}, 5, 66, 42},
        };
        for (const Limb& l : limbs) {
            wood(trunk[l.from], l.elbow, l.thick, l.thick * 0.7f);
            wood(l.elbow, l.end, l.thick * 0.7f, l.thick * 0.4f);
        }
        for (const Limb& l : limbs) cushion(l.end, l.end + Vec3(0, 0, 12), l.width, l.height);
    }

    void buildGround() {
        VoxelMat soil = make(Vec3(0.2f, 0.14f, 0.1f), 0.95f), moss = plant(Vec3(0.1f, 0.2f, 0.05f), 0.95f, 0.2f, 0.4f);
        for (int y = -140; y < 140; ++y)
            for (int x = -200; x < 200; ++x) {
                const float out = outsideTray(x + 0.5f, y + 0.5f, 173.0f, 113.0f, 30.0f);
                if (out > 0.0f) continue;
                const Eigen::Vector3i grain(int(std::floor(x / 4.0f)), int(std::floor(y / 4.0f)), 0);
                const float rise = 76.0f + 14.0f * std::exp(-Eigen::Vector2f((x + 38) / 95.0f, y / 75.0f).squaredNorm());
                const float green = noise.normalizedNoise(Vec3(x * 0.021f, y * 0.021f, 40.0f)) + 0.15f * (chance({x, y, 0}) - 0.5f);
                const int top = int(rise + 3.0f * chance(grain, 5u)), tuft = green > 0.47f ? 2 + int(4.0f * chance({x, y, 1}) * std::min(1.0f, (green - 0.47f) * 9.0f + 0.3f)) : 0;
                for (int z = top - 12; z <= top; ++z) {
                    tint(soil, Vec3(0.13f, 0.09f, 0.06f), Vec3(0.42f, 0.27f, 0.16f), {x, y, z}, 0.06f);
                    put({x, y, z}, SOIL, soil);
                }
                for (int z = top + 1; z <= top + tuft; ++z) {
                    tint(moss, Vec3(0.07f, 0.17f, 0.03f), Vec3(0.24f, 0.38f, 0.08f), {x, y, z}, 0.03f);
                    put({x, y, z}, MOSS, moss);
                }
            }
    }
};
