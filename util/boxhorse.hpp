// boxhorse.hpp - a voxel horse made of boxes: barrel, neck, head, tail and four two-part legs
//
// Like boxperson.hpp: geometry and a gait only. Each frame the parts are posed (a transverse
// gallop: legs swing in a hind-hind-front-front sequence, knees fold as each leg comes forward, the
// body rocks and the neck nods) and rasterized onto the voxel lattice for Octree::setMovingObject.
//
// The world is z-up. The body frame is x forward (nose), y left, z up, with its origin on the
// ground under the middle of the barrel.
#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

#include "../eigen/Eigen/Dense"
#include "grid/grid3eigen.hpp"

namespace Character {

class BoxHorse {
public:
    using Vec3 = Eigen::Vector3f;
    using Mat3 = Eigen::Matrix3f;

    ///@brief Colours of the parts: a bay with a white blaze
    struct Palette {
        Vec3 coat = Vec3(0.42f, 0.24f, 0.12f);
        Vec3 points = Vec3(0.07f, 0.05f, 0.04f);    ///< mane, tail and lower legs
        Vec3 muzzle = Vec3(0.24f, 0.15f, 0.09f);
        Vec3 blaze = Vec3(0.90f, 0.88f, 0.84f);
        Vec3 hoof = Vec3(0.16f, 0.15f, 0.14f);
        Vec3 eye = Vec3(0.03f, 0.03f, 0.03f);
    };

    Vec3 position = Vec3::Zero();   ///< on the ground, under the middle of the barrel
    float yaw = 0.0f;               ///< heading, radians from +x toward +y
    float pitch = 0.0f;             ///< body slope, radians, positive nose up
    float scale = 1.0f;             ///< 1: about 1.6 m at the withers
    float voxel = 0.05f;            ///< edge of the voxels it is built from
    float stride = 3.2f;            ///< ground covered per gallop cycle at scale 1
    Palette colors;

    ///@brief Advances the gallop for a distance travelled
    void gallop(float distance) {
        phase_ = std::fmod(phase_ + distance / (stride * scale), 1.0f);
    }

    ///@brief Box around position that holds every pose at any heading (for Octree::setMovingObject)
    void extent(Vec3& lo, Vec3& hi) const {
        lo = Vec3(-1.9f, -1.9f, -0.2f) * scale;
        hi = Vec3(1.9f, 1.9f, 2.6f) * scale;
    }

    ///@brief The posed horse as voxels: cell centres on the voxel lattice
    std::vector<Grid::ObjectVoxel> voxels() const {
        std::vector<Grid::ObjectVoxel> out;
        out.reserve(8000);
        const float s = scale;
        const float tau = 2.0f * float(M_PI);
        const float cycle = tau * phase_;

        // the body rocks and rises once per cycle; it is highest in the gathered, airborne phase
        const float bob = 0.06f * s * std::sin(cycle + 0.6f);
        const float rock = 0.07f * std::sin(cycle);
        const Mat3 body = Eigen::AngleAxisf(yaw, Vec3::UnitZ()).toRotationMatrix()
                        * Eigen::AngleAxisf(-(pitch + rock), Vec3::UnitY()).toRotationMatrix();
        const Vec3 root = position + Vec3(0, 0, bob);

        // barrel, with a slightly deeper chest in front
        box(out, root + body * (Vec3(0.0f, 0.0f, 1.22f) * s), body, Vec3(0.78f, 0.27f, 0.30f) * s, colors.coat);
        box(out, root + body * (Vec3(0.50f, 0.0f, 1.12f) * s), body, Vec3(0.26f, 0.26f, 0.26f) * s, colors.coat);

        // neck rises forward from the shoulders and nods with the stride
        const float nod = 0.12f * std::sin(cycle + 0.5f);
        const Mat3 neck = body * pitchUp(0.95f + nod);
        const Vec3 neckBase = root + body * (Vec3(0.62f, 0.0f, 1.36f) * s);
        box(out, neckBase + neck * (Vec3(0.42f, 0.0f, 0.0f) * s), neck, Vec3(0.44f, 0.13f, 0.17f) * s, colors.coat);
        box(out, neckBase + neck * (Vec3(0.40f, 0.0f, 0.19f) * s), neck, Vec3(0.40f, 0.04f, 0.05f) * s, colors.points);

        // head angles down from the top of the neck
        const Mat3 head = neck * pitchUp(-1.55f);
        const Vec3 poll = neckBase + neck * (Vec3(0.84f, 0.0f, 0.04f) * s);
        box(out, poll + head * (Vec3(0.26f, 0.0f, -0.02f) * s), head, Vec3(0.28f, 0.12f, 0.14f) * s, colors.coat);
        box(out, poll + head * (Vec3(0.55f, 0.0f, -0.04f) * s), head, Vec3(0.08f, 0.11f, 0.11f) * s, colors.muzzle);
        box(out, poll + head * (Vec3(0.32f, 0.0f, 0.13f) * s), head, Vec3(0.20f, 0.04f, 0.025f) * s, colors.blaze);
        for (int side = -1; side <= 1; side += 2) {
            box(out, poll + head * (Vec3(0.02f, 0.07f * side, 0.19f) * s), head, Vec3(0.04f, 0.03f, 0.08f) * s, colors.coat);
            box(out, poll + head * (Vec3(0.14f, 0.125f * side, 0.05f) * s), head, Vec3(0.03f, 0.012f, 0.03f) * s, colors.eye);
        }

        // tail streams back from the croup and flicks with the stride
        const Mat3 tail = body * Eigen::AngleAxisf(0.12f * std::sin(cycle * 2.0f), Vec3::UnitZ()).toRotationMatrix()
                        * hang(-(0.85f + 0.15f * std::sin(cycle + 1.2f)));   // swung back
        const Vec3 croup = root + body * (Vec3(-0.76f, 0.0f, 1.42f) * s);
        box(out, croup + tail * (Vec3(0.0f, 0.0f, -0.38f) * s), tail, Vec3(0.06f, 0.08f, 0.38f) * s, colors.points);

        // legs, in the order of a transverse gallop: hind left, hind right, fore left, fore right
        const float offsets[4] = {0.0f, 0.12f, 0.50f, 0.62f};
        const Vec3 hips[4] = {Vec3(-0.58f, 0.17f, 1.00f), Vec3(-0.58f, -0.17f, 1.00f),
                              Vec3(0.58f, 0.17f, 1.00f), Vec3(0.58f, -0.17f, 1.00f)};
        for (int l = 0; l < 4; ++l) {
            const float a = cycle + tau * offsets[l];
            const float swing = 0.55f * std::sin(a);                  // forward is positive
            const float fold = 1.0f * std::max(0.0f, std::cos(a));    // the leg folds as it comes forward
            const Mat3 upper = body * hang(swing);
            const Mat3 lower = upper * hang(-fold);
            const Vec3 hip = root + body * (hips[l] * s);
            const Vec3 knee = hip + upper * (Vec3(0, 0, -0.42f) * s);
            const Vec3 fetlock = knee + lower * (Vec3(0, 0, -0.48f) * s);
            box(out, hip + upper * (Vec3(0, 0, -0.21f) * s), upper, Vec3(0.075f, 0.07f, 0.23f) * s, colors.coat);
            box(out, knee + lower * (Vec3(0, 0, -0.14f) * s), lower, Vec3(0.05f, 0.05f, 0.14f) * s, colors.coat);
            box(out, knee + lower * (Vec3(0, 0, -0.36f) * s), lower, Vec3(0.05f, 0.05f, 0.10f) * s, colors.points);
            box(out, fetlock + lower * (Vec3(0, 0, -0.05f) * s), lower, Vec3(0.065f, 0.065f, 0.05f) * s, colors.hoof);
        }
        return out;
    }

private:
    float phase_ = 0.0f;   ///< gallop cycle, 0..1

    ///@brief Rotation that tips the forward axis up by angle (radians) about the left axis
    static Mat3 pitchUp(float angle) {
        return Eigen::AngleAxisf(-angle, Vec3::UnitY()).toRotationMatrix();
    }

    ///@brief Rotation that swings a part hanging along -z forward by angle (radians)
    static Mat3 hang(float angle) {
        return Eigen::AngleAxisf(-angle, Vec3::UnitY()).toRotationMatrix();
    }

    ///@brief Rasterizes one oriented box of a single colour onto the lattice
    void box(std::vector<Grid::ObjectVoxel>& out, const Vec3& centre, const Mat3& rot, const Vec3& half, const Vec3& color) const {
        Vec3 lo = Vec3::Constant(1e30f), hi = Vec3::Constant(-1e30f);
        for (int c = 0; c < 8; ++c) {
            const Vec3 corner((c & 1 ? 1.0f : -1.0f) * half.x(), (c & 2 ? 1.0f : -1.0f) * half.y(), (c & 4 ? 1.0f : -1.0f) * half.z());
            const Vec3 p = centre + rot * corner;
            lo = lo.cwiseMin(p);
            hi = hi.cwiseMax(p);
        }
        const Mat3 toLocal = rot.transpose();
        const Eigen::Vector3i k0 = (lo / voxel).array().floor().cast<int>();
        const Eigen::Vector3i k1 = (hi / voxel).array().floor().cast<int>();
        for (int z = k0.z(); z <= k1.z(); ++z) {
            for (int y = k0.y(); y <= k1.y(); ++y) {
                for (int x = k0.x(); x <= k1.x(); ++x) {
                    const Vec3 cell = (Eigen::Vector3i(x, y, z).cast<float>() + Vec3::Constant(0.5f)) * voxel;
                    const Vec3 local = toLocal * (cell - centre);
                    if (std::abs(local.x()) > half.x() || std::abs(local.y()) > half.y() || std::abs(local.z()) > half.z()) continue;
                    out.push_back(Grid::ObjectVoxel{cell, color});
                }
            }
        }
    }
};

}