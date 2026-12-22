// boxperson.hpp - a simple voxel character made of boxes: head, torso, two arms, two legs
//
// Geometry, walking and a walk cycle. Each frame the parts are posed (legs and arms swing about
// the hips and shoulders) and rasterized onto the voxel lattice, ready for Octree::setMovingObject.
// Physical interaction comes later, once the physics can drive it.
//
// The world is z-up. The body frame is x forward, y left, z up, with its origin between the feet.
#pragma once

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

#include "../eigen/Eigen/Dense"
#include "grid/grid3eigen.hpp"

namespace Character {

class BoxPerson {
public:
    using Vec3 = Eigen::Vector3f;

    ///@brief Colours of the parts
    struct Palette {
        Vec3 skin = Vec3(0.86f, 0.66f, 0.52f);
        Vec3 hair = Vec3(0.20f, 0.13f, 0.08f);
        Vec3 eyes = Vec3(0.05f, 0.05f, 0.07f);
        Vec3 shirt = Vec3(0.18f, 0.42f, 0.70f);
        Vec3 trousers = Vec3(0.22f, 0.22f, 0.28f);
        Vec3 shoes = Vec3(0.30f, 0.18f, 0.10f);
    };

    Vec3 position = Vec3::Zero();   ///< between the feet, on the ground
    float yaw = 0.0f;               ///< facing, radians from +x toward +y
    float height = 1.8f;            ///< standing height
    float voxel = 0.05f;            ///< edge of the voxels it is built from
    bool drawHead = true;           ///< off for a camera looking out of the head
    Palette colors;

    float walkSpeed = 1.6f;         ///< metres per second
    float runSpeed = 4.0f;
    float turnRate = 10.0f;         ///< radians per second toward the direction of travel

    float stepHeight = 0.45f;       ///< highest ledge it steps up onto, for a 1.8 m person
    float gravity = 9.81f;

    ///@brief Top of the solid ground below a point
    ///@param top Height to look down from (above any ledge it could step onto)
    ///@param depth How far below top to look
    ///@param passThrough Objects that are not ground (water, grass, leaves, fire)
    ///@param out Height of the ground
    ///@return Whether there is ground within depth
    template<typename T>
    static bool groundBelow(Grid::Octree<T>& octree, float x, float y, float top, float depth,
                            const std::vector<int>& passThrough, float& out) {
        Vec3 from(x, y, top);
        const Vec3 down(0.0f, 0.0f, -1.0f);
        std::shared_ptr<typename Grid::Octree<T>::NodeData> skip;
        float travelled = 0.0f;
        for (int tries = 0; tries < 32; ++tries) {
            typename Grid::Octree<T>::RayHit hit;
            if (!octree.raycast(from, down, depth - travelled, hit, skip)) return false;
            const int oid = hit.node ? hit.node->objectId : -1;
            if (std::find(passThrough.begin(), passThrough.end(), oid) == passThrough.end()) {
                out = hit.hitPoint.z();
                return true;
            }
            skip = hit.node;
            travelled += hit.distance;
            from = hit.hitPoint;
        }
        return false;
    }

    ///@brief Walks one frame: moves along wish, steps up ledges up to stepHeight, slides along
    ///       what it cannot climb, falls when the ground drops away, and animates
    ///@param wish Horizontal direction to walk in, length 0..1 (0 = stand still)
    ///@param run Run instead of walk
    ///@param dt Frame time in seconds
    ///@param passThrough Objects that are not ground
    template<typename T>
    void step(Grid::Octree<T>& octree, Vec3 wish, bool run, float dt, const std::vector<int>& passThrough) {
        wish.z() = 0.0f;
        const float wishLen = std::min(1.0f, wish.norm());
        const Vec3 dir = wishLen > 1e-4f ? Vec3(wish / wish.norm()) : Vec3::Zero();
        const float s = height / 1.8f;
        const float climb = stepHeight * s;
        const float dist = (run ? runSpeed : walkSpeed) * wishLen * dt;

        // try the full move, then each axis alone, so it slides along walls
        const Vec3 tries[3] = {dir * dist, Vec3(dir.x() * dist, 0, 0), Vec3(0, dir.y() * dist, 0)};
        Vec3 moved = Vec3::Zero();
        float groundZ = 0.0f;
        bool haveGround = groundBelow(octree, position.x(), position.y(), position.z() + climb, climb + 50.0f,
                                      passThrough, groundZ);
        for (const Vec3& t : tries) {
            if (t.squaredNorm() < 1e-12f) continue;
            float g;
            const Vec3 to = position + t;
            if (!groundBelow(octree, to.x(), to.y(), position.z() + climb, climb + 50.0f, passThrough, g)) continue;
            if (g > position.z() + climb) continue;   // a wall, or a ledge too high
            moved = t;
            groundZ = g;
            haveGround = true;
            break;
        }
        position += moved;

        // stand on the ground, stepping up at once and falling down
        if (haveGround && groundZ >= position.z()) {
            position.z() = groundZ;
            fallSpeed_ = 0.0f;
        } else {
            fallSpeed_ += gravity * dt;
            position.z() -= fallSpeed_ * dt;
            if (haveGround && position.z() <= groundZ) {
                position.z() = groundZ;
                fallSpeed_ = 0.0f;
            }
        }
        animate(moved.norm(), dir, dt);
    }

    ///@brief Puts the character on the ground below (x, y)
    template<typename T>
    void placeAt(Grid::Octree<T>& octree, float x, float y, const std::vector<int>& passThrough) {
        float g = 0.0f;
        position = Vec3(x, y, 0.0f);
        if (groundBelow(octree, x, y, 100.0f, 200.0f, passThrough, g)) position.z() = g;
        fallSpeed_ = 0.0f;
    }

    ///@brief Advances the walk cycle and the facing for a step already taken
    ///@param moved Distance travelled this frame (horizontal)
    ///@param travel Direction of travel (horizontal; zero when standing)
    ///@param dt Frame time in seconds
    void animate(float moved, const Vec3& travel, float dt) {
        const float speed = dt > 0.0f ? moved / dt : 0.0f;
        // swing grows with speed, and eases back to standing when it stops
        const float target = std::clamp(speed / runSpeed, 0.0f, 1.0f);
        const float ease = 1.0f - std::exp(-dt * 8.0f);
        stride_ += (target - stride_) * ease;
        // one full cycle (two steps) per stride length, about 0.8 of the height
        phase_ = std::fmod(phase_ + moved / (0.8f * height) * 2.0f * float(M_PI), 2.0f * float(M_PI));
        if (moved <= 1e-5f) phase_ *= (1.0f - ease);   // feet come together when standing

        if (travel.head<2>().squaredNorm() > 1e-8f) {
            const float want = std::atan2(travel.y(), travel.x());
            float d = std::remainder(want - yaw, 2.0f * float(M_PI));
            const float maxTurn = turnRate * dt;
            yaw += std::clamp(d, -maxTurn, maxTurn);
        }
    }

    ///@brief Box around position that holds every pose (for Octree::setMovingObject)
    void extent(Vec3& lo, Vec3& hi) const {
        const float s = height / 1.8f;
        lo = Vec3(-0.65f, -0.65f, -0.05f) * s;
        hi = Vec3(0.65f, 0.65f, 1.85f) * s;
    }

    ///@brief Eye position, for a camera looking out of the head (draw it with drawHead off)
    Vec3 eye() const {
        const float s = height / 1.8f;
        return position + Vec3(0, 0, 1.58f * s) + forward() * (0.06f * s);
    }

    ///@brief Facing direction (horizontal unit vector)
    Vec3 forward() const {
        return Vec3(std::cos(yaw), std::sin(yaw), 0.0f);
    }

    ///@brief The posed character as voxels: cell centres on the voxel lattice
    std::vector<Grid::ObjectVoxel> voxels() const {
        std::vector<Grid::ObjectVoxel> out;
        out.reserve(1500);
        const float s = height / 1.8f;   // proportions are for a 1.8 m person
        const float legSwing = (0.25f + 0.45f * stride_) * std::sin(phase_) * std::min(1.0f, stride_ * 6.0f);
        const float armSwing = -0.8f * legSwing;

        // legs hang from the hips, arms from the shoulders; torso and head are fixed
        const float hip = 0.84f * s;
        addPart(out, Part::LEG, Vec3(0, 0.10f * s, hip), Vec3(0.07f, 0.07f, 0.42f) * s, legSwing);
        addPart(out, Part::LEG, Vec3(0, -0.10f * s, hip), Vec3(0.07f, 0.07f, 0.42f) * s, -legSwing);
        addPart(out, Part::TORSO, Vec3(0, 0, hip), Vec3(0.11f, 0.20f, 0.28f) * s, 0.0f);
        const float shoulder = 1.36f * s;
        addPart(out, Part::ARM, Vec3(0, 0.255f * s, shoulder), Vec3(0.055f, 0.055f, 0.31f) * s, armSwing);
        addPart(out, Part::ARM, Vec3(0, -0.255f * s, shoulder), Vec3(0.055f, 0.055f, 0.31f) * s, -armSwing);
        if (drawHead) addPart(out, Part::HEAD, Vec3(0, 0, 1.43f * s), Vec3(0.12f, 0.11f, 0.13f) * s, 0.0f);
        return out;
    }

private:
    enum class Part { LEG, TORSO, ARM, HEAD };

    float phase_ = 0.0f;       ///< walk cycle, radians
    float stride_ = 0.0f;      ///< 0 standing, 1 running
    float fallSpeed_ = 0.0f;   ///< metres per second, downward

    ///@brief Colour of a part at a point given in the part's frame (x forward, z up, origin at
    ///       the box centre)
    Vec3 colorAt(Part part, const Vec3& local, const Vec3& half) const {
        const float fromBottom = local.z() + half.z();
        const float fromTop = half.z() - local.z();
        switch (part) {
            case Part::LEG:
                return fromBottom < 0.12f * height / 1.8f ? colors.shoes : colors.trousers;
            case Part::ARM:
                return fromBottom < 0.11f * height / 1.8f ? colors.skin : colors.shirt;
            case Part::TORSO:
                return colors.shirt;
            case Part::HEAD: {
                if (fromTop < 0.055f * height / 1.8f) return colors.hair;
                const bool front = local.x() > half.x() - voxel;
                const bool eyeRow = std::abs(local.z() - 0.02f * height / 1.8f) < 0.5f * voxel;
                const bool eyeCol = std::abs(std::abs(local.y()) - 0.05f * height / 1.8f) < 0.5f * voxel;
                if (front && eyeRow && eyeCol) return colors.eyes;
                const bool back = local.x() < -half.x() + voxel;
                if (back && fromTop < 0.12f * height / 1.8f) return colors.hair;
                return colors.skin;
            }
        }
        return colors.skin;
    }

    ///@brief Rasterizes one box onto the lattice
    ///@param pivot Joint in the body frame: the box hangs below it (legs, arms) or stands on it
    ///             (torso, head)
    ///@param half Half extents of the box
    ///@param swing Rotation about the body's left axis, positive swinging the part forward
    void addPart(std::vector<Grid::ObjectVoxel>& out, Part part, const Vec3& pivot, const Vec3& half, float swing) const {
        const bool hangs = part == Part::LEG || part == Part::ARM;
        // body frame -> world: yaw about z, then translate to the feet
        const Eigen::Matrix3f body = Eigen::AngleAxisf(yaw, Vec3::UnitZ()).toRotationMatrix();
        // swing about the body's y (left) axis: positive moves a hanging part's end forward
        const Eigen::Matrix3f swingRot = Eigen::AngleAxisf(-swing, Vec3::UnitY()).toRotationMatrix();
        const Eigen::Matrix3f rot = body * swingRot;
        const Vec3 centreFromPivot = Vec3(0, 0, hangs ? -half.z() : half.z());
        const Vec3 centre = position + body * pivot + rot * centreFromPivot;

        Vec3 lo = Vec3::Constant(1e30f), hi = Vec3::Constant(-1e30f);
        for (int c = 0; c < 8; ++c) {
            const Vec3 corner((c & 1 ? 1.0f : -1.0f) * half.x(), (c & 2 ? 1.0f : -1.0f) * half.y(), (c & 4 ? 1.0f : -1.0f) * half.z());
            const Vec3 p = centre + rot * corner;
            lo = lo.cwiseMin(p);
            hi = hi.cwiseMax(p);
        }
        const Eigen::Matrix3f toLocal = rot.transpose();
        const Eigen::Vector3i k0 = (lo / voxel).array().floor().cast<int>();
        const Eigen::Vector3i k1 = (hi / voxel).array().floor().cast<int>();
        for (int z = k0.z(); z <= k1.z(); ++z) {
            for (int y = k0.y(); y <= k1.y(); ++y) {
                for (int x = k0.x(); x <= k1.x(); ++x) {
                    const Vec3 cell = (Eigen::Vector3i(x, y, z).cast<float>() + Vec3::Constant(0.5f)) * voxel;
                    const Vec3 local = toLocal * (cell - centre);
                    if (std::abs(local.x()) > half.x() || std::abs(local.y()) > half.y() || std::abs(local.z()) > half.z()) continue;
                    out.push_back(Grid::ObjectVoxel{cell, colorAt(part, local, half)});
                }
            }
        }
    }
};

}  // namespace Character
