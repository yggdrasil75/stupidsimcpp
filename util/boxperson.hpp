// boxperson.hpp - a character that walks: steps up ledges, slides along walls and falls, and turns to face its way
//
// It is not drawn. Its body comes with the physics that can move one.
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

    ExactPosition position;
    float yaw = 0.0f;
    float height = 1.8f;

    float walkSpeed = 1.6f;
    float runSpeed = 4.0f;
    float turnRate = 10.0f;

    float stepHeight = 0.45f;
    float gravity = 9.81f;

    ///@brief Top of the solid ground below a point
    ///@param from Where to look down from (above any ledge it could step onto)
    ///@param depth How far below top to look
    ///@param passThrough Objects that are not ground (water, grass, leaves, fire)
    ///@param out Height of the ground
    ///@return Whether there is ground within depth
    template<typename T>
    static bool groundBelow(Grid::Octree<T>& octree, ExactPosition from, float depth,
                            const std::vector<int>& passThrough, float& out) {
        const Vec3 down(0.0f, 0.0f, -1.0f);
        std::shared_ptr<typename Grid::Octree<T>::NodeData> skip;
        float travelled = 0.0f;
        for (int tries = 0; tries < 32; ++tries) {
            typename Grid::Octree<T>::RayHit hit;
            if (!octree.raycast(from, down, depth - travelled, hit, skip)) return false;
            const int oid = hit.node ? hit.node->objectId() : -1;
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
    ///       what it cannot climb, and falls when the ground drops away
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
        bool haveGround = groundBelow(octree, position + Vec3(0, 0, climb), climb + 50.0f, passThrough, groundZ);
        for (const Vec3& t : tries) {
            if (t.squaredNorm() < 1e-12f) continue;
            float g;
            if (!groundBelow(octree, position + t + Vec3(0, 0, climb), climb + 50.0f, passThrough, g)) continue;
            if (g > position.z() + climb) continue;   // a wall, or a ledge too high
            moved = t;
            groundZ = g;
            haveGround = true;
            break;
        }
        position += moved;

        // stand on the ground, stepping up at once and falling down
        if (haveGround && groundZ >= position.z()) {
            position += Vec3(0, 0, groundZ - position.z());
            fallSpeed_ = 0.0f;
        } else {
            fallSpeed_ += gravity * dt;
            position -= Vec3(0, 0, fallSpeed_ * dt);
            if (haveGround && position.z() <= groundZ) {
                position += Vec3(0, 0, groundZ - position.z());
                fallSpeed_ = 0.0f;
            }
        }
        face(dir, dt);
    }

    ///@brief Puts the character on the ground within 100 m of a place
    template<typename T>
    void placeAt(Grid::Octree<T>& octree, const ExactPosition& at, const std::vector<int>& passThrough) {
        float g = 0.0f;
        position = at;
        if (groundBelow(octree, position + Vec3(0, 0, 100.0f), 200.0f, passThrough, g)) position += Vec3(0, 0, g - position.z());
        fallSpeed_ = 0.0f;
    }

    ///@brief Turns to face the way it goes
    ///@param travel Direction of travel (horizontal; zero when standing)
    ///@param dt Frame time in seconds
    void face(const Vec3& travel, float dt) {
        if (travel.head<2>().squaredNorm() > 1e-8f) {
            const float want = std::atan2(travel.y(), travel.x());
            float d = std::remainder(want - yaw, 2.0f * float(M_PI));
            const float maxTurn = turnRate * dt;
            yaw += std::clamp(d, -maxTurn, maxTurn);
        }
    }

    ///@brief Eye position, for a camera looking out of the head
    ExactPosition eye() const {
        const float s = height / 1.8f;
        return position + Vec3(0, 0, 1.58f * s) + forward() * (0.06f * s);
    }

    ///@brief Facing direction (horizontal unit vector)
    Vec3 forward() const {
        return Vec3(std::cos(yaw), std::sin(yaw), 0.0f);
    }

private:
    float fallSpeed_ = 0.0f;
};

}  // namespace Character
