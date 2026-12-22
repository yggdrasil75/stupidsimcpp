#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <vector>

#include "../eigen/Eigen/Dense"
#include "grid/grid3eigen.hpp"
#include "sim/creaturedna.hpp"

namespace Anatomy {
using Vec3 = Eigen::Vector3f;
using Mat3 = Eigen::Matrix3f;

enum class Tissue {
    NONE, BONE, CARTILAGE, ORGAN, MUSCLE, TENDON, FAT, SKIN,
    LIPS, BROW, HAIR, EYE_WHITE, IRIS, PUPIL, NAIL, CLOTH, CLOTH2, COUNT
};

///@brief Distances to the bare skin with the sleeve's limb split off
struct SkinParts {
    float all = 1.0f;
    float body = 1.0f;
    float limb = 1.0f;
};

enum class Layer { SKELETON, MUSCLE, FAT, SKIN, DRESSED };

///@brief Smooth minimum
inline float blend(float a, float b, float k) {
    if (k <= 0.0f) return std::min(a, b);
    const float h = std::max(k - std::abs(a - b), 0.0f) / k;
    return std::min(a, b) - h * h * h * k / 6.0f;
}

///@brief Smooth subtraction of b from a
inline float carve(float a, float b, float k) { return -blend(-a, b, k); }

inline float ramp(float from, float to, float v) {
    const float u = std::clamp((v - from) / (to - from), 0.0f, 1.0f);
    return u * u * (3.0f - 2.0f * u);
}

///@brief Rest-to-grown transform of a bone
struct Placement {
    Mat3 stretch = Mat3::Identity();
    Vec3 from = Vec3::Zero();
    Vec3 to = Vec3::Zero();

    Vec3 grown(const Vec3& p) const { return to + stretch * (p - from); }
    Vec3 rest(const Vec3& p) const { return from + stretch.inverse() * (p - to); }
    float girth() const { return std::cbrt(std::abs(stretch.determinant())); }
};

enum class BodyPart { PELVIS, SPINE, CHEST, SHOULDER, NECK, SKULL, JAW, ARM, HAND, LEG, FOOT };

///@brief Bounding sphere for culling
struct Ball {
    Vec3 center = Vec3::Zero();
    float radius = 1e9f;

    float atLeast(const Vec3& p) const { return (p - center).norm() - radius; }
};

enum class FatKind { GENERAL, BELLY, HIP, CHEST, FACE };
enum class Feature { NONE, EAR, NOSE, GUT };

inline Vec3 mirrored(const Vec3& p) { return Vec3(-p.x(), p.y(), p.z()); }

///@brief Approximate signed distance to an ellipsoid
inline float ellipsoid(const Vec3& q, const Vec3& radii) {
    const Vec3 a = q.cwiseQuotient(radii);
    const float k0 = a.norm();
    if (k0 < 1e-4f) return -radii.minCoeff();
    return std::max(k0 * (k0 - 1.0f) / a.cwiseQuotient(radii).norm(), q.norm() - radii.maxCoeff());
}

struct Knot {
    Vec3 at;
    float wide;
    float thick;
};

///@brief Tube with an elliptical cross-section along a Catmull-Rom curve
class Sweep {
public:
    Sweep() = default;

    Sweep(const std::vector<Knot>& knots, const Vec3& facing, int steps) {
        const int n = int(knots.size());
        for (int i = 0; i + 1 < n; ++i) {
            const Knot& a = knots[std::max(i - 1, 0)];
            const Knot& b = knots[i];
            const Knot& c = knots[i + 1];
            const Knot& d = knots[std::min(i + 2, n - 1)];
            for (int s = (i == 0 ? 0 : 1); s <= steps; ++s) {
                const float u = float(s) / float(steps), u2 = u * u, u3 = u2 * u;
                const float wa = -0.5f * u3 + u2 - 0.5f * u, wb = 1.5f * u3 - 2.5f * u2 + 1.0f;
                const float wc = -1.5f * u3 + 2.0f * u2 + 0.5f * u, wd = 0.5f * u3 - 0.5f * u2;
                line_.push_back(Knot{a.at * wa + b.at * wb + c.at * wc + d.at * wd,
                                     std::max(1e-4f, a.wide * wa + b.wide * wb + c.wide * wc + d.wide * wd),
                                     std::max(1e-4f, a.thick * wa + b.thick * wb + c.thick * wc + d.thick * wd)});
            }
        }
        facing_ = facing.normalized();
        measure();
    }

    std::vector<Knot>& edit() { return line_; }

    ///@brief Updates the bounds and tangents after edit()
    void measure(float exact = NEAR) {
        exact_ = exact;
        reach_ = 0.0f;
        axes_.resize(line_.size());
        for (size_t i = 0; i < line_.size(); ++i)
            axes_[i] = (line_[std::min(i + 1, line_.size() - 1)].at - line_[i > 0 ? i - 1 : 0].at).normalized();
        Vec3 lo = Vec3::Constant(1e9f), hi = Vec3::Constant(-1e9f);
        for (const Knot& k : line_) {
            lo = lo.cwiseMin(k.at);
            hi = hi.cwiseMax(k.at);
        }
        center_ = 0.5f * (lo + hi);
        for (const Knot& k : line_) reach_ = std::max(reach_, (k.at - center_).norm() + std::max(k.wide, k.thick));
    }

    static constexpr float NEAR = 0.03f;

    ///@brief Lower bound of the distance
    float atLeast(const Vec3& p) const { return (p - center_).norm() - reach_; }

    const Vec3& center() const { return center_; }
    float reach() const { return reach_; }

    float distance(const Vec3& p, float* along = nullptr) const {
        const float outer = atLeast(p);
        if (outer > exact_) return outer;
        float best = 1e30f, bestT = 0.0f;
        int seg = 0;
        for (int i = 0; i + 1 < int(line_.size()); ++i) {
            const Vec3 ab = line_[i + 1].at - line_[i].at;
            const float t = std::clamp((p - line_[i].at).dot(ab) / std::max(1e-12f, ab.squaredNorm()), 0.0f, 1.0f);
            const float d2 = (p - line_[i].at - ab * t).squaredNorm();
            if (d2 < best) { best = d2; bestT = t; seg = i; }
        }
        if (along) *along = (float(seg) + bestT) / float(line_.size() - 1);
        const Knot& a = line_[seg];
        const Knot& b = line_[seg + 1];
        const float wide = a.wide + (b.wide - a.wide) * bestT, thick = a.thick + (b.thick - a.thick) * bestT;
        const Vec3 off = p - (a.at + (b.at - a.at) * bestT);
        if (std::abs(wide - thick) < 1e-5f) return off.norm() - wide;
        const Vec3 axis = (axes_[seg] + (axes_[seg + 1] - axes_[seg]) * bestT).normalized();
        const Vec3 face = wraps ? Vec3(p.x(), p.y(), 0.0f) : facing_;
        const Vec3 out = (face - axis * face.dot(axis)).normalized();
        const Vec3 side = axis.cross(out);
        return ellipsoid(Vec3(off.dot(side), off.dot(out), off.dot(axis)), Vec3(wide, thick, std::min(wide, thick)));
    }

    const std::vector<Knot>& line() const { return line_; }

    bool wraps = false;

private:
    std::vector<Knot> line_;
    std::vector<Vec3> axes_;
    float exact_ = NEAR;
    Vec3 facing_ = Vec3::UnitY();
    Vec3 center_ = Vec3::Zero();
    float reach_ = 0.0f;
};

struct Blob {
    Vec3 center = Vec3::Zero();
    Vec3 radii = Vec3::Ones();
    Mat3 turn = Mat3::Identity();
    float exact = Sweep::NEAR;

    float distance(const Vec3& p) const {
        const Vec3 off = p - center;
        const float outer = off.norm() - radii.maxCoeff();
        if (outer > exact) return outer;
        return ellipsoid(turn.transpose() * off, radii);
    }
};

struct Piece {
    bool isSweep = false;
    Sweep sweep;
    Blob blob;
    float smooth = 0.0f;
    bool hollow = false;
    Feature feature = Feature::NONE;
    std::string name;

    float distance(const Vec3& p) const { return isSweep ? sweep.distance(p) : blob.distance(p); }
    float atLeast(const Vec3& p) const { return isSweep ? sweep.atLeast(p) : (p - blob.center).norm() - blob.radii.maxCoeff(); }

    void exactWithin(float range) {
        if (isSweep) sweep.measure(range);
        else blob.exact = range;
    }
};

struct Bone {
    std::string name;
    int parent = -1;
    BodyPart part = BodyPart::SPINE;
    Vec3 joint = Vec3::Zero();
    int region = 0;
    std::vector<Piece> pieces;
    Ball around;
};

///@brief Strands running from one bone to another
struct Muscle {
    std::string name;
    int origin = -1;
    int insertion = -1;
    int region = 0;
    float tendonStart = 0.0f;
    float tendonEnd = 0.0f;
    float knit = 0.004f;
    std::vector<Sweep> strands;
    Ball around;
};

///@brief Layout of a muscle: strands spread between two lines
struct MuscleShape {
    std::array<Vec3, 2> from;
    std::array<Vec3, 2> to;
    std::array<Vec3, 2> over;
    bool bent = false;
    int strands = 1;
    float wide = 0.01f;
    float thick = 0.01f;
    float belly = 0.5f;
    float tendon = 0.25f;
    Vec3 facing = Vec3::UnitY();
    bool wraps = false;
};

struct FatPad {
    std::string name;
    Vec3 center;
    Vec3 radii;
    float depth;
    int region;
    FatKind kind = FatKind::GENERAL;
};

///@brief Body part whose skin is wrapped on its own, then blended into its parent
struct Region {
    std::string name;
    int parent = -1;
    Vec3 root = Vec3::Zero();
    float reach = 0.0f;
    float join = 0.0f;
    float fat = 0.0f;
    float wrap = 0.0f;
    bool middle = false;
    Vec3 lo = Vec3::Constant(1e9f), hi = Vec3::Constant(-1e9f);
};

struct Eye {
    bool present = false;
    Vec3 center = Vec3::Zero();
    Vec3 gaze = Vec3::UnitY();
    float radius = 0.0f;
    float iris = 0.45f;
    float pupil = 0.19f;
    float lid = 0.001f;
    float openWide = 0.0f;
    float openUp = 0.0f;
    float openDown = 0.0f;
    float tilt = 0.0f;
};

///@brief Bones, muscles, organs and fat, and the skin they add up to
class Creature {
public:
    virtual ~Creature() = default;

    std::vector<Region> regions;
    std::vector<Bone> bones;
    std::vector<Muscle> muscles;
    std::vector<Piece> organs;
    std::vector<int> organRegion;
    std::vector<Piece> cartilage;
    std::vector<int> cartilageRegion;
    std::vector<FatPad> fatPads;
    std::vector<FatPad> leanSpots;
    Eye eye;
    float skinThickness = 0.0012f;
    Vec3 boundsLo = Vec3::Zero(), boundsHi = Vec3::Ones();
    CreatureDNA dna;
    float stature = 1.0f;

    int addRegion(const std::string& name, const std::string& parent, const Vec3& root, float reach, float join,
                  float fat, float wrap, bool middle = false) {
        Region r;
        r.name = name;
        r.parent = parent.empty() ? -1 : regionId(parent);
        r.root = root;
        r.reach = reach;
        r.join = join;
        r.fat = fat;
        r.wrap = wrap;
        r.middle = middle;
        regions.push_back(r);
        return int(regions.size()) - 1;
    }

    void describing(BodyPart part) { part_ = part; }

    void addBone(const std::string& name, const std::string& parent, const std::string& region, const Vec3& joint) {
        Bone b;
        b.name = name;
        b.parent = parent.empty() ? -1 : boneId(parent);
        b.region = regionId(region);
        b.part = part_;
        b.joint = joint;
        bones.push_back(b);
    }

    void shaft(const std::vector<Knot>& knots, float smooth = 0.004f, const Vec3& facing = Vec3::UnitY()) {
        addPiece(bones.back().pieces, bones.back().region, sweepPiece(knots, smooth, facing));
    }

    void lump(const Vec3& center, const Vec3& radii, float smooth = 0.004f, const Mat3& turn = Mat3::Identity()) {
        addPiece(bones.back().pieces, bones.back().region, blobPiece(center, radii, smooth, turn, false));
    }

    void hollow(const Vec3& center, const Vec3& radii, float smooth = 0.003f) {
        addPiece(bones.back().pieces, bones.back().region, blobPiece(center, radii, smooth, Mat3::Identity(), true));
    }

    void addOrgan(const std::string& name, const std::string& region, const Vec3& center, const Vec3& radii, float smooth) {
        addPiece(organs, regionId(region), blobPiece(center, radii, smooth, Mat3::Identity(), false));
        organRegion.push_back(regionId(region));
        organs.back().name = name;
    }

    void addOrgan(const std::string& name, const std::string& region, const std::vector<Knot>& knots, float smooth) {
        addPiece(organs, regionId(region), sweepPiece(knots, smooth, Vec3::UnitY()));
        organRegion.push_back(regionId(region));
        organs.back().name = name;
    }

    void addCartilage(const std::string& region, Piece piece, Feature feature = Feature::NONE) {
        piece.feature = feature;
        addPiece(cartilage, regionId(region), piece);
        cartilageRegion.push_back(regionId(region));
    }

    void addMuscle(const std::string& name, const std::string& origin, const std::string& insertion,
                   const std::string& region, const MuscleShape& m) {
        Muscle out;
        out.name = name;
        out.origin = boneId(origin);
        out.insertion = boneId(insertion);
        out.region = regionId(region);
        out.knit = std::max(0.004f, std::min(1.1f * std::max(m.wide, m.thick), 0.3f * m.wide + 1.4f * m.thick));
        const float spanA = std::max(0.05f, m.belly), spanB = std::max(0.05f, 1.0f - m.belly);
        out.tendonStart = m.tendon < 0.45f ? 0.35f * spanA : 0.0f;
        out.tendonEnd = m.tendon < 0.45f ? 0.45f * spanB : 0.0f;
        for (int i = 0; i < m.strands; ++i) {
            const float f = m.strands > 1 ? float(i) / float(m.strands - 1) : 0.5f;
            const Vec3 a = m.from[0] + (m.from[1] - m.from[0]) * f, b = m.to[0] + (m.to[1] - m.to[0]) * f;
            const Vec3 c = m.bent ? Vec3(m.over[0] + (m.over[1] - m.over[0]) * f) : Vec3(0.5f * (a + b));
            std::vector<Knot> knots;
            constexpr int KNOTS = 7;
            for (int k = 0; k < KNOTS; ++k) {
                const float u = float(k) / float(KNOTS - 1);
                const Vec3 at = a * (1.0f - u) * (1.0f - 2.0f * u) + c * 4.0f * u * (1.0f - u) + b * u * (2.0f * u - 1.0f);
                const float off = u < m.belly ? (m.belly - u) / spanA : (u - m.belly) / spanB;
                const float swell = m.tendon + (1.0f - m.tendon) * std::pow(std::max(0.0f, 1.0f - off * off), 0.8f);
                knots.push_back(Knot{at, m.wide * swell, m.thick * swell});
            }
            out.strands.push_back(Sweep(knots, m.facing, 2));
            out.strands.back().wraps = m.wraps;
            grow(out.region, out.strands.back());
        }
        muscles.push_back(out);
    }

    void addFat(const std::string& name, const std::string& region, const Vec3& center, const Vec3& radii, float depth, FatKind kind = FatKind::GENERAL) {
        fatPads.push_back(FatPad{name, center, radii, depth, regionId(region), kind});
    }

    void addLeanSpot(const std::string& name, const std::string& region, const Vec3& center, const Vec3& radii) {
        leanSpots.push_back(FatPad{name, center, radii, 1.0f, regionId(region)});
    }

    static Piece sweepPiece(const std::vector<Knot>& knots, float smooth, const Vec3& facing) {
        Piece p;
        p.isSweep = true;
        p.sweep = Sweep(knots, facing, 4);
        p.smooth = smooth;
        return p;
    }

    static Piece blobPiece(const Vec3& center, const Vec3& radii, float smooth, const Mat3& turn = Mat3::Identity(), bool hollow = false) {
        Piece p;
        p.blob.center = center;
        p.blob.radii = radii;
        p.blob.turn = turn;
        p.smooth = smooth;
        p.hollow = hollow;
        return p;
    }

    int boneId(const std::string& name) const {
        for (size_t i = 0; i < bones.size(); ++i)
            if (bones[i].name == name) return int(i);
        std::cerr << "anatomy: no bone called " << name << std::endl;
        return -1;
    }

    int regionId(const std::string& name) const {
        for (size_t i = 0; i < regions.size(); ++i)
            if (regions[i].name == name) return int(i);
        std::cerr << "anatomy: no region called " << name << std::endl;
        return 0;
    }

    ///@brief Signed distance to the body built up to a layer
    float distance(const Vec3& point, Layer layer) const {
        const Vec3 p = half(point);
        if (layer == Layer::SKELETON) return std::min(boneDistance(p), cartilageDistance(p));
        if (layer == Layer::MUSCLE) return std::min(leanDistance(p), eyeball(p));
        SkinParts parts;
        const float skin = skinDistance(p, &parts);
        if (layer == Layer::FAT) return std::min(skin + skinThickness, eyeball(p));
        if (layer == Layer::SKIN) return std::min({skin, eyeball(p), hair(p, skin)});
        return std::min({skin, eyeball(p), hair(p, skin), clothes(p, parts)});
    }

    ///@brief Tissue at a point, NONE outside
    Tissue tissue(const Vec3& point, Layer layer, float reach = 0.0f) const {
        const Vec3 p = half(point);
        if (boneDistance(p) <= reach) return Tissue::BONE;
        if (cartilageDistance(p) <= reach) return Tissue::CARTILAGE;
        if (layer == Layer::SKELETON) return Tissue::NONE;
        if (eyeball(p) <= reach) return eyeColor(p);
        const Tissue lean = leanTissue(p, reach);
        if (lean != Tissue::NONE || layer == Layer::MUSCLE) return lean;
        SkinParts parts;
        const float skin = skinDistance(p, &parts);
        if (skin <= -skinThickness + (layer == Layer::FAT ? reach : 0.0f)) return Tissue::FAT;
        if (layer == Layer::FAT) return Tissue::NONE;
        if (skin <= reach && (layer == Layer::SKIN || skin <= 0.0f)) {
            if (hair(p, skin) < skin) return Tissue::HAIR;
            return skinDetail(p);
        }
        if (hair(p, skin) <= reach) return Tissue::HAIR;
        if (layer == Layer::DRESSED && clothes(p, parts) <= reach) return clothTissue(p);
        return skin <= reach ? skinDetail(p) : Tissue::NONE;
    }

    ///@brief Tissue shown at a point on the surface
    Tissue surface(const Vec3& point, Layer layer) const {
        if (layer < Layer::SKIN) {
            for (float reach = 0.0002f; reach < 0.004f; reach *= 1.6f) {
                const Tissue t = tissue(point, layer, reach);
                if (t != Tissue::NONE) return t;
            }
            return layer == Layer::SKELETON ? Tissue::BONE : (layer == Layer::MUSCLE ? Tissue::MUSCLE : Tissue::FAT);
        }
        const Vec3 p = half(point);
        SkinParts parts;
        const float skin = skinDistance(p, &parts), eyes = eyeball(p), locks = hair(p, skin);
        const float cloth = layer == Layer::DRESSED ? clothes(p, parts) : 1.0f;
        if (eyes < std::min({skin, locks, cloth})) return eyeColor(p);
        if (cloth < std::min(skin, locks)) return clothTissue(p);
        if (locks < skin) return Tissue::HAIR;
        return skinDetail(p);
    }

    ///@brief Signed distance to the bare skin
    float skinDistance(const Vec3& p, SkinParts* parts = nullptr) const {
        std::array<float, MAX_REGIONS> own;
        const int n = int(regions.size());
        for (int r = 0; r < n; ++r) own[r] = regionSkin(r, p);
        if (parts) {
            std::array<float, MAX_REGIONS> part = own;
            for (int r = n - 1; r > 0; --r)
                if (r != sleeveRegion) part[regions[r].parent] = blend(part[regions[r].parent], part[r], joinAt(regions[r], p));
            parts->limb = sleeveRegion >= 0 ? part[sleeveRegion] : 1.0f;
            parts->body = part[0];
        }
        for (int r = n - 1; r > 0; --r) {
            own[regions[r].parent] = blend(own[regions[r].parent], own[r], joinAt(regions[r], p));
        }
        own[0] = finishSkin(p, own[0]);
        if (parts) parts->all = own[0];
        return own[0];
    }

protected:
    static constexpr int MAX_REGIONS = 32;

    virtual float finishSkin(const Vec3&, float skin) const { return skin; }
    virtual float hair(const Vec3&, float) const { return 1.0f; }
    virtual float clothes(const Vec3&, const SkinParts&) const { return 1.0f; }
    virtual Tissue clothTissue(const Vec3&) const { return Tissue::CLOTH; }
    virtual Tissue skinDetail(const Vec3&) const { return Tissue::SKIN; }

    static float joinAt(const Region& g, const Vec3& p) {
        return std::max(0.0008f, g.join * (1.0f - ramp(0.4f * g.reach, g.reach, (p - g.root).norm())));
    }

    static Vec3 half(const Vec3& p) { return Vec3(std::abs(p.x()), p.y(), p.z()); }

    float eyeball(const Vec3& p) const { return eye.present ? (p - eye.center).norm() - eye.radius : 1.0f; }

    float eyelids(const Vec3& p) const {
        const Vec3 off = p - eye.center;
        const float shell = off.norm() - eye.radius - eye.lid;
        if (shell > 0.02f) return shell;
        const float across = off.x() / eye.openWide;
        const float room = std::sqrt(std::max(0.0f, 1.0f - across * across));
        const float up = off.z() - eye.tilt * across;
        const float gap = off.y() > 0.0f ? (up > 0.0f ? eye.openUp : eye.openDown) * room - std::abs(up) : -1.0f;
        return std::max(shell, gap);
    }

    std::vector<Placement> placed_;
    Vec3 crown_ = Vec3::UnitZ();
    Vec3 sole_ = Vec3::Zero();
    std::string crownBone_, soleBone_;

    Vec3 atRest(int bone, const Vec3& p) const { return placed_.empty() ? p : placed_[bone].rest(p); }

    ///@brief Applies the DNA to the body plan. Call once, after describing it
    void growFrom(const CreatureDNA& from) {
        dna = from;
        placeBones(Vec3::Zero());
        placeBones(Vec3(0.0f, 0.0f, -placed_[boneId(soleBone_)].grown(sole_).z()));
        stature = placed_[boneId(crownBone_)].grown(crown_).z();

        const std::vector<Bone> plan = bones;
        for (size_t i = 0; i < muscles.size(); ++i) growMuscle(muscles[i], plan);
        for (size_t i = 0; i < organs.size(); ++i) growSoft(organs[i], organRegion[i], plan);
        for (size_t i = 0; i < cartilage.size(); ++i) growSoft(cartilage[i], cartilageRegion[i], plan);
        for (FatPad& f : fatPads) {
            const Placement at = nearby(f.center, f.region, plan);
            f.center = at.grown(f.center);
            f.radii *= at.girth();
            const TissueDNA& t = dna.tissue;
            const float share[5] = {1.0f, t.bellyFat, t.hipFat, t.chestFat, t.faceFat};
            f.depth *= t.fat * share[int(f.kind)];
        }
        for (FatPad& f : leanSpots) {
            const Placement at = nearby(f.center, f.region, plan);
            f.center = at.grown(f.center);
            f.radii *= at.girth();
        }
        for (Region& r : regions) {
            r.fat *= dna.tissue.fat;
            if (!eye.present || &r != &regions[eyeRegion]) r.wrap *= std::sqrt(0.4f + 0.6f * dna.tissue.fat);
            if (r.parent < 0) continue;
            const Placement at = nearby(r.root, r.parent, plan);
            r.root = at.grown(r.root);
            r.reach *= at.girth();
        }
        for (size_t i = 0; i < bones.size(); ++i) {
            for (Piece& piece : bones[i].pieces) {
                if (piece.isSweep) {
                    for (Knot& k : piece.sweep.edit()) {
                        k.at = placed_[i].grown(k.at);
                        k.wide *= girth(i);
                        k.thick *= girth(i);
                    }
                    piece.sweep.measure();
                } else {
                    piece.blob.center = placed_[i].grown(piece.blob.center);
                    piece.blob.radii *= placed_[i].girth();
                }
            }
            bones[i].joint = placed_[i].to;
        }
        if (eye.present) {
            const Placement& skull = placed_[boneId(crownBone_)];
            eye.center = skull.grown(eye.center);
            const float s = skull.girth() * dna.head.eyeSize;
            for (float* v : {&eye.radius, &eye.lid, &eye.openWide, &eye.openUp, &eye.openDown, &eye.tilt}) *v *= s;
        }
        skinThickness *= dna.tissue.skinThickness;
        measureRegions();
        float deep = 0.0f, thickest = 0.0f, wrap = 0.0f;
        for (const FatPad& f : fatPads) deep = std::max(deep, f.depth);
        for (const Region& r : regions) {
            thickest = std::max(thickest, r.fat);
            wrap = std::max(wrap, r.wrap);
        }
        exactWithin(std::max(Sweep::NEAR, 1.5f * deep + thickest + wrap + 0.008f));
    }

private:
    void exactWithin(float range) {
        for (Muscle& m : muscles) {
            Vec3 middle = Vec3::Zero();
            for (Sweep& s : m.strands) {
                s.measure(range);
                middle += s.center() / float(m.strands.size());
            }
            m.around = Ball{middle, 0.0f};
            for (const Sweep& s : m.strands) m.around.radius = std::max(m.around.radius, (s.center() - middle).norm() + s.reach() + m.knit);
        }
        for (Bone& b : bones) {
            Vec3 middle = Vec3::Zero();
            for (Piece& piece : b.pieces) {
                piece.exactWithin(range);
                middle += (piece.isSweep ? piece.sweep.center() : piece.blob.center) / float(b.pieces.size());
            }
            b.around = Ball{middle, 0.0f};
            for (const Piece& piece : b.pieces) b.around.radius = std::max(b.around.radius, -piece.atLeast(middle) + 2.0f * ((piece.isSweep ? piece.sweep.center() : piece.blob.center) - middle).norm() + piece.smooth);
        }
        for (Piece& piece : organs) piece.exactWithin(range);
    }

    BodyPart part_ = BodyPart::SPINE;

    ///@brief Bone scale: x y z for trunk and head, across and along the shaft for limbs
    Vec3 partScale(BodyPart part) const {
        const FrameDNA& f = dna.frame;
        const HeadDNA& h = dna.head;
        const float thick = std::sqrt(f.boneGirth);
        switch (part) {
            case BodyPart::PELVIS: return Vec3(f.hipWidth, 0.5f * (1.0f + f.hipWidth), 0.5f * (1.0f + f.trunkLength));
            case BodyPart::SPINE: return Vec3(0.5f * (f.hipWidth + f.shoulderWidth), f.chestDepth, f.trunkLength);
            case BodyPart::CHEST: return Vec3(0.3f + 0.7f * f.shoulderWidth, f.chestDepth, f.trunkLength);
            case BodyPart::SHOULDER: return Vec3(f.shoulderWidth, f.chestDepth, 0.5f * (1.0f + f.trunkLength));
            case BodyPart::NECK: return Vec3(0.5f * (1.0f + h.headSize), 0.5f * (1.0f + h.headSize), f.neckLength);
            case BodyPart::SKULL: return Vec3::Constant(h.headSize);
            case BodyPart::JAW: return Vec3::Constant(h.headSize * h.jawSize);
            case BodyPart::ARM: return Vec3(thick, thick, f.armLength);
            case BodyPart::HAND: return Vec3::Constant(f.handSize);
            case BodyPart::LEG: return Vec3(thick, thick, f.legLength);
            case BodyPart::FOOT: return Vec3::Constant(f.footSize);
        }
        return Vec3::Ones();
    }

    static bool isLimb(BodyPart p) { return p == BodyPart::ARM || p == BodyPart::LEG; }

    float girth(size_t bone) const {
        const Vec3 s = partScale(bones[bone].part);
        return isLimb(bones[bone].part) ? s.x() * std::sqrt(dna.frame.boneGirth) : std::sqrt(s.x() * s.y()) * std::sqrt(dna.frame.boneGirth);
    }

    static Vec3 shaftDirection(const Bone& b) {
        Vec3 far = Vec3::Zero();
        for (const Piece& piece : b.pieces)
            if (piece.isSweep)
                for (const Knot& k : piece.sweep.line())
                    if ((k.at - b.joint).norm() > far.norm()) far = k.at - b.joint;
        return far.norm() > 1e-6f ? Vec3(far.normalized()) : Vec3(Vec3::UnitZ());
    }

    void placeBones(const Vec3& start) {
        placed_.assign(bones.size(), Placement{});
        for (size_t i = 0; i < bones.size(); ++i) {
            const Bone& b = bones[i];
            const Vec3 s = partScale(b.part);
            Placement& at = placed_[i];
            at.from = b.joint;
            at.to = b.parent < 0 ? Vec3(b.joint + start) : placed_[b.parent].grown(b.joint);
            if (isLimb(b.part)) {
                const Vec3 a = shaftDirection(b);
                at.stretch = s.x() * Mat3::Identity() + (s.z() - s.x()) * a * a.transpose();
            } else {
                at.stretch = s.asDiagonal();
            }
        }
    }

    static float boneNearness(const Bone& b, const Vec3& p) {
        const float d = std::max(0.0f, bonePieces(b, p)) + 0.004f;
        return 1.0f / (d * d * d * d);
    }

    static void addWeighted(Placement& sum, float& total, const Placement& at, const Vec3& p, float w) {
        if (total == 0.0f) sum.stretch.setZero();
        sum.stretch += w * at.stretch;
        sum.to += w * at.grown(p);
        total += w;
    }

    static Placement finish(Placement sum, float total, const Vec3& p) {
        sum.from = p;
        sum.stretch /= total;
        sum.to /= total;
        return sum;
    }

    ///@brief Placement blended from the bones around a point
    Placement nearby(const Vec3& p, int region, const std::vector<Bone>& plan) const {
        Placement sum;
        float total = 0.0f;
        for (size_t i = 0; i < plan.size(); ++i)
            if (plan[i].region == region) addWeighted(sum, total, placed_[i], p, boneNearness(plan[i], p));
        return total > 0.0f ? finish(sum, total, p) : placed_[0];
    }

    void growMuscle(Muscle& m, const std::vector<Bone>& plan) {
        std::vector<int> path;
        for (int i = m.origin; i >= 0; i = plan[i].parent) path.push_back(i);
        for (int i = m.insertion; i >= 0; i = plan[i].parent) {
            const std::vector<int>::iterator met = std::find(path.begin(), path.end(), i);
            if (met != path.end()) {
                path.erase(met + 1, path.end());
                break;
            }
            path.push_back(i);
        }
        const BodyPart pulls = plan[m.insertion].part;
        const bool lower = pulls == BodyPart::LEG || pulls == BodyPart::FOOT;
        const bool head = pulls == BodyPart::SKULL || pulls == BodyPart::JAW;
        const TissueDNA& t = dna.tissue;
        const float bulk = head ? std::sqrt(std::sqrt(t.muscle)) : std::sqrt(t.muscle * (lower ? t.lowerMuscle : t.upperMuscle));
        for (Sweep& s : m.strands) {
            std::vector<Knot>& line = s.edit();
            for (size_t k = 0; k < line.size(); ++k) {
                const float u = float(k) / float(line.size() - 1);
                Placement sum;
                float total = 0.0f;
                for (int bone : path) {
                    float w = boneNearness(plan[bone], line[k].at);
                    if (bone == m.origin) w += 1e10f * std::pow(1.0f - u, 12.0f);
                    if (bone == m.insertion) w += 1e10f * std::pow(u, 12.0f);
                    addWeighted(sum, total, placed_[bone], line[k].at, w);
                }
                const Placement at = finish(sum, total, line[k].at);
                line[k].at = at.to;
                const float size = std::sqrt(at.girth()) * bulk;
                line[k].wide *= head ? at.girth() * bulk : size;
                line[k].thick *= head ? at.girth() * bulk : size;
            }
            s.measure();
        }
    }

    void growSoft(Piece& piece, int region, const std::vector<Bone>& plan) {
        float size = piece.feature == Feature::GUT ? std::cbrt(dna.tissue.gut) : 1.0f;
        if (piece.feature == Feature::EAR) size = dna.head.earSize;
        if (piece.feature == Feature::NOSE) size = dna.head.noseSize;
        const Vec3 pivot = featurePivot(piece.feature);
        if (piece.isSweep) {
            for (Knot& k : piece.sweep.edit()) {
                const Placement at = nearby(piece.feature == Feature::NONE || piece.feature == Feature::GUT ? k.at : pivot, region, plan);
                k.at = at.grown(reshaped(k.at, piece.feature, pivot, size));
                k.wide *= at.girth() * size;
                k.thick *= at.girth() * size;
            }
            piece.sweep.measure();
            return;
        }
        const Placement at = nearby(piece.feature == Feature::NONE || piece.feature == Feature::GUT ? piece.blob.center : pivot, region, plan);
        const float tall = piece.feature == Feature::EAR ? 1.0f + 0.5f * dna.head.earPoint * (piece.blob.radii.z() > 0.008f ? 1.0f : 0.0f) : 1.0f;
        const Vec3 center = piece.feature == Feature::GUT ? piece.blob.center : reshaped(piece.blob.center, piece.feature, pivot, size);
        piece.blob.center = at.grown(center) + Vec3(0.0f, piece.feature == Feature::GUT ? 0.6f * piece.blob.radii.y() * (size - 1.0f) : 0.0f, (tall - 1.0f) * piece.blob.radii.z() * at.girth());
        const Vec3 stretch(at.stretch.col(0).norm(), at.stretch.col(1).norm(), at.stretch.col(2).norm() * tall);
        piece.blob.radii = piece.blob.radii.cwiseProduct(stretch) * size;
    }

    Vec3 featurePivot(Feature f) const {
        if (f == Feature::EAR) return earRoot;
        if (f == Feature::NOSE) return noseRoot;
        return Vec3::Zero();
    }

    Vec3 reshaped(const Vec3& p, Feature f, const Vec3& pivot, float size) const {
        if (f != Feature::EAR && f != Feature::NOSE) return p;
        Vec3 off = (p - pivot) * size;
        if (f == Feature::EAR && off.z() > 0.0f && dna.head.earPoint > 0.0f) {
            const float up = off.z() / (0.016f * size);
            const float draw = dna.head.earPoint * up * up;
            off.z() += 0.016f * size * draw;
            off.y() = off.y() * (1.0f - 0.75f * std::min(1.0f, draw)) - 0.010f * size * draw;
            off.x() += 0.004f * size * draw;
        }
        return pivot + off;
    }

    void measureRegions() {
        for (Region& r : regions) {
            r.lo = Vec3::Constant(1e9f);
            r.hi = Vec3::Constant(-1e9f);
        }
        for (const Bone& b : bones)
            for (const Piece& piece : b.pieces) box(b.region, piece);
        for (const Muscle& m : muscles)
            for (const Sweep& s : m.strands) grow(m.region, s);
        for (size_t i = 0; i < organs.size(); ++i) box(organRegion[i], organs[i]);
        for (size_t i = 0; i < cartilage.size(); ++i) box(cartilageRegion[i], cartilage[i]);
        boundsLo = Vec3::Constant(1e9f);
        boundsHi = Vec3::Constant(-1e9f);
        float fat = 0.0f;
        for (const FatPad& f : fatPads) fat = std::max(fat, f.depth);
        for (Region& r : regions) {
            boundsLo = boundsLo.cwiseMin(r.lo - Vec3::Constant(fat + r.fat + 0.02f));
            boundsHi = boundsHi.cwiseMax(r.hi + Vec3::Constant(fat + r.fat + 0.02f));
            r.lo -= Vec3::Constant(fat);
            r.hi += Vec3::Constant(fat);
        }
        boundsLo.x() = -boundsHi.x();
        boundsLo.z() = -0.004f;
    }

    void box(int region, const Piece& piece) {
        if (piece.hollow) return;
        if (piece.isSweep) {
            grow(region, piece.sweep);
            return;
        }
        const Vec3 r = Vec3::Constant(piece.blob.radii.maxCoeff());
        regions[region].lo = regions[region].lo.cwiseMin(piece.blob.center - r);
        regions[region].hi = regions[region].hi.cwiseMax(piece.blob.center + r);
    }

    void grow(int region, const Sweep& s) {
        for (const Knot& k : s.line()) {
            const float r = std::max(k.wide, k.thick);
            regions[region].lo = regions[region].lo.cwiseMin(k.at - Vec3::Constant(r));
            regions[region].hi = regions[region].hi.cwiseMax(k.at + Vec3::Constant(r));
        }
    }

    void addPiece(std::vector<Piece>& to, int region, const Piece& piece) {
        to.push_back(piece);
        box(region, piece);
    }

    static float add(float d, const Piece& piece, const Vec3& p) {
        const float e = piece.distance(p);
        return piece.hollow ? carve(d, e, piece.smooth) : blend(d, e, piece.smooth);
    }

    static float bonePieces(const Bone& b, const Vec3& p) {
        float d = 1.0f;
        for (const Piece& piece : b.pieces)
            if (piece.hollow || piece.atLeast(p) < d + piece.smooth) d = add(d, piece, p);
        return d;
    }

    float boneDistance(const Vec3& p) const {
        float d = 1.0f;
        for (const Bone& b : bones)
            if (b.around.atLeast(p) < d) d = std::min(d, bonePieces(b, p));
        return d;
    }

    float cartilageDistance(const Vec3& p) const {
        float d = 1.0f;
        for (const Piece& c : cartilage) d = add(d, c, p);
        return d;
    }

    static float muscleDistance(const Muscle& m, const Vec3& p, float* along = nullptr) {
        float d = 1.0f;
        for (const Sweep& s : m.strands) {
            if (s.atLeast(p) >= d + m.knit) continue;
            float t;
            const float e = s.distance(p, &t);
            if (along && e < d) *along = t;
            d = blend(d, e, m.knit);
        }
        return d;
    }

    float leanDistance(const Vec3& p) const {
        float d = std::min(boneDistance(p), cartilageDistance(p));
        for (const Muscle& m : muscles)
            if (m.around.atLeast(p) < d) d = std::min(d, muscleDistance(m, p));
        float o = 1.0f;
        for (const Piece& piece : organs) o = add(o, piece, p);
        return std::min(d, o);
    }

    Tissue leanTissue(const Vec3& p, float reach) const {
        float best = reach;
        Tissue t = Tissue::NONE;
        for (const Muscle& m : muscles) {
            if (m.around.atLeast(p) > best) continue;
            float along = 0.5f;
            const float d = muscleDistance(m, p, &along);
            if (d <= best) {
                best = d;
                t = along < m.tendonStart || along > 1.0f - m.tendonEnd ? Tissue::TENDON : Tissue::MUSCLE;
            }
        }
        float o = 1.0f;
        for (const Piece& piece : organs) o = add(o, piece, p);
        return o < best ? Tissue::ORGAN : t;
    }

    float regionLean(int r, const Vec3& p) const {
        const Region& g = regions[r];
        float d = 1.0f;
        for (const Muscle& m : muscles)
            if (m.region == r && m.around.atLeast(p) < d + g.wrap) d = blend(d, muscleDistance(m, p), g.wrap);
        for (const Bone& b : bones)
            if (b.region == r && b.around.atLeast(p) < d + 0.6f * g.wrap) d = blend(d, bonePieces(b, p), 0.6f * g.wrap);
        for (size_t i = 0; i < organs.size(); ++i)
            if (organRegion[i] == r && organs[i].atLeast(p) < d + organs[i].smooth) d = blend(d, organs[i].distance(p), organs[i].smooth);
        return d;
    }

    ///@brief Skin of one region
    float regionSkin(int r, const Vec3& p) const {
        const Region& g = regions[r];
        const float away = ((g.lo - p).cwiseMax(p - g.hi)).cwiseMax(0.0f).norm();
        if (away > 0.05f) return away - 0.02f;
        float d = regionLean(r, p);
        if (g.middle && p.x() < 0.045f) d = blend(d, regionLean(r, mirrored(p)), g.wrap * (1.0f - ramp(0.015f, 0.045f, p.x())));
        float fat = g.fat;
        for (const FatPad& f : fatPads) {
            if (f.region != r) continue;
            const float q = (p - f.center).cwiseQuotient(f.radii).squaredNorm();
            const float m = (mirrored(p) - f.center).cwiseQuotient(f.radii).squaredNorm();
            fat += f.depth * std::exp(-std::min(q, m));
        }
        float grows = 1.0f;
        for (const FatPad& f : leanSpots)
            if (f.region == r) grows *= 1.0f - f.depth * std::exp(-(p - f.center).cwiseQuotient(f.radii).squaredNorm());
        fat *= grows + (1.0f - grows) / std::max(0.05f, dna.tissue.fat);
        d -= fat + skinThickness;
        for (size_t i = 0; i < cartilage.size(); ++i) {
            if (cartilageRegion[i] != r) continue;
            const float c = cartilage[i].distance(p) - (cartilage[i].hollow ? -0.6f : 0.6f) * skinThickness;
            d = cartilage[i].hollow ? carve(d, c, cartilage[i].smooth) : blend(d, c, cartilage[i].smooth);
        }
        if (eye.present && r == eyeRegion) {
            const float socket = (p - eye.center).norm() - eye.radius - 0.0002f;
            d = carve(d, socket, 0.001f);
            if (p.y() > eye.center.y()) d = carve(d, Vec3((p.x() - eye.center.x()) / 1.25f, (p.y() - eye.center.y() - eye.radius) / 1.4f, p.z() - eye.center.z()).norm() - eye.radius * 0.62f, 0.006f);
            d = blend(d, eyelids(p), 0.0022f);
        }
        return d;
    }

    Tissue eyeColor(const Vec3& p) const {
        const float off = std::acos(std::clamp((p - eye.center).normalized().dot(eye.gaze), -1.0f, 1.0f));
        return off < eye.pupil ? Tissue::PUPIL : (off < eye.iris ? Tissue::IRIS : Tissue::EYE_WHITE);
    }

public:
    int eyeRegion = 0;
    int sleeveRegion = -1;
    Vec3 earRoot = Vec3::Zero(), noseRoot = Vec3::Zero();
};

///@brief First object id, one per tissue
static constexpr int OID_CREATURE = 700;

inline Grid::VoxelMat tissueMaterial(Tissue t, const CreatureDNA& dna) {
    Grid::VoxelMat m;
    m.roughness = 0.6f;
    switch (t) {
        case Tissue::BONE: m.albedo = Vec3(0.78f, 0.74f, 0.62f); break;
        case Tissue::CARTILAGE: m.albedo = Vec3(0.62f, 0.70f, 0.74f); break;
        case Tissue::ORGAN: m.albedo = Vec3(0.55f, 0.30f, 0.32f); m.roughness = 0.4f; break;
        case Tissue::MUSCLE: m.albedo = Vec3(0.45f, 0.09f, 0.08f); m.roughness = 0.45f; break;
        case Tissue::TENDON: m.albedo = Vec3(0.74f, 0.66f, 0.58f); m.roughness = 0.45f; break;
        case Tissue::FAT: m.albedo = Vec3(0.84f, 0.68f, 0.32f); m.roughness = 0.5f; break;
        case Tissue::LIPS: m.albedo = dna.color.skin.cwiseProduct(Vec3(0.86f, 0.64f, 0.72f)); break;
        case Tissue::BROW: m.albedo = 0.7f * dna.color.hair + 0.15f * dna.color.skin; break;
        case Tissue::HAIR: m.albedo = dna.color.hair; m.roughness = 0.5f; break;
        case Tissue::EYE_WHITE: m.albedo = Vec3(0.80f, 0.78f, 0.76f); m.roughness = 0.15f; break;
        case Tissue::IRIS: m.albedo = dna.color.iris; m.roughness = 0.15f; break;
        case Tissue::PUPIL: m.albedo = Vec3(0.01f, 0.01f, 0.01f); m.roughness = 0.15f; break;
        case Tissue::CLOTH: m.albedo = Vec3(0.16f, 0.32f, 0.52f); m.roughness = 0.95f; break;
        case Tissue::CLOTH2: m.albedo = Vec3(0.12f, 0.13f, 0.17f); m.roughness = 0.95f; break;
        default: m.albedo = dna.color.skin; break;
    }
    return m;
}

struct CreatureBuild {
    Layer layer = Layer::DRESSED;
    bool solid = false;
};

///@brief Builds a creature out of voxels, facing +y
template<typename T>
size_t buildCreature(Grid::Octree<T>& octree, const Creature& c, const Vec3& base, float voxel, const CreatureBuild& how = CreatureBuild{}) {
    struct Cell {
        Vec3 position;
        Tissue tissue;
    };
    constexpr int BLOCK = 8;
    const float scale = c.dna.frame.height / c.stature;
    const float cell = voxel / scale;
    const Eigen::Vector3i first = ((base + c.boundsLo * scale) / voxel).array().floor().cast<int>();
    const Eigen::Vector3i last = ((base + c.boundsHi * scale) / voxel).array().ceil().cast<int>();
    const Eigen::Vector3i blocks = (last - first) / BLOCK + Eigen::Vector3i::Ones();
    constexpr float SLACK = 1.4f;
    const float reach = SLACK * 0.5f * std::sqrt(3.0f) * float(BLOCK) * cell + 2.0f * cell;

    constexpr int EDGE = BLOCK + 2;
    constexpr float UNKNOWN = 1e30f;
    constexpr int STEP[6] = {1, -1, EDGE, -EDGE, EDGE * EDGE, -EDGE * EDGE};
    std::vector<std::vector<Cell>> layers(blocks.z());
    #pragma omp parallel for schedule(dynamic, 1)
    for (int bz = 0; bz < blocks.z(); ++bz) {
        std::vector<float> d(EDGE * EDGE * EDGE);
        for (int by = 0; by < blocks.y(); ++by) {
            for (int bx = 0; bx < blocks.x(); ++bx) {
                const Eigen::Vector3i corner = first + Eigen::Vector3i(bx, by, bz) * BLOCK;
                const Vec3 middle = (corner.cast<float>() + Vec3::Constant(0.5f * BLOCK)) * voxel;
                const float around = c.distance((middle - base) / scale, how.layer);
                if (around > reach || (!how.solid && around < -reach)) continue;
                std::fill(d.begin(), d.end(), UNKNOWN);
                for (int k = 0; k < EDGE * EDGE * EDGE; ++k) {
                    if (d[k] != UNKNOWN) continue;
                    const Eigen::Vector3i in(k % EDGE, (k / EDGE) % EDGE, k / (EDGE * EDGE));
                    const Vec3 p = (((corner + in).cast<float>() - Vec3::Constant(0.5f)) * voxel - base) / scale;
                    const float here = c.distance(p, how.layer);
                    const int same = 1 + int(std::min(std::abs(here) / (SLACK * std::sqrt(3.0f) * cell), float(EDGE)));
                    const Eigen::Vector3i end = (in + Eigen::Vector3i::Constant(same)).cwiseMin(EDGE);
                    for (int z = in.z(); z < end.z(); ++z)
                        for (int y = in.y(); y < end.y(); ++y)
                            std::fill_n(d.begin() + in.x() + (y + z * EDGE) * EDGE, end.x() - in.x(), here);
                }
                for (int k = 0; k < BLOCK * BLOCK * BLOCK; ++k) {
                    const Eigen::Vector3i in(k % BLOCK, (k / BLOCK) % BLOCK, k / (BLOCK * BLOCK));
                    const int here = (in.x() + 1) + (in.y() + 1) * EDGE + (in.z() + 1) * EDGE * EDGE;
                    if (d[here] > 0.0f) continue;
                    bool open = false;
                    for (int step : STEP) open = open || d[here + step] > 0.0f;
                    if (!open && !how.solid) continue;
                    const Vec3 at = ((corner + in).cast<float>() + Vec3::Constant(0.5f)) * voxel;
                    const Vec3 p = (at - base) / scale;
                    layers[bz].push_back(Cell{at, open ? c.surface(p, how.layer) : c.tissue(p, how.layer)});
                }
            }
        }
    }

    Grid::VoxelMat materials[int(Tissue::COUNT)];
    for (int i = 0; i < int(Tissue::COUNT); ++i) materials[i] = tissueMaterial(Tissue(i), c.dna);
    size_t added = 0;
    for (const std::vector<Cell>& layer : layers)
        for (const Cell& i : layer)
            if (i.tissue != Tissue::NONE && octree.addVoxel(i.position, OID_CREATURE + int(i.tissue), voxel, materials[int(i.tissue)])) ++added;
    return added;
}

template<typename T>
void removeCreature(Grid::Octree<T>& octree) {
    for (int i = 0; i < int(Tissue::COUNT); ++i) octree.removeObject(OID_CREATURE + i);
}

}
