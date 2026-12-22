// naturescene.hpp - the outdoor world of naturetestv2, shared with naturewalk
//
//   - terrain        a kilometre of rolling hills in 0.1 m voxels (the renderer's LOD handles
//                    distance); the meadow in the middle with grass, a dirt path, gravel, sand,
//                    wet sand and mud
//   - water          a pond (Sellmeier water, blue-green absorption) over a sand and mud bed,
//                    with lily pads floating on it; a stream that runs down into it from the
//                    north-east and out of it to the south-east, a path along its north bank
//   - stone          a layered outcrop with moss on top, a quartz crystal cluster (dispersive)
//                    and a gold vein, plus a glassy obsidian boulder
//   - plants         broadleaf trees with translucent leaves and conifers over the hills, berry
//                    bushes, grass tufts and flowers in the meadow
//   - wood and fungi a fallen log with a cut face, mushrooms beside it
//   - fire           a campfire whose embers are the only light at night
//   - air            mist fog volumes over the pond
//
// Include after grid3eigen.hpp (and the renderer). The world is z-up, centred on the origin.
#pragma once

#include <vector>
#include <string>
#include <cmath>
#include <random>
#include <algorithm>
#include <iostream>

#include "../eigen/Eigen/Dense"
#include "../util/grid/grid3eigen.hpp"
#include "../util/noise/pnoise2.hpp"

using Vec3 = Eigen::Vector3f;
using Octree = Grid::Octree<int>;
using Grid::VoxelMat;

namespace cfg {
    // world
    constexpr float worldHalf   = 512.0f;
    constexpr float groundHalf  = 500.0f;
    constexpr float step        = 0.1f;    // terrain, water and stone
    constexpr float meadowHalf  = 48.0f;   // grass and flowers grow within this of the centre
    // sizes divide 0.1 evenly: the renderer's lattice pitch is the smallest voxel, and a pitch
    // that does not divide the other sizes shifts their faces by up to a pitch
    constexpr float fineStep    = 0.025f;  // bark, flowers, crystals, mushrooms
    constexpr float leafStep    = 0.05f;   // leaves and needles
    constexpr float waterLevel  = -0.2f;    // centre of the top water layer, on the terrain lattice

    // object ids
    constexpr int OID_SOIL     = 1;
    constexpr int OID_PATH     = 2;
    constexpr int OID_SAND     = 3;
    constexpr int OID_MUD      = 4;
    constexpr int OID_GRAVEL   = 5;
    constexpr int OID_WATER    = 6;
    constexpr int OID_ROCK     = 7;
    constexpr int OID_MOSS     = 8;
    constexpr int OID_QUARTZ   = 9;
    constexpr int OID_GOLD     = 10;
    constexpr int OID_OBSIDIAN = 11;
    constexpr int OID_BARK     = 12;
    constexpr int OID_LEAF     = 13;
    constexpr int OID_NEEDLE   = 14;
    constexpr int OID_GRASS    = 15;
    constexpr int OID_FLOWER   = 16;
    constexpr int OID_BERRY    = 17;
    constexpr int OID_LILY     = 18;
    constexpr int OID_LOG      = 19;
    constexpr int OID_WOOD     = 20;
    constexpr int OID_MUSHROOM = 21;
    constexpr int OID_STONE    = 22;   // campfire ring
    constexpr int OID_EMBER    = 23;
    constexpr int OID_DROP     = 30;   // falling water drops: OID_DROP + n

    constexpr int SKY_SUN  = 1;
    constexpr int SKY_MOON = 2;
}

// ---------------------------------------------------------------------------
// Placement landmarks
// ---------------------------------------------------------------------------
namespace site {
    const Vec3 pond(5.0f, -4.0f, 0.0f);       constexpr float pondRadius = 8.0f;
    const Vec3 outcrop(-7.0f, 6.0f, 0.0f);    constexpr float outcropRadius = 3.6f;  constexpr float outcropHeight = 3.2f;
    const Vec3 broadleaf(-6.0f, -14.0f, 0.0f);
    const Vec3 conifer(-12.0f, -4.0f, 0.0f);
    const Vec3 campfire(4.5f, 11.0f, 0.0f);
    const Vec3 obsidian(-2.0f, 6.5f, 0.0f);
    const Vec3 gravelBed(10.5f, 5.0f, 0.0f);
}

static std::mt19937 rng(20261208);
static float frand(float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng); }
static PNoise2 noise(4242);

///@brief Sellmeier coefficients (B, C in um^2) as the octree stores them
static void sellmeier(VoxelMat& m, const Vec3& B, const Vec3& C) {
    m.sellB = B.cast<Eigen::half>();
    m.sellC = C.cast<Eigen::half>();
    m.useSellmeier = true;
}

///@brief Material presets for everything in the scene
namespace mat {
    static VoxelMat make(const Vec3& albedo, float rough, float metal = 0.0f, float trans = 0.0f,
                         float ior = 1.45f, const Vec3& absorp = Vec3::Zero()) {
        VoxelMat m;
        m.albedo = albedo;
        m.roughness = rough;
        m.metallic = metal;
        m.transmission = trans;
        m.ior = ior;
        m.absorption = absorp;
        return m;
    }
    static VoxelMat water() {
        VoxelMat m = make(Vec3(0.85f, 0.93f, 0.97f), 0.02f, 0.0f, 0.92f, 1.333f, Vec3(0.30f, 0.08f, 0.06f));
        sellmeier(m, Vec3(5.684027565e-1f, 1.726177391e-1f, 2.086189578e-2f),
                     Vec3(5.101829712e-3f, 1.821153936e-2f, 2.620722293e-2f));
        return m;
    }
    ///@brief Crystalline quartz (ordinary ray). Absorption is per metre of path inside the
    ///       crystal: amethyst's purple needs a few per metre to show through a 30 cm prism
    static VoxelMat quartz(bool amethyst) {
        VoxelMat m = amethyst
            ? make(Vec3(0.80f, 0.62f, 0.95f), 0.01f, 0.0f, 0.95f, 1.544f, Vec3(4.8f, 3.6f, 0.3f))
            : make(Vec3(0.97f, 0.97f, 0.98f), 0.01f, 0.0f, 0.97f, 1.544f, Vec3(0.05f, 0.04f, 0.03f));
        sellmeier(m, Vec3(0.663044f, 0.517852f, 0.175912f), Vec3(0.0036f, 0.011236f, 0.014161f));
        return m;
    }
}

// ---------------------------------------------------------------------------
// Terrain
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Streams: polylines (Chaikin-smoothed meanders) with a width and a water surface level per point
// ---------------------------------------------------------------------------
struct StreamPoint { Eigen::Vector2f p; float width; float surface; };

///@brief A meandering stream through the given waypoints: rounded corners, a width and water level
///       running linearly from the first waypoint to the last
static std::vector<StreamPoint> makeStream(const std::vector<Eigen::Vector2f>& way, float w0, float w1,
                                           float level0, float level1, uint32_t seed) {
    std::mt19937 r(seed);
    std::uniform_real_distribution<float> U(-1.0f, 1.0f);
    std::vector<Eigen::Vector2f> pts;
    for (size_t i = 0; i + 1 < way.size(); ++i) {
        const Eigen::Vector2f a = way[i], b = way[i + 1];
        const Eigen::Vector2f d = b - a, n(-d.y(), d.x());
        const int k = std::max(2, int(d.norm() / 25.0f));
        for (int j = 0; j < k; ++j) {
            const float t = float(j) / k;
            // sideways wander, more on long reaches, none at the waypoints
            const float wander = (j == 0) ? 0.0f : U(r) * std::min(0.18f, 12.0f / std::max(d.norm(), 1.0f));
            pts.push_back(a + d * t + n * wander);
        }
    }
    pts.push_back(way.back());
    for (int pass = 0; pass < 4; ++pass) {
        std::vector<Eigen::Vector2f> cut;
        cut.push_back(pts.front());
        for (size_t i = 0; i + 1 < pts.size(); ++i) {
            cut.push_back(0.75f * pts[i] + 0.25f * pts[i + 1]);
            cut.push_back(0.25f * pts[i] + 0.75f * pts[i + 1]);
        }
        cut.push_back(pts.back());
        pts.swap(cut);
    }
    float total = 0.0f;
    for (size_t i = 1; i < pts.size(); ++i) total += (pts[i] - pts[i - 1]).norm();
    std::vector<StreamPoint> out;
    float run = 0.0f;
    for (size_t i = 0; i < pts.size(); ++i) {
        if (i > 0) run += (pts[i] - pts[i - 1]).norm();
        const float t = total > 0.0f ? run / total : 0.0f;
        out.push_back({pts[i], w0 + (w1 - w0) * t, level0 + (level1 - level0) * t});
    }
    return out;
}

///@brief The stream into the pond: from the north-east edge down to the pond's east shore
static const std::vector<StreamPoint>& inletStream() {
    static const std::vector<StreamPoint> s = makeStream(
        {Eigen::Vector2f(495.0f, 330.0f), Eigen::Vector2f(300.0f, 240.0f), Eigen::Vector2f(170.0f, 90.0f),
         Eigen::Vector2f(70.0f, 25.0f), Eigen::Vector2f(30.0f, 2.0f), Eigen::Vector2f(site::pond.x() + site::pondRadius * 0.9f, -2.5f)},
        1.0f, 2.0f, 9.0f, cfg::waterLevel + 0.05f, 777u);
    return s;
}

///@brief The stream out of the pond: from its south shore down to the south-east edge
static const std::vector<StreamPoint>& outletStream() {
    static const std::vector<StreamPoint> s = makeStream(
        {Eigen::Vector2f(site::pond.x() + 1.0f, site::pond.y() - site::pondRadius * 0.9f), Eigen::Vector2f(15.0f, -40.0f),
         Eigen::Vector2f(60.0f, -110.0f), Eigen::Vector2f(170.0f, -230.0f), Eigen::Vector2f(300.0f, -420.0f),
         Eigen::Vector2f(360.0f, -495.0f)},
        2.0f, 3.5f, cfg::waterLevel - 0.05f, -7.0f, 778u);
    return s;
}

///@brief Distance from points to a polyline, precomputed on a coarse grid over the world: a cheap
///       lower bound that lets far points skip the exact search over every segment
struct DistanceGrid {
    static constexpr float CELL = 4.0f;
    int n = 0;
    std::vector<float> dist;

    ///@brief Grid of exact distances from the cell centres to the polyline through pts
    void build(const std::vector<Eigen::Vector2f>& pts) {
        n = int(std::ceil(2.0f * cfg::worldHalf / CELL));
        dist.assign(size_t(n) * n, 1e9f);
        #pragma omp parallel for schedule(dynamic, 8)
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) {
                const Eigen::Vector2f q(-cfg::worldHalf + (i + 0.5f) * CELL, -cfg::worldHalf + (j + 0.5f) * CELL);
                float best = 1e9f;
                for (size_t k = 0; k + 1 < pts.size(); ++k) {
                    const Eigen::Vector2f a = pts[k], d = pts[k + 1] - a;
                    const float len2 = d.squaredNorm();
                    const float t = len2 > 0.0f ? std::clamp((q - a).dot(d) / len2, 0.0f, 1.0f) : 0.0f;
                    best = std::min(best, (q - (a + d * t)).norm());
                }
                dist[size_t(i) * n + j] = best;
            }
    }

    ///@brief A distance from (x, y) to the polyline that is never more than the true one
    float lowerBound(float x, float y) const {
        const int i = std::clamp(int((x + cfg::worldHalf) / CELL), 0, n - 1);
        const int j = std::clamp(int((y + cfg::worldHalf) / CELL), 0, n - 1);
        return dist[size_t(i) * n + j] - CELL * 0.7072f;   // half the cell's diagonal
    }
};

///@brief The coarse distance grid of a stream (built on first use)
static const DistanceGrid& streamGrid(const std::vector<StreamPoint>& s) {
    static DistanceGrid inlet, outlet;
    static bool built = false;
    if (!built) {
        std::vector<Eigen::Vector2f> a, b;
        for (const StreamPoint& p : inletStream()) a.push_back(p.p);
        for (const StreamPoint& p : outletStream()) b.push_back(p.p);
        inlet.build(a);
        outlet.build(b);
        built = true;
    }
    return &s == &inletStream() ? inlet : outlet;
}

///@brief The nearest point of a stream to (x, y)
///@param dist Receives the distance to the stream's centre line
///@param width Receives the stream's width there
///@param surface Receives its water level there
///@param normal Receives the unit side vector (left of the direction of flow)
static void streamNearest(const std::vector<StreamPoint>& s, float x, float y, float& dist, float& width,
                          float& surface, Eigen::Vector2f& normal) {
    const Eigen::Vector2f q(x, y);
    dist = 1e9f;
    width = s.front().width;
    surface = s.front().surface;
    normal = Eigen::Vector2f(0.0f, 1.0f);
    // nothing calls this about points farther than the valleys reach (40 m past the water)
    const float bound = streamGrid(s).lowerBound(x, y);
    if (bound > 45.0f) {
        dist = bound;
        return;
    }
    for (size_t i = 0; i + 1 < s.size(); ++i) {
        const Eigen::Vector2f a = s[i].p, d = s[i + 1].p - a;
        const float len2 = d.squaredNorm();
        if (len2 <= 0.0f) continue;
        const float t = std::clamp((q - a).dot(d) / len2, 0.0f, 1.0f);
        const float dd = (q - (a + d * t)).norm();
        if (dd < dist) {
            dist = dd;
            width = s[i].width + (s[i + 1].width - s[i].width) * t;
            surface = s[i].surface + (s[i + 1].surface - s[i].surface) * t;
            normal = Eigen::Vector2f(-d.y(), d.x()).normalized();
        }
    }
}

///@brief The path along the inlet stream's north bank: from the campfire, past the gravel, then
///       upstream beside the water
static std::vector<Eigen::Vector2f> buildStreamPath() {
    std::vector<Eigen::Vector2f> p;
    p.push_back(site::campfire.head<2>() + Eigen::Vector2f(0.8f, -0.8f));
    const std::vector<StreamPoint>& s = inletStream();
    // walk the stream from the pond end upstream, offset to the bank beside it
    for (size_t i = s.size(); i-- > 0;) {
        const size_t j = std::min(i + 1, s.size() - 1), k = i > 0 ? i - 1 : 0;
        const Eigen::Vector2f d = s[j].p - s[k].p;
        if (d.squaredNorm() <= 0.0f) continue;
        Eigen::Vector2f n(-d.y(), d.x());
        n.normalize();
        if (n.y() < 0.0f) n = -n;   // the north bank
        p.push_back(s[i].p + n * (s[i].width + 3.5f));
    }
    return p;
}

///@brief Coarse distance grid of the stream path
static DistanceGrid buildStreamPathGrid() {
    DistanceGrid g;
    g.build(buildStreamPath());
    return g;
}

///@brief Distance from (x, y) to the path along the inlet stream (buildStreamPath); points far
///       from it get a lower bound instead (still far)
static float streamPathDistance(float x, float y) {
    static const std::vector<Eigen::Vector2f> path = buildStreamPath();
    static const DistanceGrid grid = buildStreamPathGrid();
    const float bound = grid.lowerBound(x, y);
    if (bound > 8.0f) return bound;
    const Eigen::Vector2f q(x, y);
    float best = 1e9f;
    for (size_t i = 0; i + 1 < path.size(); ++i) {
        const Eigen::Vector2f a = path[i], d = path[i + 1] - a;
        const float len2 = d.squaredNorm();
        const float t = len2 > 0.0f ? std::clamp((q - a).dot(d) / len2, 0.0f, 1.0f) : 0.0f;
        best = std::min(best, (q - (a + d * t)).norm());
    }
    return best;
}

///@brief Where the streams are at (x, y): carved bed height and water level, if inside one
///@param bed Receives the channel's bed height
///@param surface Receives the water level
///@param valley Receives how much the valley around the stream shapes the ground (0..1)
///@param valleyHeight Receives the valley floor's height there
///@return Whether (x, y) is inside a stream's channel
static bool streamAt(float x, float y, float& bed, float& surface, float& valley, float& valleyHeight) {
    valley = 0.0f;
    valleyHeight = 0.0f;
    bool inside = false;
    const std::vector<StreamPoint>* streams[2] = {&inletStream(), &outletStream()};
    for (const std::vector<StreamPoint>* st : streams) {
        float d, w, lvl;
        Eigen::Vector2f n;
        streamNearest(*st, x, y, d, w, lvl, n);
        const float v = 1.0f - std::clamp((d - w) / 35.0f, 0.0f, 1.0f);
        const float vs = v * v * (3.0f - 2.0f * v);
        if (vs > valley) {
            valley = vs;
            valleyHeight = lvl + 0.15f + 0.04f * std::max(0.0f, d - w);
        }
        if (d < w) {
            inside = true;
            surface = lvl;
            bed = lvl - (0.25f + 0.25f * w) * (1.0f - (d / w) * (d / w)) - 0.1f;
        }
    }
    return inside;
}

///@brief How far (x, y) is from the nearer stream's water edge (negative inside the channel)
static float streamEdgeDistance(float x, float y) {
    float best = 1e9f;
    const std::vector<StreamPoint>* streams[2] = {&inletStream(), &outletStream()};
    for (const std::vector<StreamPoint>* st : streams) {
        float d, w, lvl;
        Eigen::Vector2f n;
        streamNearest(*st, x, y, d, w, lvl, n);
        best = std::min(best, d - w);
    }
    return best;
}

///@brief Unsnapped ground height at (x, y), z-up: a rolling meadow with a bowl carved for the pond,
///       hills that grow away from the middle, and the streams' valleys and channels
static float rawGroundHeight(float x, float y) {
    // the meadow sits above the water level everywhere; only the pond bowl dips below it
    float h = 0.45f + noise.fractalNoise(Eigen::Vector2f(x * 0.06f, y * 0.06f), 4, 0.5f, 2.0f) * 0.6f;
    h += noise.fractalNoise(Eigen::Vector2f(x * 0.5f + 70.0f, y * 0.5f), 2, 0.5f, 2.0f) * 0.06f;
    // hills, flat in the middle so the meadow keeps its shape
    const float r = std::sqrt(x * x + y * y);
    const float hills = std::clamp((r - 40.0f) / 110.0f, 0.0f, 1.0f);
    if (hills > 0.0f) {
        const float hn = noise.fractalNoise(Eigen::Vector2f(x * 0.004f + 13.0f, y * 0.004f - 7.0f), 4, 0.5f, 2.0f);
        h += hills * hills * (3.0f - 2.0f * hills) * (6.0f + 14.0f * hn);
    }
    float d = (Eigen::Vector2f(x, y) - site::pond.head<2>()).norm() / site::pondRadius;
    if (d < 1.4f) {
        float bowl = 1.0f - std::clamp((d - 0.15f) / 1.25f, 0.0f, 1.0f);
        h = h * (1.0f - bowl) + (-1.1f) * bowl * bowl * (3.0f - 2.0f * bowl);
    }
    float bed, surface, valley, valleyHeight;
    const bool inStream = streamAt(x, y, bed, surface, valley, valleyHeight);
    if (valley > 0.0f && d >= 1.0f) h = h + (valleyHeight - h) * valley;
    if (inStream) h = std::min(h, bed);
    return h;
}

///@brief Centre of the top ground voxel at (x, y). Heights sit on the same 0.1 lattice as the
///       water, so the pond's surface is flush with its banks instead of standing a step above them
static float groundHeight(float x, float y) {
    return std::round(rawGroundHeight(x, y) / cfg::step) * cfg::step;
}

///@brief Height of the ground's top face at (x, y): where things standing on it start
static float groundSurface(float x, float y) {
    return groundHeight(x, y) + 0.5f * cfg::step;
}

///@brief Distance from (x, y) to the dirt path, a curve from the south edge to the campfire
static float pathDistance(float x, float y) {
    float best = 1e9f;
    for (int i = 0; i <= 40; ++i) {
        float t = i / 40.0f;
        Eigen::Vector2f p(-1.0f + 4.5f * t + 2.0f * std::sin(t * 3.0f), -17.0f + 23.0f * t);
        best = std::min(best, (Eigen::Vector2f(x, y) - p).norm());
    }
    return best;
}

///@brief Surface material of the ground column at (x, y) with height h
static VoxelMat groundMaterial(float x, float y, float h, int& oid) {
    float t = noise.normalizedNoise(Vec3(x * 1.3f, y * 1.3f, 3.0f));
    float pondD = (Eigen::Vector2f(x, y) - site::pond.head<2>()).norm();
    float gravelD = (Eigen::Vector2f(x, y) - site::gravelBed.head<2>()).norm();

    const bool inPond = pondD < site::pondRadius * 1.3f;
    if (inPond && h < cfg::waterLevel - 0.35f) {
        oid = cfg::OID_MUD;
        return mat::make(Vec3(0.20f, 0.16f, 0.11f), 0.6f);
    }
    if (inPond && h < cfg::waterLevel + 0.5f * cfg::step) {   // shallow pond bed and the wet sand line
        oid = cfg::OID_SAND;
        return mat::make(Vec3(0.47f, 0.41f, 0.30f), 0.45f);
    }
    if (pondD < site::pondRadius * 1.25f) {
        oid = cfg::OID_SAND;
        return mat::make(Vec3(0.78f, 0.70f, 0.52f), 0.92f);
    }
    if (gravelD < 2.2f + 0.6f * t) {
        oid = cfg::OID_GRAVEL;
        return mat::make(Vec3(0.5f, 0.485f, 0.46f), 0.75f);
    }
    if (streamEdgeDistance(x, y) < 1.0f + 0.4f * t) {
        // stream bed and its banks: wet sand and pebbles
        oid = cfg::OID_SAND;
        return frand(0.0f, 1.0f) < 0.3f ? mat::make(Vec3(0.45f, 0.437f, 0.414f), 0.7f)   // pebbles
                                        : mat::make(Vec3(0.45f, 0.39f, 0.28f), 0.5f);
    }
    if (pathDistance(x, y) < 0.7f + 0.2f * t || streamPathDistance(x, y) < 0.8f + 0.25f * t) {
        oid = cfg::OID_PATH;
        return mat::make(Vec3(0.45f, 0.34f, 0.22f), 0.95f);
    }
    oid = cfg::OID_SOIL;   // meadow: grassy soil
    // the grass tint changes by region, in a few shades (a colour per voxel would fill every brick's palette)
    Vec3 a(0.20f, 0.32f, 0.10f), b(0.34f, 0.42f, 0.14f);
    const float band = std::floor(std::clamp(t, 0.0f, 0.999f) * 4.0f) / 3.0f;
    return mat::make(a + (b - a) * band, 0.9f);
}

///@brief The ground and its water: columns of cfg::step voxels whose centres lie within half of the
///       origin on both axes. Each ground material is its own object (an object's palette holds
///       256 colours)
///@return Voxels added
static size_t buildTerrain(Octree& octree, float half = cfg::groundHalf) {
    const float s = cfg::step;
    const int n = int(std::round(2.0f * half / s));
    const int w = n + 3;   // heights with a margin of one column, for the neighbours
    std::vector<float> heights(size_t(w) * w);
    #pragma omp parallel for schedule(dynamic, 16)
    for (int i = 0; i < w; ++i)
        for (int j = 0; j < w; ++j) {
            const float x = -half + (i - 1) * s, y = -half + (j - 1) * s;
            heights[size_t(i) * w + j] = std::round(rawGroundHeight(x, y) / s) * s;
        }
    size_t count = 0;
    for (int i = 0; i <= n; ++i)
        for (int j = 0; j <= n; ++j) {
            const float x = -half + i * s, y = -half + j * s;
            const size_t c = size_t(i + 1) * w + (j + 1);
            const float h = heights[c];
            int oid = 0;
            VoxelMat top = groundMaterial(x, y, h, oid);
            VoxelMat below = mat::make(Vec3(0.30f, 0.21f, 0.13f), 0.97f);   // subsoil
            // each column reaches down to its lowest neighbour, so steps never show a gap
            const float lowest = std::min(std::min(heights[c - w], heights[c + w]), std::min(heights[c - 1], heights[c + 1]));
            const int layers = std::max(2, int(std::round((h - lowest) / s)) + 1);
            // the layer under the surface keeps its colour: the sides of small steps are grass and
            // sand, not subsoil (the 0.1 m meadow showed brown patchwork from above)
            VoxelMat side = top;
            side.albedo *= 0.85f;
            for (int layer = 0; layer < layers; ++layer) {
                octree.addVoxel(Vec3(x, y, h - layer * s), layer <= 1 ? oid : cfg::OID_SOIL, s,
                                layer == 0 ? top : (layer == 1 ? side : below));
                ++count;
            }
            // water: the pond up to its level, the streams up to theirs
            float level = -1e9f;
            const bool inPond = (Eigen::Vector2f(x, y) - site::pond.head<2>()).norm() < site::pondRadius * 1.3f;
            if (inPond) level = cfg::waterLevel;
            float bed, surface, valley, valleyHeight;
            if (streamAt(x, y, bed, surface, valley, valleyHeight)) level = std::max(level, surface);
            if (level > -1e8f && h < level - 0.5f * s) {
                VoxelMat wm = mat::water();
                const float top = std::round(level / s) * s;
                const int depth = std::max(1, int(std::round((top - h) / s)));
                for (int k = 0; k < depth; ++k) {
                    octree.addVoxel(Vec3(x, y, top - k * s), cfg::OID_WATER, s, wm);
                    ++count;
                }
            }
        }
    return count;
}

// ---------------------------------------------------------------------------
// Stone
// ---------------------------------------------------------------------------

///@brief Rock surface height at (x, y) relative to the outcrop's centre, or -1e9 outside it
static float outcropTop(float x, float y) {
    const float r = std::sqrt(x * x + y * y) / site::outcropRadius;
    if (r > 1.0f) return -1e9f;
    const float wx = site::outcrop.x() + x, wy = site::outcrop.y() + y;
    return groundHeight(wx, wy) - 0.2f + site::outcropHeight * std::pow(1.0f - r * r, 0.6f)
         * (0.8f + 0.35f * noise.normalizedNoise(Vec3(wx * 0.7f, wy * 0.7f, 1.0f)));
}

static void buildOutcrop(Octree& octree) {
    const float s = cfg::step;
    const Vec3 c = site::outcrop;
    const float R = site::outcropRadius;
    // sandstone strata: colour bands by height, warped by noise
    const Vec3 bands[4] = {Vec3(0.62f, 0.50f, 0.38f), Vec3(0.72f, 0.60f, 0.45f),
                           Vec3(0.55f, 0.43f, 0.33f), Vec3(0.80f, 0.71f, 0.56f)};
    for (float x = -R; x <= R; x += s)
        for (float y = -R; y <= R; y += s) {
            float r = std::sqrt(x * x + y * y) / R;
            if (r > 1.0f) continue;
            float wx = c.x() + x, wy = c.y() + y;
            float base = groundHeight(wx, wy) - 0.2f;
            float top = outcropTop(x, y);
            float shape = top - base;
            // only the shell is visible: each column reaches down to its lowest neighbour
            float lowest = std::min(std::min(outcropTop(x - s, y), outcropTop(x + s, y)),
                                    std::min(outcropTop(x, y - s), outcropTop(x, y + s)));
            float from = std::max(base, std::min(top - 2.0f * s, lowest));
            for (float z = from; z <= top; z += s) {
                Vec3 p(wx, wy, z);
                float warp = z + 0.25f * noise.normalizedNoise(Vec3(wx * 0.4f, wy * 0.4f, 7.0f));
                int band = int(std::floor(warp / 0.45f)) & 3;
                bool mossy = z > top - 1.5f * s && shape > 0.6f
                          && noise.normalizedNoise(Vec3(wx * 0.9f, wy * 0.9f, 11.0f)) > 0.45f;
                bool vein = std::abs(z - (base + 1.1f + 0.3f * std::sin(wx * 1.7f))) < 0.06f
                         && wy < c.y() - 0.5f && frand(0.0f, 1.0f) < 0.7f;
                if (mossy)
                    octree.addVoxel(p, cfg::OID_MOSS, s, mat::make(Vec3(0.12f, 0.26f, 0.07f), 0.98f));
                else if (vein)
                    octree.addVoxel(p, cfg::OID_GOLD, s, mat::make(Vec3(1.0f, 0.77f, 0.33f), 0.3f, 1.0f));
                else
                    octree.addVoxel(p, cfg::OID_ROCK, s, mat::make(bands[band], 0.88f));
            }
        }
}

///@brief One hexagonal quartz prism with a pyramid tip, growing from base along axis
static void quartzPrism(Octree& octree, const Vec3& base, Vec3 axis, float radius, float length, bool amethyst) {
    axis.normalize();
    const float s = cfg::fineStep;
    Vec3 up = std::abs(axis.z()) < 0.9f ? Vec3(0, 0, 1) : Vec3(1, 0, 0);
    Vec3 u = axis.cross(up).normalized(), v = axis.cross(u).normalized();
    VoxelMat q = mat::quartz(amethyst);
    const float tipLen = radius * 1.6f;
    for (float a = 0.0f; a <= length + tipLen; a += s) {
        float r = a <= length ? radius : radius * (1.0f - (a - length) / tipLen);
        for (float i = -r; i <= r; i += s)
            for (float j = -r; j <= r; j += s) {
                // hexagon: |i| and the two 60 degree projections inside r
                float h1 = std::abs(i), h2 = std::abs(0.5f * i + 0.866f * j), h3 = std::abs(0.5f * i - 0.866f * j);
                if (std::max(h1, std::max(h2, h3)) > r) continue;
                octree.addVoxel(base + axis * a + u * i + v * j, cfg::OID_QUARTZ, s, q);
            }
    }
}

///@brief Where the quartz cluster grows: the outcrop's south flank, facing the pond and the sun
static Vec3 quartzAnchor() {
    Vec3 anchor = site::outcrop + Vec3(0.6f, -site::outcropRadius * 0.8f, 0.0f);
    anchor.z() = groundHeight(anchor.x(), anchor.y()) + 0.35f;
    return anchor;
}

static void buildQuartzCluster(Octree& octree) {
    const Vec3 anchor = quartzAnchor();
    for (int i = 0; i < 9; ++i) {
        // fan out from the rock: mostly south and up, spread along the flank. Two clear points
        // among the amethyst, so dispersion shows without the purple absorbing it
        float spread = (i - 4) / 4.0f;
        Vec3 axis(spread * 0.7f + frand(-0.15f, 0.15f), frand(-0.9f, -0.5f), frand(0.4f, 0.9f));
        quartzPrism(octree, anchor + Vec3(spread * 0.7f, frand(-0.05f, 0.05f), frand(-0.05f, 0.1f)),
                    axis, frand(0.12f, 0.2f), frand(0.6f, 1.1f), i != 2 && i != 6);
    }
}

static void buildObsidian(Octree& octree) {
    const float s = cfg::step * 0.5f;
    Vec3 c = site::obsidian;
    c.z() = groundHeight(c.x(), c.y()) + 0.2f;
    VoxelMat m = mat::make(Vec3(0.03f, 0.03f, 0.035f), 0.04f, 0.0f, 0.0f, 1.49f);
    // a faceted lump: intersection of a few random half-spaces with an ellipsoid
    std::vector<std::pair<Vec3, float>> cuts;
    for (int i = 0; i < 9; ++i) cuts.push_back({Vec3(frand(-1, 1), frand(-1, 1), frand(-0.3f, 1.0f)).normalized(), frand(0.45f, 0.6f)});
    for (float x = -0.8f; x <= 0.8f; x += s)
        for (float y = -0.8f; y <= 0.8f; y += s)
            for (float z = -0.3f; z <= 0.7f; z += s) {
                Vec3 p(x, y, z);
                if (p.cwiseQuotient(Vec3(0.8f, 0.65f, 0.7f)).squaredNorm() > 1.0f) continue;
                bool inside = true;
                for (auto& c2 : cuts) if (p.dot(c2.first) > c2.second) { inside = false; break; }
                if (inside) octree.addVoxel(c + p, cfg::OID_OBSIDIAN, s, m);
            }
}

// ---------------------------------------------------------------------------
// Plants
// ---------------------------------------------------------------------------

static VoxelMat leafMat(const Vec3& albedo) {
    // chlorophyll passes green: backlit leaves glow. Absorption is per metre: through one 5 cm leaf
    // about 20% of red and blue and 80% of green get through (at 0.9 / 0.15 / 0.85 per metre a
    // leaf was nearly clear glass, and the sky showed blue through bushes)
    return mat::make(albedo, 0.55f, 0.0f, 0.35f, 1.4f, Vec3(32.0f, 4.5f, 32.0f));
}

static void leafCluster(Octree& octree, const Vec3& center, float radius, float s = cfg::leafStep, int oid = cfg::OID_LEAF) {
    // one of four shades per cluster, not a colour per leaf
    const Vec3 a(0.13f, 0.40f, 0.08f), b(0.33f, 0.58f, 0.12f);
    const VoxelMat leaf = leafMat(a + (b - a) * (float(int(frand(0.0f, 4.0f))) / 3.0f));
    int n = int(radius * radius * radius * 4.19f * 0.2f / (s * s * s));
    for (int i = 0; i < n; ++i) {
        Vec3 d(frand(-1, 1), frand(-1, 1), frand(-1, 1));
        if (d.squaredNorm() > 1.0f) continue;
        octree.addVoxel(center + d.cwiseProduct(Vec3(radius, radius, radius * 0.8f)), oid, s,
                        leaf);
    }
}

///@brief Voxel sizes and objects a tree is built from
struct TreeStyle {
    float barkStep;
    float leafStep;
    int barkOid;
    int leafOid;
    int needleOid;
};
static const TreeStyle FINE_TREE = {cfg::fineStep, cfg::leafStep, cfg::OID_BARK, cfg::OID_LEAF, cfg::OID_NEEDLE};

static void branch(Octree& octree, const Vec3& base, Vec3 dir, float length, float radius, int depth,
                   const TreeStyle& st = FINE_TREE) {
    dir.normalize();
    const float s = st.barkStep;
    Vec3 up = std::abs(dir.z()) < 0.9f ? Vec3(0, 0, 1) : Vec3(1, 0, 0);
    Vec3 t1 = dir.cross(up).normalized(), t2 = dir.cross(t1).normalized();
    const Vec3 barkA(0.22f, 0.15f, 0.09f), barkB(0.38f, 0.28f, 0.18f);
    int steps = std::max(1, int(length / s));
    Vec3 tip = base;
    for (int i = 0; i <= steps; ++i) {
        float f = float(i) / steps;
        Vec3 c = base + dir * (f * length);
        tip = c;
        float r = radius * (1.0f - 0.35f * f);
        for (float a = -r; a <= r; a += s)
            for (float b = -r; b <= r; b += s) {
                float rr = a * a + b * b;
                if (rr > r * r) continue;
                if (r > 3.0f * s && rr < (r - 2.0f * s) * (r - 2.0f * s)) continue;   // hollow
                Vec3 p = c + t1 * a + t2 * b;
                float n = noise.normalizedNoise(Vec3(p * 6.0f));
                // roughness in a few steps: each distinct value is its own render material
                const float rough = 0.9f + 0.08f * std::round(n * 4.0f) / 4.0f;
                octree.addVoxel(p, st.barkOid, s, mat::make(barkA + (barkB - barkA) * n, rough));
            }
    }
    if (depth >= 4 || radius < 0.05f) { leafCluster(octree, tip + dir * 0.25f, frand(0.6f, 0.95f), st.leafStep, st.leafOid); return; }
    if (depth >= 2 && frand(0, 1) < 0.4f) leafCluster(octree, tip, frand(0.45f, 0.7f), st.leafStep, st.leafOid);
    int children = 2 + int(rng() % 2);
    for (int i = 0; i < children; ++i) {
        Vec3 lateral = (t1 * frand(-1, 1) + t2 * frand(-1, 1)).normalized();
        Vec3 childDir = (dir + lateral * frand(0.35f, 0.75f) + Vec3(0, 0, 0.25f)).normalized();
        branch(octree, tip, childDir, length * frand(0.6f, 0.75f), radius * frand(0.55f, 0.7f), depth + 1, st);
    }
}

///@brief A broadleaf tree standing at (x, y)
///@param size Scale of trunk and crown (1: the original tree)
static void broadleafAt(Octree& octree, float x, float y, float size, const TreeStyle& st) {
    Vec3 base(x, y, groundHeight(x, y) - 0.3f);
    branch(octree, base, Vec3(frand(-0.08f, 0.08f), frand(-0.08f, 0.08f), 1.0f), 3.6f * size, 0.42f * size, 0, st);
}

static void buildBroadleaf(Octree& octree) {
    broadleafAt(octree, site::broadleaf.x(), site::broadleaf.y(), 1.0f, FINE_TREE);
}

///@brief A conifer standing at (x, y)
///@param size Scale of its height and tiers (1: the original tree)
static void coniferAt(Octree& octree, float x, float y, float size, const TreeStyle& st) {
    const float s = st.barkStep;
    const float ls = st.leafStep;
    Vec3 base(x, y, groundHeight(x, y) - 0.2f);
    const float height = 7.5f * size, trunkR = std::max(0.22f * size, 1.5f * s);
    for (float z = 0.0f; z <= height; z += s)
        for (float a = -trunkR; a <= trunkR; a += s)
            for (float b = -trunkR; b <= trunkR; b += s) {
                float rr = a * a + b * b;
                if (rr > trunkR * trunkR || rr < (trunkR - 2.0f * s) * (trunkR - 2.0f * s)) continue;
                octree.addVoxel(base + Vec3(a, b, z), st.barkOid, s, mat::make(Vec3(0.28f, 0.18f, 0.12f), 0.92f));
            }
    // needle tiers: stacked cones, sparse so light gets in
    for (int tier = 0; tier < 6; ++tier) {
        float z0 = (1.4f + tier * 1.0f) * size, tierH = 1.6f * size, r0 = 2.2f * size * (1.0f - tier / 7.0f);
        int n = int(r0 * r0 * tierH * 1.05f * 0.25f / (ls * ls * ls) * 0.12f);
        for (int i = 0; i < n; ++i) {
            float h = frand(0.0f, tierH), r = r0 * (1.0f - h / tierH) * std::sqrt(frand(0.0f, 1.0f));
            float ang = frand(0.0f, 6.2832f);
            Vec3 p = base + Vec3(r * std::cos(ang), r * std::sin(ang), z0 + h);
            octree.addVoxel(p, st.needleOid, ls,
                            mat::make(Vec3(0.07f, 0.20f, 0.09f), 0.7f, 0.0f, 0.15f, 1.4f, Vec3(0.9f, 0.2f, 0.8f)));
        }
    }
}

static void buildConifer(Octree& octree) {
    coniferAt(octree, site::conifer.x(), site::conifer.y(), 1.0f, FINE_TREE);
}

///@brief Whether a plant of the given reach can stand at (x, y): clear of the pond, the streams,
///       the paths, the outcrop, the campfire and the world's edge
static bool clearForPlant(float x, float y, float reach) {
    if (std::abs(x) > cfg::groundHalf - 10.0f || std::abs(y) > cfg::groundHalf - 10.0f) return false;
    const Eigen::Vector2f q(x, y);
    if ((q - site::pond.head<2>()).norm() < site::pondRadius * 1.45f + reach) return false;
    if ((q - site::outcrop.head<2>()).norm() < site::outcropRadius + 1.0f + reach) return false;
    if ((q - site::campfire.head<2>()).norm() < 5.0f + reach) return false;
    if ((q - site::obsidian.head<2>()).norm() < 2.0f + reach) return false;
    const std::vector<StreamPoint>* streams[2] = {&inletStream(), &outletStream()};
    for (const std::vector<StreamPoint>* st : streams) {
        float d, w, lvl;
        Eigen::Vector2f n;
        streamNearest(*st, x, y, d, w, lvl, n);
        if (d < w + 2.0f + reach) return false;
    }
    if (pathDistance(x, y) < 1.5f + reach || streamPathDistance(x, y) < 1.5f + reach) return false;
    return true;
}

///@brief Trees over the whole world, clear of the water, the paths and the landmarks
static void scatterTrees(Octree& octree) {
    int placed = 0;
    for (int i = 0; i < 900 && placed < 420; ++i) {
        const float x = frand(-cfg::groundHalf, cfg::groundHalf), y = frand(-cfg::groundHalf, cfg::groundHalf);
        if (std::sqrt(x * x + y * y) < 14.0f) continue;   // the middle keeps its own trees
        const float size = frand(0.8f, 1.35f);
        if (!clearForPlant(x, y, 2.5f * size)) continue;
        if (frand(0.0f, 1.0f) < 0.45f) broadleafAt(octree, x, y, size, FINE_TREE);
        else coniferAt(octree, x, y, size, FINE_TREE);
        ++placed;
    }
    std::cout << "  trees: " << placed << std::endl;
}

///@brief A berry bush: a leaf cluster with berries on its surface
static void bushAt(Octree& octree, const Vec3& c) {
    const float s = cfg::fineStep;
    leafCluster(octree, c, frand(0.45f, 0.65f));
    for (int b = 0; b < 40; ++b) {
        Vec3 d = Vec3(frand(-1, 1), frand(-1, 1), frand(-0.3f, 1)).normalized();
        octree.addVoxel(c + d * 0.5f, cfg::OID_BERRY, s, mat::make(Vec3(0.62f, 0.04f, 0.08f), 0.15f, 0.0f, 0.1f, 1.4f));
    }
}

///@brief Bushes scattered around the meadow and along the streams' banks near the middle
static void scatterBushes(Octree& octree) {
    int placed = 0;
    for (int i = 0; i < 400 && placed < 36; ++i) {
        const float x = frand(-110.0f, 110.0f), y = frand(-110.0f, 110.0f);
        if (std::sqrt(x * x + y * y) < 12.0f || !clearForPlant(x, y, 0.8f)) continue;
        bushAt(octree, Vec3(x, y, groundHeight(x, y) + 0.35f));
        ++placed;
    }
    std::cout << "  scattered bushes: " << placed << std::endl;
}

///@brief The berry bushes round the pond's west side
static void buildBushes(Octree& octree) {
    for (int i = 0; i < 6; ++i) {
        float ang = 2.2f + i * 0.35f;
        Vec3 c = site::pond + Vec3(std::cos(ang), std::sin(ang), 0.0f) * (site::pondRadius * 1.45f);
        c.z() = groundHeight(c.x(), c.y()) + 0.35f;
        bushAt(octree, c);
    }
}

static void buildGrassAndFlowers(Octree& octree) {
    const float s = cfg::fineStep;
    // the meadow, as dense as the original 36 m meadow's 3000 tufts
    const float half = cfg::meadowHalf;
    const int tufts = int(3000.0f * (half * half) / (18.0f * 18.0f));
    for (int i = 0; i < tufts; ++i) {
        float x = frand(-half, half), y = frand(-half, half);
        float h = groundHeight(x, y);
        int oid = 0;
        groundMaterial(x, y, h, oid);
        if (oid != cfg::OID_SOIL) continue;   // grass only grows in the meadow
        if ((Eigen::Vector2f(x, y) - site::outcrop.head<2>()).norm() < site::outcropRadius + 0.2f) continue;
        Vec3 col = Vec3(0.24f, 0.48f, 0.12f) * (0.8f + 0.2f * float(int(frand(0.0f, 3.0f))));   // three shades per tuft
        int blades = 3 + int(rng() % 3);
        for (int b = 0; b < blades; ++b) {
            Vec3 root(x + frand(-0.06f, 0.06f), y + frand(-0.06f, 0.06f), h + cfg::step * 0.5f);
            Vec3 lean(frand(-0.15f, 0.15f), frand(-0.15f, 0.15f), 1.0f);
            float len = frand(0.12f, 0.3f);
            for (float t = 0.0f; t < len; t += s)
                octree.addVoxel(root + lean.normalized() * t, cfg::OID_GRASS, s, mat::make(col, 0.7f, 0.0f, 0.2f, 1.4f, Vec3(0.8f, 0.2f, 0.8f)));
        }
        if (i % 9 == 0) {   // a flower: stem plus a petal disc
            const Vec3 petals[3] = {Vec3(0.95f, 0.82f, 0.10f), Vec3(0.55f, 0.25f, 0.75f), Vec3(0.95f, 0.95f, 0.92f)};
            Vec3 petal = petals[rng() % 3];
            float stem = frand(0.25f, 0.4f);
            Vec3 top(x, y, h + stem);
            for (float t = 0.0f; t < stem; t += s)
                octree.addVoxel(Vec3(x, y, h + t), cfg::OID_GRASS, s, mat::make(col, 0.7f));
            for (float a = -0.06f; a <= 0.06f; a += s)
                for (float b = -0.06f; b <= 0.06f; b += s) {
                    if (a * a + b * b > 0.0036f) continue;
                    bool centre = a * a + b * b < 0.0006f;
                    octree.addVoxel(top + Vec3(a, b, 0.0f), cfg::OID_FLOWER, s,
                                    centre ? mat::make(Vec3(0.85f, 0.55f, 0.05f), 0.8f)
                                           : mat::make(petal, 0.6f, 0.0f, 0.3f, 1.4f, Vec3(0.2f, 0.2f, 0.2f)));
                }
        }
    }
}

static void buildLilyPads(Octree& octree) {
    const float s = cfg::fineStep;
    const int pads = int(14.0f * (site::pondRadius / 5.5f) * (site::pondRadius / 5.5f));
    for (int i = 0; i < pads; ++i) {
        float ang = frand(0.0f, 6.2832f), d = frand(1.0f, site::pondRadius * 0.7f);
        Vec3 c = site::pond + Vec3(std::cos(ang), std::sin(ang), 0.0f) * d;
        c.z() = cfg::waterLevel + cfg::step * 0.5f + s * 0.5f;
        float r = frand(0.18f, 0.32f), notch = frand(0.0f, 6.2832f);
        for (float a = -r; a <= r; a += s)
            for (float b = -r; b <= r; b += s) {
                if (a * a + b * b > r * r) continue;
                float pa = std::atan2(b, a) - notch;
                if (std::abs(std::remainder(pa, 6.2832f)) < 0.25f) continue;   // the notch
                octree.addVoxel(c + Vec3(a, b, 0.0f), cfg::OID_LILY, s,
                                mat::make(Vec3(0.16f, 0.42f, 0.12f), 0.3f, 0.0f, 0.1f, 1.4f));
            }
    }
}

// ---------------------------------------------------------------------------
// Campfire, log, mushrooms
// ---------------------------------------------------------------------------

///@brief One glowing voxel of the fire
static void addFireVoxel(Octree& octree, VoxelMat& glow, const Vec3& p, float size, const Vec3& hue, float radiance) {
    glow.albedo = hue;
    if (octree.addVoxel(p, cfg::OID_EMBER, size, glow)) octree.setEmittance(p, hue * radiance, 0.01f);
}

static void buildCampfire(Octree& octree) {
    const float s = cfg::fineStep * 2.0f;
    Vec3 c = site::campfire;
    c.z() = groundHeight(c.x(), c.y());
    // stone ring
    for (int i = 0; i < 11; ++i) {
        float ang = i * 6.2832f / 11.0f;
        Vec3 sc = c + Vec3(std::cos(ang), std::sin(ang), 0.0f) * 0.75f;
        float r = frand(0.12f, 0.18f), g = frand(0.35f, 0.5f);
        for (float x = -r; x <= r; x += s)
            for (float y = -r; y <= r; y += s)
                for (float z = 0.0f; z <= r * 1.4f; z += s) {
                    if (Vec3(x / r, y / r, (z - r * 0.4f) / r).squaredNorm() > 1.0f) continue;
                    octree.addVoxel(sc + Vec3(x, y, z), cfg::OID_STONE, s, mat::make(Vec3(g, g, g * 1.02f), 0.85f));
                }
    }
    // crossed logs, charred toward the middle
    for (int l = 0; l < 4; ++l) {
        float ang = l * 0.785f + 0.3f;
        Vec3 dir(std::cos(ang), std::sin(ang), 0.35f);
        for (float t = -0.45f; t <= 0.45f; t += s * 0.5f) {
            Vec3 p = c + Vec3(0, 0, 0.12f) + dir.normalized() * t;
            float char_ = 1.0f - std::abs(t) / 0.45f;
            Vec3 col = Vec3(0.30f, 0.20f, 0.12f) * (1.0f - 0.85f * char_);
            for (float a = -0.06f; a <= 0.06f; a += s)
                for (float b = -0.06f; b <= 0.06f; b += s)
                    octree.addVoxel(p + Vec3(a, b, 0.0f), cfg::OID_LOG, s, mat::make(col, 0.95f));
        }
    }
    // the fire's light: embers in the log pile and a flame cone above it, yellow at the core
    // and red at the edges. Bright enough to light the ring, the log and the nearby grass
    VoxelMat glow = mat::make(Vec3(1.0f, 0.45f, 0.12f), 0.9f);
    glow.emittance = 1.0f;
    for (int i = 0; i < 70; ++i)
        addFireVoxel(octree, glow, c + Vec3(frand(-0.32f, 0.32f), frand(-0.32f, 0.32f), frand(0.05f, 0.2f)), s,
             Vec3(1.0f, frand(0.30f, 0.50f), frand(0.04f, 0.10f)), frand(5.0f, 9.0f));
    for (int i = 0; i < 90; ++i) {
        float h = frand(0.0f, 1.0f);                   // 0 at the logs, 1 at the tip
        float r = 0.28f * (1.0f - h) * std::sqrt(frand(0.0f, 1.0f));
        float a = frand(0.0f, 6.2832f);
        float edge = r / std::max(0.28f * (1.0f - h), 1e-3f);
        Vec3 hue(1.0f, 0.85f - 0.5f * std::max(edge, h), 0.35f * (1.0f - std::max(edge, h)));
        addFireVoxel(octree, glow, c + Vec3(r * std::cos(a), r * std::sin(a), 0.22f + 0.7f * h), s, hue, frand(10.0f, 16.0f));
    }
}

static void buildLogAndMushrooms(Octree& octree) {
    const float s = cfg::fineStep;
    Vec3 a = site::campfire + Vec3(-2.2f, -0.6f, 0.0f), b = site::campfire + Vec3(-0.6f, -2.2f, 0.0f);
    a.z() = groundHeight(a.x(), a.y()) + 0.22f;
    b.z() = groundHeight(b.x(), b.y()) + 0.22f;
    Vec3 axis = (b - a);
    float len = axis.norm();
    axis /= len;
    Vec3 u = axis.cross(Vec3(0, 0, 1)).normalized(), v = axis.cross(u).normalized();
    const float R = 0.22f;
    for (float t = 0.0f; t <= len; t += s)
        for (float i = -R; i <= R; i += s)
            for (float j = -R; j <= R; j += s) {
                float rr = i * i + j * j;
                if (rr > R * R) continue;
                bool endFace = t < s || t > len - s;
                if (!endFace && rr < (R - 2.0f * s) * (R - 2.0f * s)) continue;
                Vec3 p = a + axis * t + u * i + v * j;
                if (endFace && rr < (R - 1.5f * s) * (R - 1.5f * s)) {
                    // cut face: pale wood with growth rings
                    float ring = 0.5f + 0.5f * std::sin(std::sqrt(rr) * 90.0f);
                    octree.addVoxel(p, cfg::OID_WOOD, s, mat::make(Vec3(0.78f, 0.62f, 0.42f) * (ring > 0.5f ? 1.0f : 0.85f), 0.7f));
                } else {
                    float n = noise.normalizedNoise(Vec3(p * 8.0f));
                    octree.addVoxel(p, cfg::OID_LOG, s, mat::make(Vec3(0.25f, 0.17f, 0.10f) * (0.8f + 0.2f * std::floor(std::clamp(n, 0.0f, 0.999f) * 3.0f)), 0.95f));
                }
            }
    // mushrooms along the log
    for (int m = 0; m < 6; ++m) {
        Vec3 base = a + axis * frand(0.2f, len - 0.2f) + u * (R + 0.08f) * (m % 2 ? 1.0f : -1.0f);
        base.z() = groundHeight(base.x(), base.y()) + cfg::step * 0.5f;
        float stem = frand(0.08f, 0.16f), capR = frand(0.06f, 0.11f);
        for (float z = 0.0f; z < stem; z += s)
            octree.addVoxel(base + Vec3(0, 0, z), cfg::OID_MUSHROOM, s, mat::make(Vec3(0.90f, 0.87f, 0.80f), 0.8f, 0.0f, 0.15f, 1.4f));
        for (float x = -capR; x <= capR; x += s)
            for (float y = -capR; y <= capR; y += s)
                for (float z = 0.0f; z <= capR * 0.6f; z += s) {
                    if (Vec3(x / capR, y / capR, z / (capR * 0.6f)).squaredNorm() > 1.0f) continue;
                    bool spot = frand(0.0f, 1.0f) < 0.12f;
                    octree.addVoxel(base + Vec3(x, y, stem + z), cfg::OID_MUSHROOM, s,
                                    spot ? mat::make(Vec3(0.95f, 0.94f, 0.90f), 0.8f)
                                         : mat::make(Vec3(0.75f, 0.08f, 0.05f), 0.35f));
                }
    }
}

// ---------------------------------------------------------------------------
// Lighting
// ---------------------------------------------------------------------------
struct LightingPass {
    std::string name;
    Vec3 sunDir;
    uint8_t sunR, sunG, sunB, sunEmit;
    float sunIrradiance;    ///< light the sun casts (linear; the day sky gives about 1.35 on flat ground)
    Vec3 moonDir;
    uint8_t moonEmit;
    float moonIrradiance;
    Vec3 sky, skylight;
    float pondMist;
};

static void applyLighting(Octree& octree, const LightingPass& p) {
    // bodies first: removing a baked body restores the sky pixels it covered, which would paint
    // the previous pass's sky over the new background
    octree.removeSkyBody(cfg::SKY_SUN);
    octree.removeSkyBody(cfg::SKY_MOON);
    octree.setBackgroundColor(p.sky);
    octree.setSkylight(p.skylight);
    octree.addSkyBody(cfg::SKY_SUN, p.sunDir, 1.5f * float(M_PI) / 180.0f, p.sunR, p.sunG, p.sunB, p.sunEmit, p.sunIrradiance);
    octree.addSkyBody(cfg::SKY_MOON, p.moonDir, 1.0f * float(M_PI) / 180.0f, 200, 205, 235, p.moonEmit, p.moonIrradiance);
    octree.bakeSkyBody(cfg::SKY_SUN);
    octree.bakeSkyBody(cfg::SKY_MOON);
    octree.clearFogVolumes();
    if (p.pondMist > 0.0f) {
        const size_t mist = octree.addFogVolume(site::pond + Vec3(-site::pondRadius * 1.3f, -site::pondRadius * 1.3f, -0.2f),
                            site::pond + Vec3( site::pondRadius * 1.3f,  site::pondRadius * 1.3f,  0.9f),
                            p.pondMist, Vec3(0.92f, 0.92f, 0.95f), Vec3::Zero(), 0.6f);
        // wisps about a unit across, thinning above the water, drifting slowly downwind
        octree.setFogShape(mist, 1.2f, 0.85f, 0.35f, Vec3(0.004f, 0.0015f, 0.0f));
    }
}

///@brief A point height above the ground's top face at (x, y)
static Vec3 aboveGround(float x, float y, float height) {
    return Vec3(x, y, groundSurface(x, y) + height);
}

///@brief The day, sunset and night lighting passes
static std::vector<LightingPass> lightingPasses() {
return {
    {"day",    Vec3(0.40f, -0.35f, 0.85f).normalized(), 255, 245, 224, 255, 3.0f, Vec3(0, 0, -1), 0, 0.0f,
               Vec3(0.47f, 0.71f, 0.92f), Vec3(0.20f, 0.26f, 0.34f), 0.0f},
    {"sunset", Vec3(0.85f, -0.45f, 0.14f).normalized(), 255, 140, 56, 255, 1.5f, Vec3(0, 0, -1), 0, 0.0f,
               Vec3(0.72f, 0.40f, 0.24f), Vec3(0.16f, 0.10f, 0.09f), 0.35f},
    {"night",  Vec3(0, 0, -1), 255, 245, 224, 0, 0.0f, Vec3(-0.35f, 0.25f, 0.75f).normalized(), 120, 0.02f,
               Vec3(0.012f, 0.016f, 0.04f), Vec3(0.008f, 0.010f, 0.02f), 0.15f},
};
}

///@brief Physics settings the world was tuned with (rain falling into the pond)
static void setupWorldPhysics(Octree& octree) {
    octree.setphys_gravityCenter(Vec3(0.0f, 0.0f, -1000.0f));
    octree.setPhysicsSmoothingRadius(0.2f);
    octree.setPhysicsGasConstant(100.0f);
    octree.setPhysicsVelocityDamping(1.0f);
    octree.setPhysicsViscosity(15.0f);
    octree.setPhysicsAirDensity(1.225f);
}

///@brief Builds the whole world into octree, printing what it is building
static void buildWorld(Octree& octree) {
    std::cout << "Terrain and pond..." << std::endl;
    size_t terrain = buildTerrain(octree);
    std::cout << "  ground and water voxels: " << terrain << std::endl;
    std::cout << "Stone..." << std::endl;
    buildOutcrop(octree);
    buildQuartzCluster(octree);
    buildObsidian(octree);
    std::cout << "Plants..." << std::endl;
    buildBroadleaf(octree);
    buildConifer(octree);
    buildBushes(octree);
    scatterBushes(octree);
    scatterTrees(octree);
    buildGrassAndFlowers(octree);
    buildLilyPads(octree);
    std::cout << "Campfire..." << std::endl;
    buildCampfire(octree);
    buildLogAndMushrooms(octree);
}
