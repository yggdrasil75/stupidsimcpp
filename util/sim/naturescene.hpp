// naturescene.hpp - the outdoor world of naturetestv2, shared with naturewalk
//
//   - terrain        a kilometre of rolling hills in 0.1 m voxels (the renderer's LOD handles
//                    distance); the meadow in the middle with grass, a dirt path, gravel, sand,
//                    wet sand and mud
//   - water          a pond (Sellmeier water, blue-green absorption) over a sand and mud bed,
//                    with lily pads floating on it; a stream that runs down into it from the
//                    north-east and out of it to the south-east, a path along its north bank
//   - stone          a dirt mound with a cave that opens toward the campfire: quartz crystals (dispersive), a gold vein
//                    and a glassy obsidian boulder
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
#include "../util/bonsai.hpp"

using Vec3 = Eigen::Vector3f;
using Octree = Grid::Octree<int>;
using Grid::VoxelMat;
using Grid::ColorRole;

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
    constexpr int OID_BONSAI   = 24;
    constexpr int OID_BONSAI_ROCK = 29;
    constexpr int OID_DROP     = 30;   // falling water drops: OID_DROP + n

    constexpr int SKY_SUN  = 1;
    constexpr int SKY_MOON = 2;
}

namespace site {
    const Vec3 pond(5.0f, -4.0f, 0.0f);
    constexpr float pondRadius = 8.0f;
    const Vec3 mound(-5.7f, 8.7f, 0.0f);
    constexpr float moundRadius = 7.5f;
    constexpr float moundHeight = 5.4f;
    const Vec3 broadleaf(-6.0f, -14.0f, 0.0f);
    const Vec3 conifer(-12.0f, -4.0f, 0.0f);
    const Vec3 campfire(4.5f, 11.0f, 0.0f);
    const Vec3 obsidian(-9.0f, -1.5f, 0.0f);
    const Vec3 gravelBed(10.5f, 5.0f, 0.0f);
    const Vec3 bonsai(-6.0f, -5.5f, 0.0f);
}

static thread_local std::mt19937 rng(20261208);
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
    static VoxelMat plant(const Vec3& albedo, float rough, float translucency, float sheen) {
        VoxelMat m = make(albedo, rough);
        m.translucency = translucency;
        m.sheen = sheen;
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
    std::vector<std::pair<uint16_t, uint16_t>> segments;

    size_t cellAt(float x, float y) const {
        const int i = std::clamp(int((x + cfg::worldHalf) / CELL), 0, n - 1);
        const int j = std::clamp(int((y + cfg::worldHalf) / CELL), 0, n - 1);
        return size_t(i) * n + j;
    }

    ///@brief Grid of exact distances from the cell centres to the polyline through pts
    void build(const std::vector<Eigen::Vector2f>& pts) {
        n = int(std::ceil(2.0f * cfg::worldHalf / CELL));
        dist.assign(size_t(n) * n, 1e9f);
        segments.resize(dist.size());
        #pragma omp parallel for schedule(dynamic, 8)
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) {
                const Eigen::Vector2f q(-cfg::worldHalf + (i + 0.5f) * CELL, -cfg::worldHalf + (j + 0.5f) * CELL);
                std::vector<float> to(pts.size() - 1);
                for (size_t k = 0; k < to.size(); ++k) {
                    const Eigen::Vector2f a = pts[k], d = pts[k + 1] - a;
                    const float len2 = d.squaredNorm();
                    const float t = len2 > 0.0f ? std::clamp((q - a).dot(d) / len2, 0.0f, 1.0f) : 0.0f;
                    to[k] = (q - (a + d * t)).norm();
                }
                const size_t cell = size_t(i) * n + j;
                dist[cell] = *std::min_element(to.begin(), to.end());
                const float reach = dist[cell] + CELL * 1.5f;
                size_t first = 0, last = to.size() - 1;
                while (to[first] > reach) ++first;
                while (to[last] > reach) --last;
                segments[cell] = {uint16_t(first), uint16_t(last)};
            }
    }

    ///@brief A distance from (x, y) to the polyline that is never more than the true one
    float lowerBound(float x, float y) const {
        return dist[cellAt(x, y)] - CELL * 0.7072f;
    }
};

static DistanceGrid buildStreamGrid(const std::vector<StreamPoint>& s) {
    std::vector<Eigen::Vector2f> points;
    for (const StreamPoint& p : s) points.push_back(p.p);
    DistanceGrid grid;
    grid.build(points);
    return grid;
}

///@brief The coarse distance grid of a stream (built on first use)
static const DistanceGrid& streamGrid(const std::vector<StreamPoint>& s) {
    static const DistanceGrid inlet = buildStreamGrid(inletStream()), outlet = buildStreamGrid(outletStream());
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
    const DistanceGrid& grid = streamGrid(s);
    const float bound = grid.lowerBound(x, y);
    if (bound > 45.0f) {
        dist = bound;
        return;
    }
    const std::pair<uint16_t, uint16_t> near = grid.segments[grid.cellAt(x, y)];
    for (size_t i = near.first; i <= near.second; ++i) {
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
    const std::pair<uint16_t, uint16_t> near = grid.segments[grid.cellAt(x, y)];
    for (size_t i = near.first; i <= near.second; ++i) {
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

///@brief A point relative to the mound: x along the way from its middle to the campfire, y across it
static Eigen::Vector2f moundLocal(float x, float y) {
    const Eigen::Vector2f out = (site::campfire - site::mound).head<2>().normalized();
    const Eigen::Vector2f d = Eigen::Vector2f(x, y) - site::mound.head<2>();
    return Eigen::Vector2f(d.dot(out), out.x() * d.y() - out.y() * d.x());
}

///@brief Headroom of the mound's cave above its floor: a chamber and the passage from it to the campfire's side
static float caveHeight(float x, float y) {
    const Eigen::Vector2f p = moundLocal(x, y);
    if (std::abs(p.x()) > site::moundRadius + 1.0f || std::abs(p.y()) > 4.0f) return 0.0f;
    const float rough = 0.88f + 0.24f * noise.normalizedNoise(Vec3(x * 0.9f, y * 0.9f, 21.0f));
    const float across = p.y() / (1.9f * rough);
    const float room = 1.0f - std::pow((p.x() + 0.4f) / 3.5f, 2.0f) - std::pow(p.y() / 3.1f, 2.0f);
    const float passage = p.x() > 0.0f ? 1.0f - std::pow(across, 4.0f) : 0.0f;
    const float headroom = rough * std::max(3.0f * std::pow(std::max(room, 0.0f), 0.45f), 2.8f * std::sqrt(std::max(passage, 0.0f)));
    return headroom > 0.8f ? headroom : 0.0f;
}

///@brief How far the dirt mound raises the ground at (x, y); nothing where the way into its cave is open to the sky
static float moundRise(float x, float y) {
    const float r2 = (Eigen::Vector2f(x, y) - site::mound.head<2>()).squaredNorm() / (site::moundRadius * site::moundRadius);
    if (r2 >= 1.0f) return 0.0f;
    const float lumps = noise.normalizedNoise(Vec3(x * 0.7f, y * 0.7f, 1.0f)) + 0.5f * noise.normalizedNoise(Vec3(x * 1.9f, y * 1.9f, 5.0f));
    const float rise = site::moundHeight * std::pow(1.0f - r2, 1.4f) * (0.8f + 0.25f * lumps);
    const float cave = caveHeight(x, y);
    return cave > 0.0f && cave + 0.35f >= rise ? 0.0f : rise;
}

///@brief Unsnapped ground height at (x, y), z-up: a rolling meadow with a bowl carved for the pond,
///       hills that grow away from the middle, and the streams' valleys and channels
static float groundUnderMound(float x, float y) {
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

static float rawGroundHeight(float x, float y) { return groundUnderMound(x, y) + moundRise(x, y); }

///@brief Centre of the top ground voxel at (x, y). Heights sit on the same 0.1 lattice as the
///       water, so the pond's surface is flush with its banks instead of standing a step above them
static float groundHeight(float x, float y) {
    return std::round(rawGroundHeight(x, y) / cfg::step) * cfg::step;
}

///@brief Height of the ground's top face at (x, y): where things standing on it start
static float groundSurface(float x, float y) {
    return groundHeight(x, y) + 0.5f * cfg::step;
}

///@brief Distance from (x, y) to the dirt path, a curve from the south edge to the campfire; points far from it get a lower bound
static float pathDistance(float x, float y) {
    static const Eigen::AlignedBox2f around(Eigen::Vector2f(-1.0f, -17.0f), Eigen::Vector2f(4.0f, 6.0f));
    const float bound = around.exteriorDistance(Eigen::Vector2f(x, y));
    if (bound > 8.0f) return bound;
    float best = 1e9f;
    for (int i = 0; i <= 40; ++i) {
        float t = i / 40.0f;
        Eigen::Vector2f p(-1.0f + 4.5f * t + 2.0f * std::sin(t * 3.0f), -17.0f + 23.0f * t);
        best = std::min(best, (Eigen::Vector2f(x, y) - p).norm());
    }
    return best;
}

///@brief The same random number, 0 to 1, for the same place
static float placeChance(const Vec3& p, uint32_t salt = 0u) {
    const Eigen::Vector3i c = (p * 1000.0f).array().round().matrix().cast<int>();
    uint32_t h = salt ^ uint32_t(c.x()) * 0x8da6b343u ^ uint32_t(c.y()) * 0xd8163841u ^ uint32_t(c.z()) * 0xcb1ab31fu;
    h = (h ^ (h >> 15)) * 0x2c1b3c6du;
    h = (h ^ (h >> 12)) * 0x297a2d39u;
    return float((h ^ (h >> 15)) >> 8) / 16777216.0f;
}

///@brief Leaves a voxel to be colored by its group, or in a few places gives it a color between two for the others to take
///@param share How many get a color of their own
static void scatterColor(VoxelMat& m, const Vec3& a, const Vec3& b, const Vec3& at, float share, int group = 0) {
    constexpr float SHADES = 8.0f;
    m.group = uint8_t(group);
    m.role = placeChance(at) < share ? ColorRole::SPREADS : ColorRole::BLENDED;
    m.albedo = 0.5f * (a + b);
    if (m.role == ColorRole::SPREADS) m.albedo = a + (b - a) * (std::floor(placeChance(at, 7u) * SHADES) / (SHADES - 1.0f));
}

///@brief A kind of ground, its color wandering between two
struct GroundKind {
    int oid;
    Vec3 color, second;
    float patch;
    float rough;
    float sheen = 0.0f;

    VoxelMat material(float x, float y) const {
        VoxelMat m = mat::make(color, rough);
        scatterColor(m, color, second, Vec3(x, y, 0.0f), cfg::step * cfg::step / (patch * patch));
        m.sheen = sheen;
        return m;
    }
};

///@property Color group of what lies under the meadow; everything else on the ground is in group 0
constexpr uint8_t GROUP_SUBSOIL = 1;

namespace ground {
    const GroundKind meadow{cfg::OID_SOIL, Vec3(0.17f, 0.29f, 0.08f), Vec3(0.42f, 0.47f, 0.17f), 1.2f, 0.9f};
    const GroundKind dirt{cfg::OID_PATH, Vec3(0.48f, 0.36f, 0.24f), Vec3(0.31f, 0.22f, 0.14f), 0.8f, 0.95f};
    const GroundKind earth{cfg::OID_PATH, Vec3(0.54f, 0.42f, 0.29f), Vec3(0.36f, 0.27f, 0.18f), 0.8f, 0.97f};
    const GroundKind sand{cfg::OID_SAND, Vec3(0.82f, 0.74f, 0.56f), Vec3(0.68f, 0.59f, 0.42f), 1.0f, 0.92f};
    const GroundKind wetSand{cfg::OID_SAND, Vec3(0.51f, 0.45f, 0.33f), Vec3(0.41f, 0.35f, 0.25f), 0.8f, 0.45f};
    const GroundKind mud{cfg::OID_MUD, Vec3(0.23f, 0.18f, 0.12f), Vec3(0.15f, 0.12f, 0.08f), 0.8f, 0.6f};
    const GroundKind gravel{cfg::OID_GRAVEL, Vec3(0.60f, 0.58f, 0.55f), Vec3(0.34f, 0.33f, 0.31f), 0.8f, 0.75f};
    const GroundKind pebbles{cfg::OID_SAND, Vec3(0.47f, 0.40f, 0.29f), Vec3(0.40f, 0.39f, 0.37f), 0.8f, 0.55f};
    const GroundKind moss{cfg::OID_MOSS, Vec3(0.10f, 0.23f, 0.06f), Vec3(0.21f, 0.36f, 0.10f), 0.8f, 0.98f, 0.3f};
}

///@brief How far the edge between two kinds of ground wanders from its line at (x, y)
static float raggedEdge(float x, float y) {
    return 0.9f * (noise.normalizedNoise(Vec3(x * 2.1f, y * 2.1f, 21.0f)) - 0.5f) + 0.5f * (placeChance(Vec3(x, y, 0.0f), 3u) - 0.5f);
}

///@brief Surface material of the ground column at (x, y) with height h
static VoxelMat groundMaterial(float x, float y, float h, int& oid) {
    const float t = noise.normalizedNoise(Vec3(x * 1.3f, y * 1.3f, 3.0f));
    const float pondD = (Eigen::Vector2f(x, y) - site::pond.head<2>()).norm();
    const float gravelD = (Eigen::Vector2f(x, y) - site::gravelBed.head<2>()).norm();
    const bool inPond = pondD < site::pondRadius * 1.3f;
    if (inPond && h < cfg::waterLevel - 0.35f) {
        oid = cfg::OID_MUD;
        return ground::mud.material(x, y);
    }
    if (inPond && h < cfg::waterLevel + 0.5f * cfg::step) {
        oid = cfg::OID_SAND;
        return ground::wetSand.material(x, y);
    }
    const Eigen::Vector2f m = moundLocal(x, y);
    const float rise = moundRise(x, y);
    std::array<std::pair<float, const GroundKind*>, 8> kinds = {{
        {site::pondRadius * 1.25f - pondD, &ground::sand},
        {2.2f + 0.6f * t - gravelD, &ground::gravel},
        {1.0f + 0.4f * t - streamEdgeDistance(x, y), &ground::pebbles},
        {0.7f + 0.2f * t - std::min(pathDistance(x, y), streamPathDistance(x, y)), &ground::dirt},
        {1.9f + 0.4f * t - (Eigen::Vector2f(x, y) - site::campfire.head<2>()).norm(), &ground::dirt},
        {rise > 0.0f ? -1.0f : std::min(1.8f + 0.4f * t - std::abs(m.y()), std::min(m.x(), 9.5f - m.x())), &ground::dirt},
    }};
    size_t count = 6;
    if (rise > 0.0f) {
        const float e = cfg::step;
        const float slope = std::hypot(moundRise(x + e, y) - moundRise(x - e, y), moundRise(x, y + e) - moundRise(x, y - e)) / (2.0f * e);
        kinds[count++] = {4.0f * (noise.normalizedNoise(Vec3(x * 0.6f, y * 0.6f, 11.0f)) - 0.6f), &ground::moss};
        kinds[count++] = {slope - (0.75f + 0.3f * t), &ground::dirt};
    }
    size_t best = 0;
    for (size_t i = 0; i < count && kinds[best].first <= 0.0f; ++i)
        if (kinds[i].first > kinds[best].first) best = i;
    const GroundKind& kind = kinds[best].first + raggedEdge(x, y) > 0.0f ? *kinds[best].second : ground::meadow;
    oid = kind.oid;
    return kind.material(x, y);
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
    VoxelMat below = mat::make(Vec3(0.30f, 0.21f, 0.13f), 0.97f);
    below.group = GROUP_SUBSOIL;
    const VoxelMat water = mat::water();
    constexpr int ROWS = 128, PART = 8;
    size_t count = 0;
    for (int first = 0; first <= n; first += ROWS) {
        const int last = std::min(first + ROWS, n + 1);
        std::vector<Grid::VoxelBatch> batches((last - first + PART - 1) / PART);
        #pragma omp parallel for schedule(dynamic, 1)
        for (size_t part = 0; part < batches.size(); ++part)
            for (int i = first + int(part) * PART; i < std::min(first + int(part + 1) * PART, last); ++i)
                for (int j = 0; j <= n; ++j) {
                    const float x = -half + i * s, y = -half + j * s;
                    if ((Eigen::Vector2f(x, y) - site::mound.head<2>()).norm() < site::moundRadius) continue;
                    const size_t c = size_t(i + 1) * w + (j + 1);
                    const float h = heights[c];
                    int oid = 0;
                    const VoxelMat top = groundMaterial(x, y, h, oid);
                    const float lowest = std::min(std::min(heights[c - w], heights[c + w]), std::min(heights[c - 1], heights[c + 1]));
                    const int layers = std::max(2, int(std::round((h - lowest) / s)) + 1);
                    for (int layer = 0; layer < layers; ++layer)
                        batches[part].addVoxel(Vec3(x, y, h - layer * s), layer <= 3 ? oid : cfg::OID_SOIL, s, layer <= 3 ? top : below);
                    float level = -1e9f;
                    const bool inPond = (Eigen::Vector2f(x, y) - site::pond.head<2>()).norm() < site::pondRadius * 1.3f;
                    if (inPond) level = cfg::waterLevel;
                    float bed, surface, valley, valleyHeight;
                    if (streamAt(x, y, bed, surface, valley, valleyHeight)) level = std::max(level, surface);
                    if (level <= -1e8f || h >= level - 0.5f * s) continue;
                    const float waterTop = std::round(level / s) * s;
                    const int depth = std::max(1, int(std::round((waterTop - h) / s)));
                    for (int k = 0; k < depth; ++k) batches[part].addVoxel(Vec3(x, y, waterTop - k * s), cfg::OID_WATER, s, water);
                }
        count += octree.addVoxels(batches);
    }
    return count;
}

///@brief The mound and the cave in it, only the voxels within two of open air
static void buildMound(Octree& octree) {
    const float s = cfg::step;
    const int half = int(site::moundRadius / s) + 3, w = 2 * half + 1;
    const Eigen::Vector2f corner = ((site::mound.head<2>() / s).array().round() - float(half)) * s;
    struct Column { int floor, roof, top; };
    std::vector<Column> columns(size_t(w) * w);
    for (int i = 0; i < w; ++i)
        for (int j = 0; j < w; ++j) {
            const float x = corner.x() + i * s, y = corner.y() + j * s, floor = groundUnderMound(x, y), rise = moundRise(x, y);
            Column& c = columns[size_t(i) * w + j];
            c.floor = int(std::round(floor / s));
            c.top = int(std::round((floor + rise) / s));
            c.roof = rise > 0.0f ? c.floor + int(std::round(caveHeight(x, y) / s)) : c.floor;
        }
    const int steps[6][3] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
    for (int i = 2; i < w - 2; ++i)
        for (int j = 2; j < w - 2; ++j) {
            const float x = corner.x() + i * s, y = corner.y() + j * s;
            if ((Eigen::Vector2f(x, y) - site::mound.head<2>()).norm() >= site::moundRadius) continue;
            const Column& c = columns[size_t(i) * w + j];
            const Eigen::Vector2f p = moundLocal(x, y);
            int outsideOid = 0;
            const VoxelMat outside = groundMaterial(x, y, c.top * s, outsideOid);
            const float veinHeight = 1.2f + 0.3f * std::sin(p.x() * 2.2f);
            for (int k = c.floor - 3; k <= c.top; ++k) {
                if (k > c.floor && k <= c.roof) continue;
                bool shows = k == c.floor;
                for (int d = 0; d < 12 && !shows; ++d) {
                    const int far = 1 + d / 6, *to = steps[d % 6];
                    const Column& n = columns[size_t(i + far * to[0]) * w + j + far * to[1]];
                    const int nk = k + far * to[2];
                    shows = nk > n.top || (nk > n.floor && nk <= n.roof);
                }
                if (!shows) continue;
                const Vec3 at(x, y, k * s);
                const bool vein = k > c.floor && p.y() < -0.8f && p.x() > 1.0f && p.x() < 4.6f && std::abs((k - c.floor) * s - veinHeight) < 0.13f;
                if (k > c.top - 2) octree.addVoxel(at, outsideOid, s, outside);
                else if (vein) octree.addVoxel(at, cfg::OID_GOLD, s, mat::make(Vec3(1.0f, 0.77f, 0.33f), 0.5f, 1.0f));
                else octree.addVoxel(at, cfg::OID_PATH, s, (k > c.floor ? ground::earth : ground::dirt).material(x + 0.37f * k * s, y));
            }
        }
}

///@brief A point in or before the cave
///@param along From the middle of the mound toward the campfire
static Vec3 caveSpot(float along, float across, float height) {
    const Eigen::Vector2f out = (site::campfire - site::mound).head<2>().normalized();
    const Eigen::Vector2f p = site::mound.head<2>() + out * along + Eigen::Vector2f(-out.y(), out.x()) * across;
    return Vec3(p.x(), p.y(), std::round(groundUnderMound(p.x(), p.y()) / cfg::step) * cfg::step + 0.5f * cfg::step + height);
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

///@brief Where the quartz cluster grows: the foot of the wall just inside the cave
static Vec3 quartzAnchor() { return caveSpot(3.4f, 1.8f, 0.2f); }

static void buildQuartzCluster(Octree& octree) {
    const Vec3 anchor = quartzAnchor();
    const Vec3 along = (caveSpot(1.0f, 0.0f, 0.0f) - caveSpot(0.0f, 0.0f, 0.0f)).cwiseProduct(Vec3(1.0f, 1.0f, 0.0f)).normalized();
    const Vec3 inward(along.y(), -along.x(), 0.0f);
    for (int i = 0; i < 9; ++i) {
        const float spread = (i - 4) / 4.0f;
        const Vec3 axis = along * (spread * 0.6f + frand(-0.15f, 0.15f)) + inward * frand(0.4f, 0.8f) + Vec3::UnitZ() * frand(0.4f, 0.9f);
        quartzPrism(octree, anchor + along * (spread * 0.8f) + Vec3(0.0f, 0.0f, frand(-0.1f, 0.1f)),
                    axis, frand(0.12f, 0.2f), frand(0.5f, 0.9f), i != 2 && i != 6);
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


static VoxelMat leafMat(const Vec3& albedo) {
    return mat::plant(albedo, 0.85f, 0.8f, 0.15f);
}

static void leafCluster(Grid::VoxelBatch& batch, const Vec3& center, float radius, float s = cfg::leafStep, int oid = cfg::OID_LEAF) {
    // one of four shades per cluster, not a colour per leaf
    const Vec3 a(0.13f, 0.40f, 0.08f), b(0.33f, 0.58f, 0.12f);
    const VoxelMat leaf = leafMat(a + (b - a) * (float(int(frand(0.0f, 4.0f))) / 3.0f));
    int n = int(radius * radius * radius * 4.19f * 0.2f / (s * s * s));
    for (int i = 0; i < n; ++i) {
        Vec3 d(frand(-1, 1), frand(-1, 1), frand(-1, 1));
        if (d.squaredNorm() > 1.0f) continue;
        batch.addVoxel(center + d.cwiseProduct(Vec3(radius, radius, radius * 0.8f)), oid, s,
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

///@property How much of the bark has a color of its own, and the color group of the conifers'
constexpr float BARK_SHARE = 0.004f;
constexpr int GROUP_CONIFER = 1;

static void branch(Grid::VoxelBatch& batch, const Vec3& base, Vec3 dir, float length, float radius, int depth,
                   const TreeStyle& st = FINE_TREE) {
    dir.normalize();
    const float s = st.barkStep;
    Vec3 up = std::abs(dir.z()) < 0.9f ? Vec3(0, 0, 1) : Vec3(1, 0, 0);
    Vec3 t1 = dir.cross(up).normalized(), t2 = dir.cross(t1).normalized();
    VoxelMat bark = mat::make(Vec3(0.20f, 0.13f, 0.08f), 0.94f);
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
                scatterColor(bark, Vec3(0.20f, 0.13f, 0.08f), Vec3(0.40f, 0.30f, 0.19f), p, BARK_SHARE);
                batch.addVoxel(p, st.barkOid, s, bark);
            }
    }
    if (depth >= 4 || radius < 0.05f) { leafCluster(batch, tip + dir * 0.25f, frand(0.6f, 0.95f), st.leafStep, st.leafOid); return; }
    if (depth >= 2 && frand(0, 1) < 0.4f) leafCluster(batch, tip, frand(0.45f, 0.7f), st.leafStep, st.leafOid);
    int children = 2 + int(rng() % 2);
    for (int i = 0; i < children; ++i) {
        Vec3 lateral = (t1 * frand(-1, 1) + t2 * frand(-1, 1)).normalized();
        Vec3 childDir = (dir + lateral * frand(0.35f, 0.75f) + Vec3(0, 0, 0.25f)).normalized();
        branch(batch, tip, childDir, length * frand(0.6f, 0.75f), radius * frand(0.55f, 0.7f), depth + 1, st);
    }
}

///@brief A broadleaf tree standing at (x, y)
///@param size Scale of trunk and crown (1: the original tree)
static void broadleafAt(Grid::VoxelBatch& batch, float x, float y, float size, const TreeStyle& st) {
    Vec3 base(x, y, groundHeight(x, y) - 0.3f);
    branch(batch, base, Vec3(frand(-0.08f, 0.08f), frand(-0.08f, 0.08f), 1.0f), 3.6f * size, 0.42f * size, 0, st);
}

static void buildBroadleaf(Octree& octree) {
    std::vector<Grid::VoxelBatch> tree(1);
    broadleafAt(tree[0], site::broadleaf.x(), site::broadleaf.y(), 1.0f, FINE_TREE);
    octree.addVoxels(tree);
}

///@brief A conifer standing at (x, y): a trunk that narrows to its tip, rings of drooping branches, needles along their twigs
///@param size Scale of its height and branches (1: 7.5 m tall)
static void coniferAt(Grid::VoxelBatch& batch, float x, float y, float size, const TreeStyle& st) {
    const float s = st.barkStep, ls = st.leafStep;
    const Vec3 base(x, y, groundHeight(x, y) - 0.2f);
    const float height = 7.5f * size, trunkR = 0.2f * size;
    VoxelMat bark = mat::make(Vec3(0.24f, 0.15f, 0.10f), 0.94f);
    VoxelMat needles = mat::plant(Vec3(0.07f, 0.20f, 0.09f), 0.85f, 0.4f, 0.1f);
    for (float z = 0.0f; z <= height; z += s) {
        const float r = std::max(trunkR * (1.0f - z / height), 0.6f * s), hollow = std::max(0.0f, r - 2.0f * s);
        for (float a = -r; a <= r; a += s)
            for (float b = -r; b <= r; b += s)
                if (a * a + b * b <= r * r && a * a + b * b >= hollow * hollow) {
                    const Vec3 p = base + Vec3(a, b, z);
                    scatterColor(bark, Vec3(0.24f, 0.15f, 0.10f), Vec3(0.38f, 0.26f, 0.18f), p, BARK_SHARE, GROUP_CONIFER);
                    batch.addVoxel(p, st.barkOid, s, bark);
                }
    }
    const float lowest = 1.1f * size;
    float turn = frand(0.0f, 6.2832f);
    for (float z = lowest; z < height - 0.15f * size; z += (0.42f - 0.2f * z / height) * size) {
        const float up = (z - lowest) / (height - lowest), reach = (2.1f * (1.0f - up) + 0.15f) * size;
        const int count = up < 0.7f ? 7 : 5;
        turn += 0.7f;
        for (int b = 0; b < count; ++b) {
            const float angle = turn + 6.2832f * b / count + frand(-0.2f, 0.2f), length = reach * frand(0.85f, 1.1f);
            const Vec3 out(std::cos(angle), std::sin(angle), 0.0f), side(-out.y(), out.x(), 0.0f);
            const float start = trunkR * (1.0f - z / height) - s, thick = std::max(s, 0.035f * size * (1.0f - up));
            const float droop = 0.4f * (1.0f - up) - 0.25f * up + frand(-0.08f, 0.08f), from = z + frand(-0.14f, 0.14f) * size;
            for (float d = start; d < length; d += s) {
                const float f = d / length, r = thick * (1.0f - 0.8f * f);
                const Vec3 at = base + out * d + Vec3(0.0f, 0.0f, from - droop * d + 0.12f * d * f);
                for (float i = -r; i <= r; i += s)
                    for (float j = -r; j <= r; j += s) {
                        const Vec3 p = at + side * i + Vec3(0.0f, 0.0f, j);
                        scatterColor(bark, Vec3(0.24f, 0.15f, 0.10f), Vec3(0.38f, 0.26f, 0.18f), p, BARK_SHARE, GROUP_CONIFER);
                        batch.addVoxel(p, st.barkOid, s, bark);
                    }
            }
            for (float d = std::max(0.25f * length, trunkR + ls); d <= length + ls; d += 1.6f * ls) {
                const float f = d / length, twig = (0.10f + 0.36f * (1.0f - f)) * std::min(1.0f, reach);
                const Vec3 at = base + out * d + Vec3(0.0f, 0.0f, from - droop * d + 0.12f * d * f);
                for (int hand = -1; hand <= 1; hand += 2)
                    for (float e = 1.2f * ls; e <= twig + ls; e += ls) {
                        const Vec3 p = at + (side * float(hand) + out * 0.6f).normalized() * e + Vec3(0.0f, 0.0f, frand(-0.6f, 0.4f) * ls - 0.35f * e);
                        scatterColor(needles, Vec3(0.07f, 0.20f, 0.09f), Vec3(0.12f, 0.29f, 0.12f), p, 0.03f);
                        batch.addVoxel(p, st.needleOid, ls, needles);
                    }
            }
        }
    }
    for (float z = height - 0.2f * size; z <= height + ls; z += ls) batch.addVoxel(base + Vec3(0.0f, 0.0f, z), st.needleOid, ls, needles);
}

static void buildConifer(Octree& octree) {
    std::vector<Grid::VoxelBatch> tree(1);
    coniferAt(tree[0], site::conifer.x(), site::conifer.y(), 1.0f, FINE_TREE);
    octree.addVoxels(tree);
}

///@brief Whether a plant of the given reach can stand at (x, y): clear of the pond, the streams,
///       the paths, the mound, the campfire and the world's edge
static bool clearForPlant(float x, float y, float reach) {
    if (std::abs(x) > cfg::groundHalf - 10.0f || std::abs(y) > cfg::groundHalf - 10.0f) return false;
    const Eigen::Vector2f q(x, y);
    if ((q - site::pond.head<2>()).norm() < site::pondRadius * 1.45f + reach) return false;
    if ((q - site::mound.head<2>()).norm() < site::moundRadius + 1.0f + reach) return false;
    if ((q - site::campfire.head<2>()).norm() < 5.0f + reach) return false;
    if ((q - site::obsidian.head<2>()).norm() < 2.0f + reach) return false;
    if ((q - site::bonsai.head<2>()).norm() < 1.5f + reach) return false;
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
    struct Tree {
        float x, y, size;
        bool broadleaf;
        uint32_t seed;
    };
    constexpr size_t ROUND = 64;
    std::vector<Tree> trees;
    for (int i = 0; i < 900 && trees.size() < 420; ++i) {
        const float x = frand(-cfg::groundHalf, cfg::groundHalf), y = frand(-cfg::groundHalf, cfg::groundHalf);
        if (std::sqrt(x * x + y * y) < 14.0f) continue;
        const float size = frand(0.8f, 1.35f);
        if (!clearForPlant(x, y, 2.5f * size)) continue;
        const bool broadleaf = frand(0.0f, 1.0f) < 0.45f;
        trees.push_back({x, y, size, broadleaf, uint32_t(rng())});
    }
    const std::mt19937 before = rng;
    for (size_t first = 0; first < trees.size(); first += ROUND) {
        std::vector<Grid::VoxelBatch> batches(std::min(ROUND, trees.size() - first));
        #pragma omp parallel for schedule(dynamic, 1)
        for (size_t i = 0; i < batches.size(); ++i) {
            const Tree& tree = trees[first + i];
            rng.seed(tree.seed);
            if (tree.broadleaf) broadleafAt(batches[i], tree.x, tree.y, tree.size, FINE_TREE);
            else coniferAt(batches[i], tree.x, tree.y, tree.size, FINE_TREE);
        }
        octree.addVoxels(batches);
    }
    rng = before;
    std::cout << "  trees: " << trees.size() << std::endl;
}

///@brief A berry bush: a leaf cluster with berries on its surface
static void bushAt(Grid::VoxelBatch& batch, const Vec3& c) {
    const float s = cfg::fineStep;
    leafCluster(batch, c, frand(0.45f, 0.65f));
    for (int b = 0; b < 40; ++b) {
        Vec3 d = Vec3(frand(-1, 1), frand(-1, 1), frand(-0.3f, 1)).normalized();
        batch.addVoxel(c + d * 0.5f, cfg::OID_BERRY, s, mat::plant(Vec3(0.62f, 0.04f, 0.08f), 0.15f, 0.2f, 0.0f));
    }
}

///@brief Bushes scattered around the meadow and along the streams' banks near the middle
static void scatterBushes(Octree& octree) {
    std::vector<Grid::VoxelBatch> bushes(1);
    int placed = 0;
    for (int i = 0; i < 400 && placed < 36; ++i) {
        const float x = frand(-110.0f, 110.0f), y = frand(-110.0f, 110.0f);
        if (std::sqrt(x * x + y * y) < 12.0f || !clearForPlant(x, y, 0.8f)) continue;
        bushAt(bushes[0], Vec3(x, y, groundHeight(x, y) + 0.35f));
        ++placed;
    }
    octree.addVoxels(bushes);
    std::cout << "  scattered bushes: " << placed << std::endl;
}

///@brief The berry bushes round the pond's west side
static void buildBushes(Octree& octree) {
    std::vector<Grid::VoxelBatch> bushes(1);
    for (int i = 0; i < 6; ++i) {
        float ang = 2.2f + i * 0.35f;
        Vec3 c = site::pond + Vec3(std::cos(ang), std::sin(ang), 0.0f) * (site::pondRadius * 1.45f);
        c.z() = groundHeight(c.x(), c.y()) + 0.35f;
        bushAt(bushes[0], c);
    }
    octree.addVoxels(bushes);
}

static void buildGrassAndFlowers(Octree& octree) {
    const float s = cfg::fineStep;
    std::vector<Grid::VoxelBatch> batch(1);
    // the meadow, as dense as the original 36 m meadow's 3000 tufts
    const float half = cfg::meadowHalf;
    const int tufts = int(3000.0f * (half * half) / (18.0f * 18.0f));
    for (int i = 0; i < tufts; ++i) {
        float x = frand(-half, half), y = frand(-half, half);
        float h = groundHeight(x, y);
        int oid = 0;
        groundMaterial(x, y, h, oid);
        if (oid != cfg::OID_SOIL) continue;   // grass only grows in the meadow
        Vec3 col = Vec3(0.24f, 0.48f, 0.12f) * (0.8f + 0.2f * float(int(frand(0.0f, 3.0f))));   // three shades per tuft
        int blades = 3 + int(rng() % 3);
        for (int b = 0; b < blades; ++b) {
            Vec3 root(x + frand(-0.06f, 0.06f), y + frand(-0.06f, 0.06f), h + (cfg::step + s) * 0.5f);
            Vec3 lean(frand(-0.15f, 0.15f), frand(-0.15f, 0.15f), 1.0f);
            float len = frand(0.12f, 0.3f);
            for (float t = 0.0f; t < len; t += s)
                batch[0].addVoxel(root + lean.normalized() * t, cfg::OID_GRASS, s, mat::plant(col, 0.85f, 0.7f, 0.15f));
        }
        if (i % 9 == 0) {   // a flower: stem plus a petal disc
            const Vec3 petals[3] = {Vec3(0.95f, 0.82f, 0.10f), Vec3(0.55f, 0.25f, 0.75f), Vec3(0.95f, 0.95f, 0.92f)};
            Vec3 petal = petals[rng() % 3];
            float stem = frand(0.25f, 0.4f);
            Vec3 top(x, y, h + stem);
            for (float t = 0.0f; t < stem; t += s)
                batch[0].addVoxel(Vec3(x, y, h + t), cfg::OID_GRASS, s, mat::make(col, 0.7f));
            for (float a = -0.06f; a <= 0.06f; a += s)
                for (float b = -0.06f; b <= 0.06f; b += s) {
                    if (a * a + b * b > 0.0036f) continue;
                    bool centre = a * a + b * b < 0.0006f;
                    batch[0].addVoxel(top + Vec3(a, b, 0.0f), cfg::OID_FLOWER, s,
                                    centre ? mat::make(Vec3(0.85f, 0.55f, 0.05f), 0.8f)
                                           : mat::plant(petal, 0.6f, 0.9f, 0.2f));
                }
        }
    }
    octree.addVoxels(batch);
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
                                mat::plant(Vec3(0.16f, 0.42f, 0.12f), 0.3f, 0.5f, 0.05f));
            }
    }
}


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
                for (float z = -r * 0.6f; z <= r * 1.4f; z += s) {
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
             Vec3(1.0f, frand(0.48f, 0.64f), frand(0.14f, 0.24f)), frand(14.0f, 24.0f));
    for (int i = 0; i < 90; ++i) {
        float h = frand(0.0f, 1.0f);                   // 0 at the logs, 1 at the tip
        float r = 0.28f * (1.0f - h) * std::sqrt(frand(0.0f, 1.0f));
        float a = frand(0.0f, 6.2832f);
        float edge = r / std::max(0.28f * (1.0f - h), 1e-3f);
        Vec3 hue(1.0f, 0.86f - 0.32f * std::max(edge, h), 0.5f - 0.34f * std::max(edge, h));
        addFireVoxel(octree, glow, c + Vec3(r * std::cos(a), r * std::sin(a), 0.22f + 0.7f * h), s, hue, frand(28.0f, 44.0f));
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
    VoxelMat bark = mat::make(Vec3(0.17f, 0.11f, 0.06f), 0.95f);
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
                    scatterColor(bark, Vec3(0.17f, 0.11f, 0.06f), Vec3(0.31f, 0.21f, 0.13f), p, BARK_SHARE);
                    octree.addVoxel(p, cfg::OID_LOG, s, bark);
                }
            }
    // mushrooms along the log
    for (int m = 0; m < 6; ++m) {
        Vec3 base = a + axis * frand(0.2f, len - 0.2f) + u * (R + 0.08f) * (m % 2 ? 1.0f : -1.0f);
        base.z() = groundHeight(base.x(), base.y()) + cfg::step * 0.5f;
        float stem = frand(0.08f, 0.16f), capR = frand(0.06f, 0.11f);
        for (float z = 0.0f; z < stem; z += s)
            octree.addVoxel(base + Vec3(0, 0, z), cfg::OID_MUSHROOM, s, mat::plant(Vec3(0.90f, 0.87f, 0.80f), 0.8f, 0.3f, 0.0f));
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

///@brief The top of the rock that the bonsai stands on
static Vec3 bonsaiSpot() {
    const float s = cfg::fineStep;
    return Vec3(site::bonsai.x(), site::bonsai.y(), std::round((groundSurface(site::bonsai.x(), site::bonsai.y()) + 0.6f) / s) * s);
}

static void buildBonsaiRock(Octree& octree) {
    const float s = cfg::fineStep;
    const Vec3 top = bonsaiSpot();
    VoxelMat rock = mat::make(Vec3(0.4f, 0.4f, 0.4f), 0.85f);
    for (int k = 1; k <= 36; ++k)
        for (int i = -26; i <= 26; ++i)
            for (int j = -20; j <= 20; ++j) {
                const Vec3 p = top + Vec3(i * s, j * s, (0.5f - k) * s);
                const float bulge = 1.0f + 0.012f * std::min(k, 14) + 0.14f * (noise.normalizedNoise(Vec3(p * 3.1f)) - 0.5f) - (k < 3 ? 0.03f * (3 - k) : 0.0f);
                if (std::pow(std::abs(i) / 20.0f, 3.0f) + std::pow(std::abs(j) / 14.5f, 3.0f) > bulge * bulge * bulge) continue;
                scatterColor(rock, Vec3(0.27f, 0.27f, 0.26f), Vec3(0.55f, 0.53f, 0.49f), p, 0.01f);
                octree.addVoxel(p, cfg::OID_BONSAI_ROCK, s, rock);
            }
}

struct LightingPass {
    std::string name;
    Vec3 sunDir;
    float sunIrradiance;
    Vec3 moonDir;
    float moonIrradiance;
    float pondMist;
    float stars;
    float exposure = 2.0f;
};

static void applyLighting(Octree& octree, const LightingPass& p, const Grid::AtmosphereSettings& air = {}) {
    // bodies first: removing a baked body restores the sky pixels it covered, which would paint
    // the previous pass's sky over the new background
    octree.removeSkyBody(cfg::SKY_SUN);
    octree.removeSkyBody(cfg::SKY_MOON);
    octree.setBackgroundColor(Vec3(0.012f, 0.016f, 0.04f));
    octree.setAtmosphere(air);
    octree.setExposure(p.exposure);
    octree.addSkyBody(cfg::SKY_SUN, p.sunDir, 1.5f * float(M_PI) / 180.0f, 255, 255, 255, 255, p.sunIrradiance);
    octree.addSkyBody(cfg::SKY_MOON, p.moonDir, 1.0f * float(M_PI) / 180.0f, 225, 228, 240, 105, p.moonIrradiance);
    octree.setSkyBodyFace(cfg::SKY_MOON, 0.55f);
    octree.setStars(p.stars);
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
    {"day",    Vec3(0.40f, -0.35f, 0.85f).normalized(), 4.0f, -Vec3::UnitZ(), 0.0f, 0.0f, 0.0f},
    {"sunset", Vec3(0.574f, -0.819f, 0.045f).normalized(), 4.0f, -Vec3::UnitZ(), 0.0f, 0.35f, 0.0f},
    {"night",  -Vec3::UnitZ(), 0.0f, Vec3(-0.80f, -0.40f, 0.50f).normalized(), 0.05f, 0.15f, 0.15f, 4.0f},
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
static void smoothSurfaces(Octree& octree) {
    const int ground[] = {cfg::OID_SOIL, cfg::OID_PATH, cfg::OID_SAND, cfg::OID_MUD, cfg::OID_GRAVEL, cfg::OID_MOSS};
    for (int id : ground) octree.setObjectSmoothness(id, 1.0f);
    octree.setObjectSmoothness(cfg::OID_BARK, 1.0f);
    octree.setObjectSmoothness(cfg::OID_LOG, 1.0f);
    octree.setObjectSmoothness(cfg::OID_BONSAI_ROCK, 1.0f);
}

static void varyColors(Octree& octree) {
    octree.setObjectNoise(cfg::OID_SOIL, Vec3(0.30f, 0.22f, 0.30f), 0.35f);
    octree.setObjectNoise(cfg::OID_PATH, Vec3(0.18f, 0.20f, 0.22f), 0.25f);
    octree.setObjectNoise(cfg::OID_SAND, Vec3(0.08f, 0.09f, 0.11f), 0.15f);
    octree.setObjectNoise(cfg::OID_MUD, Vec3(0.15f, 0.15f, 0.15f), 0.3f);
    octree.setObjectNoise(cfg::OID_GRAVEL, Vec3(0.35f, 0.35f, 0.35f), 0.15f);
    octree.setObjectNoise(cfg::OID_MOSS, Vec3(0.30f, 0.20f, 0.30f), 0.15f);
    octree.setObjectNoise(cfg::OID_BARK, Vec3(0.30f, 0.32f, 0.34f), 0.12f);
    octree.setObjectNoise(cfg::OID_LOG, Vec3(0.30f, 0.32f, 0.34f), 0.12f);
    octree.setObjectNoise(cfg::OID_NEEDLE, Vec3(0.20f, 0.15f, 0.20f), 0.2f);
}

static void buildWorld(Octree& octree) {
    std::cout << "Terrain and pond..." << std::endl;
    size_t terrain = buildTerrain(octree);
    std::cout << "  ground and water voxels: " << terrain << std::endl;
    std::cout << "Stone..." << std::endl;
    buildMound(octree);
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
    std::cout << "Bonsai..." << std::endl;
    buildBonsaiRock(octree);
    Bonsai(octree, bonsaiSpot(), cfg::OID_BONSAI).build();
    std::cout << "Campfire..." << std::endl;
    buildCampfire(octree);
    buildLogAndMushrooms(octree);
    smoothSurfaces(octree);
    varyColors(octree);
}
