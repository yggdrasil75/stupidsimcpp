// materialtestv3.cpp - Test Scene 3: the world the sim is meant to build
//
// materialtest is an interior box of metals and dielectrics, materialtestv2 is a walkthrough of
// themed rooms. This scene is outdoors and only uses materials a simulated world would contain,
// so it measures the renderer on the content it is actually for:
//   - terrain        meadow soil with grass, a dirt path, gravel, sand, wet sand and mud
//   - water          a pond (Sellmeier water, blue-green absorption) over a sand and mud bed,
//                    with lily pads floating on it
//   - stone          a layered outcrop with moss on top, a quartz crystal cluster (dispersive)
//                    and a gold vein, plus a glassy obsidian boulder
//   - plants         a broadleaf tree with translucent leaves, a conifer, berry bushes,
//                    grass tufts and flowers
//   - wood and fungi a fallen log with a cut face, mushrooms beside it
//   - fire           a campfire whose embers are the only light at night
//   - air            mist fog volumes over the pond
//
// Lighting passes: day, sunset, night (moon + campfire).
//
// Sections, each followed by a timing table:
//   Fast Section        fast frame of every view                                  stills/fast_*
//   Reference Section   full-resolution path trace of every view (day)            stills/reference_*
//   Superblend Section  one cold superblended frame per view (day)                stills/superblend_*
//   Day Video           4K, 60 fps, a spline through every view                   day/
//   Sunset Video        low orbit of the pond through the mist                    sunset/
//   Night Video         orbit of the campfire, lit by the fire and the moon       night/
//   Lighting Stills     every view at sunset and night, settled from a cut        stills/sunset_*, night_*
//   Rain Section        water drops falling into the pond (physics)               rain/
//
// Output: output/materialv3/

#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <random>
#include <algorithm>
#include <cstdio>

#include "../eigen/Eigen/Dense"
#include "../util/grid/camera.hpp"
#include "../util/grid/grid3eigen.hpp"
#include "../util/grid/grid3render.cpp"
#include "../util/grid/grid3physics.cpp"
#include "../util/output/frame.hpp"
#include "../util/output/bmpwriter.hpp"
#include "../util/output/framewriter.hpp"
#include "../util/noise/pnoise2.hpp"
#include "../util/timing_decorator.hpp"
#include "../util/timing_decorator.cpp"

using Vec3 = Eigen::Vector3f;
using Octree = Grid::Octree<int>;
using Grid::VoxelMat;

namespace cfg {
    // world
    constexpr float worldHalf   = 20.0f;
    constexpr float groundHalf  = 18.0f;
    constexpr float step        = 0.1f;    // terrain, water and stone
    // sizes divide 0.1 evenly: the renderer's lattice pitch is the smallest voxel, and a pitch
    // that does not divide the other sizes shifts their faces by up to a pitch
    constexpr float fineStep    = 0.025f;  // bark, flowers, crystals, mushrooms
    constexpr float leafStep    = 0.05f;   // leaves and needles
    constexpr float waterLevel  = -0.2f;    // centre of the top water layer, on the terrain lattice

    // render: stills at 1080p, videos at twice that, like materialtest
    constexpr int   width        = 1920;
    constexpr int   height       = 1080;
    constexpr int   videoScale   = 2;
    constexpr int   bounces      = 4;
    constexpr int   refSamples   = 32;
    constexpr int   superSamples = 7;
    constexpr float superScale   = 0.65f;
    constexpr int   settleFrames = 60;     // superblended frames before a sunset or night still is saved

    // videos
    constexpr float fps             = 60.0f;
    constexpr float daySegmentSec   = 10.0f;   // per view-to-view segment
    constexpr float sunsetSec       = 12.0f;   // one orbit of the pond
    constexpr float nightSec        = 15.0f;   // one orbit of the campfire
    constexpr float rainSec         = 8.0f;
    constexpr int   physicsSubsteps = 10;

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
    const Vec3 pond(5.0f, -4.0f, 0.0f);       constexpr float pondRadius = 5.5f;
    const Vec3 outcrop(-7.0f, 6.0f, 0.0f);    constexpr float outcropRadius = 3.6f;
    const Vec3 broadleaf(-3.0f, -8.5f, 0.0f);
    const Vec3 conifer(-12.0f, -4.0f, 0.0f);
    const Vec3 campfire(3.5f, 6.0f, 0.0f);
    const Vec3 obsidian(-1.5f, 1.5f, 0.0f);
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

///@brief Unsnapped ground height at (x, y), z-up: a rolling meadow with a bowl carved for the pond
static float rawGroundHeight(float x, float y) {
    // the meadow sits above the water level everywhere; only the pond bowl dips below it
    float h = 0.45f + noise.fractalNoise(Eigen::Vector2f(x * 0.06f, y * 0.06f), 4, 0.5f, 2.0f) * 0.6f;
    h += noise.fractalNoise(Eigen::Vector2f(x * 0.5f + 70.0f, y * 0.5f), 2, 0.5f, 2.0f) * 0.06f;
    float d = (Eigen::Vector2f(x, y) - site::pond.head<2>()).norm() / site::pondRadius;
    if (d < 1.4f) {
        float bowl = 1.0f - std::clamp((d - 0.15f) / 1.25f, 0.0f, 1.0f);
        h = h * (1.0f - bowl) + (-1.1f) * bowl * bowl * (3.0f - 2.0f * bowl);
    }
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
    float jitter = frand(0.93f, 1.05f);
    float pondD = (Eigen::Vector2f(x, y) - site::pond.head<2>()).norm();
    float gravelD = (Eigen::Vector2f(x, y) - site::gravelBed.head<2>()).norm();

    const bool inPond = pondD < site::pondRadius * 1.3f;
    if (inPond && h < cfg::waterLevel - 0.35f) {
        oid = cfg::OID_MUD;
        return mat::make(Vec3(0.20f, 0.16f, 0.11f) * jitter, 0.6f);
    }
    if (inPond && h < cfg::waterLevel + 0.5f * cfg::step) {   // shallow pond bed and the wet sand line
        oid = cfg::OID_SAND;
        return mat::make(Vec3(0.47f, 0.41f, 0.30f) * jitter, 0.45f);
    }
    if (pondD < site::pondRadius * 1.25f) {
        oid = cfg::OID_SAND;
        return mat::make(Vec3(0.78f, 0.70f, 0.52f) * jitter, 0.92f);
    }
    if (gravelD < 2.2f + 0.6f * t) {
        oid = cfg::OID_GRAVEL;
        float g = frand(0.35f, 0.65f);
        return mat::make(Vec3(g, g * 0.97f, g * 0.92f), 0.75f);
    }
    if (pathDistance(x, y) < 0.7f + 0.2f * t) {
        oid = cfg::OID_PATH;
        return mat::make(Vec3(0.45f, 0.34f, 0.22f) * jitter, 0.95f);
    }
    oid = cfg::OID_SOIL;   // meadow: grassy soil
    Vec3 a(0.20f, 0.32f, 0.10f), b(0.34f, 0.42f, 0.14f);
    return mat::make((a + (b - a) * t) * jitter, 0.9f);
}

static size_t buildTerrain(Octree& octree) {
    const float s = cfg::step;
    const int n = int(std::round(2.0f * cfg::groundHalf / s));
    size_t count = 0;
    for (int i = 0; i <= n; ++i)
        for (int j = 0; j <= n; ++j) {
            const float x = -cfg::groundHalf + i * s, y = -cfg::groundHalf + j * s;
            const float h = groundHeight(x, y);
            int oid = 0;
            VoxelMat top = groundMaterial(x, y, h, oid);
            VoxelMat below = mat::make(Vec3(0.30f, 0.21f, 0.13f) * frand(0.9f, 1.05f), 0.97f);   // subsoil
            // each column reaches down to its lowest neighbour, so steps never show a gap
            float lowest = std::min(std::min(groundHeight(x - s, y), groundHeight(x + s, y)),
                                    std::min(groundHeight(x, y - s), groundHeight(x, y + s)));
            const int layers = std::max(2, int(std::round((h - lowest) / s)) + 1);
            for (int layer = 0; layer < layers; ++layer) {
                octree.addVoxel(Vec3(x, y, h - layer * s), layer == 0 ? oid : cfg::OID_SOIL, s, layer == 0 ? top : below);
                ++count;
            }
            // water fills every pond cell above the ground and up to the water level
            const bool inPond = (Eigen::Vector2f(x, y) - site::pond.head<2>()).norm() < site::pondRadius * 1.3f;
            if (inPond && h < cfg::waterLevel - 0.5f * s) {
                VoxelMat w = mat::water();
                const int depth = int(std::round((cfg::waterLevel - h) / s));
                for (int k = 0; k < depth; ++k) {
                    octree.addVoxel(Vec3(x, y, cfg::waterLevel - k * s), cfg::OID_WATER, s, w);
                    ++count;
                }
            }
        }
    return count;
}

// ---------------------------------------------------------------------------
// Stone
// ---------------------------------------------------------------------------

static void buildOutcrop(Octree& octree) {
    const float s = cfg::step;
    const Vec3 c = site::outcrop;
    const float R = site::outcropRadius;
    const float topZ = 3.2f;
    // sandstone strata: colour bands by height, warped by noise
    const Vec3 bands[4] = {Vec3(0.62f, 0.50f, 0.38f), Vec3(0.72f, 0.60f, 0.45f),
                           Vec3(0.55f, 0.43f, 0.33f), Vec3(0.80f, 0.71f, 0.56f)};
    // rock surface height over the outcrop's footprint, or -inf outside it
    auto topAt = [&](float x, float y) {
        float r = std::sqrt(x * x + y * y) / R;
        if (r > 1.0f) return -1e9f;
        float wx = c.x() + x, wy = c.y() + y;
        return groundHeight(wx, wy) - 0.2f + topZ * std::pow(1.0f - r * r, 0.6f)
             * (0.8f + 0.35f * noise.normalizedNoise(Vec3(wx * 0.7f, wy * 0.7f, 1.0f)));
    };
    for (float x = -R; x <= R; x += s)
        for (float y = -R; y <= R; y += s) {
            float r = std::sqrt(x * x + y * y) / R;
            if (r > 1.0f) continue;
            float wx = c.x() + x, wy = c.y() + y;
            float base = groundHeight(wx, wy) - 0.2f;
            float top = topAt(x, y);
            float shape = top - base;
            // only the shell is visible: each column reaches down to its lowest neighbour
            float lowest = std::min(std::min(topAt(x - s, y), topAt(x + s, y)), std::min(topAt(x, y - s), topAt(x, y + s)));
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
                    octree.addVoxel(p, cfg::OID_MOSS, s, mat::make(Vec3(0.12f, 0.26f, 0.07f) * frand(0.85f, 1.1f), 0.98f));
                else if (vein)
                    octree.addVoxel(p, cfg::OID_GOLD, s, mat::make(Vec3(1.0f, 0.77f, 0.33f), 0.3f, 1.0f));
                else
                    octree.addVoxel(p, cfg::OID_ROCK, s, mat::make(bands[band] * frand(0.9f, 1.05f), 0.88f));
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
    // chlorophyll passes green: backlit leaves glow
    return mat::make(albedo, 0.55f, 0.0f, 0.35f, 1.4f, Vec3(0.9f, 0.15f, 0.85f));
}

static void leafCluster(Octree& octree, const Vec3& center, float radius) {
    const float s = cfg::leafStep;
    const Vec3 a(0.13f, 0.40f, 0.08f), b(0.33f, 0.58f, 0.12f);
    int n = int(radius * radius * radius * 4.19f * 0.2f / (s * s * s));
    for (int i = 0; i < n; ++i) {
        Vec3 d(frand(-1, 1), frand(-1, 1), frand(-1, 1));
        if (d.squaredNorm() > 1.0f) continue;
        octree.addVoxel(center + d.cwiseProduct(Vec3(radius, radius, radius * 0.8f)), cfg::OID_LEAF, s,
                        leafMat(a + (b - a) * frand(0.0f, 1.0f)));
    }
}

static void branch(Octree& octree, const Vec3& base, Vec3 dir, float length, float radius, int depth) {
    dir.normalize();
    const float s = cfg::fineStep;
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
                octree.addVoxel(p, cfg::OID_BARK, s, mat::make(barkA + (barkB - barkA) * n, 0.9f + 0.08f * n));
            }
    }
    if (depth >= 4 || radius < 0.05f) { leafCluster(octree, tip + dir * 0.25f, frand(0.6f, 0.95f)); return; }
    if (depth >= 2 && frand(0, 1) < 0.4f) leafCluster(octree, tip, frand(0.45f, 0.7f));
    int children = 2 + int(rng() % 2);
    for (int i = 0; i < children; ++i) {
        Vec3 lateral = (t1 * frand(-1, 1) + t2 * frand(-1, 1)).normalized();
        Vec3 childDir = (dir + lateral * frand(0.35f, 0.75f) + Vec3(0, 0, 0.25f)).normalized();
        branch(octree, tip, childDir, length * frand(0.6f, 0.75f), radius * frand(0.55f, 0.7f), depth + 1);
    }
}

static void buildBroadleaf(Octree& octree) {
    Vec3 base = site::broadleaf;
    base.z() = groundHeight(base.x(), base.y()) - 0.3f;
    branch(octree, base, Vec3(0.06f, 0.05f, 1.0f), 3.6f, 0.42f, 0);
}

static void buildConifer(Octree& octree) {
    const float s = cfg::fineStep;
    const float ls = cfg::leafStep;
    Vec3 base = site::conifer;
    base.z() = groundHeight(base.x(), base.y()) - 0.2f;
    const float height = 7.5f, trunkR = 0.22f;
    for (float z = 0.0f; z <= height; z += s)
        for (float a = -trunkR; a <= trunkR; a += s)
            for (float b = -trunkR; b <= trunkR; b += s) {
                float rr = a * a + b * b;
                if (rr > trunkR * trunkR || rr < (trunkR - 2.0f * s) * (trunkR - 2.0f * s)) continue;
                octree.addVoxel(base + Vec3(a, b, z), cfg::OID_BARK, s, mat::make(Vec3(0.28f, 0.18f, 0.12f) * frand(0.85f, 1.1f), 0.92f));
            }
    // needle tiers: stacked cones, sparse so light gets in
    for (int tier = 0; tier < 6; ++tier) {
        float z0 = 1.4f + tier * 1.0f, tierH = 1.6f, r0 = 2.2f * (1.0f - tier / 7.0f);
        int n = int(r0 * r0 * tierH * 1.05f * 0.25f / (ls * ls * ls) * 0.12f);
        for (int i = 0; i < n; ++i) {
            float h = frand(0.0f, tierH), r = r0 * (1.0f - h / tierH) * std::sqrt(frand(0.0f, 1.0f));
            float ang = frand(0.0f, 6.2832f);
            Vec3 p = base + Vec3(r * std::cos(ang), r * std::sin(ang), z0 + h);
            octree.addVoxel(p, cfg::OID_NEEDLE, ls,
                            mat::make(Vec3(0.07f, 0.20f, 0.09f) * frand(0.8f, 1.2f), 0.7f, 0.0f, 0.15f, 1.4f, Vec3(0.9f, 0.2f, 0.8f)));
        }
    }
}

static void buildBushes(Octree& octree) {
    const float s = cfg::fineStep;
    for (int i = 0; i < 6; ++i) {
        float ang = 2.2f + i * 0.35f;
        Vec3 c = site::pond + Vec3(std::cos(ang), std::sin(ang), 0.0f) * (site::pondRadius * 1.45f);
        c.z() = groundHeight(c.x(), c.y()) + 0.35f;
        leafCluster(octree, c, frand(0.45f, 0.65f));
        for (int b = 0; b < 40; ++b) {   // berries on the surface of the bush
            Vec3 d = Vec3(frand(-1, 1), frand(-1, 1), frand(-0.3f, 1)).normalized();
            octree.addVoxel(c + d * 0.5f, cfg::OID_BERRY, s, mat::make(Vec3(0.62f, 0.04f, 0.08f), 0.15f, 0.0f, 0.1f, 1.4f));
        }
    }
}

static void buildGrassAndFlowers(Octree& octree) {
    const float s = cfg::fineStep;
    for (int i = 0; i < 3000; ++i) {
        float x = frand(-cfg::groundHalf, cfg::groundHalf), y = frand(-cfg::groundHalf, cfg::groundHalf);
        float h = groundHeight(x, y);
        int oid = 0;
        groundMaterial(x, y, h, oid);
        if (oid != cfg::OID_SOIL) continue;   // grass only grows in the meadow
        if ((Eigen::Vector2f(x, y) - site::outcrop.head<2>()).norm() < site::outcropRadius + 0.2f) continue;
        Vec3 col = Vec3(0.24f, 0.48f, 0.12f) * frand(0.8f, 1.2f);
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
    for (int i = 0; i < 14; ++i) {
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
                                mat::make(Vec3(0.16f, 0.42f, 0.12f) * frand(0.9f, 1.1f), 0.3f, 0.0f, 0.1f, 1.4f));
            }
    }
}

// ---------------------------------------------------------------------------
// Campfire, log, mushrooms
// ---------------------------------------------------------------------------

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
    auto emit = [&](const Vec3& p, float size, const Vec3& hue, float radiance) {
        glow.albedo = hue;
        if (octree.addVoxel(p, cfg::OID_EMBER, size, glow)) octree.setEmittance(p, hue * radiance, 0.01f);
    };
    for (int i = 0; i < 70; ++i)
        emit(c + Vec3(frand(-0.32f, 0.32f), frand(-0.32f, 0.32f), frand(0.05f, 0.2f)), s,
             Vec3(1.0f, frand(0.30f, 0.50f), frand(0.04f, 0.10f)), frand(5.0f, 9.0f));
    for (int i = 0; i < 90; ++i) {
        float h = frand(0.0f, 1.0f);                   // 0 at the logs, 1 at the tip
        float r = 0.28f * (1.0f - h) * std::sqrt(frand(0.0f, 1.0f));
        float a = frand(0.0f, 6.2832f);
        float edge = r / std::max(0.28f * (1.0f - h), 1e-3f);
        Vec3 hue(1.0f, 0.85f - 0.5f * std::max(edge, h), 0.35f * (1.0f - std::max(edge, h)));
        emit(c + Vec3(r * std::cos(a), r * std::sin(a), 0.22f + 0.7f * h), s, hue, frand(10.0f, 16.0f));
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
                    octree.addVoxel(p, cfg::OID_WOOD, s, mat::make(Vec3(0.78f, 0.62f, 0.42f) * (0.85f + 0.15f * ring), 0.7f));
                } else {
                    float n = noise.normalizedNoise(Vec3(p * 8.0f));
                    octree.addVoxel(p, cfg::OID_LOG, s, mat::make(Vec3(0.25f, 0.17f, 0.10f) * (0.8f + 0.4f * n), 0.95f));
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
    Vec3 sunDir, sunColor;
    uint8_t sunEmit;
    Vec3 moonDir;
    uint8_t moonEmit;
    Vec3 sky, skylight;
    float pondMist;
};

static void applyLighting(Octree& octree, const LightingPass& p) {
    auto to255 = [](float v) { return uint8_t(std::clamp(v * 255.0f, 0.0f, 255.0f)); };
    // bodies first: removing a baked body restores the sky pixels it covered, which would paint
    // the previous pass's sky over the new background
    octree.removeSkyBody(cfg::SKY_SUN);
    octree.removeSkyBody(cfg::SKY_MOON);
    octree.setBackgroundColor(p.sky);
    octree.setSkylight(p.skylight);
    octree.addSkyBody(cfg::SKY_SUN, p.sunDir, 1.5f * float(M_PI) / 180.0f,
                      to255(p.sunColor.x()), to255(p.sunColor.y()), to255(p.sunColor.z()), p.sunEmit);
    octree.addSkyBody(cfg::SKY_MOON, p.moonDir, 1.0f * float(M_PI) / 180.0f, 200, 205, 235, p.moonEmit);
    octree.bakeSkyBody(cfg::SKY_SUN);
    octree.bakeSkyBody(cfg::SKY_MOON);
    octree.clearFogVolumes();
    if (p.pondMist > 0.0f)
        octree.addFogVolume(site::pond + Vec3(-site::pondRadius * 1.3f, -site::pondRadius * 1.3f, -0.2f),
                            site::pond + Vec3( site::pondRadius * 1.3f,  site::pondRadius * 1.3f,  0.9f),
                            p.pondMist, Vec3(0.92f, 0.92f, 0.95f));
}

// ---------------------------------------------------------------------------
// Views and camera path
// ---------------------------------------------------------------------------
struct View {
    std::string name;
    Vec3 origin, target;
    float fov;
};

static Camera cameraFor(const View& v) {
    Camera cam;
    cam.origin = v.origin;
    cam.direction = (v.target - v.origin).normalized();
    cam.up = Vec3(0, 0, 1);
    cam.fov = v.fov;
    return cam;
}

template <typename T>
static T catmullRom(const T& p0, const T& p1, const T& p2, const T& p3, float t) {
    float t2 = t * t, t3 = t2 * t;
    return 0.5f * ((2.0f * p1) + (-p0 + p2) * t + (2.0f * p0 - 5.0f * p1 + 4.0f * p2 - p3) * t2
                 + (-p0 + 3.0f * p1 - 3.0f * p2 + p3) * t3);
}

///@brief View i of the path, extrapolated past either end so the spline does not loop back
static View pathView(const std::vector<View>& views, int i) {
    if (i >= 0 && i < int(views.size())) return views[i];
    const bool before = i < 0;
    const View& a = before ? views[0] : views.back();
    const View& b = before ? views[1] : views[views.size() - 2];
    return {a.name, a.origin * 2.0f - b.origin, a.target * 2.0f - b.target, a.fov * 2.0f - b.fov};
}

static std::string frameName(const std::string& prefix, int i) {
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%05d", i);
    return prefix + buf + ".bmp";
}

///@brief Renders frames through the begin/end pair so one frame is always in flight
///@param count Number of frames
///@param camAt Camera for frame i
///@param pathAt Output file for frame i, or empty to discard it
///@param cutEvery Drop the temporal history every this many frames (a camera cut), 0 never
template <typename CamFn, typename PathFn>
static void renderSuperblended(Octree& octree, Grid::FrameWriter& writer, int count, int width, int height,
                               float scale, int samples, CamFn camAt, PathFn pathAt,
                               bool reference = false, int cutEvery = 1) {
    Grid::InFlightFrame inflight;
    std::string pending;
    bool havePending = false;
    for (int i = 0; i < count; ++i) {
        if (cutEvery > 0 && i % cutEvery == 0) octree.resetTemporalHistory();
        Grid::InFlightFrame next = octree.beginSuperBlendedRenderFrameVulkan(
            camAt(i), height, width, scale, frame::colormap::RGB, samples, cfg::bounces, true, true,
            reference ? samples : 1);
        if (havePending) {
            frame prev = octree.endSuperBlendedRenderFrameVulkan(inflight);
            if (!pending.empty()) writer.enqueue(std::move(prev), pending);
        }
        inflight = next;
        pending = pathAt(i);
        havePending = true;
    }
    if (havePending) {
        frame prev = octree.endSuperBlendedRenderFrameVulkan(inflight);
        if (!pending.empty()) writer.enqueue(std::move(prev), pending);
    }
}

///@brief A round water drop of FLUID voxels, like materialtest's drip
///@return Number of voxels placed
static size_t spawnWaterDrop(Octree& octree, const Vec3& center, float radius, int oid, float totalMass) {
    const float s = cfg::fineStep * 2.0f;
    std::vector<Vec3> cells;
    for (float x = -radius; x <= radius; x += s)
        for (float y = -radius; y <= radius; y += s)
            for (float z = -radius; z <= radius; z += s)
                if (x * x + y * y + z * z <= radius * radius) cells.push_back(Vec3(x, y, z));
    VoxelMat w = mat::water();
    w.bType = Grid::BodyType::FLUID;
    w.mass = totalMass / std::max<size_t>(1, cells.size());
    size_t placed = 0;
    for (const Vec3& c : cells) placed += octree.addVoxel(center + c, oid, s, w) ? 1 : 0;
    return placed;
}

///@brief A camera that circles target at the given radius and height, starting at angle a0
static Camera orbitCamera(const Vec3& target, float radius, float height, float a0, float t, float fov) {
    float a = a0 + t * 6.2832f;
    View v{"", target + Vec3(radius * std::cos(a), radius * std::sin(a), height), target, fov};
    return cameraFor(v);
}

int main() {
    std::cout << "Building material test v3 (outdoor world)..." << std::endl;
    Octree octree(Vec3::Constant(-cfg::worldHalf), Vec3::Constant(cfg::worldHalf), "output/materialv3scene", 32);
    octree.setphys_gravityCenter(Vec3(0.0f, 0.0f, -1000.0f));
    octree.setPhysicsSmoothingRadius(0.2f);
    octree.setPhysicsGasConstant(100.0f);
    octree.setPhysicsVelocityDamping(1.0f);
    octree.setPhysicsViscosity(15.0f);
    octree.setPhysicsAirDensity(1.225f);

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
    buildGrassAndFlowers(octree);
    buildLilyPads(octree);
    std::cout << "Campfire..." << std::endl;
    buildCampfire(octree);
    buildLogAndMushrooms(octree);

    octree.setLODMinDistance(1024);
    octree.setLODFalloff(0.01f);
    octree.setMaxDistance(4096);
    octree.printStats();

    const Vec3 down(0.0f, 0.0f, -1.0f);
    std::vector<LightingPass> passes = {
        {"day",    Vec3(0.40f, -0.35f, 0.85f).normalized(), Vec3(1.0f, 0.96f, 0.88f), 255, down, 0,
                   Vec3(0.47f, 0.71f, 0.92f), Vec3(0.20f, 0.26f, 0.34f), 0.0f},
        {"sunset", Vec3(0.85f, -0.45f, 0.14f).normalized(), Vec3(1.0f, 0.55f, 0.22f), 255, down, 0,
                   Vec3(0.72f, 0.40f, 0.24f), Vec3(0.16f, 0.10f, 0.09f), 0.06f},
        {"night",  down, Vec3(1.0f, 0.96f, 0.88f), 0, Vec3(-0.35f, 0.25f, 0.75f).normalized(), 120,
                   Vec3(0.012f, 0.016f, 0.04f), Vec3(0.008f, 0.010f, 0.02f), 0.03f},
    };

    auto groundAt = [](float x, float y, float above) { return Vec3(x, y, groundSurface(x, y) + above); };
    const Vec3 fire = groundAt(site::campfire.x(), site::campfire.y(), 0.3f);
    const Vec3 pondCentre(site::pond.x(), site::pond.y(), cfg::waterLevel);
    std::vector<View> views = {
        {"wide",     groundAt(14.0f, -15.0f, 6.0f),  Vec3(-1.0f, 1.0f, 0.5f), 55.0f},
        {"pond",     groundAt(9.5f, -9.5f, 0.6f),    pondCentre + Vec3(-1.0f, 1.0f, -0.3f), 50.0f},
        {"crystals", quartzAnchor() + Vec3(1.2f, -3.2f, 0.8f), quartzAnchor() + Vec3(0.0f, 0.0f, 0.4f), 45.0f},
        {"campfire", fire + Vec3(-3.0f, -3.6f, 1.0f), fire + Vec3(-0.6f, -0.6f, -0.1f), 50.0f},
        {"canopy",   groundAt(site::broadleaf.x() + 4.0f, site::broadleaf.y() + 3.5f, 1.0f), groundAt(site::broadleaf.x(), site::broadleaf.y(), 4.2f), 60.0f},
        {"obsidian", groundAt(site::obsidian.x() + 2.6f, site::obsidian.y() - 2.9f, 1.1f), groundAt(site::obsidian.x(), site::obsidian.y(), 0.3f), 45.0f},
    };

    Grid::FrameWriter writer(2, 8);
    const std::string out = "output/materialv3/";
    const int videoW = cfg::width * cfg::videoScale, videoH = cfg::height * cfg::videoScale;
    auto section = [&](const char* name) { std::cout << "\n" << name << "..." << std::endl; };
    auto report = [&]() { writer.drain(); FunctionTimer::printStats(FunctionTimer::Mode::ENHANCED); };

    // ---- stills: fast, reference and one cold superblended frame per view (day) ----
    applyLighting(octree, passes[0]);
    section("Fast Section");
    {
        ScopedFunctionTimer timer("Fast Section");
        Grid::InFlightFrame inflight;
        std::string pending;
        bool havePending = false;
        for (const View& v : views) {
            Grid::InFlightFrame next = octree.beginFastRenderFrameVulkan(cameraFor(v), cfg::height, cfg::width, frame::colormap::RGB);
            if (havePending) writer.enqueue(octree.endFastRenderFrameVulkan(inflight), pending);
            inflight = next;
            pending = out + "stills/fast_" + v.name + ".bmp";
            havePending = true;
        }
        if (havePending) writer.enqueue(octree.endFastRenderFrameVulkan(inflight), pending);
    }
    report();

    section("Reference Section");
    {
        ScopedFunctionTimer timer("Reference Section");
        renderSuperblended(octree, writer, int(views.size()), cfg::width, cfg::height, 1.0f, cfg::refSamples,
            [&](int i) { return cameraFor(views[i]); },
            [&](int i) { return out + "stills/reference_" + views[i].name + ".bmp"; }, true);
    }
    report();

    section("Superblend Section");
    {
        ScopedFunctionTimer timer("Superblend Section");
        renderSuperblended(octree, writer, int(views.size()), cfg::width, cfg::height, cfg::superScale, cfg::superSamples,
            [&](int i) { return cameraFor(views[i]); },
            [&](int i) { return out + "stills/superblend_" + views[i].name + ".bmp"; });
    }
    report();

    // ---- day video: a spline through every view ----
    section("Day Video");
    {
        ScopedFunctionTimer timer("Day Video");
        const int perSegment = int(cfg::fps * cfg::daySegmentSec);
        const int segments = int(views.size()) - 1;
        const int total = segments * perSegment + 1;
        std::cout << "  frames: " << total << std::endl;
        auto camAt = [&](int i) {
            int seg = std::min(i / perSegment, segments - 1);
            float t = float(i - seg * perSegment) / perSegment;
            View a = pathView(views, seg - 1), b = pathView(views, seg), c = pathView(views, seg + 1), d = pathView(views, seg + 2);
            View v{"", catmullRom(a.origin, b.origin, c.origin, d.origin, t),
                       catmullRom(a.target, b.target, c.target, d.target, t),
                       catmullRom(a.fov, b.fov, c.fov, d.fov, t)};
            return cameraFor(v);
        };
        renderSuperblended(octree, writer, total, videoW, videoH, cfg::superScale, cfg::superSamples, camAt,
            [&](int i) { return frameName(out + "day/frame_", i); }, false, total);
    }
    report();

    // ---- sunset video: low orbit of the pond through the mist ----
    applyLighting(octree, passes[1]);
    section("Sunset Video");
    {
        ScopedFunctionTimer timer("Sunset Video");
        const int total = int(cfg::fps * cfg::sunsetSec);
        renderSuperblended(octree, writer, total, videoW, videoH, cfg::superScale, cfg::superSamples,
            [&](int i) { return orbitCamera(pondCentre, site::pondRadius * 1.6f, 1.2f, -0.8f, float(i) / total, 55.0f); },
            [&](int i) { return frameName(out + "sunset/frame_", i); }, false, total);
    }
    report();

    // ---- night video: orbit of the campfire, lit only by the fire and the moon ----
    applyLighting(octree, passes[2]);
    section("Night Video");
    {
        ScopedFunctionTimer timer("Night Video");
        const int total = int(cfg::fps * cfg::nightSec);
        renderSuperblended(octree, writer, total, videoW, videoH, cfg::superScale, cfg::superSamples,
            [&](int i) { return orbitCamera(fire, 3.6f, 1.1f, -2.3f, float(i) / total, 55.0f); },
            [&](int i) { return frameName(out + "night/frame_", i); }, false, total);
    }
    report();

    // ---- sunset and night stills, each settled from a cut ----
    section("Lighting Stills");
    {
        ScopedFunctionTimer timer("Lighting Stills");
        for (size_t p = 1; p < passes.size(); ++p) {
            applyLighting(octree, passes[p]);
            for (const View& v : views)
                renderSuperblended(octree, writer, cfg::settleFrames, cfg::width, cfg::height, cfg::superScale, cfg::superSamples,
                    [&](int) { return cameraFor(v); },
                    [&](int i) { return i == cfg::settleFrames - 1 ? out + "stills/" + passes[p].name + "_" + v.name + ".bmp" : std::string(); },
                    false, cfg::settleFrames);
        }
    }
    report();

    // ---- physics: water drops falling into the pond, by day ----
    applyLighting(octree, passes[0]);
    section("Rain Section");
    {
        ScopedFunctionTimer timer("Rain Section");
        // drops appear one at a time above the pond and fall in
        const int drops = 4;
        auto releaseFrame = [](int d) { return int(cfg::fps * (0.5f + 1.2f * d)); };
        auto dropCentre = [&](int d) -> Vec3 {
            float a = 0.9f + d * 1.4f;
            return pondCentre + Vec3(std::cos(a), std::sin(a), 0.0f) * (1.0f + 0.6f * d) + Vec3(0, 0, 3.5f + 0.4f * d);
        };
        const int total = int(cfg::fps * cfg::rainSec);
        const float subDt = 1.0f / (cfg::fps * cfg::physicsSubsteps);
        Camera cam = cameraFor({"", groundAt(site::pond.x() + 6.0f, site::pond.y() - 5.5f, 1.3f), pondCentre + Vec3(0, 0, 1.2f), 55.0f});
        Grid::InFlightFrame inflight;
        std::string pending;
        bool havePending = false;
        octree.resetTemporalHistory();
        for (int f = 0; f < total; ++f) {
            for (int d = 0; d < drops; ++d)
                if (f == releaseFrame(d)) {
                    size_t placed = spawnWaterDrop(octree, dropCentre(d), 0.22f, cfg::OID_DROP + d, 0.05f);
                    std::cout << "  drop " << d << " at frame " << f << ": " << placed << " voxels" << std::endl;
                    octree.markPhysicsCollidersDirty();
                }
            if (f >= releaseFrame(0))
                for (int sub = 0; sub < cfg::physicsSubsteps; ++sub) octree.stepPhysics(subDt);

            Grid::InFlightFrame next = octree.beginSuperBlendedRenderFrameVulkan(
                cam, videoH, videoW, cfg::superScale, frame::colormap::RGB, cfg::superSamples, cfg::bounces, true, true, 1);
            if (havePending) writer.enqueue(octree.endSuperBlendedRenderFrameVulkan(inflight), pending);
            inflight = next;
            pending = frameName(out + "rain/frame_", f);
            havePending = true;
        }
        if (havePending) writer.enqueue(octree.endSuperBlendedRenderFrameVulkan(inflight), pending);
    }
    report();

    writer.shutdown();
    std::cout << "\nMaterial test v3 complete: " << writer.writtenCount() << " frames written to " << out << std::endl;
    return 0;
}