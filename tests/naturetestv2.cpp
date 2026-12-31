// naturetestv2.cpp - the world the sim is meant to build
//
// materialtest is an interior box of metals and dielectrics, materialtestv2 is a walkthrough of
// themed rooms. This scene is outdoors and only uses materials a simulated world would contain,
// so it measures the renderer on the content it is actually for (built in naturescene.hpp,
// which naturewalk shares):
//   - terrain        meadow soil with grass, a dirt path, gravel, sand, wet sand and mud
//   - water          a pond (Sellmeier water, blue-green absorption) over a sand and mud bed,
//                    with lily pads floating on it
//   - stone          a dirt mound with a cave that opens toward the campfire: quartz crystals (dispersive), a gold vein
//                    and a glassy obsidian boulder
//   - plants         a broadleaf tree with translucent leaves, a conifer, berry bushes,
//                    grass tufts and flowers
//   - wood and fungi a fallen log with a cut face, mushrooms beside it
//   - fire           a campfire whose embers are the only light at night
//   - air            mist fog volumes over the pond
//
// Lighting passes: day, sunset, night (moon + campfire).
//
// Sections, each followed by a timing table:
//   Horse Video         4K, 60 fps, a horse gallops in along the dirt path, once   horse.avi
//                       round the pond and back out (off: cfg::horseVideo)
//   Fast Section        fast frame of every view                                  stills/fast_*
//   Reference Section   full-resolution path trace of every view (day)            stills/reference_*
//   Superblend Section  one cold superblended frame per view (day)                stills/superblend_*
//   Day Video           4K, 60 fps, a tour from view to view                      day.avi
//   Sunset Video        low orbit of the pond through the mist                    sunset.avi
//   Night Video         orbit of the campfire, lit by the fire and the moon       night.avi
//   Lighting Stills     every view at sunset and night, settled from a cut        stills/sunset_*, night_*
//   Day to Night Video  4K, 60 fps, 10 minutes round the scene from noon to night  daynight.avi
//                       (switch: cfg::dayNightVideo)
//   Rain Section        water drops falling into the pond (physics)               rain.avi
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
#include "../util/sim/naturescene.hpp"
// #include "../util/boxhorse.hpp"

namespace cfg {
    // render: stills at 1080p, videos at twice that, like materialtest
    constexpr int   width        = 1920;
    constexpr int   height       = 1080;
    constexpr int   videoScale   = 2;
    constexpr int   bounces      = 4;
    constexpr int   refSamples   = 32;
    constexpr int   superSamples = 1;
    constexpr float superScale   = 0.5f;
    constexpr int   settleFrames = 60;     // superblended frames before a sunset or night still is saved
    // videos
    constexpr float fps             = 60.0f;
    constexpr float daySegmentSec   = 10.0f;   // per view-to-view segment
    constexpr float sunsetSec       = 12.0f;   // one orbit of the pond
    constexpr float nightSec        = 15.0f;   // one orbit of the campfire
    ///@property After the orbit: how long it goes on, when the camera comes to rest and when lightning strikes
    constexpr float nightSkySec = 7.0f;
    constexpr float nightRestSec = 5.0f;
    constexpr float nightFlashSec = 4.5f;
    constexpr float nightFlash = 20.0f;
    constexpr float rainSec         = 8.0f;
    constexpr int   physicsSubsteps = 10;
    // constexpr bool  horseVideo      = false;   // the horse video; off for now
    // constexpr float horseSpeed      = 7.0f;    // metres per second, a gallop
    // constexpr float horseShore      = site::pondRadius * 1.24f;   // radius of its lap round the pond
    // constexpr int   OID_HORSE       = 40;
    constexpr bool  dayNightVideo   = false;    // the noon to night video
    constexpr float dayNightSec     = 600.0f;
    constexpr float dayNightTurn    = 1.72f;   // radians the sky turns over the video
}

struct View {
    std::string name;
    Vec3 origin, target;
    float fov;
};

static Camera makeCamera(const Vec3& origin, const Vec3& target, float fov) {
    Camera cam;
    cam.origin = origin;
    cam.direction = (target - origin).normalized();
    cam.up = Vec3(0, 0, 1);
    cam.fov = fov;
    return cam;
}

static Camera makeCamera(const View& v) {
    return makeCamera(v.origin, v.target, v.fov);
}

///@brief Camera a fraction t of the way from view a to view b, eased in and out of each view
static Camera betweenViews(const View& a, const View& b, float t) {
    t = t * t * (3.0f - 2.0f * t);
    return makeCamera(a.origin + (b.origin - a.origin) * t, a.target + (b.target - a.target) * t, a.fov + (b.fov - a.fov) * t);
}

///@brief Camera circling target at the given radius and height, a fraction t of the way round from angle a0
static Camera orbitCamera(const Vec3& target, float radius, float height, float a0, float t, float fov) {
    const float a = a0 + t * 6.2832f;
    return makeCamera(target + Vec3(radius * std::cos(a), radius * std::sin(a), height), target, fov);
}

///@brief The night video's camera: once round the campfire, then it slows down, backs off and looks up past the fire
static Camera nightCamera(const Vec3& fire, float seconds) {
    constexpr float RADIUS = 3.6f, HEIGHT = 1.1f, FROM = -2.3f, FOV = 55.0f, BACK_OFF = 1.9f, RISE = 0.5f, LOOK_UP = 2.2f;
    if (seconds < cfg::nightSec) return orbitCamera(fire, RADIUS, HEIGHT, FROM, seconds / cfg::nightSec, FOV);
    const float t = std::min((seconds - cfg::nightSec) / cfg::nightRestSec, 1.0f), eased = t * t * (3.0f - 2.0f * t);
    const float a = FROM + 6.2832f * cfg::nightRestSec / cfg::nightSec * (t - 0.5f * t * t), radius = RADIUS + BACK_OFF * eased;
    return makeCamera(fire + Vec3(radius * std::cos(a), radius * std::sin(a), HEIGHT + RISE * eased), fire + Vec3(0.0f, 0.0f, LOOK_UP * eased), FOV);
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

///@brief Frame at which drop d appears
static int dropReleaseFrame(int d) {
    return int(cfg::fps * (0.5f + 1.2f * d));
}

///@brief Where drop d appears: spread around the pond, each a little higher than the last
static Vec3 dropCentre(const Vec3& pondCentre, int d) {
    const float a = 0.9f + d * 1.4f;
    return pondCentre + Vec3(std::cos(a), std::sin(a), 0.0f) * (1.0f + 0.6f * d) + Vec3(0, 0, 3.5f + 0.4f * d);
}

static void startSection(const std::string& name) {
    std::cout << "\n" << name << "..." << std::endl;
}

///@brief Waits for the writer, then prints the timing table
static void finishSection(Grid::FrameWriter& writer) {
    writer.drain();
    FunctionTimer::printStats(FunctionTimer::Mode::ENHANCED);
}

// ///@brief Point at t (0 south end, 1 north end) on the dirt path (naturescene.hpp's pathDistance)
// static Eigen::Vector2f pathPoint(float t) {
//     return Eigen::Vector2f(-1.0f + 4.5f * t + 2.0f * std::sin(t * 3.0f), -17.0f + 23.0f * t);
// }

// ///@brief The horse's route: in from the south end of the dirt path to the pond shore, once round
// ///       the pond, and back out along the path. The path runs through the pond, so it is left
// ///       where it reaches the shore. Corners are rounded off (Chaikin)
// static std::vector<Eigen::Vector2f> horseRoute() {
//     const Eigen::Vector2f pond = site::pond.head<2>();
//     // where the path comes within the lap's radius of the pond
//     float tShore = 0.0f;
//     while (tShore < 1.0f && (pathPoint(tShore) - pond).norm() > cfg::horseShore) tShore += 0.002f;
//     std::vector<Eigen::Vector2f> pts;
//     for (float t = 0.0f; t < tShore; t += 0.02f) pts.push_back(pathPoint(t));
//     const Eigen::Vector2f join = pathPoint(tShore) - pond;
//     const float a0 = std::atan2(join.y(), join.x());
//     // clockwise, which turns least sharply off the path (it heads north, the lap starts heading west)
//     for (int k = 0; k <= 72; ++k) {
//         const float a = a0 - k * 6.2832f / 72.0f;
//         pts.push_back(pond + cfg::horseShore * Eigen::Vector2f(std::cos(a), std::sin(a)));
//     }
//     for (float t = tShore; t >= 0.0f; t -= 0.02f) pts.push_back(pathPoint(t));
//     pts.push_back(pathPoint(0.0f));
//     for (int pass = 0; pass < 4; ++pass) {
//         std::vector<Eigen::Vector2f> cut;
//         cut.push_back(pts.front());
//         for (size_t i = 0; i + 1 < pts.size(); ++i) {
//             cut.push_back(0.75f * pts[i] + 0.25f * pts[i + 1]);
//             cut.push_back(0.25f * pts[i] + 0.75f * pts[i + 1]);
//         }
//         cut.push_back(pts.back());
//         pts.swap(cut);
//     }
//     return pts;
// }

// ///@brief Point a distance along a polyline, and its direction there
// static Eigen::Vector2f alongRoute(const std::vector<Eigen::Vector2f>& route, float distance, Eigen::Vector2f& dir) {
//     for (size_t i = 0; i + 1 < route.size(); ++i) {
//         const Eigen::Vector2f seg = route[i + 1] - route[i];
//         const float len = seg.norm();
//         if (distance <= len || i + 2 == route.size()) {
//             dir = len > 1e-6f ? Eigen::Vector2f(seg / len) : Eigen::Vector2f(1.0f, 0.0f);
//             return route[i] + seg * std::clamp(distance / std::max(len, 1e-6f), 0.0f, 1.0f);
//         }
//         distance -= len;
//     }
//     dir = Eigen::Vector2f(1.0f, 0.0f);
//     return route.empty() ? Eigen::Vector2f::Zero() : route.back();
// }

// ///@brief Length of a polyline
// static float routeLength(const std::vector<Eigen::Vector2f>& route) {
//     float len = 0.0f;
//     for (size_t i = 0; i + 1 < route.size(); ++i) len += (route[i + 1] - route[i]).norm();
//     return len;
// }

// ///@brief Puts the horse a distance along its route: on the ground, sloped with it, galloping
// static void placeHorse(Octree& octree, Character::BoxHorse& horse, const std::vector<Eigen::Vector2f>& route,
//                        float distance, float moved, const VoxelMat& coat) {
//     Eigen::Vector2f dir;
//     const Eigen::Vector2f p = alongRoute(route, distance, dir);
//     const Eigen::Vector2f front = p + dir * 0.6f, back = p - dir * 0.6f;
//     horse.position = Vec3(p.x(), p.y(), groundSurface(p.x(), p.y()));
//     horse.yaw = std::atan2(dir.y(), dir.x());
//     horse.pitch = std::atan2(groundSurface(front.x(), front.y()) - groundSurface(back.x(), back.y()), 1.2f);
//     horse.gallop(moved);
//     Vec3 lo, hi;
//     horse.extent(lo, hi);
//     octree.setMovingObject(cfg::OID_HORSE, horse.voxel, horse.position, lo, hi, horse.voxels(), coat);
// }

///@brief Where the noon to night camera passes, evenly spaced in time: round the pond, to the mound,
///       under the trees, to the west shore for the sunset, and round the campfire at night
static std::vector<View> dayNightRoute(const Vec3& pondCentre, const Vec3& fire) {
    const Vec3 canopy = aboveGround(site::broadleaf.x(), site::broadleaf.y(), 4.0f);
    const Vec3 conifer = aboveGround(site::conifer.x(), site::conifer.y(), 3.0f);
    const Vec3 obsidian = aboveGround(site::obsidian.x(), site::obsidian.y(), 0.5f);
    const Vec3 sunset = pondCentre + Vec3(4.0f, -2.5f, 0.6f);
    return {
        {"wide",        aboveGround(14.0f, -15.0f, 6.0f), Vec3(-1.0f, 1.0f, 0.5f), 55.0f},
        {"east shore",  aboveGround(16.0f, -4.0f, 3.0f), pondCentre + Vec3(-4.0f, 3.0f, 0.0f), 55.0f},
        {"gravel",      aboveGround(12.0f, 6.0f, 2.0f), pondCentre + Vec3(-5.0f, 6.0f, 0.5f), 55.0f},
        {"crystals",    caveSpot(7.0f, -0.7f, 1.4f), caveSpot(3.0f, 0.4f, 0.8f), 50.0f},
        {"cave",        caveSpot(-1.8f, -0.4f, 1.5f), caveSpot(3.0f, 1.0f, 0.9f), 60.0f},
        {"mouth",       caveSpot(5.4f, 0.0f, 1.5f), fire, 55.0f},
        {"obsidian",    aboveGround(-3.0f, -2.0f, 1.8f), obsidian, 50.0f},
        {"conifer",     aboveGround(-6.5f, -3.0f, 1.8f), conifer, 60.0f},
        {"canopy",      aboveGround(-2.0f, -10.0f, 1.2f), canopy, 60.0f},
        {"south shore", aboveGround(-4.0f, -6.5f, 1.7f), sunset, 55.0f},
        {"west shore",  aboveGround(-5.0f, -2.5f, 1.4f), sunset, 55.0f},
        {"dusk",        aboveGround(-2.0f, 0.3f, 1.7f), sunset, 55.0f},
        {"to the fire", aboveGround(0.0f, 6.8f, 1.9f), fire, 55.0f},
        {"fire west",   fire + Vec3(-3.4f, -1.8f, 1.1f), fire, 55.0f},
        {"fire south",  fire + Vec3(1.0f, -3.7f, 1.0f), fire, 55.0f},
        {"fire east",   fire + Vec3(3.8f, 0.6f, 1.3f), fire, 55.0f},
        {"night",       fire + Vec3(5.0f, 5.0f, 3.2f), pondCentre + Vec3(-2.0f, 5.0f, 0.5f), 55.0f},
    };
}

static Vec3 splinePoint(const Vec3& a, const Vec3& b, const Vec3& c, const Vec3& d, float t) {
    return 0.5f * (2.0f * b + (c - a) * t + (2.0f * a - 5.0f * b + 4.0f * c - d) * t * t + (3.0f * b - a - 3.0f * c + d) * t * t * t);
}

///@brief Camera a fraction t of the way along a route, moving smoothly through every view
static Camera alongViews(const std::vector<View>& views, float t) {
    const float x = std::clamp(t, 0.0f, 1.0f) * float(views.size() - 1);
    const size_t i = std::min(size_t(x), views.size() - 2);
    const float f = x - float(i);
    const View& a = views[i > 0 ? i - 1 : 0];
    const View& b = views[i];
    const View& c = views[i + 1];
    const View& d = views[std::min(i + 2, views.size() - 1)];
    return makeCamera(splinePoint(a.origin, b.origin, c.origin, d.origin, f), splinePoint(a.target, b.target, c.target, d.target, f),
                      b.fov + (c.fov - b.fov) * f * f * (3.0f - 2.0f * f));
}

///@brief Prints progress once per second of video and on the last frame
static void printProgress(const std::string& label, int done, int total) {
    if (done % int(cfg::fps) != 0 && done != total) return;
    std::cout << "  " << label << ": frame " << done << "/" << total << " (" << (100 * done / total) << "%)" << std::endl;
}

///@brief Writes a video's last frames and finishes the file
static void finishVideo(Grid::FrameWriter& writer, int video, const std::string& name) {
    std::cout << "  writing the end of " << name << "..." << std::endl;
    if (!writer.closeVideo(video)) std::cout << "  " << name << " FAILED to write" << std::endl;
    else std::cout << "  " << name << " written" << std::endl;
}

int main() {
    std::cout << "Building nature test v2 (outdoor world)..." << std::endl;
    Octree octree(Vec3::Constant(-cfg::worldHalf), Vec3::Constant(cfg::worldHalf), "output/materialv3scene", 32);
    octree.setMemoryLimit(32768);
    setupWorldPhysics(octree);
    buildWorld(octree);

    octree.setLODMinDistance(256);
    octree.setLODFalloff(0.01f);
    octree.setMaxDistance(4096);
    octree.setDistanceFog(200.0f, 4500.0f);
    octree.printStats();

    const std::vector<LightingPass> passes = lightingPasses();

    const Vec3 fire = aboveGround(site::campfire.x(), site::campfire.y(), 0.3f);
    const Vec3 pondCentre(site::pond.x(), site::pond.y(), cfg::waterLevel);
    const std::vector<View> views = {
        {"wide",     aboveGround(14.0f, -15.0f, 6.0f), Vec3(-1.0f, 1.0f, 0.5f), 55.0f},
        {"pond",     aboveGround(9.5f, -9.5f, 0.6f), pondCentre + Vec3(-1.0f, 1.0f, -0.3f), 50.0f},
        {"crystals", caveSpot(7.0f, -0.7f, 1.3f), caveSpot(3.0f, 0.4f, 0.8f), 50.0f},
        {"cave",     caveSpot(-2.6f, -0.8f, 1.5f), caveSpot(6.0f, 0.2f, 0.9f), 65.0f},
        {"mouth",    caveSpot(5.4f, 0.0f, 1.5f), fire, 55.0f},
        {"campfire", fire + Vec3(-3.0f, -3.6f, 1.0f), fire + Vec3(-0.6f, -0.6f, -0.1f), 50.0f},
        {"canopy",   aboveGround(site::broadleaf.x() + 4.0f, site::broadleaf.y() + 3.5f, 1.0f),
                     aboveGround(site::broadleaf.x(), site::broadleaf.y(), 4.2f), 60.0f},
        {"obsidian", aboveGround(site::obsidian.x() + 2.6f, site::obsidian.y() - 2.9f, 1.1f),
                     aboveGround(site::obsidian.x(), site::obsidian.y(), 0.3f), 45.0f},
        {"bonsai",   bonsaiSpot() + Vec3(-0.75f, -1.15f, 0.55f), bonsaiSpot() + Vec3(0.0f, 0.0f, 0.28f), 35.0f},
    };

    // The renderer drops its temporal history by itself at a camera cut or a lighting change, so
    // every view below starts cold and no section has to reset anything. Each section keeps one
    // frame in flight from its first frame to its last.
    Grid::FrameWriter writer(2, 8);
    const std::string out = "output/materialv3/";
    const int videoW = cfg::width * cfg::videoScale, videoH = cfg::height * cfg::videoScale;

    applyLighting(octree, passes[0]);
    // if (cfg::horseVideo) {
    //     startSection("Horse Video");
    //     ScopedFunctionTimer timer("Horse Video");
    //     const std::vector<Eigen::Vector2f> route = horseRoute();
    //     const float length = routeLength(route);
    //     const int total = int(length / cfg::horseSpeed * cfg::fps) + 1;
    //     const float step = length / float(total - 1);
    //     // the camera stands on a pole in the pond and follows the horse round
    //     const Vec3 pole(site::pond.x(), site::pond.y(), cfg::waterLevel + 2.6f);
    //     Character::BoxHorse horse;
    //     VoxelMat coat;
    //     coat.roughness = 0.75f;
    //     placeHorse(octree, horse, route, 0.0f, 0.0f, coat);
    //     Vec3 look = horse.position + Vec3(0, 0, 1.1f);
    //     std::cout << "  route " << length << " m, " << total << " frames" << std::endl;
    //     const int video = writer.openVideo(out + "horse.avi", videoW, videoH, cfg::fps);
    //     Grid::InFlightFrame inflight;
    //     bool havePending = false;
    //     for (int i = 0; i < total; ++i) {
    //         if (i > 0) placeHorse(octree, horse, route, i * step, step, coat);
    //         // ease the view toward the horse, so the pan is smooth
    //         const Vec3 target = horse.position + Vec3(0, 0, 1.1f);
    //         look += (target - look) * (i == 0 ? 1.0f : 0.15f);
    //         Grid::InFlightFrame next = octree.beginSuperBlendedRenderFrameVulkan(makeCamera(pole, look, 48.0f), videoH, videoW,
    //             cfg::superScale, frame::colormap::RGB, cfg::superSamples, cfg::bounces, true, true);
    //         if (havePending) writer.enqueueVideo(octree.endSuperBlendedRenderFrameVulkan(inflight), video);
    //         inflight = next;
    //         havePending = true;
    //         printProgress("horse", i + 1, total);
    //     }
    //     writer.enqueueVideo(octree.endSuperBlendedRenderFrameVulkan(inflight), video);
    //     finishVideo(writer, video, "horse.avi");
    //     octree.removeMovingObject(cfg::OID_HORSE);
    //     finishSection(writer);
    // }

    std::vector<View> stills = views;
    const std::vector<Sight> lands = sights();
    for (const Sight& l : lands) stills.push_back({l.name, l.from, l.to, 60.0f});

    {
        ScopedFunctionTimer timer("Fast Section");
        startSection("Saving");
        octree.printStats();
        octree.save(out + "world.bin");
        octree.printStats();
        octree.load(out + "world.bin");
        octree.printStats();
    }
    finishSection(writer);
    
    startSection("Fast Section");
    {
        ScopedFunctionTimer timer("Fast Section");
        Grid::InFlightFrame inflight;
        std::string pending;
        for (const View& v : stills) {
            Grid::InFlightFrame next = octree.beginFastRenderFrameVulkan(makeCamera(v), cfg::height, cfg::width, frame::colormap::RGB);
            if (!pending.empty()) writer.enqueue(octree.endFastRenderFrameVulkan(inflight), pending);
            inflight = next;
            pending = out + "stills/fast_" + v.name + ".bmp";
        }
        writer.enqueue(octree.endFastRenderFrameVulkan(inflight), pending);
    }
    finishSection(writer);

    startSection("Reference Section");
    {
        ScopedFunctionTimer timer("Reference Section");
        Grid::InFlightFrame inflight;
        std::string pending;
        for (const View& v : stills) {
            std::cout << "  " << v.name << std::endl;
            Grid::InFlightFrame next = octree.beginSuperBlendedRenderFrameVulkan(makeCamera(v), cfg::height, cfg::width, 1.0f,
                frame::colormap::RGB, cfg::refSamples, cfg::bounces, true, true, cfg::refSamples);
            if (!pending.empty()) writer.enqueue(octree.endSuperBlendedRenderFrameVulkan(inflight), pending);
            inflight = next;
            pending = out + "stills/reference_" + v.name + ".bmp";
        }
        writer.enqueue(octree.endSuperBlendedRenderFrameVulkan(inflight), pending);
    }
    finishSection(writer);

    startSection("Superblend Section");
    {
        ScopedFunctionTimer timer("Superblend Section");
        Grid::InFlightFrame inflight;
        std::string pending;
        for (const View& v : stills) {
            std::cout << "  " << v.name << std::endl;
            Grid::InFlightFrame next = octree.beginSuperBlendedRenderFrameVulkan(makeCamera(v), cfg::height, cfg::width,
                cfg::superScale, frame::colormap::RGB, cfg::superSamples, cfg::bounces, true, true);
            if (!pending.empty()) writer.enqueue(octree.endSuperBlendedRenderFrameVulkan(inflight), pending);
            inflight = next;
            pending = out + "stills/superblend_" + v.name + ".bmp";
        }
        writer.enqueue(octree.endSuperBlendedRenderFrameVulkan(inflight), pending);
    }
    finishSection(writer);

    startSection("Day Video");
    {
        ScopedFunctionTimer timer("Day Video");
        const int perSegment = int(cfg::fps * cfg::daySegmentSec);
        const int total = perSegment * int(views.size() - 1);
        const int video = writer.openVideo(out + "day.avi", videoW, videoH, cfg::fps);
        Grid::InFlightFrame inflight;
        bool havePending = false;
        int done = 0;
        for (size_t s = 0; s + 1 < views.size(); ++s) {
            std::cout << "  " << views[s].name << " -> " << views[s + 1].name << std::endl;
            for (int j = 0; j < perSegment; ++j) {
                Camera cam = betweenViews(views[s], views[s + 1], float(j) / perSegment);
                Grid::InFlightFrame next = octree.beginSuperBlendedRenderFrameVulkan(cam, videoH, videoW,
                    cfg::superScale, frame::colormap::RGB, cfg::superSamples, cfg::bounces, true, true);
                if (havePending) writer.enqueueVideo(octree.endSuperBlendedRenderFrameVulkan(inflight), video);
                inflight = next;
                havePending = true;
                printProgress("day", ++done, total);
            }
        }
        writer.enqueueVideo(octree.endSuperBlendedRenderFrameVulkan(inflight), video);
        finishVideo(writer, video, "day.avi");
    }
    finishSection(writer);

    startSection("Lands Video");
    if (!lands.empty()) {
        ScopedFunctionTimer timer("Lands Video");
        constexpr float SECONDS = 6.0f, TURN = 0.5f;
        const int each = int(cfg::fps * SECONDS), total = each * int(lands.size());
        const int video = writer.openVideo(out + "lands.avi", videoW, videoH, cfg::fps);
        Grid::InFlightFrame inflight;
        bool havePending = false;
        for (int i = 0; i < total; ++i) {
            const Sight& l = lands[i / each];
            const Vec3 along = Eigen::AngleAxisf(TURN * (float(i % each) / each - 0.5f), Vec3::UnitZ()) * (l.to - l.from);
            Grid::InFlightFrame next = octree.beginSuperBlendedRenderFrameVulkan(makeCamera(l.from, l.from + along, 60.0f), videoH, videoW,
                cfg::superScale, frame::colormap::RGB, cfg::superSamples, cfg::bounces, true, true);
            if (havePending) writer.enqueueVideo(octree.endSuperBlendedRenderFrameVulkan(inflight), video);
            inflight = next;
            havePending = true;
            printProgress("lands", i + 1, total);
        }
        writer.enqueueVideo(octree.endSuperBlendedRenderFrameVulkan(inflight), video);
        finishVideo(writer, video, "lands.avi");
    }
    finishSection(writer);

    applyLighting(octree, passes[1]);
    startSection("Sunset Video");
    {
        ScopedFunctionTimer timer("Sunset Video");
        const int total = int(cfg::fps * cfg::sunsetSec);
        const int video = writer.openVideo(out + "sunset.avi", videoW, videoH, cfg::fps);
        Grid::InFlightFrame inflight;
        bool havePending = false;
        for (int i = 0; i < total; ++i) {
            Camera cam = orbitCamera(pondCentre, site::pondRadius * 1.6f, 1.2f, -0.8f, float(i) / total, 55.0f);
            Grid::InFlightFrame next = octree.beginSuperBlendedRenderFrameVulkan(cam, videoH, videoW,
                cfg::superScale, frame::colormap::RGB, cfg::superSamples, cfg::bounces, true, true);
            if (havePending) writer.enqueueVideo(octree.endSuperBlendedRenderFrameVulkan(inflight), video);
            inflight = next;
            havePending = true;
            printProgress("sunset", i + 1, total);
        }
        writer.enqueueVideo(octree.endSuperBlendedRenderFrameVulkan(inflight), video);
        finishVideo(writer, video, "sunset.avi");
    }
    finishSection(writer);

    applyLighting(octree, passes[2]);
    startSection("Night Video");
    {
        ScopedFunctionTimer timer("Night Video");
        const int total = int(cfg::fps * (cfg::nightSec + cfg::nightSkySec));
        const int video = writer.openVideo(out + "night.avi", videoW, videoH, cfg::fps);
        const Vec3 hit = aboveGround(fire.x() - 25.0f, fire.y() + 160.0f, 0.0f), cloud = hit + Vec3(50.0f, 30.0f, 400.0f);
        Grid::InFlightFrame inflight;
        bool havePending = false;
        for (int i = 0; i < total; ++i) {
            const float seconds = float(i) / cfg::fps;
            octree.setLightning(cloud, hit, cfg::nightFlash * flashAt(seconds - cfg::nightSec - cfg::nightFlashSec));
            const Camera cam = nightCamera(fire, seconds);
            Grid::InFlightFrame next = octree.beginSuperBlendedRenderFrameVulkan(cam, videoH, videoW,
                cfg::superScale, frame::colormap::RGB, cfg::superSamples, cfg::bounces, true, true);
            if (havePending) writer.enqueueVideo(octree.endSuperBlendedRenderFrameVulkan(inflight), video);
            inflight = next;
            havePending = true;
            printProgress("night", i + 1, total);
        }
        writer.enqueueVideo(octree.endSuperBlendedRenderFrameVulkan(inflight), video);
        finishVideo(writer, video, "night.avi");
    }
    finishSection(writer);

    startSection("Lighting Stills");
    {
        ScopedFunctionTimer timer("Lighting Stills");
        for (size_t p = 1; p < passes.size(); ++p) {
            applyLighting(octree, passes[p]);   // between passes, so no frame is in flight
            Grid::InFlightFrame inflight;
            bool havePending = false;
            std::string pending;   // where the frame in flight goes; empty while it is settling
            for (const View& v : stills) {
                std::cout << "  " << passes[p].name << " " << v.name << std::endl;
                for (int i = 0; i < cfg::settleFrames; ++i) {
                    Grid::InFlightFrame next = octree.beginSuperBlendedRenderFrameVulkan(makeCamera(v), cfg::height, cfg::width,
                        cfg::superScale, frame::colormap::RGB, cfg::superSamples, cfg::bounces, true, true);
                    if (havePending) {
                        frame prev = octree.endSuperBlendedRenderFrameVulkan(inflight);
                        if (!pending.empty()) writer.enqueue(std::move(prev), pending);
                    }
                    inflight = next;
                    havePending = true;
                    pending = i == cfg::settleFrames - 1 ? out + "stills/" + passes[p].name + "_" + v.name + ".bmp" : std::string();
                }
            }
            writer.enqueue(octree.endSuperBlendedRenderFrameVulkan(inflight), pending);
        }
    }
    finishSection(writer);

    if (cfg::dayNightVideo) {
        startSection("Day to Night Video");
        ScopedFunctionTimer timer("Day to Night Video");
        LightingPass noon = passes[0];
        const Vec3 axis = noon.sunDir.cross(passes[1].sunDir).normalized();
        noon.moonDir = Eigen::AngleAxisf(-cfg::dayNightTurn, axis) * passes[2].moonDir;
        noon.moonIrradiance = passes[2].moonIrradiance;
        noon.pondMist = passes[2].pondMist;
        noon.stars = passes[2].stars;
        applyLighting(octree, noon);
        octree.setSkyHorizon(Vec3::UnitZ());
        const std::vector<View> route = dayNightRoute(pondCentre, fire);
        const int total = int(cfg::fps * cfg::dayNightSec);
        const int video = writer.openVideo(out + "daynight.avi", videoW, videoH, cfg::fps);
        Grid::InFlightFrame inflight;
        bool havePending = false;
        for (int i = 0; i < total; ++i) {
            const float t = float(i) / float(total - 1);
            octree.setSkyRotation(Eigen::Quaternionf(Eigen::AngleAxisf(cfg::dayNightTurn * t, axis)));
            const float dusk = std::clamp((t - 0.5f) / 0.25f, 0.0f, 1.0f);
            octree.setExposure(passes[0].exposure * std::pow(passes[2].exposure / passes[0].exposure, dusk));
            Grid::InFlightFrame next = octree.beginSuperBlendedRenderFrameVulkan(alongViews(route, t), videoH, videoW,
                cfg::superScale, frame::colormap::RGB, cfg::superSamples, cfg::bounces, true, true);
            if (havePending) writer.enqueueVideo(octree.endSuperBlendedRenderFrameVulkan(inflight), video);
            inflight = next;
            havePending = true;
            printProgress("day to night", i + 1, total);
        }
        writer.enqueueVideo(octree.endSuperBlendedRenderFrameVulkan(inflight), video);
        finishVideo(writer, video, "daynight.avi");
        octree.setSkyRotation(Eigen::Quaternionf::Identity());
        octree.setSkyHorizon(Vec3::Zero());
        finishSection(writer);
    }

    applyLighting(octree, passes[0]);
    startSection("Rain Section");
    {
        ScopedFunctionTimer timer("Rain Section");
        const int drops = 4;
        const int total = int(cfg::fps * cfg::rainSec);
        const float subDt = 1.0f / (cfg::fps * cfg::physicsSubsteps);
        const Camera cam = makeCamera(aboveGround(site::pond.x() + 6.0f, site::pond.y() - 5.5f, 1.3f),
                                      pondCentre + Vec3(0, 0, 1.2f), 55.0f);
        const int video = writer.openVideo(out + "rain.avi", videoW, videoH, cfg::fps);
        Grid::InFlightFrame inflight;
        bool havePending = false;
        for (int f = 0; f < total; ++f) {
            for (int d = 0; d < drops; ++d) {
                if (f != dropReleaseFrame(d)) continue;
                size_t placed = spawnWaterDrop(octree, dropCentre(pondCentre, d), 0.22f, cfg::OID_DROP + d, 0.05f);
                std::cout << "  drop " << d << " at frame " << f << ": " << placed << " voxels" << std::endl;
                octree.markPhysicsCollidersDirty();
            }
            if (f >= dropReleaseFrame(0)) {
                for (int sub = 0; sub < cfg::physicsSubsteps; ++sub) octree.stepPhysics(subDt);
            }
            Grid::InFlightFrame next = octree.beginSuperBlendedRenderFrameVulkan(cam, videoH, videoW,
                cfg::superScale, frame::colormap::RGB, cfg::superSamples, cfg::bounces, true, true);
            if (havePending) writer.enqueueVideo(octree.endSuperBlendedRenderFrameVulkan(inflight), video);
            inflight = next;
            havePending = true;
            printProgress("rain", f + 1, total);
        }
        writer.enqueueVideo(octree.endSuperBlendedRenderFrameVulkan(inflight), video);
        finishVideo(writer, video, "rain.avi");
    }
    finishSection(writer);

    writer.shutdown();
    std::cout << "\nNature test v2 complete: " << writer.writtenCount() << " frames written to " << out << std::endl;
    return 0;
}