#include <algorithm>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include "../eigen/Eigen/Dense"
#include "../util/grid/grid3eigen.hpp"
#include "../util/grid/grid3render.cpp"
#include "../util/grid/grid3physics.cpp"
#include "../util/human.hpp"
#include "../util/output/bmpwriter.hpp"
#include "../util/timing_decorator.hpp"
#include "../util/timing_decorator.cpp"

using Vec3 = Eigen::Vector3f;
using Octree = Grid::Octree<int>;

namespace cfg {
    constexpr int OID_FLOOR = 10;
    constexpr int SKY_SUN = 1;
    constexpr int settleFrames = 12;
    constexpr int samples = 4;
    constexpr int bounces = 4;
    constexpr float ptScale = 0.5f;
}

struct Shot {
    std::string name;
    Vec3 target;
    Vec3 from;
    float distance;
    float fov;
    float aspect;
};

static std::vector<Shot> shots() {
    const Vec3 body(0.0f, 0.0f, 0.50f), face(0.0f, 0.02f, 0.93f);
    return {
        {"front",         body, Vec3(0.0f, 1.0f, 0.06f), 1.75f, 36.0f, 0.5625f},
        {"three_quarter", body, Vec3(-0.7f, 0.8f, 0.12f), 1.75f, 36.0f, 0.5625f},
        {"side",          body, Vec3(-1.0f, 0.0f, 0.06f), 1.75f, 36.0f, 0.5625f},
        {"back",          body, Vec3(0.25f, -1.0f, 0.06f), 1.75f, 36.0f, 0.5625f},
        {"face",          face, Vec3(-0.25f, 1.0f, 0.03f), 0.42f, 24.0f, 1.0f},
        {"face_side",     face, Vec3(-1.0f, 0.35f, 0.03f), 0.42f, 24.0f, 1.0f},
        {"hand",          Vec3(-0.165f, 0.02f, 0.43f), Vec3(-1.0f, 0.65f, 0.25f), 0.42f, 26.0f, 1.0f},
        {"feet",          Vec3(0.0f, 0.03f, 0.04f), Vec3(-0.5f, 1.0f, 0.55f), 0.50f, 28.0f, 1.0f},
    };
}

static void picture(Octree& octree, const Shot& s, float height, int pixels, const std::string& out) {
    Camera cam;
    const Vec3 target = s.target * height;
    cam.origin = target + s.from.normalized() * s.distance * height;
    cam.direction = (target - cam.origin).normalized();
    cam.up = Vec3(0.0f, 0.0f, 1.0f);
    cam.fov = s.fov;
    octree.resetTemporalHistory();
    frame shown;
    for (int i = 0; i < cfg::settleFrames; ++i)
        shown = octree.superBlendedRenderFrameVulkan(cam, pixels, int(float(pixels) * s.aspect), cfg::ptScale, frame::colormap::RGB, cfg::samples, cfg::bounces);
    BMPWriter::saveBMP(out + s.name + ".bmp", shown);
    std::cout << "  " << out << s.name << ".bmp" << std::endl;
}

static void build(Octree& octree, const std::string& kind, const Vec3& base, float voxel, Anatomy::Layer layer) {
    const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    const Anatomy::Human human(Anatomy::humanDNA(kind));
    Anatomy::CreatureBuild how;
    how.layer = layer;
    const size_t voxels = Anatomy::buildCreature(octree, human, base, voxel, how);
    std::cout << kind << ": " << voxels << " voxels of " << voxel * 1000.0f << " mm, built in "
              << std::chrono::duration<float>(std::chrono::steady_clock::now() - start).count() << " s" << std::endl;
}

int main(int argc, char** argv) {
    const std::string kind = argc > 1 ? argv[1] : "average";
    const float voxel = argc > 2 ? std::stof(argv[2]) : 0.002f;
    const int pixels = argc > 3 ? std::stoi(argv[3]) : 1440;
    const std::vector<std::string>& kinds = Anatomy::humanKinds();
    if (kind != "all" && std::find(kinds.begin(), kinds.end(), kind) == kinds.end()) {
        std::cerr << "no kind called " << kind << ". There is all";
        for (const std::string& k : kinds) std::cerr << ", " << k;
        std::cerr << std::endl;
        return 1;
    }
    const std::string out = "./output/character/";
    std::filesystem::create_directories(out);

    Octree octree(Vec3(-8.0f, -8.0f, -8.0f), Vec3(8.0f, 8.0f, 8.0f), "output/characterstore", 32);
    octree.insertCube(Vec3(0.0f, 0.0f, -0.05f), Vec3(14.0f, 14.0f, 0.1f), 0.05f, Vec3(0.42f, 0.41f, 0.40f), cfg::OID_FLOOR);
    octree.setBackgroundColor(Vec3(0.50f, 0.58f, 0.68f));
    octree.setSkylight(Vec3(0.34f, 0.37f, 0.42f));
    octree.addSkyBody(cfg::SKY_SUN, Vec3(-0.55f, 0.75f, 0.75f).normalized(), 0.05f, 255, 244, 228, 255, 2.2f);
    octree.bakeSkyBody(cfg::SKY_SUN);
    octree.setLODMinDistance(1024);

    if (kind == "all") {
        for (size_t i = 0; i < kinds.size(); ++i)
            build(octree, kinds[i], Vec3(0.5f * float(kinds.size() - 1) * 0.75f - 0.75f * float(i), 0.0f, 0.0f), voxel, Anatomy::Layer::DRESSED);
        picture(octree, Shot{"kinds", Vec3(0.0f, 0.0f, 0.55f), Vec3(0.0f, 1.0f, 0.05f), 8.0f, 9.6f, 3.4f}, 1.75f, pixels, out);
    } else {
        if (!Anatomy::isChild(kind)) {
            const Anatomy::Layer layers[4] = {Anatomy::Layer::SKELETON, Anatomy::Layer::MUSCLE, Anatomy::Layer::FAT, Anatomy::Layer::DRESSED};
            for (int i = 0; i < 4; ++i) build(octree, kind, Vec3(1.2f - 0.8f * float(i), 0.0f, 0.0f), voxel, layers[i]);
            picture(octree, Shot{"layers", Vec3(0.0f, 0.0f, 0.52f), Vec3(0.0f, 1.0f, 0.08f), 5.2f, 13.5f, 1.7f}, 1.75f, pixels, out);
            Anatomy::removeCreature(octree);
        }
        build(octree, kind, Vec3::Zero(), voxel, Anatomy::Layer::DRESSED);
        octree.save(out + kind + ".grid");
        for (const Shot& s : shots()) picture(octree, s, Anatomy::humanDNA(kind).frame.height, pixels, out);
    }
    FunctionTimer::printStats(FunctionTimer::Mode::ENHANCED);
    return 0;
}
