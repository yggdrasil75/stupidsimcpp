#include <cmath>
#include <cstdio>
#include <iostream>

#include <vulkan/vulkan.h>
#include <GLFW/glfw3.h>
#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_vulkan.h"

#include "../eigen/Eigen/Dense"
#include "../util/grid/camera.hpp"
#include "../util/grid/grid3eigen.hpp"
#include "../util/grid/grid3render.cpp"
#include "../util/grid/grid3physics.cpp"
#include "../util/grid/grid3edit.cpp"
#include "../util/timing_decorator.cpp"
#include "../util/vkwindow.hpp"
#include "../util/bonsai.hpp"

class BonsaiUI {
public:
    BonsaiUI() : octree(Vec3::Constant(-2.0f), Vec3::Constant(2.0f), "output/bonsaiscene", 32), bonsai(octree, Vec3::Zero(), 1) {
        std::cout << "Building the bonsai..." << std::endl;
        bonsai.build();
        buildTable();
        octree.setLODMinDistance(1024);
        octree.setMaxDistance(4096);
        octree.setSkyHorizon(Vec3::UnitZ());
        octree.setBackgroundColor(Vec3(0.012f, 0.016f, 0.04f));
        octree.setAtmosphere(Grid::AtmosphereSettings());
        octree.setAdaptiveExposure(exposure);
        placeSun();
        cam.up = Vec3(0, 0, 1);
        cam.fov = 35.0f;
        placeCamera();
    }

    VulkanWindow* window = nullptr;

    void renderUI() {
        octree.setFrameTime(ImGui::GetIO().DeltaTime);
        drawPanel();
        drawViewport();
    }

private:
    static constexpr int OID_TABLE = 1 + Bonsai::PARTS;
    static constexpr int SKY_SUN = 1;

    Octree octree;
    Bonsai bonsai;
    Camera cam;

    Vec3 target = Vec3(0.0f, 0.0f, 0.28f);
    float turn = -1.0f;
    float tilt = 0.2f;
    float distance = 1.4f;

    float sunHeight = 50.0f;
    float sunTurn = -40.0f;
    float exposure = 1.0f;

    int width = 960;
    int height = 540;
    float ptScale = 0.5f;
    int samplesPerPixel = 2;
    int maxBounces = 4;

    void buildTable() {
        VoxelMat wood;
        wood.albedo = Vec3(0.30f, 0.19f, 0.11f);
        wood.roughness = 0.5f;
        octree.insertCube(Vec3(0.0f, 0.0f, -0.02f), Vec3(1.2f, 0.8f, 0.04f), 0.01f, wood, OID_TABLE);
    }

    void placeSun() {
        const float up = sunHeight * float(M_PI) / 180.0f, around = sunTurn * float(M_PI) / 180.0f;
        const Vec3 dir(std::cos(up) * std::cos(around), std::cos(up) * std::sin(around), std::sin(up));
        octree.removeSkyBody(SKY_SUN);
        octree.addSkyBody(SKY_SUN, dir, Grid::SUN_RADIUS, 255, 255, 255, 255, 4.0f);
        octree.bakeSkyBody(SKY_SUN);
    }

    void placeCamera() {
        const Vec3 off(std::cos(tilt) * std::cos(turn), std::cos(tilt) * std::sin(turn), std::sin(tilt));
        cam.origin = target + off * distance;
        cam.direction = -off;
    }

    void drawPanel() {
        ImGui::SetNextWindowPos(ImVec2(10, 10), ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSize(ImVec2(330, 320), ImGuiCond_FirstUseEver);
        ImGui::Begin("Bonsai");
        bool sun = ImGui::SliderFloat("Sun height", &sunHeight, -5.0f, 90.0f, "%.0f deg");
        sun = ImGui::SliderFloat("Sun direction", &sunTurn, -180.0f, 180.0f, "%.0f deg") || sun;
        if (sun) placeSun();
        if (ImGui::SliderFloat("Exposure", &exposure, 0.0f, 8.0f)) octree.setAdaptiveExposure(exposure);
        ImGui::Separator();
        ImGui::InputInt("Width", &width, 8);
        ImGui::InputInt("Height", &height, 8);
        width = std::max(width, 64);
        height = std::max(height, 64);
        ImGui::SliderFloat("PT scale", &ptScale, 0.1f, 1.0f);
        ImGui::SliderInt("Samples/pixel", &samplesPerPixel, 1, 16);
        ImGui::SliderInt("Max bounces", &maxBounces, 1, 12);
        ImGui::Text("%.1f ms (%.0f fps)", 1000.0f / std::max(1.0f, ImGui::GetIO().Framerate), ImGui::GetIO().Framerate);
        ImGui::TextWrapped("MB3 drag: turn around the tree. Shift+MB3: move up, down and sideways. Scroll: closer or further.");
        ImGui::End();
    }

    void drawViewport() {
        ImGui::SetNextWindowPos(ImVec2(350, 10), ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSize(ImVec2(1240, 740), ImGuiCond_FirstUseEver);
        ImGui::Begin("Viewport");
        octree.superBlendedRenderFrameVulkan(cam, height, width, ptScale, frame::colormap::RGB, samplesPerPixel, maxBounces, true, true, 1);
        const float availW = ImGui::GetContentRegionAvail().x;
        const ImVec2 size(availW, availW * float(height) / float(width));
        const ImTextureID tex = window ? window->displayTexture() : ImTextureID(0);
        if (tex) ImGui::Image(tex, size);
        else ImGui::Dummy(size);
        if (ImGui::IsItemHovered()) moveCamera();
        ImGui::End();
    }

    void moveCamera() {
        const ImGuiIO& io = ImGui::GetIO();
        distance = std::clamp(distance * std::exp(-0.1f * io.MouseWheel), 0.05f, 10.0f);
        if (ImGui::IsMouseDown(ImGuiMouseButton_Middle)) {
            if (io.KeyShift) {
                const Vec3 right = cam.direction.cross(cam.up).normalized();
                target += (right.cross(cam.direction) * io.MouseDelta.y - right * io.MouseDelta.x) * distance * 0.001f;
            } else {
                turn -= io.MouseDelta.x * 0.01f;
                tilt = std::clamp(tilt + io.MouseDelta.y * 0.01f, -1.5f, 1.5f);
            }
        }
        placeCamera();
    }
};

static void glfwErrorCallback(int error, const char* description) {
    std::fprintf(stderr, "GLFW Error %d: %s\n", error, description);
}

int main() {
    glfwSetErrorCallback(glfwErrorCallback);
    if (!glfwInit()) return 1;
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    GLFWwindow* window = glfwCreateWindow(1600, 900, "StupidSim Bonsai", nullptr, nullptr);
    if (window == nullptr) {
        glfwTerminate();
        return 1;
    }

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGui::StyleColorsDark();
    VulkanWindow vkWindow;
    if (!vkWindow.init(window)) {
        ImGui::DestroyContext();
        glfwDestroyWindow(window);
        glfwTerminate();
        return 1;
    }

    {
        BonsaiUI ui;
        ui.window = &vkWindow;
        while (!glfwWindowShouldClose(window)) {
            glfwPollEvents();
            ImGui_ImplVulkan_NewFrame();
            ImGui_ImplGlfw_NewFrame();
            ImGui::NewFrame();
            ui.renderUI();
            ImGui::Render();
            vkWindow.drawFrame(ImGui::GetDrawData());
        }
        vkWindow.shutdown();
    }
    ImGui::DestroyContext();
    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}
