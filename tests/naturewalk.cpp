#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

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
#include "../util/sim/naturescene.hpp"
#include "../util/boxperson.hpp"

enum class RenderMode { FAST_VK, SUPERBLENDED_VK };
enum class CameraMode { WALK, FREE };

struct RenderSettings {
    RenderMode mode = RenderMode::FAST_VK;
    int width = 960;
    int height = 540;
    float ptScale = 0.5f;
    int samplesPerPixel = 2;
    int minSamplesPerPixel = 1;
    int maxBounces = 4;
    int lightingInterval = 1;
    bool supersampleFar = false;
    int memoryLimitMB = 32768;
    int brickMemoryMB = 0;
    int brickLoadMB = 32;
    bool globalIllumination = true;
    bool useLod = true;
};

class WalkUI {
public:

    WalkUI() : octree(Vec3::Constant(-cfg::worldHalf), Vec3::Constant(cfg::worldHalf), "output/naturewalkscene", 32) {
        std::cout << "Building the nature world..." << std::endl;
        setupWorldPhysics(octree);
        buildWorld(octree);
        octree.setLODMinDistance(1024);
        octree.setBrickLoadLimit(uint64_t(rs.brickLoadMB));
        octree.setLODFalloff(0.01f);
        octree.setMaxDistance(4096);
        octree.setDistanceFog(fogStart, fogEnd);
        octree.setMemoryLimit(size_t(rs.memoryLimitMB));
        passes = lightingPasses();
        applyLighting(octree, passes[passIndex]);
        octree.setSkyHorizon(Vec3::UnitZ());

        person.placeAt(octree, site::obsidian + Vec3(3.0f, -3.0f, 0.0f), passThrough);
        person.yaw = std::atan2(site::pond.y() - person.position.y(), site::pond.x() - person.position.x());
        viewYaw = person.yaw;
        cam.up = Vec3(0, 0, 1);
        cam.fov = 60.0f;
        updateWalkCamera();
    }

    VulkanWindow* window = nullptr;   

    void renderUI() {
        ImGuiIO& io = ImGui::GetIO();
        const float dt = io.DeltaTime > 0.0f ? std::min(io.DeltaTime, 0.1f) : 0.016f;
        if (!io.WantTextInput && ImGui::IsKeyPressed(ImGuiKey_Tab, false)) toggleCameraMode();
        if (cameraMode == CameraMode::WALK) {
            walk(dt);
        } else {
            freeKeyboard(dt);
        }
        octree.setFrameTime(dt);
        drawPanel();
        if (boltSeconds >= 0.0f) {
            const float bright = flashAt(boltSeconds);
            octree.setLightning(boltFrom, boltTo, boltBrightness * bright, boltSeed);
            boltSeconds = bright > 0.0f ? boltSeconds + dt : -1.0f;
        }
        drawViewport();
    }

private:
    Octree octree;
    std::vector<LightingPass> passes;
    const std::vector<Sight> places = sights();
    float skyTurn = 0.0f;
    Grid::AtmosphereSettings air;
    float exposure = 1.0f;
    bool adaptiveExposure = true;
    float bloom = octree.getBloom();
    float saturation = octree.getSaturation();
    float contrast = octree.getContrast();
    float fogStart = 200.0f;
    float fogEnd = 4500.0f;
    int passIndex = 0;

    ExactPosition boltFrom, boltTo;
    float boltSeconds = -1.0f;
    float boltBrightness = 40.0f;
    uint32_t boltSeed = 0;

    Character::BoxPerson person;
    /// not ground to stand on: the character walks through these
    const std::vector<int> passThrough = {cfg::OID_GRASS, cfg::OID_FLOWER, cfg::OID_LILY,
                                          cfg::OID_LEAF, cfg::OID_NEEDLE, cfg::OID_BERRY, cfg::OID_EMBER};

    Camera cam;
    RenderSettings rs;
    CameraMode cameraMode = CameraMode::WALK;

    // walk camera: orbits the character's head
    float viewYaw = 0.0f;       
    float viewPitch = -0.15f;   
    float viewDistance = 0.0f;  
    float turnSpeed = 1.5f;     
    float lookSpeed = 0.006f;   

    // free camera, as in the editor
    float moveSpeed = 4.0f;
    bool orbiting = false;
    ExactPosition orbitTarget;
    float orbitAzimuth = 0.0f;
    float orbitElevation = 0.0f;
    float orbitRadius = 6.0f;
    bool orbitInit = false;

    float frameMs = 0.0f;             

    // ---- walking ----

    ///@brief Horizontal unit vector the camera looks along
    Vec3 viewForward() const {
        return Vec3(std::cos(viewYaw), std::sin(viewYaw), 0.0f);
    }

    void walk(float dt) {
        ImGuiIO& io = ImGui::GetIO();
        Vec3 wish = Vec3::Zero();
        if (!io.WantTextInput) {
            const Vec3 fwd = viewForward();
            const Vec3 right(fwd.y(), -fwd.x(), 0.0f);
            if (ImGui::IsKeyDown(ImGuiKey_W)) wish += fwd;
            if (ImGui::IsKeyDown(ImGuiKey_S)) wish -= fwd;
            if (ImGui::IsKeyDown(ImGuiKey_D)) wish += right;
            if (ImGui::IsKeyDown(ImGuiKey_A)) wish -= right;
            if (ImGui::IsKeyDown(ImGuiKey_Q)) viewYaw += turnSpeed * dt;
            if (ImGui::IsKeyDown(ImGuiKey_E)) viewYaw -= turnSpeed * dt;
        }
        if (wish.squaredNorm() > 1e-6f) wish.normalize();
        person.step(octree, wish, io.KeyShift, dt, passThrough);
        // looking out of the eyes, the body turns with the view
        if (viewDistance <= 0.0f) person.yaw = viewYaw;
        updateWalkCamera();
    }

    ///@brief Places the walk camera behind the head, or at the eyes when zoomed all the way in
    void updateWalkCamera() {
        const Vec3 look(std::cos(viewPitch) * std::cos(viewYaw), std::cos(viewPitch) * std::sin(viewYaw), std::sin(viewPitch));
        if (viewDistance <= 0.0f) {
            cam.origin = person.eye();
        } else {
            const ExactPosition head = person.position + Vec3(0, 0, 1.5f * person.height / 1.8f);
            cam.origin = head - look * viewDistance;
        }
        cam.direction = look;
        cam.up = Vec3(0, 0, 1);
    }

    void toggleCameraMode() {
        if (cameraMode == CameraMode::WALK) {
            cameraMode = CameraMode::FREE;
            orbitInit = false;
        } else {
            cameraMode = CameraMode::WALK;
            viewYaw = std::atan2(cam.direction.y(), cam.direction.x());
        }
    }

    // ---- free camera (the editor's controls, z up) ----

    void freeKeyboard(float dt) {
        ImGuiIO& io = ImGui::GetIO();
        if (io.WantTextInput) return;
        const float d = moveSpeed * dt;
        const Vec3 fwd = cam.direction.normalized();
        const Vec3 right = fwd.cross(cam.up).normalized();
        const Vec3 up = cam.up.normalized();
        if (ImGui::IsKeyDown(ImGuiKey_W)) cam.origin += fwd * d;
        if (ImGui::IsKeyDown(ImGuiKey_S)) cam.origin -= fwd * d;
        if (ImGui::IsKeyDown(ImGuiKey_A)) cam.origin -= right * d;
        if (ImGui::IsKeyDown(ImGuiKey_D)) cam.origin += right * d;
        if (ImGui::IsKeyDown(ImGuiKey_Z)) cam.origin += up * d;
        if (ImGui::IsKeyDown(ImGuiKey_X)) cam.origin -= up * d;
        if (ImGui::IsKeyDown(ImGuiKey_Q)) rotateAroundUp(turnSpeed * dt);
        if (ImGui::IsKeyDown(ImGuiKey_E)) rotateAroundUp(-turnSpeed * dt);
    }

    void rotateAroundUp(float angle) {
        const Eigen::Matrix3f r = Eigen::AngleAxisf(angle, cam.up.normalized()).toRotationMatrix();
        cam.direction = (r * cam.direction).normalized();
    }

    void panCamera(float dx, float dy) {
        const Vec3 fwd = cam.direction.normalized();
        const Vec3 right = fwd.cross(cam.up).normalized();
        const Vec3 up = right.cross(fwd).normalized();
        cam.origin += right * (-dx) + up * dy;
    }

    void beginOrbit() {
        const Vec3 offset = cam.origin - orbitTarget;
        orbitRadius = std::max(offset.norm(), 1e-4f);
        const Vec3 n = offset / orbitRadius;
        orbitElevation = std::asin(std::clamp(n.z(), -1.0f, 1.0f));
        orbitAzimuth = std::atan2(n.y(), n.x());
        orbitInit = true;
    }

    void orbitCamera(float dx, float dy) {
        if (!orbitInit) beginOrbit();
        orbitAzimuth -= dx;
        orbitElevation = std::clamp(orbitElevation + dy, -1.5f, 1.5f);
        const float ce = std::cos(orbitElevation);
        const Vec3 offset(ce * std::cos(orbitAzimuth), ce * std::sin(orbitAzimuth), std::sin(orbitElevation));
        cam.origin = orbitTarget + offset * orbitRadius;
        cam.direction = (-offset).normalized();
        cam.up = Vec3(0, 0, 1);
    }

    // ---- UI ----

    static bool numF(const char* label, float* v, float step = 0.01f) {
        return ImGui::InputFloat(label, v, step, step * 10.0f, "%.3f");
    }
    static bool numI(const char* label, int* v, int step = 1) {
        return ImGui::InputInt(label, v, step, step * 10);
    }

    void drawWalkTab() {
        int mode = (int)cameraMode;
        if (ImGui::RadioButton("Walk camera", &mode, (int)CameraMode::WALK) && cameraMode != CameraMode::WALK) toggleCameraMode();
        ImGui::SameLine();
        if (ImGui::RadioButton("Free camera", &mode, (int)CameraMode::FREE) && cameraMode != CameraMode::FREE) toggleCameraMode();
        ImGui::Text("Position %.2f %.2f %.2f", person.position.x(), person.position.y(), person.position.z());
        numF("Walk speed", &person.walkSpeed, 0.1f);
        numF("Run speed", &person.runSpeed, 0.1f);
        numF("Camera distance (0 = eyes)", &viewDistance, 0.25f);
        viewDistance = std::max(0.0f, viewDistance);
        if (ImGui::Button("Back to start")) {
            person.placeAt(octree, site::obsidian + Vec3(3.0f, -3.0f, 0.0f), passThrough);
        }
        ImGui::SeparatorText("Go to");
        for (const Sight& s : places) {
            if (ImGui::Button(s.name.c_str())) {
                cameraMode = CameraMode::FREE;
                cam.origin = s.from;
                cam.direction = (s.to - s.from).normalized();
            }
            ImGui::SameLine();
        }
        ImGui::NewLine();
        ImGui::SeparatorText("Controls");
        if (cameraMode == CameraMode::WALK) {
            ImGui::TextWrapped("First person. WASD walk, Shift run, Q/E turn. MB3 drag: look around. Scroll out: camera behind the character, back in: the eyes. Tab: free camera.");
        } else {
            ImGui::TextWrapped("WASD move, Z/X up/down, Q/E turn. MB3 drag: pan. Shift+MB3: orbit screen centre. Scroll: forward/back. Tab: walk camera.");
        }
    }

    void strikeLightning() {
        const float turn = std::atan2(cam.direction.y(), cam.direction.x()) + frand(-0.4f, 0.4f), away = frand(60.0f, 400.0f);
        const float x = std::clamp(cam.origin.x() + away * std::cos(turn), -cfg::groundHalf, cfg::groundHalf);
        const float y = std::clamp(cam.origin.y() + away * std::sin(turn), -cfg::groundHalf, cfg::groundHalf);
        boltTo = Vec3(x, y, groundSurface(x, y));
        boltFrom = boltTo + Vec3(frand(-90.0f, 90.0f), frand(-90.0f, 90.0f), 400.0f);
        boltSeconds = 0.0f;
        ++boltSeed;
    }

    void applyExposure() {
        if (adaptiveExposure) octree.setAdaptiveExposure(exposure);
        else octree.setExposure(exposure);
    }

    void drawLightingTab() {
        for (int i = 0; i < (int)passes.size(); ++i) {
            if (ImGui::RadioButton(passes[i].name.c_str(), passIndex == i) && passIndex != i) {
                passIndex = i;
                applyLighting(octree, passes[passIndex], air);
                applyExposure();
            }
        }
        if (ImGui::SliderFloat("Sky brightness", &air.brightness, 0.5f, 6.0f)) octree.setAtmosphere(air);
        if (ImGui::SliderFloat("Haze", &air.haze, 0.0f, 10.0f)) octree.setAtmosphere(air);
        if (ImGui::SliderFloat("Eye adaptation", &air.adaptation, 0.0f, 1.0f)) octree.setAtmosphere(air);
        if (ImGui::Button("Strike lightning")) strikeLightning();
        ImGui::SliderFloat("Lightning brightness", &boltBrightness, 1.0f, 200.0f);
        if (ImGui::Checkbox("Adaptive exposure", &adaptiveExposure)) applyExposure();
        if (ImGui::SliderFloat(adaptiveExposure ? "Least exposure###exposure" : "Exposure###exposure", &exposure, 0.0f, 8.0f)) applyExposure();
        if (ImGui::SliderFloat("Saturation", &saturation, 0.0f, 2.0f)) octree.setSaturation(saturation);
        if (ImGui::SliderFloat("Contrast", &contrast, 0.5f, 2.0f)) octree.setContrast(contrast);
        if (ImGui::SliderFloat("Bloom", &bloom, 0.0f, 0.2f)) octree.setBloom(bloom);
        bool fog = ImGui::SliderFloat("Fog starts at", &fogStart, 0.0f, 5000.0f, "%.0f m");
        fog |= ImGui::SliderFloat("Fog is thickest at", &fogEnd, 10.0f, 15000.0f, "%.0f m");
        if (fog) octree.setDistanceFog(fogStart, fogEnd);
        if (ImGui::SliderFloat("Turn the sky", &skyTurn, -180.0f, 180.0f, "%.1f deg"))
            octree.setSkyRotation(Eigen::Quaternionf(Eigen::AngleAxisf(skyTurn * float(M_PI) / 180.0f, Vec3::UnitY())));
    }

    void drawRenderTab() {
        int m = (int)rs.mode;
        ImGui::RadioButton("Fast (Vulkan)", &m, (int)RenderMode::FAST_VK);
        ImGui::RadioButton("Super Blended (Vulkan)", &m, (int)RenderMode::SUPERBLENDED_VK);
        rs.mode = (RenderMode)m;
        ImGui::Separator();
        numI("Width", &rs.width, 8);
        numI("Height", &rs.height, 8);
        rs.width = std::max(rs.width, 64);
        rs.height = std::max(rs.height, 64);
        numF("FOV", &cam.fov, 1.0f);
        if (rs.mode == RenderMode::SUPERBLENDED_VK) {
            numF("PT scale", &rs.ptScale);
            numI("Samples/pixel", &rs.samplesPerPixel);
            numI("Min samples/pixel", &rs.minSamplesPerPixel);
            numI("Max bounces", &rs.maxBounces);
            if (ImGui::Checkbox("Supersample far", &rs.supersampleFar)) octree.setGuideSupersample(rs.supersampleFar ? 1.0f : 0.0f);
            if (numI("Lighting every N frames", &rs.lightingInterval)) {
                rs.lightingInterval = std::clamp(rs.lightingInterval, 1, 8);
                octree.setLightingInterval(rs.lightingInterval);
            }
            ImGui::Checkbox("Global illumination", &rs.globalIllumination);
            ImGui::Checkbox("Use LOD", &rs.useLod);
        }
        if (numI("World memory MB (0: no limit)", &rs.memoryLimitMB, 1024)) {
            rs.memoryLimitMB = std::max(rs.memoryLimitMB, 0);
            octree.setMemoryLimit(size_t(rs.memoryLimitMB));
        }
        ImGui::Text("World in memory: %zu MB, out to %.0f m", octree.getEstimatedMemoryUsageMB(), octree.getKeepDistance());
        if (numI("Brick memory MB (0: automatic)", &rs.brickMemoryMB, 256)) {
            rs.brickMemoryMB = std::max(rs.brickMemoryMB, 0);
            octree.setBrickMemoryBudget(uint64_t(rs.brickMemoryMB));
        }
        if (numI("Brick load MB per frame (0: all)", &rs.brickLoadMB, 8)) {
            rs.brickLoadMB = std::max(rs.brickLoadMB, 0);
            octree.setBrickLoadLimit(uint64_t(rs.brickLoadMB));
        }
        ImGui::Text("Bricks on the GPU: %.0f MB, %u regions waiting", double(octree.getBrickLoadedBytes()) / 1048576.0, octree.getBrickRegionsWaiting());
        if (rs.brickMemoryMB > 0) {
            const float d = octree.getBrickFullDetailDistance();
            if (std::isinf(d)) ImGui::Text("Full detail everywhere");
            else ImGui::Text("Full detail out to %.0f m", d);
        }
        ImGui::Text("Frame %.1f ms (%.0f fps), submit %.1f ms%s", 1000.0f / std::max(1.0f, ImGui::GetIO().Framerate),
                    ImGui::GetIO().Framerate, frameMs, window && window->vsync() ? ", vsync" : "");
    }

    void drawPanel() {
        // first run only: imgui.ini remembers where the windows were left
        ImGui::SetNextWindowPos(ImVec2(10, 10), ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSize(ImVec2(330, 420), ImGuiCond_FirstUseEver);
        ImGui::Begin("Nature walk");
        if (ImGui::BeginTabBar("tabs")) {
            if (ImGui::BeginTabItem("Walk")) { drawWalkTab(); ImGui::EndTabItem(); }
            if (ImGui::BeginTabItem("Lighting")) { drawLightingTab(); ImGui::EndTabItem(); }
            if (ImGui::BeginTabItem("Render")) { drawRenderTab(); ImGui::EndTabItem(); }
            ImGui::EndTabBar();
        }
        ImGui::End();
    }

    frame renderCurrent() {
        if (rs.mode == RenderMode::SUPERBLENDED_VK) {
            return octree.superBlendedRenderFrameVulkan(cam, rs.height, rs.width, rs.ptScale, frame::colormap::RGB,
                rs.samplesPerPixel, rs.maxBounces, rs.globalIllumination, rs.useLod, rs.minSamplesPerPixel);
        }
        return octree.fastRenderFrameVulkan(cam, rs.height, rs.width);
    }

    void drawViewport() {
        ImGui::SetNextWindowPos(ImVec2(350, 10), ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSize(ImVec2(1240, 740), ImGuiCond_FirstUseEver);
        ImGui::Begin("Viewport");
        const double t0 = glfwGetTime();
        renderCurrent();   // presents on the GPU into the window's display image: nothing comes back
        frameMs = float((glfwGetTime() - t0) * 1000.0);

        const float aspect = float(rs.width) / float(rs.height);
        const float availW = ImGui::GetContentRegionAvail().x;
        const ImTextureID tex = window ? window->displayTexture() : ImTextureID(0);
        if (tex) ImGui::Image(tex, ImVec2(availW, availW / aspect));
        else ImGui::Dummy(ImVec2(availW, availW / aspect));
        handleViewportInput();
        ImGui::End();
    }

    void handleViewportInput() {
        const bool hovered = ImGui::IsItemHovered();
        ImGuiIO& io = ImGui::GetIO();
        if (cameraMode == CameraMode::WALK) {
            if (hovered && io.MouseWheel != 0.0f) {
                viewDistance = std::clamp(viewDistance - io.MouseWheel * 0.5f, 0.0f, 20.0f);
                if (viewDistance < 0.5f && io.MouseWheel > 0.0f) viewDistance = 0.0f;   // snap into the eyes
            }
            if (ImGui::IsMouseDown(ImGuiMouseButton_Middle) && (hovered || orbiting)) {
                orbiting = true;
                viewYaw -= io.MouseDelta.x * lookSpeed;
                viewPitch = std::clamp(viewPitch - io.MouseDelta.y * lookSpeed, -1.4f, 1.4f);
            }
            if (ImGui::IsMouseReleased(ImGuiMouseButton_Middle)) orbiting = false;
            updateWalkCamera();
            return;
        }

        if (hovered && io.MouseWheel != 0.0f) {
            cam.origin += cam.direction.normalized() * io.MouseWheel * (moveSpeed * 0.15f);
            orbitInit = false;
        }
        if (hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Middle) && io.KeyShift) {
            Octree::RayHit hit;
            if (octree.raycastFromCamera(cam, rs.width / 2, rs.height / 2, rs.width, rs.height, hit)) {
                orbitTarget = hit.hitPoint;
            } else {
                orbitTarget = cam.origin + cam.direction.normalized() * 6.0f;
            }
            orbiting = true;
            beginOrbit();
        }
        if (ImGui::IsMouseDown(ImGuiMouseButton_Middle) && (hovered || orbiting)) {
            const ImVec2 dv = io.MouseDelta;
            if (io.KeyShift && orbiting) {
                orbitCamera(dv.x * 0.01f, dv.y * 0.01f);
            } else {
                panCamera(dv.x * (moveSpeed * 0.004f), dv.y * (moveSpeed * 0.004f));
            }
        }
        if (ImGui::IsMouseReleased(ImGuiMouseButton_Middle)) orbiting = false;
    }
};

static void glfwErrorCallback(int error, const char* description) {
    std::fprintf(stderr, "GLFW Error %d: %s\n", error, description);
}

int main() {
    glfwSetErrorCallback(glfwErrorCallback);
    if (!glfwInit()) return 1;
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);   // Vulkan draws the window
    GLFWwindow* window = glfwCreateWindow(1600, 900, "StupidSim Nature Walk", nullptr, nullptr);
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
        WalkUI ui;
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
    FunctionTimer::printStats(FunctionTimer::Mode::ENHANCED);
    return 0;
}
