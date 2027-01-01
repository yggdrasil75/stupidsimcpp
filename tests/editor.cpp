#include <iostream>
#include <vector>
#include <string>
#include <cstring>
#include <cmath>

#include "../eigen/Eigen/Dense"
#include "../util/grid/camera.hpp"
#include "../util/grid/grid3eigen.hpp"
#include "../util/grid/grid3render.cpp"
#include "../util/grid/grid3physics.cpp"
#include "../util/grid/grid3edit.cpp"
#include "../util/timing_decorator.cpp"
#include "../util/human.hpp"
#include "../util/vkwindow.hpp"

using Vec3 = Eigen::Vector3f;
using Grid3 = Grid::Octree<int>;
using Grid::VoxelMat;

static const int ANCHOR_OBJ = 1000000;
static const int SKY_SUN = 1;

enum class RenderMode { FAST_VK, SUPERBLENDED_VK };
enum class PrimType { CUBE, SPHERE, PYRAMID, CYLINDER };

struct RenderSettings {
    RenderMode mode = RenderMode::FAST_VK;
    int width = 640;
    int height = 640;
    float ptScale = 0.5f;
    int samplesPerPixel = 2;
    int minSamplesPerPixel = 1;
    int maxBounces = 4;
    bool globalIllumination = true;
    bool useLod = true;
};

struct LightSettings {
    bool sun = true;
    float sunDirection[3] = {-0.45f, 0.75f, 0.65f};
    float sunColor[3] = {1.0f, 0.96f, 0.89f};
    float sunStrength = 2.2f;
    float sky[3] = {0.53f, 0.81f, 0.92f};
};

struct PrimSettings {
    PrimType type = PrimType::CUBE;
    float voxel = 0.1f;
    float dims[3] = {1.0f, 1.0f, 1.0f};
    float radius = 0.5f;
    float height = 1.0f;
    float baseSize = 1.0f;
    float center[3] = {0.0f, 0.0f, 0.0f};
    float color[3] = {0.7f, 0.7f, 0.7f};
    bool hollow = false;
};

struct MatUI {
    float albedo[3] = {0.7f, 0.7f, 0.7f};
    float emittance = 0.0f;
    float roughness = 1.0f;
    float metallic = 0.0f;
    float transmission = 0.0f;
    float ior = 1.45f;
    float absorption[3] = {0.0f, 0.0f, 0.0f};
    float sheen = 0.0f;
    float translucency = 0.0f;
    float haze = 0.0f;
    bool useSellmeier = false;
    float sellB[3] = {0.0f, 0.0f, 0.0f};
    float sellC[3] = {0.0f, 0.0f, 0.0f};
    int bodyType = 0;
    float mass = 1.0f;
    int role = 0;
    int group = 0;
    bool materialApart = false;
    int materialRole = 0;
    int materialGroup = 0;
};

struct LookUI {
    int group = -1;
    float colorNoise[3] = {0.0f, 0.0f, 0.0f};
    float colorNoiseSize = 0.0f;
    float materialNoise[3] = {0.0f, 0.0f, 0.0f};
    float materialNoiseSize = 0.0f;
    float smoothness = 0.0f;
    float stretch = 1.0f;
    float highlight = 0.0f;
    float grain[3] = {0.0f, 0.0f, 0.0f};
    float subsurface = 0.0f;
    float flicker = 0.0f;
};

class EditorUI {
private:
    Grid3 grid{Vec3(-64,-64,-64),Vec3(64,64,64), "/tmp/editorstore", 8};
    Camera cam;
    RenderSettings rs;
    PrimSettings ps;
    MatUI mat;
    LookUI look;

    LightSettings light;
    ImVec2 lastImageMin{0, 0};
    ImVec2 lastImageSize{0, 0};

    int editObjectId = -1;
    float editRadius = 0.5f;
    int bevelLayers = 1;
    int extrudeLayers = 1;
    int roundPasses = 1;
    float addColor[3] = {0.8f, 0.2f, 0.2f};
    char savePath[256] = "object.bin";

    float moveSpeed = 4.0f;
    float orbitSpeed = 1.5f;

    CreatureDNA charDNA = Anatomy::humanDNA("average");
    int charKind = 0;
    int charLayer = int(Anatomy::Layer::DRESSED);
    bool charSolid = false;
    float charMutation = 0.3f;
    std::mt19937 charRandom{1};
    float charDetail = 0.004f;
    float charCenter[3] = {0.0f, 0.0f, 0.0f};
    int   lastCharCount = 0;

    bool orbiting = false;
    ExactPosition orbitTarget;
    float orbitAzimuth = 0.0f;
    float orbitElevation = 0.0f;
    float orbitRadius = 6.0f;
    bool orbitInit = false;

public:
    EditorUI() {
        grid = Grid3(Vec3(-64, -64, -64), Vec3(64, 64, 64), "/tmp/editorstore", 8);
        grid.insert(0, Vec3(0, 0, 0), true, Vec3(0.9f, 0.9f, 0.2f), 0.1f, true, ANCHOR_OBJ);
        cam.origin = Vec3(0, 2, -6);
        cam.up = Vec3(0, 1, 0);
        cam.fov = 60.0f;
        cam.direction = (Vec3(0, 0, 0) - cam.origin).normalized();
        cam.up = Vec3(0, 1, 0);
        applyLight();
    }

    void renderUI(VulkanWindow& window) {
        handleKeyboardCamera();
        drawToolPanel();
        drawViewport(window);
    }

private:
    using RayHit = Grid3::RayHit;

    void applyLight() {
        grid.removeSkyBody(SKY_SUN);
        grid.setBackgroundColor(Vec3(light.sky[0], light.sky[1], light.sky[2]));
        const Vec3 toSun(light.sunDirection[0], light.sunDirection[1], light.sunDirection[2]);
        if (!light.sun || toSun.norm() < 1e-4f) return;
        grid.addSkyBody(SKY_SUN, toSun.normalized(), Grid::SUN_RADIUS, uint8_t(255.0f * light.sunColor[0]), uint8_t(255.0f * light.sunColor[1]),
                        uint8_t(255.0f * light.sunColor[2]), 255, light.sunStrength);
        grid.bakeSkyBody(SKY_SUN);
    }

    VoxelMat buildMat() const {
        VoxelMat m;
        m.albedo = Vec3(mat.albedo[0], mat.albedo[1], mat.albedo[2]);
        m.emittance = mat.emittance;
        m.roughness = mat.roughness;
        m.metallic = mat.metallic;
        m.transmission = mat.transmission;
        m.ior = mat.ior;
        m.absorption = Vec3(mat.absorption[0], mat.absorption[1], mat.absorption[2]);
        m.sheen = mat.sheen;
        m.translucency = mat.translucency;
        m.haze = mat.haze;
        m.useSellmeier = mat.useSellmeier;
        if (mat.useSellmeier) {
            m.sellB = Grid::v3half(Eigen::half(mat.sellB[0]), Eigen::half(mat.sellB[1]), Eigen::half(mat.sellB[2]));
            m.sellC = Grid::v3half(Eigen::half(mat.sellC[0]), Eigen::half(mat.sellC[1]), Eigen::half(mat.sellC[2]));
        }
        m.bType = (Grid::BodyType)mat.bodyType;
        m.mass = mat.mass;
        m.role = Grid::ColorRole(mat.role);
        m.group = uint8_t(mat.group);
        m.materialApart = mat.materialApart;
        m.materialRole = Grid::ColorRole(mat.materialRole);
        m.materialGroup = uint8_t(mat.materialGroup);
        return m;
    }

    void handleKeyboardCamera() {
        ImGuiIO& io = ImGui::GetIO();
        if (io.WantTextInput) return;
        float dt = io.DeltaTime > 0.0f ? io.DeltaTime : 0.016f;
        float d = moveSpeed * dt;
        Vec3 fwd = cam.direction.normalized();
        Vec3 right = fwd.cross(cam.up).normalized();
        Vec3 up = cam.up.normalized();

        if (ImGui::IsKeyDown(ImGuiKey_W)) cam.origin += fwd * d;
        if (ImGui::IsKeyDown(ImGuiKey_S)) cam.origin -= fwd * d;
        if (ImGui::IsKeyDown(ImGuiKey_A)) cam.origin -= right * d;
        if (ImGui::IsKeyDown(ImGuiKey_D)) cam.origin += right * d;
        if (ImGui::IsKeyDown(ImGuiKey_Z)) cam.origin += up * d;
        if (ImGui::IsKeyDown(ImGuiKey_X)) cam.origin -= up * d;
        if (ImGui::IsKeyDown(ImGuiKey_Q)) rotateAroundUp(orbitSpeed * dt);
        if (ImGui::IsKeyDown(ImGuiKey_E)) rotateAroundUp(-orbitSpeed * dt);
    }

    void rotateAroundUp(float angle) {
        Eigen::Matrix3f r;
        r = Eigen::AngleAxisf(angle, cam.up.normalized());
        cam.direction = (r * cam.direction).normalized();
    }

    void panCamera(float dx, float dy) {
        Vec3 fwd = cam.direction.normalized();
        Vec3 right = fwd.cross(cam.up).normalized();
        Vec3 up = right.cross(fwd).normalized();
        cam.origin += right * (-dx) + up * dy;
    }

    void beginOrbit() {
        Vec3 offset = cam.origin - orbitTarget;
        orbitRadius = offset.norm();
        if (orbitRadius < 1e-4f) orbitRadius = 1e-4f;
        Vec3 n = offset / orbitRadius;
        orbitElevation = std::asin(std::clamp(n.y(), -1.0f, 1.0f));
        orbitAzimuth = std::atan2(n.x(), n.z());
        orbitInit = true;
    }

    void orbitCamera(float dx, float dy) {
        if (!orbitInit) beginOrbit();
        orbitAzimuth += dx;
        orbitElevation += dy;

        float ce = std::cos(orbitElevation);
        float se = std::sin(orbitElevation);
        float ca = std::cos(orbitAzimuth);
        float sa = std::sin(orbitAzimuth);

        Vec3 offset(ce * sa, se, ce * ca);
        cam.origin = orbitTarget + offset * orbitRadius;
        cam.direction = (-offset).normalized();
        Vec3 right(ca, 0.0f, -sa);
        cam.up = right.cross(cam.direction).normalized();
    }

    static bool numF(const char* label, float* v, float step = 0.01f) {
        return ImGui::InputFloat(label, v, step, step * 10.0f, "%.4f");
    }
    static bool numI(const char* label, int* v, int step = 1) {
        return ImGui::InputInt(label, v, step, step * 10);
    }

    void drawMaterialControls() {
        ImGui::ColorEdit3("Albedo", mat.albedo);
        numF("Emittance (chroma mult)", &mat.emittance);
        numF("Roughness", &mat.roughness);
        float gloss = 1.0f - mat.roughness;
        if (numF("Glossiness", &gloss)) mat.roughness = 1.0f - gloss;
        numF("Metallic", &mat.metallic);
        numF("Transmission", &mat.transmission);
        numF("IOR", &mat.ior);
        ImGui::ColorEdit3("Absorption", mat.absorption);
        numF("Sheen", &mat.sheen);
        numF("Translucency", &mat.translucency);
        numF("Haze", &mat.haze);
        ImGui::Checkbox("Use raw Sellmeier B/C", &mat.useSellmeier);
        if (mat.useSellmeier) {
            ImGui::InputFloat3("Sellmeier B", mat.sellB, "%.4f");
            ImGui::InputFloat3("Sellmeier C", mat.sellC, "%.4f");
        }
        const char* bodies[] = {"Static", "Fluid", "Rigid"};
        ImGui::Combo("Body type", &mat.bodyType, bodies, 3);
        numF("Mass", &mat.mass);
        roleControls("Color role", "Color group", mat.role, mat.group);
        ImGui::Checkbox("Material blends apart from color", &mat.materialApart);
        if (mat.materialApart) roleControls("Material role", "Material group", mat.materialRole, mat.materialGroup);
    }

    static void roleControls(const char* roleLabel, const char* groupLabel, int& role, int& group) {
        const char* roles[] = {"Spreads", "Fixed", "Blended"};
        ImGui::Combo(roleLabel, &role, roles, 3);
        ImGui::SliderInt(groupLabel, &group, 0, Grid::COLOR_GROUPS - 1);
    }

    void drawLookTab() {
        numI("Object id", &editObjectId);
        if (editObjectId < 0) {
            ImGui::TextWrapped("Insert or pick an object first.");
            return;
        }
        ImGui::SliderInt("Group (-1: all)", &look.group, -1, Grid::COLOR_GROUPS - 1);
        ImGui::SeparatorText("Noise");
        bool noise = ImGui::SliderFloat3("Color", look.colorNoise, 0.0f, 1.0f);
        noise = numF("Color noise size (m)", &look.colorNoiseSize) || noise;
        if (noise) grid.setObjectNoise(editObjectId, Vec3(look.colorNoise[0], look.colorNoise[1], look.colorNoise[2]), look.colorNoiseSize, look.group);
        noise = ImGui::SliderFloat3("Rough, metal, sheen", look.materialNoise, -1.0f, 1.0f);
        noise = numF("Material noise size (m)", &look.materialNoiseSize) || noise;
        if (noise) grid.setObjectMaterialNoise(editObjectId, Vec3(look.materialNoise[0], look.materialNoise[1], look.materialNoise[2]), look.materialNoiseSize, look.group);
        ImGui::SeparatorText("Grain and strands");
        bool grain = ImGui::SliderFloat("Stretch", &look.stretch, 1.0f, 64.0f, "%.1f", ImGuiSliderFlags_Logarithmic);
        grain = ImGui::SliderFloat("Highlight across", &look.highlight, 0.0f, 1.0f) || grain;
        grain = ImGui::InputFloat3("Direction", look.grain, "%.2f") || grain;
        if (grain) grid.setObjectGrain(editObjectId, look.stretch, look.highlight, Vec3(look.grain[0], look.grain[1], look.grain[2]), look.group);
        ImGui::SeparatorText("Light");
        if (ImGui::SliderFloat("Smooth shading", &look.smoothness, 0.0f, 1.0f)) grid.setObjectSmoothness(editObjectId, look.smoothness);
        if (numF("Light under the surface (m)", &look.subsurface, 0.001f)) grid.setObjectSubsurface(editObjectId, look.subsurface, look.group);
        if (ImGui::SliderFloat("Flicker", &look.flicker, 0.0f, 1.0f)) grid.setObjectFlicker(editObjectId, look.flicker);
    }

    void drawPrimTab() {
        const char* names[] = {"Cube", "Sphere", "Pyramid", "Cylinder"};
        int t = (int)ps.type;
        if (ImGui::Combo("Primitive", &t, names, 4)) ps.type = (PrimType)t;
        numF("Voxel size", &ps.voxel);
        ImGui::InputFloat3("Center", ps.center, "%.3f");
        ImGui::Checkbox("Hollow", &ps.hollow);
        switch (ps.type) {
            case PrimType::CUBE:
                ImGui::InputFloat3("Dimensions", ps.dims, "%.3f");
                break;
            case PrimType::SPHERE:
                numF("Radius", &ps.radius);
                break;
            case PrimType::PYRAMID:
                numF("Base size", &ps.baseSize);
                numF("Height", &ps.height);
                break;
            case PrimType::CYLINDER:
                numF("Radius", &ps.radius);
                numF("Height", &ps.height);
                break;
        }
        ImGui::SeparatorText("Material");
        drawMaterialControls();
        ImGui::Separator();
        if (ImGui::Button("Insert Primitive")) insertPrimitive();
        if (editObjectId >= 0) ImGui::Text("Active object id: %d", editObjectId);
    }

    void insertPrimitive() {
        Vec3 c(ps.center[0], ps.center[1], ps.center[2]);
        VoxelMat m = buildMat();
        int id = -1;
        switch (ps.type) {
            case PrimType::CUBE:
                id = grid.insertCube(c, Vec3(ps.dims[0], ps.dims[1], ps.dims[2]), ps.voxel, m, -1, ps.hollow);
                break;
            case PrimType::SPHERE:
                id = grid.insertSphere(c, ps.radius, ps.voxel, m, -1, ps.hollow);
                break;
            case PrimType::PYRAMID:
                id = grid.insertPyramid(c, ps.baseSize, ps.height, ps.voxel, m, -1, ps.hollow);
                break;
            case PrimType::CYLINDER:
                id = grid.insertCylinder(c, ps.radius, ps.height, ps.voxel, m, -1, ps.hollow);
                break;
        }
        if (id >= 0) editObjectId = id;
    }

    void generateCharacter() {
        Anatomy::removeCreature(grid);
        Anatomy::CreatureBuild how;
        how.layer = Anatomy::Layer(charLayer);
        how.solid = charSolid;
        const Vec3 base(charCenter[0], charCenter[1], charCenter[2]);
        lastCharCount = int(Anatomy::buildCreature(grid, Anatomy::Human(charDNA), base, charDetail, how));
        editObjectId = Anatomy::OID_CREATURE + int(charLayer == int(Anatomy::Layer::SKELETON) ? Anatomy::Tissue::BONE : Anatomy::Tissue::SKIN);
    }

    void drawCharacterTab() {
        const std::vector<std::string>& kinds = Anatomy::humanKinds();
        if (ImGui::BeginCombo("Start from", kinds[charKind].c_str())) {
            for (int i = 0; i < int(kinds.size()); ++i) {
                if (!ImGui::Selectable(kinds[i].c_str(), i == charKind)) continue;
                charKind = i;
                charDNA = Anatomy::humanDNA(kinds[i]);
            }
            ImGui::EndCombo();
        }
        if (Anatomy::isChild(kinds[charKind])) charLayer = int(Anatomy::Layer::DRESSED);
        else ImGui::Combo("Build up to", &charLayer, "Bones\0Muscles\0Fat\0Skin\0Clothes\0");
        ImGui::Checkbox("Solid (filled with its tissues)", &charSolid);
        numF("Voxel size", &charDetail, 0.0005f);
        charDetail = std::max(charDetail, 0.0005f);
        ImGui::InputFloat3("Stands at", charCenter, "%.3f");

        if (ImGui::Button("Build")) generateCharacter();
        ImGui::SameLine();
        if (ImGui::Button("Clear Character")) {
            Anatomy::removeCreature(grid);
            lastCharCount = 0;
        }
        if (lastCharCount > 0) ImGui::Text("Inserted %d voxels (active id %d).", lastCharCount, editObjectId);

        ImGui::SeparatorText("DNA");
        ImGui::SliderFloat("Mutation rate", &charMutation, 0.0f, 1.0f);
        if (ImGui::Button("Mutate")) charDNA.mutate(charMutation, charRandom);
        ImGui::SameLine();
        ImGui::Text("generation %d", charDNA.generation);
        for (const TraitRef& t : charDNA.traits()) ImGui::SliderFloat(t.name, t.value, t.low, t.high);
    }

    void drawToolsTab() {
        ImGui::Text("Active object id");
        numI("##objid", &editObjectId);
        ImGui::Separator();

        ImGui::ColorEdit3("Add color", addColor);
        ImGui::TextWrapped("Left-click viewport: add voxel. Right-click: remove.");
        ImGui::Separator();
        numI("Bevel layers", &bevelLayers);
        if (ImGui::Button("Bevel") && editObjectId >= 0) grid.bevelObject(editObjectId, bevelLayers);
        ImGui::SameLine();
        if (ImGui::Button("Chamfer") && editObjectId >= 0) grid.chamferObject(editObjectId);
        numI("Round passes", &roundPasses);
        if (ImGui::Button("Round") && editObjectId >= 0) grid.roundObject(editObjectId, roundPasses);
        ImGui::SameLine();
        if (ImGui::Button("Fillet") && editObjectId >= 0) grid.filletObject(editObjectId, bevelLayers);

        if (ImGui::Button("Subdivide") && editObjectId >= 0) grid.subdivideObject(editObjectId);
        ImGui::SameLine();
        if (ImGui::Button("Smooth") && editObjectId >= 0) grid.smoothObject(editObjectId);

        ImGui::Separator();
        numI("Extrude layers", &extrudeLayers);
        ImGui::TextWrapped("Middle-click viewport: extrude face.");
        numF("Flatten radius", &editRadius);
        ImGui::TextWrapped("Shift+Left-click viewport: flatten surface.");
    }

    void drawRenderTab() {
        ImGui::Text("Render Mode");
        int m = (int)rs.mode;
        ImGui::RadioButton("Fast (Vulkan)", &m, (int)RenderMode::FAST_VK);
        ImGui::RadioButton("Super Blended (Vulkan)", &m, (int)RenderMode::SUPERBLENDED_VK);
        rs.mode = (RenderMode)m;

        ImGui::Separator();
        numI("Width", &rs.width, 8);
        numI("Height", &rs.height, 8);
        switch (rs.mode) {
            case RenderMode::FAST_VK:
                ImGui::TextDisabled("No extra settings.");
                break;
            case RenderMode::SUPERBLENDED_VK:
                numF("PT scale", &rs.ptScale);
                numI("Samples/pixel", &rs.samplesPerPixel);
                numI("Min samples/pixel", &rs.minSamplesPerPixel);
                numI("Max bounces", &rs.maxBounces);
                ImGui::Checkbox("Global illumination", &rs.globalIllumination);
                ImGui::Checkbox("Use LOD", &rs.useLod);
                break;
        }

        ImGui::SeparatorText("Light");
        bool changed = ImGui::Checkbox("Sun", &light.sun);
        changed |= ImGui::SliderFloat3("Direction to sun", light.sunDirection, -1.0f, 1.0f);
        changed |= ImGui::SliderFloat("Sun strength", &light.sunStrength, 0.0f, 10.0f);
        changed |= ImGui::ColorEdit3("Sun color", light.sunColor);
        changed |= ImGui::ColorEdit3("Sky color", light.sky);
        if (changed) applyLight();
    }

    void drawCameraTab() {
        float pos[3] = {cam.origin.x(), cam.origin.y(), cam.origin.z()};
        if (ImGui::InputFloat3("Position", pos, "%.3f"))
            cam.origin = Vec3(pos[0], pos[1], pos[2]);
        float dir[3] = {cam.direction.x(), cam.direction.y(), cam.direction.z()};
        if (ImGui::InputFloat3("Direction", dir, "%.3f"))
            cam.direction = Vec3(dir[0], dir[1], dir[2]).normalized();
        numF("FOV", &cam.fov, 1.0f);
        numF("Move speed", &moveSpeed, 0.5f);
        numF("Orbit speed", &orbitSpeed, 0.1f);
        if (ImGui::Button("Look at origin"))
            cam.direction = (Vec3(0, 0, 0) - cam.origin).normalized();
        ImGui::SeparatorText("Controls");
        ImGui::TextWrapped("WASD move, Z/X up/down, Q/E orbit-turn. MB3 drag: pan. Shift+MB3: orbit screen center. Scroll: forward/back.");
    }

    void drawFileTab() {
        ImGui::InputText("Path", savePath, sizeof(savePath));
        if (ImGui::Button("Save object") && editObjectId >= 0) grid.saveObject(editObjectId, savePath);
        ImGui::SameLine();
        if (ImGui::Button("Export (drop anchor)")) exportObject();
        if (ImGui::Button("Load object")) {
            int id = grid.loadObject(savePath, Vec3(0, 0, 0), -1);
            if (id >= 0) editObjectId = id;
        }
        ImGui::Separator();
        if (ImGui::Button("Save full scene")) grid.save(savePath);
        ImGui::SameLine();
        if (ImGui::Button("Load full scene")) grid.load(savePath);
    }

    void exportObject() {
        if (editObjectId < 0) return;
        grid.remove(Vec3(0, 0, 0), 0.06f);
        grid.saveObject(editObjectId, savePath);
        grid.insert(0, Vec3(0, 0, 0), true, Vec3(0.9f, 0.9f, 0.2f), 0.1f, true, ANCHOR_OBJ);
    }

    void drawToolPanel() {
        ImGui::Begin("Editor");
        if (ImGui::BeginTabBar("tabs")) {
            if (ImGui::BeginTabItem("Primitives")) { drawPrimTab(); ImGui::EndTabItem(); }
            if (ImGui::BeginTabItem("Look")) { drawLookTab(); ImGui::EndTabItem(); }
            if (ImGui::BeginTabItem("Tools")) { drawToolsTab(); ImGui::EndTabItem(); }
            if (ImGui::BeginTabItem("Character")) { drawCharacterTab(); ImGui::EndTabItem(); }
            if (ImGui::BeginTabItem("Render")) { drawRenderTab(); ImGui::EndTabItem(); }
            if (ImGui::BeginTabItem("Camera")) { drawCameraTab(); ImGui::EndTabItem(); }
            if (ImGui::BeginTabItem("File")) { drawFileTab(); ImGui::EndTabItem(); }
            ImGui::EndTabBar();
        }
        ImGui::End();
    }

    void renderCurrent() {
        if (rs.mode == RenderMode::SUPERBLENDED_VK)
            grid.superBlendedRenderFrameVulkan(cam, rs.height, rs.width, rs.ptScale,
                frame::colormap::RGB, rs.samplesPerPixel, rs.maxBounces, rs.globalIllumination, rs.useLod, rs.minSamplesPerPixel);
        else
            grid.fastRenderFrameVulkan(cam, rs.height, rs.width);
    }

    void drawViewport(VulkanWindow& window) {
        ImGui::Begin("Viewport");
        renderCurrent();

        float aspect = (float)rs.width / (float)rs.height;
        float availW = ImGui::GetContentRegionAvail().x;
        ImVec2 imgSize(availW, availW / aspect);
        lastImageMin = ImGui::GetCursorScreenPos();
        lastImageSize = imgSize;
        const ImTextureID shown = window.displayTexture();
        if (shown) ImGui::Image(shown, imgSize);
        else ImGui::Dummy(imgSize);

        handleViewportInput();
        ImGui::End();
    }

    bool pixelUnderMouse(int& px, int& py) {
        ImVec2 mouse = ImGui::GetIO().MousePos;
        float u = (mouse.x - lastImageMin.x) / lastImageSize.x;
        float v = (mouse.y - lastImageMin.y) / lastImageSize.y;
        if (u < 0.0f || u > 1.0f || v < 0.0f || v > 1.0f) return false;
        px = (int)(u * rs.width);
        py = (int)(v * rs.height);
        return true;
    }

    void handleViewportInput() {
        bool hovered = ImGui::IsItemHovered();
        ImGuiIO& io = ImGui::GetIO();

        if (hovered && io.MouseWheel != 0.0f) {
            cam.origin += cam.direction.normalized() * io.MouseWheel * (moveSpeed * 0.15f);
            orbitInit = false;
        }

        if (hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Middle)) {
            if (io.KeyShift) {
                RayHit hit;
                if (grid.raycastFromCamera(cam, rs.width / 2, rs.height / 2, rs.width, rs.height, hit))
                    orbitTarget = hit.hitPoint;
                else
                    orbitTarget = cam.origin + cam.direction.normalized() * 6.0f;
                orbiting = true;
                beginOrbit();
            }
        }
        if (ImGui::IsMouseDown(ImGuiMouseButton_Middle) && (hovered || orbiting)) {
            ImVec2 dv = io.MouseDelta;
            if (io.KeyShift && orbiting) {
                orbitCamera(dv.x * 0.01f, dv.y * 0.01f);
            } else {
                panCamera(dv.x * (moveSpeed * 0.004f), dv.y * (moveSpeed * 0.004f));
            }
        }
        if (ImGui::IsMouseReleased(ImGuiMouseButton_Middle)) orbiting = false;

        if (!hovered) return;

        int px, py;
        if (!pixelUnderMouse(px, py)) return;
        bool shift = io.KeyShift;
        if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
            if (shift) {
                grid.flattenSurface(cam, px, py, rs.width, rs.height, editRadius);
            } else {
                Vec3 col(addColor[0], addColor[1], addColor[2]);
                grid.addVoxelAtPixel(cam, px, py, rs.width, rs.height, col, editObjectId < 0 ? -2 : editObjectId);
            }
        } else if (ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
            grid.removeVoxelAtPixel(cam, px, py, rs.width, rs.height);
        }
        if (ImGui::IsMouseReleased(ImGuiMouseButton_Middle) && io.MouseDragMaxDistanceSqr[ImGuiMouseButton_Middle] < 9.0f && !shift) {
            grid.extrudeFace(cam, px, py, rs.width, rs.height, extrudeLayers);
        }
    }
};

static void glfw_error_callback(int error, const char* description) {
    fprintf(stderr, "GLFW Error %d: %s\n", error, description);
}

int main() {
    glfwSetErrorCallback(glfw_error_callback);
    if (!glfwInit()) return 1;
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    GLFWwindow* window = glfwCreateWindow(1600, 900, "StupidSim Editor", nullptr, nullptr);
    if (window == nullptr) {
        glfwTerminate();
        return 1;
    }

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGui::GetIO().ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    ImGui::StyleColorsDark();
    VulkanWindow vkWindow;
    if (!vkWindow.init(window)) {
        ImGui::DestroyContext();
        glfwDestroyWindow(window);
        glfwTerminate();
        return 1;
    }

    {
        EditorUI editor;
        while (!glfwWindowShouldClose(window)) {
            glfwPollEvents();
            ImGui_ImplVulkan_NewFrame();
            ImGui_ImplGlfw_NewFrame();
            ImGui::NewFrame();
            editor.renderUI(vkWindow);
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