#include "grid3eigen.hpp"
namespace Grid {

const Vec3 LUMA(0.2126f, 0.7152f, 0.0722f);

struct EmissiveCell {
    uint32_t src;
    uint32_t claimedBy;
};

static bool emissiveSlabMatches(const std::unordered_map<std::array<int64_t, 3>, EmissiveCell, Vec3i64Hash>& lattice,
        const std::vector<GPURenderData>& pts, const std::vector<uint32_t>& cand,
        const GPURenderData& seed, const std::array<int64_t, 3>& base, int64_t spanX, int64_t spanY) {
    for (int64_t dy = 0; dy < spanY; ++dy) {
        for (int64_t dx = 0; dx < spanX; ++dx) {
            auto it = lattice.find({base[0] + dx, base[1] + dy, base[2]});
            if (it == lattice.end() || it->second.claimedBy != INVALID_IDX) return false;
            const GPURenderData& p = pts[cand[it->second.src]];
            if (p.chromaticity != seed.chromaticity) return false;
            if (p.size != seed.size) return false;
            if ((p.extent & ~(EXTENT_STATIC_BIT | EXTENT_REUSE_BIT)) != EXTENT_UNIT) return false;
            if (extentIsStatic(p.extent) != extentIsStatic(seed.extent) || extentIsReusable(p.extent) != extentIsReusable(seed.extent)) return false;
        }
    }
    return true;
}

static void emissiveClaimSlab(std::unordered_map<std::array<int64_t, 3>, EmissiveCell, Vec3i64Hash>& lattice,
        const std::array<int64_t, 3>& base, int64_t spanX, int64_t spanY, uint32_t owner) {
    for (int64_t dy = 0; dy < spanY; ++dy)
        for (int64_t dx = 0; dx < spanX; ++dx)
            lattice[{base[0] + dx, base[1] + dy, base[2]}].claimedBy = owner;
}

static int mergeEmissiveProxies(std::vector<GPURenderData>& points,
                                std::vector<uint32_t>& outLights) {
    outLights.clear();

    std::vector<uint32_t> emissive;
    emissive.reserve(points.size() / 8 + 1);
    float cellSize = 0.0f;
    bool mixedSize = false;
    for (uint32_t i = 0; i < points.size(); ++i) {
        const GPURenderData& p = points[i];
        if (p.chromaticity == 0u) continue;
        if ((p.extent & ~(EXTENT_STATIC_BIT | EXTENT_REUSE_BIT)) != EXTENT_UNIT) {
            outLights.push_back(i);
            continue;
        }
        if (cellSize == 0.0f) cellSize = p.size;
        else if (p.size != cellSize) mixedSize = true;
        emissive.push_back(i);
    }

    if (emissive.size() < 2 || cellSize <= 0.0f || mixedSize) {
        for (uint32_t idx : emissive) outLights.push_back(idx);
        return static_cast<int>(outLights.size());
    }

    Vec3 lo = points[emissive[0]].position;
    for (uint32_t idx : emissive) lo = lo.cwiseMin(points[idx].position);
    const float invCell = 1.0f / cellSize;

    std::unordered_map<std::array<int64_t, 3>, EmissiveCell, Vec3i64Hash> lattice;
    lattice.reserve(emissive.size() * 2);
    std::vector<std::array<int64_t, 3>> coords(emissive.size());
    std::vector<uint32_t> passthrough;

    for (uint32_t i = 0; i < emissive.size(); ++i) {
        const Vec3 rel = (points[emissive[i]].position - lo) * invCell;
        coords[i] = {static_cast<int64_t>(std::llround(rel.x())),
                     static_cast<int64_t>(std::llround(rel.y())),
                     static_cast<int64_t>(std::llround(rel.z()))};
        const Vec3 snapped(static_cast<float>(coords[i][0]),
                           static_cast<float>(coords[i][1]),
                           static_cast<float>(coords[i][2]));
        if ((rel - snapped).cwiseAbs().maxCoeff() > LATTICE_EPS) {
            passthrough.push_back(i);
            continue;
        }
        if (!lattice.emplace(coords[i], EmissiveCell{i, INVALID_IDX}).second) {
            passthrough.push_back(i);
        }
    }

    const int64_t lim = static_cast<int64_t>(EXTENT_MAX);
    std::vector<char> keep(points.size(), 1);

    for (uint32_t i = 0; i < emissive.size(); ++i) {
        auto seedIt = lattice.find(coords[i]);
        if (seedIt == lattice.end() || seedIt->second.src != i) continue;
        if (seedIt->second.claimedBy != INVALID_IDX) continue;

        const uint32_t seedPtIdx = emissive[i];
        const GPURenderData seed = points[seedPtIdx];
        const std::array<int64_t, 3> c = coords[i];
        const uint32_t owner = seedPtIdx;
        seedIt->second.claimedBy = owner;

        int64_t ex = 1, ey = 1, ez = 1;
        while (ex < lim && emissiveSlabMatches(lattice, points, emissive, seed,
                                               {c[0] + ex, c[1], c[2]}, 1, 1)) {
            emissiveClaimSlab(lattice, {c[0] + ex, c[1], c[2]}, 1, 1, owner);
            ex++;
        }
        while (ey < lim && emissiveSlabMatches(lattice, points, emissive, seed,
                                               {c[0], c[1] + ey, c[2]}, ex, 1)) {
            emissiveClaimSlab(lattice, {c[0], c[1] + ey, c[2]}, ex, 1, owner);
            ey++;
        }
        while (ez < lim && emissiveSlabMatches(lattice, points, emissive, seed,
                                               {c[0], c[1], c[2] + ez}, ex, ey)) {
            emissiveClaimSlab(lattice, {c[0], c[1], c[2] + ez}, ex, ey, owner);
            ez++;
        }

        uint32_t packed = packExtent(static_cast<uint32_t>(ex),
                                     static_cast<uint32_t>(ey),
                                     static_cast<uint32_t>(ez));
        packed = extentSetStatic(packed, extentIsStatic(seed.extent));
        packed = extentSetReusable(packed, extentIsReusable(seed.extent));
        points[seedPtIdx].extent = packed;
        outLights.push_back(seedPtIdx);
    }

    for (uint32_t i = 0; i < emissive.size(); ++i) {
        auto it = lattice.find(coords[i]);
        if (it == lattice.end()) continue;
        if (it->second.src != i) continue;
        if (it->second.claimedBy != emissive[i]) keep[emissive[i]] = 0;
    }
    for (uint32_t i : passthrough) outLights.push_back(emissive[i]);

    
    std::vector<uint32_t> remap(points.size(), INVALID_IDX);
    std::vector<GPURenderData> compact;
    compact.reserve(points.size());
    for (uint32_t i = 0; i < points.size(); ++i) {
        if (!keep[i]) continue;
        remap[i] = static_cast<uint32_t>(compact.size());
        compact.push_back(points[i]);
    }
    points.swap(compact);
    for (uint32_t& li : outLights) li = remap[li];

    return static_cast<int>(outLights.size());
}

///@brief Geometry-only products of the render prologue, reused across frames
template<typename T>
static void uploadFogVolumes(GpuContext& vkCtx, GPUCameraData& camData,
                             const std::vector<T>& fogVolumes, const Eigen::Vector3d& view) {
    std::vector<GPUFogVolume> gpuFog;
    gpuFog.reserve(fogVolumes.size());
    for (const auto& fv : fogVolumes) {
        GPUFogVolume g{};
        g.minB = (fv.minB.exact() - view).template cast<float>();
        g.density = fv.density;
        g.maxB = (fv.maxB.exact() - view).template cast<float>();
        g.scatter = srgbToLinear(fv.scatterColor);
        g.absorb = fv.absorption;
        g.anisotropy = fv.anisotropy;
        g.invNoiseScale = fv.noiseScale > 0.0f ? 1.0f / fv.noiseScale : 0.0f;
        g.noiseAmount = fv.noiseAmount;
        g.drift = fv.driftPerFrame;
        g.heightScale = fv.heightScale;
        gpuFog.push_back(g);
    }
    uint32_t cells = 0;
    for (float scale = 1.0f;; scale *= 1.25f) {
        cells = 0;
        for (GPUFogVolume& g : gpuFog) {
            const Vec3 extent = g.maxB - g.minB;
            const float cell = scale * std::min(FOG_GRID_CELL, extent.maxCoeff() / FOG_GRID_MIN_CELLS);
            for (int a = 0; a < 3; ++a)
                g.gridDim[a] = std::clamp(int(std::ceil(extent[a] / cell)), 2, FOG_GRID_MAX_AXIS);
            g.gridOffset = int(cells);
            cells += uint32_t(g.gridDim[0]) * uint32_t(g.gridDim[1]) * uint32_t(g.gridDim[2]);
        }
        if (cells <= FOG_GRID_MAX_CELLS) break;
    }
    uint64_t signature = FNV_OFFSET;
    for (size_t i = 0; i < gpuFog.size(); ++i) {
        const GPUFogVolume& g = gpuFog[i];
        const T& fv = fogVolumes[i];
        const double key[9] = {fv.minB.at(0), fv.minB.at(1), fv.minB.at(2), fv.maxB.at(0), fv.maxB.at(1), fv.maxB.at(2),
                               double(g.gridDim[0]), double(g.gridDim[1]), double(g.gridDim[2])};
        signature = hashBytes(key, sizeof(key), signature);
    }
    vkCtx.updateFogBuffer(gpuFog);
    vkCtx.ensureFogGrid(cells, signature);
    camData.fogVolumeCount = static_cast<int>(gpuFog.size());
    camData.fogGridCells = int(cells);
}

///@brief Path traces the detail pass's pixel list: one sample per listed full-resolution pixel,
///       in tiles that are ranges of list entries
///@param firstCamera First free path tracing camera slot (after the base tiles)
static void runDetailTiles(int width, int height, const GPUCameraData& camTemplate, uint32_t capacity,
                           int maxBounces, uint32_t firstCamera) {
    const uint32_t chunk = std::max<uint32_t>(4096u, uint32_t(vkCtx.tileTarget()));
    const uint32_t tiles = (capacity + chunk - 1u) / chunk;
    vkCtx.ensurePathTraceCameras(firstCamera + tiles);
    for (uint32_t i = 0; i < tiles; ++i) {
        GPUCameraData cd = camTemplate;
        cd.width = width;
        cd.height = height;
        cd.pixelListMode = 1;
        cd.tileOffsetX = int(i * chunk);
        cd.tileOffsetY = 0;
        cd.tileW = int(std::min(chunk, capacity - i * chunk));
        cd.tileH = 1;
        cd.currentSampleOffset = 1;
        cd.dispatchSamples = 1;
        cd.targetSamples = 1;
        vkCtx.setPathTraceCamera(firstCamera + i, cd);
    }
    for (uint32_t i = 0; i < tiles; ++i) {
        const int n = int(std::min(chunk, capacity - i * chunk));
        vkCtx.dispatchWavefront(n, 1, maxBounces, 1, 0, firstCamera + i, false, true);
    }
}

static constexpr float SKY_LUM_CAP = 5.0f;

///@brief Turns the light of each sky cell into the path tracer's sampling distribution
static void skyDistribution(const std::vector<double>& cell, std::vector<float>& out) {
    const double total = std::accumulate(cell.begin(), cell.end(), 0.0);
    out.assign(4 + (SKY_GRID_H + 1) + size_t(SKY_GRID_H) * (SKY_GRID_W + 1), 0.0f);
    out[1] = float(SKY_GRID_W);
    out[2] = float(SKY_GRID_H);
    if (total <= 0.0) return;
    out[0] = 1.0f;
    out[3] = float(total * 0.25);
    float* rowCdf = out.data() + 4;
    float* colCdf = rowCdf + (SKY_GRID_H + 1);
    double run = 0.0;
    for (int cy = 0; cy < SKY_GRID_H; ++cy) {
        double rowSum = 0.0;
        for (int cx = 0; cx < SKY_GRID_W; ++cx) rowSum += cell[size_t(cy) * SKY_GRID_W + cx];
        float* cdf = colCdf + size_t(cy) * (SKY_GRID_W + 1);
        double r = 0.0;
        for (int cx = 0; cx < SKY_GRID_W; ++cx) {
            cdf[cx] = rowSum > 0.0 ? float(r / rowSum) : float(cx) / float(SKY_GRID_W);
            r += cell[size_t(cy) * SKY_GRID_W + cx];
        }
        cdf[SKY_GRID_W] = 1.0f;
        rowCdf[cy] = float(run / total);
        run += rowSum;
    }
    rowCdf[SKY_GRID_H] = 1.0f;
}

///@brief Builds the sky's sampling distribution for the path tracer
///@param sky Linear sky texture, skyW x skyH, as uploaded
///@param bodies Sky bodies; those with irradiance are masked out
///@param out Receives the distribution
static void buildSkyImportance(const std::vector<Eigen::Vector4f>& sky, size_t skyW, size_t skyH,
                               const std::map<int, CelestialBody>& bodies, std::vector<float>& out) {
    TIME_FUNCTION;
    std::vector<double> cell(size_t(SKY_GRID_W) * SKY_GRID_H, 0.0);
    std::vector<Vec3> discDir;
    std::vector<float> discCos;
    for (std::map<int, CelestialBody>::const_iterator it = bodies.begin(); it != bodies.end(); ++it) {
        if (it->second.irradiance <= 0.0f) continue;
        discDir.push_back(it->second.direction);
        discCos.push_back(it->second.cosAngularRadius);
    }
    const double texelArea = (2.0 * M_PI / double(skyW)) * (M_PI / double(skyH));
    if (sky.size() >= skyW * skyH && skyW > 1 && skyH > 1) {
        #pragma omp parallel for schedule(static)
        for (int64_t yi = 0; yi < int64_t(skyH); ++yi) {
            const size_t y = size_t(yi);
            const double lat = (0.5 - (double(y) + 0.5) / double(skyH)) * M_PI;
            const double w = std::cos(lat) * texelArea;
            const int cy = std::min(SKY_GRID_H - 1, int(y * SKY_GRID_H / skyH));
            for (size_t x = 0; x < skyW; ++x) {
                const Eigen::Vector4f& c = sky[y * skyW + x];
                float lum = c.head<3>().dot(LUMA);
                lum = std::min(lum, SKY_LUM_CAP);
                if (lum <= 0.0f) continue;
                if (!discDir.empty()) {
                    const float u = (float(x) + 0.5f) / float(skyW), v = (float(y) + 0.5f) / float(skyH);
                    const float theta = (u - 0.5f) * 2.0f * float(M_PI), phi = (0.5f - v) * float(M_PI);
                    const Vec3 d(std::cos(theta) * std::cos(phi), std::sin(phi), std::sin(theta) * std::cos(phi));
                    bool inDisc = false;
                    for (size_t k = 0; k < discDir.size(); ++k) inDisc |= d.dot(discDir[k]) >= discCos[k];
                    if (inDisc) continue;
                }
                const int cx = std::min(SKY_GRID_W - 1, int(x * SKY_GRID_W / skyW));
                cell[size_t(cy) * SKY_GRID_W + cx] += lum * w;
            }
        }
    }
    skyDistribution(cell, out);
}

template<typename T>
const std::vector<float>& Octree<T>::getSkyImportance() {
    const uint64_t ver = skyboxVersion_.load(std::memory_order_relaxed);
    size_t skyW, skyH;
    const std::vector<Eigen::Vector4f>& sky = getCachedSkyData(skyW, skyH);
    if (!skybox_.air.enabled && (ver != skyImportanceVersion_ || skyImportance_.empty())) {
        buildSkyImportance(sky, skyW, skyH, skybox_.bodies, skyImportance_);
        skyImportanceVersion_ = ver;
    }
    return skyImportance_;
}

template<typename T>
Eigen::Vector2f Octree<T>::groundAnchor(const Camera& cam) const {
    const Eigen::Vector3d at = viewCell_.template cast<double>() * WORLD_CELL + cam.origin.exact();
    const Eigen::Vector2d cells = Eigen::Vector2d(at.dot(skybox_.air.east.template cast<double>()), at.dot(skybox_.air.north.template cast<double>())) / GROUND_CELL;
    return (cells.array() - (cells.array() / GROUND_SIZE).floor() * GROUND_SIZE).matrix().template cast<float>();
}

template<typename T>
void Octree<T>::updateSky(const Camera& cam, size_t& skyW, size_t& skyH) {
    const std::vector<Eigen::Vector4f>& sky = getCachedSkyData(skyW, skyH);
    vkCtx.updateSkyboxBuffer(sky, skyDataId_);
    Atmosphere& air = skybox_.air;
    vkCtx.setAir(air.enabled);
    if (!air.enabled) return;
    constexpr float JUMP = 0.01f;
    std::vector<AtmosphereLight> lights;
    for (std::map<int, CelestialBody>::const_iterator it = skybox_.bodies.begin(); it != skybox_.bodies.end(); ++it)
        if (it->second.irradiance > 0.0f) lights.push_back({skybox_.bodyDirection(it->second), it->second.light()});
    air.place(lights);

    GpuContext::SkyMapPush push{};
    push.skyWidth = int(skyW);
    push.skyHeight = int(skyH);
    push.bodies = int(std::min<size_t>(lights.size(), MAX_SKY_LIGHTS));
    Eigen::Map<Eigen::Vector2f>(push.anchor) = groundAnchor(cam);
    Eigen::Map<Eigen::Vector4f>(push.rotation) = skybox_.skyRotation.coeffs();
    bool same = lights.size() == airLights_.size();
    bool moving = false;
    for (size_t i = 0; same && i < lights.size(); ++i) {
        const float moved = (lights[i].direction - airLights_[i].direction).norm();
        same = lights[i].light == airLights_[i].light && moved < JUMP;
        moving |= moved > 0.0f;
    }
    for (int i = 0; i < push.bodies; ++i) {
        const Vec3& d = lights[i].direction;
        Eigen::Map<Eigen::Vector4f>(push.toBody[i]) << d.dot(air.east), d.dot(air.north), d.dot(air.up), 0.0f;
        Eigen::Map<Eigen::Vector4f>(push.light[i]) << lights[i].light * (air.gain(i) * air.settings.brightness), 0.0f;
    }
    if (!same) vkCtx.airFresh = true;
    airLights_ = lights;
    vkCtx.recordSkyMap(push, air, moving);
}

static void fillSkyLights(const Skybox& sky, GPUCameraData& camData) {
    camData.skyLightCount = 0;
    size_t lit = 0;
    for (std::map<int, CelestialBody>::const_iterator it = sky.bodies.begin(); it != sky.bodies.end(); ++it) {
        const CelestialBody& body = it->second;
        if (body.irradiance <= 0.0f) continue;
        const size_t index = lit++;
        if (camData.skyLightCount >= MAX_SKY_LIGHTS || sky.bodyHasSet(body)) continue;
        const Vec3 dir = sky.bodyDirection(body);
        Vec3 light = body.light(), disc = srgbToLinear(Vec3(body.r, body.g, body.b) / 255.0f * (body.emittance / 255.0f));
        if (sky.air.enabled) {
            const Vec3 through = sky.air.directLight(index, dir, body.angularRadius);
            light = light.cwiseProduct(through);
            if (light.maxCoeff() < 1e-6f) continue;
            disc = disc.cwiseProduct(through) / through.maxCoeff();
        }
        const bool shines = body.emittance == 255;
        if (shines) disc = light / (float(M_PI) * std::pow(std::sin(body.angularRadius), 2.0f));
        const int i = camData.skyLightCount++;
        Eigen::Map<Eigen::Vector4f>(camData.skyLightDir[i]) << dir, body.cosAngularRadius;
        Eigen::Map<Vec3>(camData.skyLightE[i]) = light;
        Eigen::Map<Eigen::Vector4f>(camData.skyLightDisc[i]) << disc, shines ? -1.0f : body.face;
    }
    Eigen::Map<Eigen::Vector4f>(camData.skyRotation) = sky.skyRotation.coeffs();
    camData.skyEast[3] = vkCtx.brightest();
    if (sky.air.enabled) {
        Eigen::Map<Eigen::Vector4f>(camData.skyUp) << sky.air.up, sky.air.horizon;
        Eigen::Map<Vec3>(camData.skyEast) = sky.air.east;
        camData.skylight = sky.air.skyIrradiance / float(M_PI);
    } else {
        Eigen::Map<Eigen::Vector4f>(camData.skyImpRotation) = sky.skyRotation.coeffs();
    }
}

///@brief Path traces the low-resolution frame in tiles. Every tile reads its own camera
///       record, so the tiles go to the GPU back to back without waiting.
///@param width Path tracing width in pixels
///@param height Path tracing height in pixels
///@param camTemplate Camera data; tile fields are filled in per tile
///@param samplesPerPixel Samples per pixel
///@param maxBounces Maximum bounces per path
///@param sampleOffset First global sample index
static void runWavefrontTiles(int width, int height, const GPUCameraData& camTemplate,
                              int samplesPerPixel, int maxBounces, int sampleOffset) {
    using Tile = Eigen::Matrix<int, 4, 1>;
    vkCtx.probeTileTarget(camTemplate);
    const std::vector<Tile> tiles = buildTiles(width, height, vkCtx.tileTarget());
    vkCtx.ensurePathTraceCameras(uint32_t(tiles.size()) + 1);
    for (size_t i = 0; i < tiles.size(); ++i) {
        const Tile& t = tiles[i];
        GPUCameraData cd = camTemplate;
        cd.tileOffsetX = t.x();
        cd.tileOffsetY = t.y();
        cd.tileW = t.z();
        cd.tileH = t.w();
        cd.currentSampleOffset = sampleOffset;
        cd.dispatchSamples = samplesPerPixel;
        vkCtx.setPathTraceCamera(uint32_t(i) + 1, cd);
    }
    for (size_t i = 0; i < tiles.size(); ++i) {
        vkCtx.dispatchWavefront(tiles[i].z(), tiles[i].w(), maxBounces, samplesPerPixel, 0, uint32_t(i) + 1, false);
    }
}

///@brief Builds a frame from presented 8-bit sRGB RGB bytes, adopting them when the frame is RGB
static frame frameFromPresented(const uint8_t* rgb, int width, int height, frame::colormap format) {
    frame outFrame(width, height, format);
    if (!rgb) return frame();
    std::vector<uint8_t> bytes(rgb, rgb + size_t(width) * size_t(height) * 3);
    if (format == frame::colormap::RGB) outFrame.setData(std::move(bytes));
    else outFrame.setData(bytes, frame::colormap::RGB);
    return outFrame;
}

template<typename T>
static frame collectFinalOut(InFlightFrame& pending) {
    if (!pending.pending) return frame();
    pending.pending = false;
    if (vkCtx.displayDirect) return frame();
    vkCtx.awaitSlot(pending.postSlot);
    std::vector<uint8_t> rgb;
    if (!vkCtx.readPackedFrame(pending.postSlot, rgb)) return frame();
    if (pending.colorformat == frame::colormap::RGB) return frame(pending.width, pending.height, pending.colorformat, std::move(rgb));
    frame outFrame(pending.width, pending.height, pending.colorformat);
    outFrame.setData(rgb, frame::colormap::RGB);
    return outFrame;
}


template<typename T>
Camera Octree<T>::enterView(const Camera& camera) {
    constexpr double REACH = 0.75 * WORLD_CELL;
    Camera cam = camera;
    Eigen::Vector3d at = camera.origin.exact() - viewCell_.template cast<double>() * WORLD_CELL;
    if (at.cwiseAbs().maxCoeff() > REACH) {
        const Eigen::Vector3i by = (at / WORLD_CELL).array().round().matrix().template cast<int>();
        const Eigen::Vector3d meters = by.template cast<double>() * WORLD_CELL;
        viewCell_ += by;
        at -= meters;
        historyCamera_.origin -= meters.template cast<float>();
        vkCtx.shiftHistory(meters.template cast<float>());
        viewMoved_ = true;
    }
    cam.origin = at.template cast<float>();
    return cam;
}

template<typename T>
InFlightFrame Octree<T>::beginFastRenderFrameVulkan(const Camera& camera, int height, int width, frame::colormap colorformat) {
    TIME_FUNCTION;
    vkCtx.init();
    const Camera cam = enterView(camera);
    updateStreaming(camera);
    vkCtx.beginFrame();
    int emissiveCount = 0;
    const Eigen::AlignedBox3f scene = prepareBrickFrame(cam, emissiveCount);
    const bool fog = farthest(cam, scene) > fogStart();
    // distant bricks trace at coarser levels once a pixel covers two or more voxels
    vkCtx.setBrickLod(2.0f * std::tan(cam.fovRad() * 0.5f) / float(height), BRICK_LOD_LEVELS);
    selectRegions(cam);
    updateBrickRadianceVolume(cam, scene.min(), scene.max());

    size_t skyW, skyH;
    updateSky(cam, skyW, skyH);
    float aspect = static_cast<float>(width) / height;
    float tanHalfFov = tan(cam.fovRad() * 0.5f);
    float invFogRange = 1.0f / std::max(0.001f, fogEnd() - fogStart());
    Vec3 camBasisRight_, camBasisUp_, camBasisFwd_;
    cam.orthonormalBasis(camBasisRight_, camBasisUp_, camBasisFwd_);
    GPUCameraData camData = {
        cam.origin, fogStart(), camBasisFwd_, invLodf, camBasisUp_, 0.1f, camBasisRight_, rayLength(cam, scene),
        srgbToLinear(skylight_), tanHalfFov * aspect, srgbToLinear(backgroundColor_), tanHalfFov,
        width, height, 1, 1, invFogRange, frameCounter_++, (int)skyW, (int)skyH, 0, 1, 0,
        0, (uint32_t)brickLightPoints_.size(), 0, 0, emissiveCount, 1
    };
    size_t outSize = width * height * 5 * sizeof(float);
    fillSkyLights(skybox_, camData);
    vkCtx.updateCommonBuffers(outSize, camData);
    vkCtx.updateCameraData(camData);

    InFlightFrame pending;
    pending.width = width;
    pending.height = height;
    pending.outSize = outSize;
    pending.colorformat = colorformat;
    pending.pending = true;
    pending.slot = vkCtx.submitFastFullFrame(width, height, fog);
    return pending;
}

template<typename T>
frame Octree<T>::endFastRenderFrameVulkan(InFlightFrame& pending) {
    TIME_FUNCTION;
    if (!pending.pending) return frame();

    pending.pending = false;
    if (!vkCtx.displayDirect) vkCtx.awaitSlot(pending.slot);
    vkCtx.collectGpuTimers();
    if (vkCtx.displayDirect) return frame();
    return frameFromPresented(vkCtx.readbackSlot(pending.slot), pending.width, pending.height, pending.colorformat);
}

template<typename T>
frame Octree<T>::fastRenderFrameVulkan(const Camera& cam, int height, int width, frame::colormap colorformat) {
    InFlightFrame pending = beginFastRenderFrameVulkan(cam, height, width, colorformat);
    return endFastRenderFrameVulkan(pending);
}

///@brief Order emissive proxy indices by radiant power so pickLight's best-first scan works
static void sortLightsByPower(const std::vector<GPURenderData>& points,
                              std::vector<uint32_t>& lights) {
    struct LightRef { float power; uint32_t idx; };
    std::vector<LightRef> lightRefs;
    lightRefs.reserve(lights.size());
    for (uint32_t li : lights) {
        const GPURenderData& p = points[li];
        Vec3 ext = unpackExtent(p.extent);
        float s2 = p.size * p.size;
        float fxy = ext.x() * ext.y(), fyz = ext.y() * ext.z(), fxz = ext.x() * ext.z();
        float faceCells = std::max(fxy, std::max(fyz, fxz));
        Vec3 emit = unpackRGB9E5(p.chromaticity);
        float cr = float(p.color & 0xFFu) / 255.0f;
        float cg = float((p.color >> 8) & 0xFFu) / 255.0f;
        float cb = float((p.color >> 16) & 0xFFu) / 255.0f;
        float lum = emit.cwiseProduct(Vec3(cr,cg,cb)).dot(LUMA);
        lightRefs.push_back({lum * s2 * faceCells, li});
    }
    std::sort(lightRefs.begin(), lightRefs.end(),
              [](const LightRef& a, const LightRef& b) { return a.power > b.power; });
    for (size_t k = 0; k < lightRefs.size(); ++k) lights[k] = lightRefs[k].idx;
}

template<typename T>
void Octree<T>::resetTemporalHistory() {
    vkCtx.resetSVGF();
}

///@brief Drops the temporal history when this frame cannot reuse the last one: the camera jumped,
///       turned sharply or changed its field of view, or the lighting was edited abruptly
///@return Whether this frame cut
template<typename T>
bool Octree<T>::detectHistoryCut(const Camera& cam) {
    const uint64_t lighting = lightingCutVersion_.load(std::memory_order_relaxed);
    bool cut = !historyCameraValid_ || lighting != historyLightingVersion_;
    if (!cut) {
        const float moved = (cam.origin - historyCamera_.origin).norm();
        const float turn = cam.direction.normalized().dot(historyCamera_.direction.normalized());
        cut = moved > cutDistance_ || turn < cutCosAngle_ || std::abs(cam.fov - historyCamera_.fov) > 5.0f;
    }
    if (cut) vkCtx.resetSVGF();
    if (lighting != historyLightingVersion_) {
        vkCtx.clearWorldCache();
        lightsFrame_ = frameCounter_ + 1;
    }
    historyCamera_ = cam;
    historyCameraValid_ = true;
    historyLightingVersion_ = lighting;
    return cut;
}

static void addBoltParts(std::vector<std::array<Eigen::Vector4f, 2>>& parts, const Vec3& from, const Vec3& to, int levels, float radius, float brightness, std::mt19937& rng) {
    constexpr float BEND = 0.11f;
    constexpr float CALMER = 0.55f;
    std::uniform_real_distribution<float> either(-1.0f, 1.0f);
    std::vector<Vec3> points{from, to};
    float bend = BEND * (to - from).norm();
    for (int level = 0; level < levels; ++level, bend *= CALMER) {
        std::vector<Vec3> finer{points[0]};
        for (size_t i = 1; i < points.size(); ++i) {
            finer.push_back(0.5f * (points[i - 1] + points[i]) + bend * Vec3(either(rng), either(rng), either(rng)));
            finer.push_back(points[i]);
        }
        points = std::move(finer);
    }
    for (size_t i = 1; i < points.size(); ++i) {
        std::array<Eigen::Vector4f, 2>& part = parts.emplace_back();
        part[0] << points[i - 1], radius;
        part[1] << points[i], brightness;
    }
}

template<typename T>
void Octree<T>::makeBolt() {
    constexpr int LEVELS = 5, BRANCH_LEVELS = 3, BRANCHES = 6;
    constexpr float RADIUS = 0.15f, BRANCH_RADIUS = 0.07f, BRANCH_BRIGHTNESS = 0.4f;
    std::mt19937 rng(bolt_.seed);
    std::uniform_real_distribution<float> share(0.0f, 1.0f), either(-1.0f, 1.0f);
    const Vec3 whole = bolt_.to - bolt_.from;
    bolt_.parts.clear();
    addBoltParts(bolt_.parts, Vec3::Zero(), whole, LEVELS, RADIUS, 1.0f, rng);
    bolt_.mainParts = bolt_.parts.size();
    for (int i = 0; i < BRANCHES; ++i) {
        const float at = 0.1f + 0.7f * share(rng);
        const Vec3 from = bolt_.parts[size_t(at * float(bolt_.mainParts))][0].template head<3>();
        const Vec3 along = whole.normalized() + 0.7f * Vec3(either(rng), either(rng), either(rng));
        addBoltParts(bolt_.parts, from, from + along * (whole.norm() * (1.0f - at) * (0.25f + 0.4f * share(rng))), BRANCH_LEVELS, BRANCH_RADIUS, BRANCH_BRIGHTNESS, rng);
    }
}

template<typename T>
void Octree<T>::uploadBolt(const Camera& cam) {
    constexpr float MEASURED_AT = 100.0f, SKY_NEAREST = 200.0f, SKY_SHARE = 0.15f;
    const Vec3 COLOR(0.80f, 0.87f, 1.0f);
    vkCtx.lightning = bolt_.brightness > 0.0f;
    if (!vkCtx.lightning) return;
    const Vec3 from = (bolt_.from.exact() - viewCell_.template cast<double>() * WORLD_CELL).template cast<float>();
    const Vec3 toward = from + 0.5f * (bolt_.to - bolt_.from) - cam.origin;
    const Vec3 light = COLOR * (bolt_.brightness * MEASURED_AT * MEASURED_AT / float(M_PI));
    std::vector<Eigen::Vector4f> data(4, Eigen::Vector4f::Zero());
    data[0] << light, float(bolt_.parts.size());
    data[1] << COLOR * bolt_.brightness, float(bolt_.mainParts);
    data[2] << light * (SKY_SHARE / std::max(toward.squaredNorm(), SKY_NEAREST * SKY_NEAREST)), 0.0f;
    data[3] << toward.normalized(), 0.0f;
    for (const std::array<Eigen::Vector4f, 2>& part : bolt_.parts)
        for (Eigen::Vector4f end : part) {
            end.template head<3>() += from;
            data.push_back(end);
        }
    vkCtx.uploadVector(vkCtx.boltBuffer, data);
}

template<typename T>
InFlightFrame Octree<T>::beginSuperBlendedRenderFrameVulkan(const Camera& camera, int height, int width, float ptScale,
                frame::colormap colorformat, int samplesPerPixel, int maxBounces, bool globalIllumination,
                bool useLod, int minSamplesPerPixel) {
    TIME_FUNCTION;
    vkCtx.init();
    const Camera cam = enterView(camera);
    updateStreaming(camera);
    vkCtx.beginFrame();
    const bool historyCut = detectHistoryCut(cam);
    Vec3 globalMin, globalMax;
    int emissiveCount = 0;
    prepareWavefrontScene(globalMin, globalMax, emissiveCount);
    const Eigen::AlignedBox3f scene(globalMin, globalMax);
    const bool fog = farthest(cam, scene) > fogStart();

    float aspect = static_cast<float>(width) / height;
    float fovRad = cam.fovRad();
    float tanHalfFov = tan(fovRad * 0.5f);
    float invFogRange = 1.0f / std::max(0.001f, fogEnd() - fogStart());

    size_t skyW, skyH;
    updateSky(cam, skyW, skyH);
    if (!skybox_.air.enabled) vkCtx.updateSkyImportance(getSkyImportance());
    if (std::exchange(litSkyVersion_, skyboxVersion_.load()) != skyboxVersion_ || lightsFrame_ > frameCounter_) vkCtx.lightingFrame = frameCounter_ + 1;

    int lowW = std::max(1, static_cast<int>(width * ptScale));
    int lowH = std::max(1, static_cast<int>(height * ptScale));

    Vec3 camBasisRight_, camBasisUp_, camBasisFwd_;
    cam.orthonormalBasis(camBasisRight_, camBasisUp_, camBasisFwd_);
    GPUCameraData guideCamData = {
        cam.origin, fogStart(), camBasisFwd_, invLodf, camBasisUp_, 0.1f, camBasisRight_, rayLength(cam, scene),
        srgbToLinear(skylight_), tanHalfFov * aspect, srgbToLinear(backgroundColor_), tanHalfFov,
        width, height, 1, useLod ? 1 : 0, invFogRange, frameCounter_, (int)skyW, (int)skyH, 0, 1, 2,
        0, (uint32_t)brickLightPoints_.size(), 0, 0, emissiveCount, 1
    };
    fillSkyLights(skybox_, guideCamData);
    guideCamData.viewOrigin = viewCell_.template cast<float>() * float(WORLD_CELL);
    guideCamData.fogVolumeCount = int(fogVolumes_.size());   // uploaded below, before the guide runs

    vkCtx.updateCameraData(guideCamData);
    vkCtx.setBrickLod(2.0f * tanHalfFov / float(height), useLod ? BRICK_LOD_LEVELS : 0u);
    selectRegions(cam);
    const int minS = std::clamp(minSamplesPerPixel, 1, samplesPerPixel);

    GPUCameraData pbrCamData = {
        cam.origin, fogStart(), camBasisFwd_, invLodf, camBasisUp_, 0.1f, camBasisRight_, rayLength(cam, scene),
        srgbToLinear(skylight_), tanHalfFov * aspect, srgbToLinear(backgroundColor_), tanHalfFov,
        lowW, lowH, maxBounces, useLod ? 1 : 0, invFogRange, frameCounter_++,
        (int)skyW, (int)skyH, 0, 0, globalIllumination ? 1 : 0,
        0, (uint32_t)brickLightPoints_.size(), 0, 0, emissiveCount, samplesPerPixel
    };

    const size_t pbrOutSize = size_t(lowW) * size_t(lowH) * 5 * sizeof(float);

    if (phys_gravity.norm() > 0.0f) vkCtx.skyward = -phys_gravity.normalized();
    pbrCamData.wcEnabled = globalIllumination ? 1 : 0;
    pbrCamData.viewOrigin = guideCamData.viewOrigin;
    pbrCamData.wcCapacity = vkCtx.lightMemorySlots();
    pbrCamData.wcFrame = frameCounter_;
    pbrCamData.wcMaxAge = std::max(WC_MAX_AGE, int(pbrCamData.wcFrame - lightsFrame_));
    pbrCamData.guideWidth = width;
    pbrCamData.guideHeight = height;

    Vec3 ddgiOrigin, ddgiSpacing;
    Eigen::Vector3i ddgiScroll;
    placeProbeGrid(cam, globalMin, globalMax, giProbeSpacing_, ddgiOrigin, ddgiSpacing, ddgiScroll);
    pbrCamData.ddgiEnabled = (globalIllumination) ? 1.0f : 0.0f;
    pbrCamData.ddgiOrigin = ddgiOrigin;
    pbrCamData.ddgiSpacing = ddgiSpacing;
    if (globalIllumination) placeFineProbes(cam, pbrCamData);
    pbrCamData.ddgiScrollX = ddgiScroll.x();
    pbrCamData.ddgiScrollY = ddgiScroll.y();
    pbrCamData.ddgiScrollZ = ddgiScroll.z();
    pbrCamData.ddgiNormalBias = DDGI_NORMAL_BIAS * ddgiSpacing.minCoeff();
    pbrCamData.ddgiProbesX = DDGI_PROBES_X;
    pbrCamData.ddgiProbesY = DDGI_PROBES_Y;
    pbrCamData.ddgiProbesZ = DDGI_PROBES_Z;
    pbrCamData.ddgiIrrRes = DDGI_IRR_RES;
    pbrCamData.ddgiDepthRes = DDGI_DEPTH_RES;
    pbrCamData.ddgiDepthSharpness = DDGI_DEPTH_SHARPNESS;

    vkCtx.collectGpuTimers();
    uploadFogVolumes(vkCtx, pbrCamData, fogVolumes_, viewCell_.template cast<double>() * WORLD_CELL);
    fillSkyLights(skybox_, pbrCamData);
    {
        float skyE = 0.0f;
        for (int i = 0; i < pbrCamData.skyLightCount; ++i)
            skyE += 0.2126f * pbrCamData.skyLightE[i][0] + 0.7152f * pbrCamData.skyLightE[i][1] + 0.0722f * pbrCamData.skyLightE[i][2];
        updateLightGrid(skyE, globalMin, globalMax);
    }
    vkCtx.updateCommonBuffers(pbrOutSize, pbrCamData);
    vkCtx.setPathTraceCamera(0, pbrCamData);

    vkCtx.ensureReservoirs(pbrCamData.wcCapacity);
    vkCtx.ensureWorldCache(pbrCamData.wcCapacity);
    vkCtx.ensureDDGIBuffers(uint32_t(DDGI_PROBE_GRIDS * DDGI_PROBES_X * DDGI_PROBES_Y * DDGI_PROBES_Z));
    uploadBolt(cam);
    vkCtx.recordGuide(width, height);
    vkCtx.writeWavefrontDescriptors();

    const bool traceLighting = lightingInterval_ <= 1 || historyCut || framesSinceLighting_ + 1 >= lightingInterval_
                               || lowW != lightingLowW_ || lowH != lightingLowH_;
    if (traceLighting) {
        framesSinceLighting_ = 0;
        lightingLowW_ = lowW;
        lightingLowH_ = lowH;
    } else {
        ++framesSinceLighting_;
        vkCtx.detailActive = false;
        vkCtx.dispatchBlend(width, height, lowW, lowH, ptScale, 1, pbrCamData, true, true);
        InFlightFrame pending;
        pending.width = width;
        pending.height = height;
        pending.colorformat = colorformat;
        pending.pending = true;
        pending.postSlot = vkCtx.frameSlot;
        return pending;
    }

    if (globalIllumination) vkCtx.dispatchDDGIUpdate(uint32_t((pbrCamData.ddgiFineEnabled != 0.0f ? DDGI_PROBE_GRIDS : 1) * DDGI_PROBES_X * DDGI_PROBES_Y * DDGI_PROBES_Z));
    vkCtx.dispatchFogLight(uint32_t(pbrCamData.fogGridCells));
    if (historyCut || !fog) vkCtx.farViewFrames = 0;
    if (historyCut) vkCtx.exposureFresh = true;
    if (fog) vkCtx.recordFarView(vkCtx.farViewPipe, vkCtx.wfLayout, 1);
    if (skybox_.air.enabled) {
        vkCtx.groundFresh |= historyCut;
        vkCtx.recordGround(groundAnchor(cam));
    }

    vkCtx.detailActive = false;
    const int reach = std::max(1, int(std::ceil(float(width) / float(lowW))));
    const uint32_t detailCapacity = vkCtx.planDetail(width, height, reach, detailSamples_);
    vkCtx.planSamplesOnGpu(width, height, lowW, lowH, samplesPerPixel, minS, detailCapacity > 0);

    runWavefrontTiles(lowW, lowH, pbrCamData, samplesPerPixel, maxBounces, 1);
    if (detailCapacity > 0) {
        const uint32_t baseTiles = uint32_t(buildTiles(lowW, lowH, vkCtx.tileTarget()).size());
        runDetailTiles(width, height, pbrCamData, detailCapacity, maxBounces, baseTiles + 1u);
        vkCtx.accumulateDetail(width, height, pbrCamData);
    }

    if (!vkCtx.svgfEnabled || !vkCtx.submitSVGF(lowW, lowH, samplesPerPixel, pbrCamData, false)) {
        vkCtx.dispatchSmoothPasses(lowW, lowH, samplesPerPixel, 2, false);
    }
    vkCtx.ensureLowResBuffer(pbrOutSize);
    vkCtx.recordCopy(vkCtx.outBuffer, vkCtx.lowResOutBuffer, pbrOutSize);

    vkCtx.dispatchBlend(width, height, lowW, lowH, ptScale, 1, pbrCamData, true);

    InFlightFrame pending;
    pending.width = width;
    pending.height = height;
    pending.colorformat = colorformat;
    pending.pending = true;
    pending.postSlot = vkCtx.frameSlot;
    return pending;
}

template<typename T>
frame Octree<T>::endSuperBlendedRenderFrameVulkan(InFlightFrame& pending) {
    TIME_FUNCTION;
    return collectFinalOut<T>(pending);
}

template<typename T>
frame Octree<T>::superBlendedRenderFrameVulkan(const Camera& cam, int height, int width, float ptScale,
                frame::colormap colorformat, int samplesPerPixel, int maxBounces, bool globalIllumination,
                bool useLod, int minSamplesPerPixel) {
    InFlightFrame pending = beginSuperBlendedRenderFrameVulkan(cam, height, width, ptScale, colorformat,
                                samplesPerPixel, maxBounces, globalIllumination, useLod, minSamplesPerPixel);
    return endSuperBlendedRenderFrameVulkan(pending);
}


template<typename T>
bool Octree<T>::finishPalette(BrickGPUData& g) {
    bool changed = false;
    vkCtx.surfaceEffects = false;
    for (const std::pair<const int, BrickPaletteRange>& at : g.paletteRanges) {
        BrickObject& obj = brickWorld_.objects.at(at.first);
        const std::shared_ptr<GridObject> object = getObject(at.first);
        std::vector<GPUMaterial> all(1, gpuMaterial(RenderMaterial()));
        std::array<bool, 256> hazy{};
        uint32_t hazyGroups = 0;
        if (object) {
            s_lock lock(object->objMutex);
            all.resize(std::max<size_t>(object->renderMaterials.size(), 1), all[0]);
            for (size_t i = 0; i < object->renderMaterials.size(); ++i) {
                all[i] = gpuMaterial(object->renderMaterials[i]);
                hazy[i] = object->renderMaterials[i].haze > 0.0f;
            }
        }
        const std::vector<GPUMaterial> before = std::exchange(obj.materials, {});
        const uint32_t finest = packNoise(Vec3::Zero(), obj.voxelSize) & 0xFF000000u;
        std::array<float, COLOR_GROUPS> smoothest, shiniest;
        smoothest.fill(1.0f);
        shiniest.fill(0.0f);
        for (size_t i = 1; i < obj.palette.size(); ++i) {
            if (obj.palette[i] == PaletteEntry{}) continue;
            const uint32_t props = all[obj.palette[i].renderMatIdx].materialProps;
            const int group = materialGroupOf(obj.palette[i].flags);
            if (hazy[obj.palette[i].renderMatIdx] && materialRoleOf(obj.palette[i].flags) == ColorRole::BLENDED) hazyGroups |= 1u << group;
            smoothest[group] = std::min(smoothest[group], float(props & 0xFFu) / 255.0f);
            shiniest[group] = std::max(shiniest[group], float((props >> 8) & 0xFFu) / 255.0f);
        }
        for (int group = 0; group < COLOR_GROUPS; ++group) {
            const uint32_t color = obj.noise[group], material = obj.materialNoise[group];
            g.palette[at.second.noiseAt(group)] = color >> 24 ? color : color | finest;
            g.palette[at.second.noiseAt(COLOR_GROUPS + group)] = material;
            g.palette[at.second.noiseAt(2 * COLOR_GROUPS + group)] = obj.effects[group];
            vkCtx.surfaceEffects = vkCtx.surfaceEffects || (obj.effects[group] >> EFFECT_FLICKER == 0u && obj.effects[group] >> EFFECT_SUBSURFACE != 0u);
        }
        obj.materialOf.assign(obj.palette.size(), 0u);
        for (size_t i = 1; i < obj.palette.size(); ++i) {
            const PaletteEntry& p = obj.palette[i];
            if (p == PaletteEntry{}) continue;
            const GPUMaterial m = all[p.renderMatIdx];
            uint32_t flags = p.flags & ~uint32_t(PALETTE_FLAG_REUSE);
            if (m.chromaticity != 0u) flags &= ~uint32_t(COLOR_BITS | MATERIAL_BITS);
            const int group = materialGroupOf(flags);
            const uint32_t noise = obj.materialNoise[group];
            const bool blends = materialRoleOf(flags) == ColorRole::BLENDED;
            const float rough = (blends ? smoothest[group] : float(m.materialProps & 0xFFu) / 255.0f) - std::abs(float(int8_t(noise))) / 127.0f;
            const float metal = (blends ? shiniest[group] : float((m.materialProps >> 8) & 0xFFu) / 255.0f) + std::abs(float(int8_t(noise >> 8))) / 127.0f;
            if ((flags & PALETTE_FLAG_STATIC) && (p.colorRGBA8 >> 24) >= 242u && rough >= 0.246f && (metal <= 0.5f || rough >= 0.497f)) flags |= PALETTE_FLAG_REUSE;
            if (m.chromaticity != 0u) flags |= PALETTE_FLAG_GLOWS;
            if (hazy[p.renderMatIdx] || (blends && ((hazyGroups >> group) & 1u))) flags |= PALETTE_FLAG_HAZE;
            if ((obj.noise[colorGroupOf(flags)] & 0xFFFFFFu) != 0u) flags |= PALETTE_FLAG_NOISE;
            if ((noise & 0xFFFFFFu) != 0u) flags |= PALETTE_FLAG_MATERIAL_NOISE;
            size_t k = 0;
            while (k < obj.materials.size() && std::memcmp(&obj.materials[k], &m, sizeof(m)) != 0) ++k;
            if (k == obj.materials.size()) {
                obj.materials.push_back(m);
                std::memcpy(&g.palette[at.second.materialAt(uint32_t(k))], &m, sizeof(m));
            }
            obj.materialOf[i] = uint8_t(k);
            g.palette[at.second.colorAt(i)] = p.colorRGBA8;
            g.palette[at.second.colorAt(i) + 1] = flags | uint32_t(k) << 24;
        }
        bool follows;
        const uint32_t cloudy = brickBlendedGroups(obj, follows)[int(BlendKind::ABSORPTION)];
        for (size_t i = 1; i < obj.palette.size(); ++i) {
            uint32_t& flags = g.palette[at.second.colorAt(i) + 1];
            if (materialRoleOf(flags) != ColorRole::FIXED && ((cloudy >> materialGroupOf(flags)) & 1u)) flags |= PALETTE_FLAG_CLOUDY;
        }
        changed = changed || before.size() != obj.materials.size() || std::memcmp(before.data(), obj.materials.data(), before.size() * sizeof(GPUMaterial)) != 0;
    }
    return changed;
}

template<typename T>
AwayBricks Octree<T>::gatherAway(std::span<const AwayRegion> group) const {
    constexpr double REACH = 12.0;
    AwayBricks from;
    from.part.regionSizes = brickGpu_.regionSizes;
    std::set<uint32_t> near;
    std::set<std::array<int, 4>> places;
    for (const AwayRegion& away : group) {
        BrickRegion reg = brickGpu_.regions[away.region];
        reg.brickSize = reg.size * BRICK_DIM / BRICK_REGION_VOXELS;
        const Eigen::Vector3d low = worldMeters(reg.offset), margin = Eigen::Vector3d::Constant(REACH * reg.brickSize);
        from.reach[reg.owner].push_back(Eigen::AlignedBox3d(low - margin, low + margin + Eigen::Vector3d::Constant(reg.size)));
        const WorldBox box = boxAround(reg);
        const Eigen::Vector3i cell = (low / double(reg.size)).array().round().matrix().template cast<int>();
        from.keys.push_back(BrickRegionKey{reg.owner, reg.size, cell.x(), cell.y(), cell.z()});
        for (int n = 0; n < 27; ++n) {
            const std::map<BrickRegionKey, uint32_t>::const_iterator at = brickGpu_.regionOf.find(BrickRegionKey{reg.owner, reg.size, cell.x() + n % 3 - 1, cell.y() + n / 3 % 3 - 1, cell.z() + n / 9 - 1});
            if (at == brickGpu_.regionOf.end()) continue;
            near.insert(at->second);
            for (const std::array<int, 4>& place : brickGpu_.regions[at->second].away)
                if (nodeOfPlace(place).bounds().intersects(box)) places.insert(place);
        }
    }
    from.places.assign(places.begin(), places.end());
    for (const std::array<int, 4>& place : places)
        for (const std::pair<int, BrickKey>& part : storedRegions_.at(place)) from.copyOf(brickGpu_, brickWorld_.objects.at(part.first));
    for (uint32_t r : near)
        for (const std::pair<int, uint32_t>& m : brickGpu_.regions[r].members) {
            const BrickObject& obj = brickWorld_.objects.at(m.first);
            from.add(from.copyOf(brickGpu_, obj), Brick(obj.bricks[m.second]));
        }
    return from;
}

template<typename T>
void Octree<T>::makeAway(AwayBricks& from, std::span<AwayRegion> group) {
    std::array<uint8_t, 256> same;
    std::iota(same.begin(), same.end(), uint8_t(0));
    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t p = 0; p < from.places.size(); ++p) {
        const std::string data = packedRegion(from.places[p]);
        std::istringstream in(data);
        size_t bytes = 0;
        readVal(in, bytes);
        const std::vector<PackedPart> packed = unpackParts(in);
        const bool small = in && std::any_of(packed.begin(), packed.end(), std::mem_fn(&PackedPart::small));
        std::vector<std::vector<Brick>> bricks(packed.size());
        for (size_t i = 0; i < packed.size(); ++i)
            if (small || from.world.objects.contains(packed[i].objectId)) bricks[i] = packed[i].bricks(same);
        if (small) keepFast(from.places[p], data, packed, bricks);
        #pragma omp critical(awayBricks)
        for (size_t i = 0; i < packed.size(); ++i) {
            const std::unordered_map<int, BrickObject>::iterator copy = from.world.objects.find(packed[i].objectId);
            if (copy == from.world.objects.end()) continue;
            for (Brick& b : bricks[i]) from.add(copy->second, std::move(b));
        }
    }
    for (std::pair<const int, BrickObject>& o : from.world.objects)
        for (uint32_t i = 0; i < o.second.bricks.size(); ++i)
            brickAddToRegion(from.part.regions[brickRegionFor(from.part, o.second, o.second.bricks[i].key)], o.second, i);
    for (size_t i = 0; i < group.size(); ++i) {
        AwayRegion& away = group[i];
        const std::map<BrickRegionKey, uint32_t>::const_iterator at = from.part.regionOf.find(from.keys[i]);
        if (at == from.part.regionOf.end()) continue;
        BrickRegion& reg = from.part.regions[at->second];
        reg.index = away.region;
        away.box = reg.box;
        away.brickSize = reg.brickSize;
        away.fullBytes = reg.fullBytes;
        away.fullBricks = uint32_t(reg.members.size());
        brickOrderRegion(from.world, reg, false);
        brickBuildRegion(from.world, from.part, at->second, away.wanted, away.levels);
        if ((away.wanted & GpuContext::BRICK_FAR_BITS) && away.levels[BRICK_STREAMED].bricks.empty()) brickBuildRegion(from.world, from.part, at->second, 1u, away.levels);
    }
}

template<typename T>
void Octree<T>::runAwayLoad(AwayLoad* load) {
    omp_set_num_threads(1);
    makeAway(load->from, load->made);
    load->from = AwayBricks();
}

template<typename T>
void Octree<T>::startAwayLoads(const std::vector<uint32_t>& regions) {
    const size_t most = std::max(1, omp_get_num_procs() / 4);
    std::set<uint32_t> running;
    for (const std::unique_ptr<AwayLoad>& load : awayLoads_) running.insert(load->made[0].region);
    for (uint32_t r : regions) {
        if (awayLoads_.size() >= most) return;
        if (running.contains(r)) continue;
        AwayLoad* load = awayLoads_.emplace_back(std::make_unique<AwayLoad>()).get();
        load->made.resize(1);
        load->made[0].region = r;
        load->made[0].wanted = 1u << brickGpu_.regions[r].wants;
        load->version = brickGpu_.regions[r].version;
        load->from = gatherAway(load->made);
        load->done = std::async(std::launch::async, &Octree<T>::runAwayLoad, this, load);
    }
}

template<typename T>
void Octree<T>::showAwayLoads() {
    constexpr uint64_t PER_FRAME = 64ull << 20;
    const uint64_t most = brickLoadLimit_ > 0 ? brickLoadLimit_ : PER_FRAME;
    uint64_t sent = 0;
    for (size_t i = 0; i < awayLoads_.size() && sent < most;) {
        AwayLoad& load = *awayLoads_[i];
        if (load.done.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
            ++i;
            continue;
        }
        AwayRegion& made = load.made[0];
        const BrickRegion& reg = brickGpu_.regions[made.region];
        const size_t index = size_t(made.region) * BRICK_LEVELS + reg.wants;
        if (reg.version == load.version && made.wanted == 1u << reg.wants && !vkCtx.brickSlots[index].loaded) {
            bool full = false;
            sent += made.levels[reg.wants].bytes();
            vkCtx.loadBrickLevels(brickGpu_, {{index, &made.levels[reg.wants]}}, full);
        }
        awayLoads_.erase(awayLoads_.begin() + i);
    }
}

template<typename T>
bool Octree<T>::loadAway(const std::vector<uint32_t>& regions, bool streamed) {
    constexpr size_t UPLOAD = 32, TOGETHER = 2048;
    constexpr uint64_t MOST_BYTES = uint64_t(1) << 30;
    for (size_t next = 0; next < regions.size();) {
        std::vector<std::pair<uint64_t, uint32_t>> order;
        uint64_t bytes = 0;
        for (; next < regions.size() && order.size() < TOGETHER && bytes < MOST_BYTES; ++next) {
            const BrickRegion& reg = brickGpu_.regions[regions[next]];
            if (streamed) bytes += vkCtx.brickLevelBytes(brickGpu_, reg.index, reg.wants);
            const Eigen::Matrix<int64_t, 3, 1> cell = (worldMeters(reg.offset) / reg.size).array().round().template cast<int64_t>() + (int64_t(1) << 20);
            order.push_back({mortonSpread(cell.x()) | mortonSpread(cell.y()) << 1 | mortonSpread(cell.z()) << 2, reg.index});
        }
        std::sort(order.begin(), order.end());
        std::vector<AwayRegion> made(order.size());
        for (size_t i = 0; i < made.size(); ++i) {
            made[i].region = order[i].second;
            made[i].wanted = streamed ? 1u << brickGpu_.regions[made[i].region].wants : GpuContext::BRICK_FAR_BITS;
        }
        const size_t group = made.size() < 4 * size_t(omp_get_max_threads()) ? 1 : 4;
        #pragma omp parallel for schedule(dynamic, 1) if (made.size() > 1)
        for (size_t i = 0; i < made.size(); i += group) {
            const std::span<AwayRegion> together = std::span(made).subspan(i, std::min(group, made.size() - i));
            AwayBricks from = gatherAway(together);
            makeAway(from, together);
        }
        std::vector<std::pair<size_t, BrickLevel*>> levels;
        for (size_t i = 0; i < made.size(); ++i) {
            AwayRegion& m = made[i];
            brickGpu_.regions[m.region].box = m.box;
            brickGpu_.regions[m.region].brickSize = m.brickSize;
            for (uint32_t level = 0; level < BRICK_LEVELS; ++level)
                if (streamed ? level == brickGpu_.regions[m.region].wants : level >= BRICK_STREAMED || !m.levels[level].bricks.empty()) levels.push_back({size_t(m.region) * BRICK_LEVELS + level, &m.levels[level]});
            if ((i + 1) % UPLOAD != 0 && i + 1 < made.size()) continue;
            bool noRoom = false;
            vkCtx.loadBrickLevels(brickGpu_, levels, noRoom);
            vkCtx.finish();
            if (noRoom) return false;
            levels.clear();
        }
        for (const AwayRegion& m : made) {
            BrickRegion& reg = brickGpu_.regions[m.region];
            if (streamed || reg.measured) continue;
            reg.fullBytes = m.fullBytes;
            reg.fullBricks = m.fullBricks;
        }
    }
    return true;
}

template<typename T>
void Octree<T>::rebuildBricks() {
    TIME_FUNCTION;
    awayLoads_.clear();
    TreeChange change(gate_);
    buildBrickWorld();
    brickGpu_ = brickFlatten(brickWorld_);
    if (finishPalette(brickGpu_)) vkCtx.lightingFrame = frameCounter_ + 1;
    vkCtx.init();
    for (const auto& [place, parts] : storedRegions_)
        for (uint32_t r : regionsOf(parts)) brickGpu_.regions[r].away.push_back(place);
    brickGpu_.lightFrame = uint32_t(std::bit_ceil(brickGpu_.regions.size() + 64));
    vkCtx.uploadBricksFull(brickWorld_, brickGpu_, brickMemoryBudget_);
    bricksDirty_ = false;
    bricksUploaded_ = true;
    std::vector<uint32_t> away;
    for (const BrickRegion& reg : brickGpu_.regions)
        if (!reg.away.empty()) away.push_back(reg.index);
    if (!loadAway(away, false)) std::cerr << "GPU memory full: some far bricks are missing" << std::endl;
    placeRegions();
    rebuildBrickLights();
}

template<typename T>
void Octree<T>::brickSetVoxel(int objectId, const ExactPosition& worldPos, uint8_t paletteIdx) {
    TreeUse use(gate_);
    if (!bricksUploaded_) return;
    auto it = brickWorld_.objects.find(objectId);
    if (it == brickWorld_.objects.end()) return;
    const std::shared_ptr<GridObject> obj = getObject(objectId);
    if (!obj) return;
    Eigen::Vector3i c = it->second.toLattice(obj->toLocal(worldPos.exact()));
    it->second.setVoxel(c.x(), c.y(), c.z(), paletteIdx);
}

static bool canEmit(const BrickObject& obj, const std::vector<RenderMaterial>& materials) {
    for (const PaletteEntry& p : obj.palette)
        if (!(p == PaletteEntry{}) && p.renderMatIdx < materials.size() && materials[p.renderMatIdx].chromaticity != 0u) return true;
    return false;
}

///@brief A light proxy's emitted radiance times its largest face area, per color channel
static Vec3 lightProxyIntensity(const GPURenderData& p) {
    const Vec3 ext = unpackExtent(p.extent);
    const float faceCells = std::max(ext.x() * ext.y(), std::max(ext.y() * ext.z(), ext.x() * ext.z()));
    const Vec3 emit = unpackRGB9E5(p.chromaticity);
    const Vec3 color(float(p.color & 0xFFu) / 255.0f, float((p.color >> 8) & 0xFFu) / 255.0f,
                      float((p.color >> 16) & 0xFFu) / 255.0f);
    return emit.cwiseProduct(color) * (p.size * p.size * faceCells);
}

static const ViewFrame& lightFrame(const BrickGPUData& g, const GPURenderData& p) {
    return p.frame < g.regions.size() ? g.regions[p.frame].view : g.lights;
}

///@brief Centre of a light proxy's box, relative to the view cell
static Vec3 lightProxyCentre(const BrickGPUData& g, const GPURenderData& p) {
    return lightFrame(g, p).toView(p.position + 0.5f * p.size * (unpackExtent(p.extent) - Vec3::Ones()));
}

static float lightClusterRadius(const GPURenderData& p) { return std::min(LIGHT_CLUSTER_RADIUS, LIGHT_CLUSTER_VOXELS * p.size); }

///@brief Bin of point c in a grid of cells as wide as a cluster's radius
static std::array<int64_t, 3> lightClusterBin(const Vec3& c, float radius) {
    const float inv = 1.0f / radius;
    return {int64_t(std::floor(c.x() * inv)), int64_t(std::floor(c.y() * inv)), int64_t(std::floor(c.z() * inv))};
}

///@brief Orders light grid entries strongest first
static bool strongerLightEntry(const std::pair<float, uint32_t>& p, const std::pair<float, uint32_t>& q) {
    return p.first > q.first;
}

///@brief Groups light proxies into clusters by distance (any material, gaps allowed): the
///       brightest unclaimed proxy seeds a cluster and takes every unclaimed proxy within
///       lightClusterRadius of it that has the same. Reorders lights so each cluster's members are contiguous
///@param points Light proxies
///@param lights Proxy indices, brightest first; reordered by cluster
///@param clusters Output clusters (reach left at 0)
///@param clusterOf Output cluster of every proxy
static void clusterLights(const BrickGPUData& g, const std::vector<GPURenderData>& points,
                          std::vector<uint32_t>& lights, std::vector<GPULightCluster>& clusters,
                          std::vector<uint32_t>& clusterOf) {
    clusters.clear();
    clusterOf.assign(points.size(), 0u);
    if (lights.empty()) return;
    std::map<float, std::unordered_map<std::array<int64_t, 3>, std::vector<uint32_t>, Vec3i64Hash>> binsOf;
    for (uint32_t k = 0; k < lights.size(); ++k) {
        const float radius = lightClusterRadius(points[lights[k]]);
        binsOf[radius][lightClusterBin(lightProxyCentre(g, points[lights[k]]), radius)].push_back(k);
    }
    std::vector<char> claimed(lights.size(), 0);
    std::vector<uint32_t> ordered;
    ordered.reserve(lights.size());
    for (uint32_t k = 0; k < lights.size(); ++k) {
        if (claimed[k]) continue;
        const Vec3 seed = lightProxyCentre(g, points[lights[k]]);
        const float radius = lightClusterRadius(points[lights[k]]);
        const std::unordered_map<std::array<int64_t, 3>, std::vector<uint32_t>, Vec3i64Hash>& bins = binsOf.at(radius);
        const std::array<int64_t, 3> b = lightClusterBin(seed, radius);
        GPULightCluster c{};
        c.first = uint32_t(ordered.size());
        Vec3 weighted = Vec3::Zero();
        float weight = 0.0f;
        for (int64_t dz = -1; dz <= 1; ++dz)
        for (int64_t dy = -1; dy <= 1; ++dy)
        for (int64_t dx = -1; dx <= 1; ++dx) {
            auto it = bins.find({b[0] + dx, b[1] + dy, b[2] + dz});
            if (it == bins.end()) continue;
            for (uint32_t m : it->second) {
                if (claimed[m] || (lightProxyCentre(g, points[lights[m]]) - seed).norm() > radius) continue;
                claimed[m] = 1;
                ordered.push_back(lights[m]);
                clusterOf[lights[m]] = uint32_t(clusters.size());
                const Vec3 I = lightProxyIntensity(points[lights[m]]);
                c.intensity += I;
                const float w = std::max(1e-6f, I.dot(LUMA));
                weighted += lightProxyCentre(g, points[lights[m]]) * w;
                weight += w;
            }
        }
        c.count = uint32_t(ordered.size()) - c.first;
        c.center = weighted / weight;
        for (uint32_t m = c.first; m < c.first + c.count; ++m) {
            const GPURenderData& p = points[ordered[m]];
            const Vec3 off = lightFrame(g, p).turn.transpose() * (c.center - lightProxyCentre(g, p));
            c.radius = std::max(c.radius, (off.cwiseAbs() + 0.5f * p.size * unpackExtent(p.extent)).norm());
        }
        clusters.push_back(c);
    }
    lights.swap(ordered);
}

///@brief Appends cells of the light grid. Each lists the clusters whose reach sphere touches it, strongest there first,
///       or is split into smaller cells
///@param among Clusters to look at
///@param lo Corner of the first cell
///@param depth How often these cells have been split
static void fillLightCells(const std::vector<GPULightCluster>& clusters, const std::vector<uint32_t>& among, const Vec3& lo, float cell,
                           const Eigen::Vector3i& dims, int depth, std::vector<uint32_t>& grid) {
    const size_t cells = size_t(dims.x()) * size_t(dims.y()) * size_t(dims.z()), first = grid.size();
    std::vector<std::vector<std::pair<float, uint32_t>>> lists(cells);
    std::vector<char> split(cells, 0);
    for (uint32_t ci : among) {
        const GPULightCluster& c = clusters[ci];
        const float lum = c.intensity.dot(LUMA);
        const Eigen::Vector3i a = ((c.center - Vec3::Constant(c.reach) - lo) / cell).array().floor().cast<int>().max(0).matrix();
        const Eigen::Vector3i b = ((c.center + Vec3::Constant(c.reach) - lo) / cell).array().floor().cast<int>().min(dims.array() - 1).matrix();
        for (int z = a.z(); z <= b.z(); ++z)
        for (int y = a.y(); y <= b.y(); ++y)
        for (int x = a.x(); x <= b.x(); ++x) {
            const Vec3 cmin = lo + Vec3(float(x), float(y), float(z)) * cell;
            const Vec3 nearest = c.center.cwiseMax(cmin).cwiseMin(cmin + Vec3::Constant(cell));
            const float d = (nearest - c.center).norm();
            if (d > c.reach) continue;
            const float dc = std::max((cmin + Vec3::Constant(0.5f * cell) - c.center).norm(), c.radius + 0.1f * cell);
            const size_t at = (size_t(z) * dims.y() + y) * dims.x() + x;
            lists[at].push_back({lum / (dc * dc), ci});
            split[at] |= c.radius * float(LIGHT_GRID_SPLIT) < cell && d < 0.5f * cell;
        }
    }
    grid.resize(first + cells * 2);
    for (size_t i = 0; i < cells; ++i) {
        std::vector<std::pair<float, uint32_t>>& l = lists[i];
        if (split[i] && l.size() > 1 && depth < LIGHT_GRID_SPLITS) {
            std::vector<uint32_t> inside;
            for (const std::pair<float, uint32_t>& e : l) inside.push_back(e.second);
            const Vec3 corner = lo + Vec3(float(i % dims.x()), float(i / dims.x() % dims.y()), float(i / dims.x() / dims.y())) * cell;
            grid[first + i * 2] = uint32_t(grid.size());
            grid[first + i * 2 + 1] = LIGHT_GRID_SPLIT_BIT;
            fillLightCells(clusters, inside, corner, cell / float(LIGHT_GRID_SPLIT), Eigen::Vector3i::Constant(LIGHT_GRID_SPLIT), depth + 1, grid);
            continue;
        }
        std::partial_sort(l.begin(), l.begin() + std::min<size_t>(l.size(), LIGHT_GRID_CELL_CAP), l.end(), strongerLightEntry);
        if (l.size() > LIGHT_GRID_CELL_CAP) l.resize(LIGHT_GRID_CELL_CAP);
        grid[first + i * 2] = uint32_t(grid.size());
        grid[first + i * 2 + 1] = uint32_t(l.size());
        for (const std::pair<float, uint32_t>& e : l) grid.push_back(e.second);
    }
}

template<typename T>
void Octree<T>::updateLightGrid(float skyIrradiance, const Vec3& sceneMin, const Vec3& sceneMax) {
    vkCtx.daylight = FLICKER_DAYLIGHT * skyIrradiance / float(M_PI);
    float threshold = std::max(LIGHT_REACH_FLOOR, LIGHT_REACH_FRACTION * skyIrradiance);
    if (threshold > lightGridThreshold_ * 0.8f && threshold < lightGridThreshold_ * 1.25f) threshold = lightGridThreshold_;
    lightGridThreshold_ = threshold;
    uint32_t tbits;
    std::memcpy(&tbits, &threshold, sizeof(tbits));
    const uint64_t key = (lightsVersion_ << 32) ^ tbits;
    if (key == uploadedLightGridKey_ && vkCtx.lightGridBuffer) return;
    uploadedLightGridKey_ = key;

    std::vector<uint32_t> grid(LIGHT_GRID_HEADER, 0u);
    Vec3 lo = Vec3::Constant(std::numeric_limits<float>::max()), hi = -lo;
    for (GPULightCluster& c : brickLightClusters_) {
        const float lum = c.intensity.dot(LUMA);
        c.reach = c.radius + std::sqrt(std::max(0.0f, lum) / threshold);
        lo = lo.cwiseMin(c.center - Vec3::Constant(c.reach));
        hi = hi.cwiseMax(c.center + Vec3::Constant(c.reach));
    }
    lo = lo.cwiseMax(sceneMin);
    hi = hi.cwiseMin(sceneMax);
    if (!brickLightClusters_.empty() && (hi.array() > lo.array()).all()) {
        const Vec3 extent = hi - lo;
        const float cell = std::max(LIGHT_GRID_MIN_CELL, extent.maxCoeff() / float(LIGHT_GRID_MAX_AXIS));
        const Eigen::Vector3i dims = (extent / cell).array().ceil().cast<int>().max(1).matrix();
        std::memcpy(&grid[0], &lo.x(), 4);
        std::memcpy(&grid[1], &lo.y(), 4);
        std::memcpy(&grid[2], &lo.z(), 4);
        std::memcpy(&grid[3], &cell, 4);
        grid[4] = uint32_t(dims.x());
        grid[5] = uint32_t(dims.y());
        grid[6] = uint32_t(dims.z());
        std::vector<uint32_t> all(brickLightClusters_.size());
        std::iota(all.begin(), all.end(), 0u);
        fillLightCells(brickLightClusters_, all, lo, cell, dims, 0, grid);
    }
    std::vector<GPULightCluster> clusters = brickLightClusters_;
    vkCtx.firelit.setEmpty();
    for (GPULightCluster& c : clusters) {
        const std::unordered_map<int, BrickObject>::const_iterator of = brickWorld_.objects.find(brickLightPoints_[brickLightIndices_[c.first]].objectId);
        if (of != brickWorld_.objects.end()) c.flicker = of->second.effects[0] >> EFFECT_FLICKER;
        if (c.flicker == 0u) continue;
        const float seen = c.radius + std::sqrt(c.intensity.dot(LUMA) / (float(M_PI) * FLICKER_LEAST * std::max(vkCtx.daylight, 1e-6f)));
        const Vec3 reach = Vec3::Constant(std::min(c.reach, seen));
        vkCtx.firelit.extend(Eigen::AlignedBox3f(Vec3(c.center - reach), Vec3(c.center + reach)));
    }
    if (clusters.empty()) clusters.resize(1);
    std::vector<uint32_t> clusterOf = brickLightClusterOf_;
    if (clusterOf.empty()) clusterOf.resize(1, 0u);
    vkCtx.updateLightGrid(clusters, grid, clusterOf);
}

static bool glows(const BrickObject& obj, const std::vector<RenderMaterial>& materials, uint8_t color) {
    const uint8_t material = obj.palette[color].renderMatIdx;
    return material < materials.size() && materials[material].chromaticity != 0u;
}

static void collectLightVoxels(const BrickObject& obj, const Brick& b, const std::vector<RenderMaterial>& materials, const Eigen::Vector3d& from, uint32_t frame,
                               std::vector<GPURenderData>& out) {
    if (b.isPlain() && !glows(obj, materials, b.single)) return;
    for (int w = 0; w < BRICK_OCC_WORDS; ++w)
        for (uint64_t bits = b.occ[w]; bits != 0u; bits &= bits - 1u) {
            const int i = w * 64 + std::countr_zero(bits);
            if (!glows(obj, materials, b.matAt(i))) continue;
            const PaletteEntry& p = obj.palette[b.matAt(i)];
            const Eigen::Vector3i cell(b.key.x * BRICK_DIM + i % BRICK_DIM, b.key.y * BRICK_DIM + (i / BRICK_DIM) % BRICK_DIM,
                                       b.key.z * BRICK_DIM + i / (BRICK_DIM * BRICK_DIM));
            GPURenderData& light = out.emplace_back(GPURenderData{(obj.middleOf(cell, 1) - from).cast<float>(), obj.voxelSize, p.colorRGBA8, materials[p.renderMatIdx].chromaticity, obj.objectId, EXTENT_UNIT});
            light.frame = frame;
        }
}

template<typename T>
std::vector<GPURenderData> Octree<T>::lightsOf(const std::vector<uint32_t>& places) const {
    std::map<int, std::vector<GPURenderData>> byObject;
    for (uint32_t p : places) {
        const BrickObject& obj = *brickPlaces_[p].bricks;
        collectLightVoxels(obj, *brickPlaces_[p].get(), brickPlaces_[p].object->renderMaterials, obj.start, 0u, byObject[obj.objectId]);
    }
    std::vector<GPURenderData> merged;
    for (std::pair<const int, std::vector<GPURenderData>>& o : byObject) {
        std::vector<uint32_t> lights;
        mergeEmissiveProxies(o.second, lights);
        for (uint32_t i : lights) merged.push_back(o.second[i]);
    }
    return merged;
}

static bool samePlaces(const std::vector<GPURenderData>& now, const std::vector<GPURenderData>& before, uint32_t worldFrame, const Vec3& shift) {
    if (now.size() != before.size()) return false;
    for (size_t i = 0; i < now.size(); ++i) {
        const Vec3 moved = now[i].position + (now[i].frame == worldFrame ? shift : Vec3::Zero()) - before[i].position;
        if (now[i].size != before[i].size || now[i].extent != before[i].extent || moved.cwiseAbs().maxCoeff() > 0.1f * now[i].size) return false;
    }
    return true;
}

template<typename T>
void Octree<T>::rebuildBrickLights() {
    const std::vector<GPURenderData> before = std::exchange(brickLightPoints_, {});
    const Vec3 shift = (viewCell_ - lightCell_).template cast<float>() * float(WORLD_CELL);
    brickLightIndices_.clear();
    lightCell_ = viewCell_;
    std::unordered_map<int, uint32_t> regionOf;
    for (uint32_t r = 0; r < brickGpu_.regions.size(); ++r) regionOf.emplace(brickGpu_.regions[r].owner, r);
    std::map<int, std::vector<GPURenderData>> byOwner;
    std::unordered_map<int, std::pair<Eigen::Vector3d, uint32_t>> starts;
    for (const std::pair<const int, BrickObject>& o : brickWorld_.objects) {
        const std::shared_ptr<GridObject> object = getObject(o.first);
        if (!object) continue;
        s_lock lock(object->objMutex);
        const std::vector<RenderMaterial> materials = object->renderMaterials;
        lock.unlock();
        if (!canEmit(o.second, materials)) continue;
        const bool turned = o.second.turned;
        const uint32_t frame = turned ? regionOf.at(o.first) : brickGpu_.lightFrame;
        const Eigen::Vector3d from = turned ? worldMeters(brickGpu_.regions[frame].offset) : Eigen::Vector3d(lightCell_.template cast<double>() * WORLD_CELL);
        for (const Brick& b : o.second.bricks) collectLightVoxels(o.second, b, materials, from, frame, byOwner[turned ? o.first : BRICK_NO_OWNER]);
        starts[o.first] = {o.second.start - from, frame};
    }

    for (std::pair<const int, std::vector<GPURenderData>>& o : byOwner) {
        std::vector<uint32_t> lights;
        mergeEmissiveProxies(o.second, lights);
        for (uint32_t i : lights) brickLightIndices_.push_back(i + uint32_t(brickLightPoints_.size()));
        brickLightPoints_.insert(brickLightPoints_.end(), o.second.begin(), o.second.end());
    }
    for (const auto& [place, lights] : storedLights_)
        for (GPURenderData light : lights) {
            const std::unordered_map<int, std::pair<Eigen::Vector3d, uint32_t>>::const_iterator start = starts.find(light.objectId);
            if (start == starts.end()) continue;
            light.position = (start->second.first + light.position.template cast<double>()).template cast<float>();
            light.frame = start->second.second;
            brickLightIndices_.push_back(uint32_t(brickLightPoints_.size()));
            brickLightPoints_.push_back(light);
        }
    if (!samePlaces(brickLightPoints_, before, brickGpu_.lightFrame, shift)) lightsFrame_ = frameCounter_ + 1;
    brickGpu_.lights = ViewFrame(Eigen::Matrix3f::Identity(), lightCell_.template cast<double>() * WORLD_CELL, viewCell_);
    arrangeBrickLights();
}

template<typename T>
void Octree<T>::arrangeBrickLights() {
    sortLightsByPower(brickLightPoints_, brickLightIndices_);
    clusterLights(brickGpu_, brickLightPoints_, brickLightIndices_, brickLightClusters_, brickLightClusterOf_);
    ++lightsVersion_;
}

template<typename T>
void Octree<T>::placeRegions() {
    for (BrickRegion& reg : brickGpu_.regions) reg.view = ViewFrame(reg.turn, reg.corner, viewCell_);
}

template<typename T>
void Octree<T>::selectRegions(const Camera& cam) {
    constexpr float LOOK_AHEAD = 30.0f, SMOOTHING = 0.2f;
    constexpr size_t KEPT_SHARE = 8;
    TreeUse use(gate_);
    const Eigen::Vector3d at = viewCell_.template cast<double>() * WORLD_CELL + cam.origin.exact();
    const Vec3 moved = (at - selectedFrom_).template cast<float>();
    if (moved.norm() > cutDistance_) {
        vkCtx.farViewFrames = 0;
        vkCtx.exposureFresh = true;
    }
    cameraMotion_ = moved.norm() > cutDistance_ ? Vec3(Vec3::Zero()) : Vec3(cameraMotion_ + SMOOTHING * (moved - cameraMotion_));
    selectedFrom_ = at;
    const Vec3 ahead = cam.origin + LOOK_AHEAD * cameraMotion_;
    vkCtx.brickKeepLimit = memoryLimit_ / KEPT_SHARE;
    showAwayLoads();
    vkCtx.selectBrickRegions(brickWorld_, brickGpu_, cam.origin, ahead, lodMinDistance_, brickMemoryBudget_, brickLoadLimit_);
    if (offloadedNodes_ == 0) return;
    std::vector<std::pair<float, uint32_t>> waiting;
    for (const BrickRegion& reg : brickGpu_.regions)
        if (reg.waiting && !reg.away.empty() && !vkCtx.isKept(reg, reg.wants) && !vkCtx.brickSlots[size_t(reg.index) * BRICK_LEVELS + reg.wants].loaded) waiting.push_back({reg.box.exteriorDistance(reg.view.toLocal(cam.origin)), reg.index});
    if (waiting.empty()) return;
    std::sort(waiting.begin(), waiting.end());
    std::vector<uint32_t> now, later;
    for (const std::pair<float, uint32_t>& w : waiting) (brickLoadLimit_ > 0 || vkCtx.brickCanWait(brickGpu_.regions[w.second], w.first) ? later : now).push_back(w.second);
    startAwayLoads(later);
    if (now.empty()) return;
    for (uint32_t r : now) brickGpu_.regions[r].waiting = false;
    loadAway(now, true);
    vkCtx.selectBrickRegions(brickWorld_, brickGpu_, cam.origin, ahead, lodMinDistance_, brickMemoryBudget_, brickLoadLimit_);
}

template<typename T>
void Octree<T>::refreshFrames() {
    if (!brickUploadWasFull_ && !viewMoved_) return;
    viewMoved_ = false;
    placeRegions();
    brickGpu_.lights = ViewFrame(Eigen::Matrix3f::Identity(), lightCell_.template cast<double>() * WORLD_CELL, viewCell_);
    vkCtx.uploadBrickFrames(brickGpu_);
    vkCtx.brickTlasDirty = true;
    arrangeBrickLights();
}

template<typename T>
void Octree<T>::uploadBrickChanges() {
    TreeUse use(gate_);
    bool lights = false, colors = false;
    for (std::pair<const int, BrickObject>& o : brickWorld_.objects) {
        if (o.second.changed.empty() && o.second.colorsUploaded == o.second.palette.size()) continue;
        const std::shared_ptr<GridObject> object = getObject(o.first);
        if (object && !lights) {
            s_lock lock(object->objMutex);
            lights = canEmit(o.second, object->renderMaterials);
        }
        const std::unordered_map<int, BrickPaletteRange>::const_iterator range = brickGpu_.paletteRanges.find(o.first);
        const bool tooSmall = range != brickGpu_.paletteRanges.end() && o.second.palette.size() > range->second.room;
        colors = colors || range == brickGpu_.paletteRanges.end() || o.second.palette.size() != o.second.colorsUploaded;
        if (range == brickGpu_.paletteRanges.end() || tooSmall) brickPlacePalette(brickGpu_, o.second, true);
        if (tooSmall) {
            for (uint32_t i = 0; i < o.second.bricks.size(); ++i)
                if (!o.second.bricks[i].empty()) o.second.noteChange(i);
            remadeAway_.insert(o.first);
        }
        if (o.second.colorsUploaded == 0)
            for (const GPURenderData& l : brickLightPoints_) lights = lights || l.objectId == o.first;
        o.second.colorsUploaded = o.second.palette.size();
    }
    if (!brickGpu_.emptied.empty())
        for (const GPURenderData& l : brickLightPoints_) lights = lights || !brickWorld_.objects.contains(l.objectId);
    if (lights || colors) brickGpu_.regionSizes.merge(brickRegionSizes(brickWorld_));
    std::vector<std::pair<uint32_t, Eigen::AlignedBox3f>> boxes;
    std::vector<uint32_t> stale = brickFlattenDirty(brickWorld_, brickGpu_, boxes);
    if (std::exchange(brickGpu_.hasNewRegions, false)) {
        placeRegions();
        viewMoved_ = true;
        if (brickGpu_.regions.size() > brickGpu_.lightFrame) {
            brickGpu_.lightFrame = uint32_t(std::bit_ceil(brickGpu_.regions.size() + 64));
            lights = true;
        }
    }
    for (const std::pair<uint32_t, Eigen::AlignedBox3f>& b : boxes) brickChanges_.push_back(brickGpu_.regions[b.first].view.boxToView(b.second));
    if (colors) {
        if (finishPalette(brickGpu_)) vkCtx.lightingFrame = frameCounter_ + 1;
        vkCtx.uploadBrickPalette(brickGpu_);
    }
    std::set<uint32_t> again;
    size_t whole = 0;
    for (uint32_t r : stale) {
        const bool away = !brickGpu_.regions[r].away.empty();
        if (away && remadeAway_.empty()) loadWithin(root_, boxAround(brickGpu_.regions[r]));
        if (away && !remadeAway_.empty()) again.insert(r);
        else stale[whole++] = r;
    }
    stale.resize(whole);
    if (!stale.empty()) vkCtx.uploadBricksDirty(brickWorld_, brickGpu_, stale);
    remakeAway(std::move(again));
    if (lights) rebuildBrickLights();
}

template<typename T>
void Octree<T>::remakeAway(std::set<uint32_t> regions) {
    const std::set<int> objects = std::exchange(remadeAway_, {});
    if (objects.empty()) return;
    for (const auto& [place, parts] : storedRegions_)
        for (const std::pair<int, BrickKey>& part : parts)
            if (objects.contains(part.first)) regions.insert(brickRegionFor(brickGpu_, brickWorld_.objects.at(part.first), part.second));
    std::vector<uint32_t> away;
    for (uint32_t r : regions) {
        if (brickGpu_.regions[r].away.empty()) continue;
        brickGpu_.regions[r].version = ++brickGpu_.versions;
        brickGpu_.regions[r].blank = 0;
        for (uint32_t level = 0; level < BRICK_STREAMED; ++level) vkCtx.dropBrickSlot(size_t(r) * BRICK_LEVELS + level);
        away.push_back(r);
    }
    if (!loadAway(away, false)) std::cerr << "GPU memory full: some far bricks are missing" << std::endl;
}

template<typename T>
void Octree<T>::ensureBricksUploaded(Vec3& boundsMin, Vec3& boundsMax) {
    TIME_FUNCTION;
    brickUploadWasFull_ = false;
    brickChanges_.clear();
    const Eigen::Vector3d view = viewCell_.template cast<double>() * WORLD_CELL;
    for (const WorldBox& box : std::exchange(brickMoves_, {}))
        brickChanges_.push_back(Eigen::AlignedBox3f((worldMeters(box.min()) - view).template cast<float>(), (worldMeters(box.max()) - view).template cast<float>()));
    if (!bricksDirty_ && bricksUploaded_) uploadBrickChanges();
    if (bricksDirty_ || !bricksUploaded_) {
        rebuildBricks();
        brickUploadWasFull_ = true;
    }
    TreeUse use(gate_);
    const bool moved = brickUploadWasFull_ || viewMoved_ || !brickChanges_.empty();
    refreshFrames();
    if (moved || brickBounds_.isEmpty()) {
        brickBounds_.setEmpty();
        for (const BrickRegion& r : brickGpu_.regions) brickBounds_.extend(r.view.boxToView(r.box));
    }
    boundsMin = brickBounds_.min();
    boundsMax = brickBounds_.max();
    if (boundsMin.x() > boundsMax.x()) {
        boundsMin = Vec3::Zero();
        boundsMax = Vec3::Ones();
    }
}

template<typename T>
Eigen::AlignedBox3f Octree<T>::prepareBrickFrame(const Camera& cam, int& emissiveCount) {
    Vec3 boundsMin, boundsMax;
    prepareWavefrontScene(boundsMin, boundsMax, emissiveCount);
    return Eigen::AlignedBox3f(boundsMin, boundsMax);
}

template<typename T>
float Octree<T>::farthest(const Camera& cam, const Eigen::AlignedBox3f& scene) const {
    return (scene.min() - cam.origin).cwiseAbs().cwiseMax((scene.max() - cam.origin).cwiseAbs()).norm();
}

template<typename T>
float Octree<T>::rayLength(const Camera& cam, const Eigen::AlignedBox3f& scene) const {
    return std::max({maxDistance_, farthest(cam, scene), scene.diagonal().norm()});
}

template<typename T>
bool Octree<T>::prepareWavefrontScene(Vec3& boundsMin, Vec3& boundsMax, int& emissiveCount) {
    TIME_FUNCTION;
    ensureBricksUploaded(boundsMin, boundsMax);
    TreeUse use(gate_);
    const bool sceneChanged = brickUploadWasFull_ || !brickChanges_.empty();

    // the shaders index these buffers unconditionally, so keep one dummy entry when empty
    emissiveCount = (int)brickLightIndices_.size();
    if (lightsVersion_ != uploadedLightsVersion_ || !vkCtx.fastPointBuffer || !vkCtx.lightBuffer) {
        if (brickLightPoints_.empty()) vkCtx.updateEmissiveProxyBuffer(std::vector<GPURenderData>(1));
        else vkCtx.updateEmissiveProxyBuffer(brickLightPoints_);
        if (brickLightIndices_.empty()) vkCtx.updateLightBuffer(std::vector<uint32_t>(1, 0u));
        else vkCtx.updateLightBuffer(brickLightIndices_);
        uploadedLightsVersion_ = lightsVersion_;
    }
    return sceneChanged;
}

template<typename T>
void Octree<T>::updateBrickRadianceVolume(const Camera& cam, const Vec3& boundsMin, const Vec3& boundsMax) {
    TreeUse use(gate_);
    for (const BrickRegion& reg : brickGpu_.regions)
        if (std::exchange(vkCtx.brickSlots[size_t(reg.index) * BRICK_LEVELS].isNew, false)) brickChanges_.push_back(reg.view.boxToView(reg.box));
    const float sceneSide = std::max((boundsMax - boundsMin).maxCoeff() * 1.04f, 1e-3f);
    Vec3 volMin;
    float side;
    if (sceneSide <= giVolumeSize_) {
        // the whole scene fits: a cube around it, fixed while the scene does not change
        side = sceneSide;
        volMin = 0.5f * (boundsMin + boundsMax) - Vec3::Constant(0.5f * side);
    } else {
        // follow the camera in quarter-volume steps, so it revoxelizes only now and then
        side = giVolumeSize_;
        const float step = 0.25f * side;
        const Vec3 centre = (cam.origin / step).array().round().matrix() * step;
        volMin = centre - Vec3::Constant(0.5f * side);
    }
    vkCtx.vctBuildVolumeBricks(volMin, side, true, brickWorld_, brickGpu_, brickUploadWasFull_, brickChanges_);
}

///@brief Places closer probes around things of small voxels near the camera, which would fall between the scene's
template<typename T>
void Octree<T>::placeFineProbes(const Camera& cam, GPUCameraData& data) {
    constexpr float FINER = 32.0f, NEAR = 64.0f, VOXELS = 3.0f, AROUND = 4.0f, WORTH = 2.0f;
    const float spacing = giProbeSpacing_ / FINER;
    if (data.ddgiSpacing.maxCoeff() < WORTH * spacing) return;
    Eigen::AlignedBox3f box;
    for (const BrickRegion& reg : brickGpu_.regions) {
        if (reg.box.isEmpty() || reg.brickSize / float(BRICK_DIM) * VOXELS > spacing) continue;
        if (reg.box.exteriorDistance(reg.view.toLocal(cam.origin)) < NEAR * spacing) box.extend(reg.view.boxToView(reg.box));
    }
    if (box.isEmpty()) return;
    const Vec3 around = Vec3::Constant(AROUND * spacing);
    Vec3 origin, step;
    Eigen::Vector3i scroll;
    placeProbeGrid(cam, box.min() - around, box.max() + around, spacing, origin, step, scroll);
    const Eigen::Vector3d place = viewCell_.template cast<double>() * WORLD_CELL + box.min().template cast<double>();
    if ((place - fineProbesAt_).norm() > 0.1 * spacing || step != fineProbeStep_) {
        fineProbesAt_ = place;
        fineProbeStep_ = step;
        ++fineProbePlaces_;
    }
    data.ddgiFineEnabled = 1.0f;
    data.ddgiFineOrigin = origin;
    data.ddgiFineSpacing = step;
    data.ddgiFineNormalBias = DDGI_NORMAL_BIAS * step.minCoeff();
    for (int a = 0; a < 3; ++a) data.ddgiFineScroll[a] = step[a] == spacing ? scroll[a] : fineProbePlaces_;
}

template<typename T>
void Octree<T>::placeProbeGrid(const Camera& cam, const Vec3& sceneMin, const Vec3& sceneMax, float most,
                               Vec3& origin, Vec3& spacing, Eigen::Vector3i& scroll) const {
    const int counts[3] = {DDGI_PROBES_X, DDGI_PROBES_Y, DDGI_PROBES_Z};
    for (int a = 0; a < 3; ++a) {
        const int n = counts[a];
        const float ext = std::max(sceneMax[a] - sceneMin[a], 1e-3f);
        if (ext <= float(n - 1) * most) {
            spacing[a] = ext / float(n - 1);
            origin[a] = sceneMin[a];
            scroll[a] = 0;
        } else {
            const float sp = most;
            const double start = viewCell_[a] * WORLD_CELL;
            const int lo = int(std::floor((start + sceneMin[a]) / sp));
            const int hi = int(std::ceil((start + sceneMax[a]) / sp)) - (n - 1);
            const int cell = std::clamp(int(std::floor((start + cam.origin[a]) / sp)) - (n - 1) / 2, lo, std::max(lo, hi));
            spacing[a] = sp;
            origin[a] = float(cell * double(sp) - start);
            scroll[a] = cell;
        }
    }
}

}