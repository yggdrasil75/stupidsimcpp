#include "grid3eigen.hpp"
namespace Grid {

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
            if (p.materialIdx != seed.materialIdx) return false;
            if (p.size != seed.size) return false;
            if ((p.extent & ~(EXTENT_STATIC_BIT | EXTENT_REUSE_BIT)) != EXTENT_UNIT) return false;
            if (extentIsStatic(p.extent) != extentIsStatic(seed.extent) || extentIsReusable(p.extent) != extentIsReusable(seed.extent)) return false;
        }
    }
    return true;
}

static void emissiveClaimSlab(
        std::unordered_map<std::array<int64_t, 3>, EmissiveCell, Vec3i64Hash>& lattice,
        const std::array<int64_t, 3>& base, int64_t spanX, int64_t spanY, uint32_t owner) {
    for (int64_t dy = 0; dy < spanY; ++dy)
        for (int64_t dx = 0; dx < spanX; ++dx)
            lattice[{base[0] + dx, base[1] + dy, base[2]}].claimedBy = owner;
}

template<typename MaterialT>
static int mergeEmissiveProxies(std::vector<GPURenderData>& points,
                                const std::vector<MaterialT>& materials,
                                std::vector<uint32_t>& outLights) {
    outLights.clear();

    std::vector<uint32_t> emissive;
    emissive.reserve(points.size() / 8 + 1);
    float cellSize = 0.0f;
    bool mixedSize = false;
    for (uint32_t i = 0; i < points.size(); ++i) {
        const GPURenderData& p = points[i];
        if (p.materialIdx >= materials.size()) continue;
        if (materials[p.materialIdx].chromaticity == 0u) continue;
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
                             const std::vector<T>& fogVolumes) {
    std::vector<GPUFogVolume> gpuFog;
    gpuFog.reserve(fogVolumes.size());
    for (const auto& fv : fogVolumes) {
        GPUFogVolume g{};
        g.minB = fv.minB;
        g.density = fv.density;
        g.maxB = fv.maxB;
        g.scatter = fv.scatterColor;
        g.absorb = fv.absorption;
        gpuFog.push_back(g);
    }
    vkCtx.updateFogBuffer(gpuFog);
    camData.fogVolumeCount = static_cast<int>(gpuFog.size());
}

static void runWavefrontTilesMultiGPU(int width, int height, const GPUCameraData& camTemplate,
                                      int samplesPerPixel, int maxBounces, int sampleOffset, size_t pixFloats, size_t bufBytes,
                                      bool buffersPreSeeded = false) {
    // TIME_FUNCTION;
    using Tile = Eigen::Matrix<int, 4, 1>;

    gpuFleet.probeTileTargets(camTemplate);

    int start = 0;
    const size_t nGPU = gpuFleet.count();

    if (nGPU <= 1) {
        const std::vector<Tile> tiles = buildTiles(width, height, vkCtx.tileTarget());
        for (const auto& t : tiles) {
            GPUCameraData cd = camTemplate;
            cd.tileOffsetX = t.x();
            cd.tileOffsetY = t.y();
            cd.tileW = t.z();
            cd.tileH = t.w();
            cd.currentSampleOffset = sampleOffset;
            cd.dispatchSamples = samplesPerPixel;
            vkCtx.updateCameraData(cd);
            vkCtx.dispatchWavefront(t.z(), t.w(), maxBounces, samplesPerPixel, start);
        }
        return;
    }


    std::vector<float> zeros(pixFloats, 0.0f);
    std::vector<float> seedPix, seedAd;
    if (buffersPreSeeded) {
        seedPix.resize(pixFloats);
        seedAd.resize(pixFloats);
        vkCtx.downloadFromBuffer(vkCtx.outBuffer, seedPix.data(), bufBytes);
        vkCtx.downloadFromBuffer(vkCtx.adaptiveBuffer, seedAd.data(), bufBytes);
    }

    static std::vector<double> speedEMA;
    if (speedEMA.size() != nGPU) speedEMA.assign(nGPU, 0.0);
    bool needCalib = false;
    for (size_t g = 0; g < nGPU; ++g) needCalib |= (speedEMA[g] <= 0.0);
    if (needCalib) {
        int calibTarget = TILE_MAX;
        for (size_t g = 0; g < nGPU; ++g) {
            calibTarget = std::min(calibTarget, gpuFleet.ctx(g).tileTarget());
        }
        const std::vector<Tile> calibTiles = buildTiles(width, height, calibTarget);
        const Tile& ct = calibTiles[calibTiles.size() / 2];
        std::vector<std::thread> calib;
        for (size_t g = 0; g < nGPU; ++g) {
            calib.emplace_back([&, g] {
                auto& ctx = gpuFleet.ctx(g);
                GPUCameraData cd = camTemplate;
                cd.tileOffsetX = ct.x();
                cd.tileOffsetY = ct.y();
                cd.tileW = ct.z();
                cd.tileH = ct.w();
                cd.currentSampleOffset = 1;
                cd.dispatchSamples = 1;
                ctx.updateCameraData(cd);
                auto t0 = std::chrono::steady_clock::now();
                ctx.dispatchWavefront(ct.z(), ct.w(), maxBounces, 1, 0);
                double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                speedEMA[g] = 1.0 / std::max(ms, 1e-3);
            });
        }
        for (auto& t : calib) t.join();
    }

    double speedSum = 0.0;
    for (size_t g = 0; g < nGPU; ++g) speedSum += speedEMA[g];
    std::vector<int> counts(nGPU, 0);
    int assigned = 0;
    size_t fastest = 0;
    for (size_t g = 0; g < nGPU; ++g) {
        counts[g] = (int)std::floor(samplesPerPixel * speedEMA[g] / speedSum);
        assigned += counts[g];
        if (speedEMA[g] > speedEMA[fastest]) fastest = g;
    }
    counts[fastest] += samplesPerPixel - assigned;

    for (size_t g = 0; g < nGPU; ++g) {
        auto& ctx = gpuFleet.ctx(g);
        const float* pix = (g == 0 && buffersPreSeeded) ? seedPix.data() : zeros.data();
        const float* ad  = (g == 0 && buffersPreSeeded) ? seedAd.data()  : zeros.data();
        ctx.uploadToBuffer(ctx.outBuffer, pix, bufBytes);
        ctx.uploadToBuffer(ctx.adaptiveBuffer, ad, bufBytes);
    }

    std::vector<double> msSpent(nGPU, 0.0);
    std::vector<std::thread> workers;
    for (size_t g = 0; g < nGPU; ++g) {
        int myStart = start, myCount = counts[g];
        start += myCount;
        if (myCount <= 0) continue;
        workers.emplace_back([&, g, myStart, myCount] {
            auto t0 = std::chrono::steady_clock::now();
            const std::vector<Tile> myTiles = buildTiles(width, height, gpuFleet.ctx(g).tileTarget());
            for (const auto& t : myTiles) {
                GPUCameraData cd = camTemplate;
                cd.tileOffsetX = t.x();
                cd.tileOffsetY = t.y();
                cd.tileW = t.z();
                cd.tileH = t.w();
                cd.currentSampleOffset = sampleOffset;
                cd.dispatchSamples = myCount;
                gpuFleet.ctx(g).updateCameraData(cd);
                gpuFleet.ctx(g).dispatchWavefront(t.z(), t.w(), maxBounces, myCount, myStart);
            }
            msSpent[g] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        });
    }
    for (auto& w : workers) w.join();

    for (size_t g = 0; g < nGPU; ++g) {
        if (counts[g] > 0 && msSpent[g] > 0.0) {
            double measured = double(counts[g]) / msSpent[g];
            speedEMA[g] = 0.5 * speedEMA[g] + 0.5 * measured;
        }
    }

    std::vector<float> merged(pixFloats, 0.0f), mergedAd(pixFloats, 0.0f), tmp(pixFloats);
    for (size_t g = 0; g < nGPU; ++g) {
        auto& ctx = gpuFleet.ctx(g);
        if (g != 0 && counts[g] <= 0) continue;
        const float* src = ctx.readbackOut(bufBytes);
        for (size_t i = 0; i < pixFloats; ++i) merged[i] += src[i];

        ctx.downloadFromBuffer(ctx.adaptiveBuffer, tmp.data(), bufBytes);
        for (size_t i = 0; i < pixFloats; ++i) mergedAd[i] += tmp[i];
    }
    vkCtx.uploadToBuffer(vkCtx.outBuffer, merged.data(), bufBytes);
    vkCtx.uploadToBuffer(vkCtx.adaptiveBuffer, mergedAd.data(), bufBytes);
}

template<typename T>
static frame collectFinalOut(InFlightFrame& pending) {
    if (!pending.pending) return frame();
    vkCtx.awaitPostSlot(pending.postSlot);
    pending.pending = false;

    frame outFrame(pending.width, pending.height, pending.colorformat);
    std::vector<float> colorBuffer(size_t(pending.width) * size_t(pending.height) * 3);
    void* mappedData;
    vkMapMemory(vkCtx.device, vkCtx.finalOutMem[pending.postSlot], 0, colorBuffer.size() * sizeof(float), 0, &mappedData);
    memcpy(colorBuffer.data(), mappedData, colorBuffer.size() * sizeof(float));
    vkUnmapMemory(vkCtx.device, vkCtx.finalOutMem[pending.postSlot]);

    outFrame.setData(colorBuffer, frame::colormap::RGB);
    return outFrame;
}


template<typename T>
InFlightFrame Octree<T>::beginFastRenderFrameVulkan(const Camera& cam, int height, int width, frame::colormap colorformat) {
    TIME_FUNCTION;
    updateStreaming(cam);
    vkCtx.init();
    int emissiveCount = 0;
    prepareBrickFrame(cam, emissiveCount);
    // distant bricks trace at coarser levels once a pixel covers two or more voxels
    vkCtx.setBrickLod(2.0f * std::tan(cam.fovRad() * 0.5f) / float(height), BRICK_LOD_LEVELS);

    size_t skyW, skyH;
    const std::vector<Eigen::Vector4f>& skyData = getCachedSkyData(skyW, skyH);
    float aspect = static_cast<float>(width) / height;
    float tanHalfFov = tan(cam.fovRad() * 0.5f);
    float invFogRange = 1.0f / std::max(0.001f, maxDistance_ - lodMinDistance_);
    Vec3 camBasisRight_, camBasisUp_, camBasisFwd_;
    cam.orthonormalBasis(camBasisRight_, camBasisUp_, camBasisFwd_);
    GPUCameraData camData = {
        cam.origin, lodMinDistance_, camBasisFwd_, invLodf, camBasisUp_, 0.1f, camBasisRight_, maxDistance_,
        skylight_, tanHalfFov * aspect, backgroundColor_, tanHalfFov,
        width, height, 1, 1, invFogRange, frameCounter_++, (int)skyW, (int)skyH, 0, 1, 0,
        0, (uint32_t)brickLightPoints_.size(), 0, 0, emissiveCount, 1
    };
    size_t outSize = width * height * 5 * sizeof(float);
    vkCtx.updateCommonBuffers(outSize, camData);
    vkCtx.updateSkyboxBuffer(skyData);

    InFlightFrame pending;
    pending.width = width;
    pending.height = height;
    pending.outSize = outSize;
    pending.colorformat = colorformat;
    pending.pending = true;
    pending.slot = vkCtx.submitFastFullFrame(width, height, outSize);
    return pending;
}

template<typename T>
frame Octree<T>::endFastRenderFrameVulkan(InFlightFrame& pending) {
    TIME_FUNCTION;
    if (!pending.pending) return frame();

    vkCtx.awaitFastFullFrame(pending.slot);
    vkCtx.recordFastGpuTime(pending.slot);
    pending.pending = false;

    const int width = pending.width;
    const int height = pending.height;
    frame outFrame(width, height, pending.colorformat);
    std::vector<float> colorBuffer(width * height * 3);

    const float* raw = vkCtx.readbackSlot(pending.slot);
    if (!raw) return frame();
    const int pixelCount = width * height;
    for (int i = 0; i < pixelCount; ++i) {
        int outIdx = i * 3;
        int inIdx = i * 5;
        colorBuffer[outIdx] = std::clamp(raw[inIdx], 0.0f, 1.0f);
        colorBuffer[outIdx + 1] = std::clamp(raw[inIdx + 1], 0.0f, 1.0f);
        colorBuffer[outIdx + 2] = std::clamp(raw[inIdx + 2], 0.0f, 1.0f);
    }

    outFrame.setData(colorBuffer, frame::colormap::RGB);
    return outFrame;
}

template<typename T>
frame Octree<T>::fastRenderFrameVulkan(const Camera& cam, int height, int width, frame::colormap colorformat) {
    InFlightFrame pending = beginFastRenderFrameVulkan(cam, height, width, colorformat);
    return endFastRenderFrameVulkan(pending);
}

///@brief Order emissive proxy indices by radiant power so pickLight's best-first scan works
static void sortLightsByPower(const std::vector<GPURenderData>& points,
                              const std::vector<RenderMaterial>& materials,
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
        Vec3 emit = unpackRGB9E5(materials[p.materialIdx].chromaticity);
        float cr = float(p.color & 0xFFu) / 255.0f;
        float cg = float((p.color >> 8) & 0xFFu) / 255.0f;
        float cb = float((p.color >> 16) & 0xFFu) / 255.0f;
        float lum = 0.2126f * emit.x() * cr + 0.7152f * emit.y() * cg + 0.0722f * emit.z() * cb;
        lightRefs.push_back({lum * s2 * faceCells, li});
    }
    std::sort(lightRefs.begin(), lightRefs.end(),
              [](const LightRef& a, const LightRef& b) { return a.power > b.power; });
    for (size_t k = 0; k < lightRefs.size(); ++k) lights[k] = lightRefs[k].idx;
}

///@brief CPU version of sample_plan.comp, used when path tracing is split across GPUs
///@param guide Guide frame, width * height * 5 floats (rgb, depth, object id)
///@param width Guide width in pixels
///@param height Guide height in pixels
///@param lowW Path tracing width in pixels
///@param lowH Path tracing height in pixels
///@param samplesPerPixel Maximum samples per path traced pixel
///@param minS Minimum samples per path traced pixel
///@param adaptiveSeed Output adaptive buffer contents, lowW * lowH * 5 floats
///@param pixelSeed Output path-trace seed contents, lowW * lowH * 5 floats
static void planSamplesOnCpu(const std::vector<float>& guide, int width, int height, int lowW, int lowH,
                             int samplesPerPixel, int minS,
                             std::vector<float>& adaptiveSeed, std::vector<float>& pixelSeed) {
    adaptiveSeed.assign(size_t(lowW) * size_t(lowH) * 5, 0.0f);
    pixelSeed.assign(size_t(lowW) * size_t(lowH) * 5, 0.0f);
    const float invScaleX = float(width)  / float(lowW);
    const float invScaleY = float(height) / float(lowH);

    #pragma omp parallel for schedule(static)
    for (int ly = 0; ly < lowH; ++ly) {
        int y0 = (int)(ly * invScaleY);
        int y1 = std::min(height, std::max(y0 + 1, (int)((ly + 1) * invScaleY)));
        for (int lx = 0; lx < lowW; ++lx) {
            int x0 = (int)(lx * invScaleX);
            int x1 = std::min(width, std::max(x0 + 1, (int)((lx + 1) * invScaleX)));

            float lumMin = 1e30f, lumMax = -1e30f;
            float depthMin = 1e30f, depthMax = -1e30f;
            float firstObj = guide[(size_t(y0) * width + x0) * 5 + 4];
            bool objEdge = false;
            for (int y = y0; y < y1; ++y) {
                for (int x = x0; x < x1; ++x) {
                    size_t gi = (size_t(y) * width + x) * 5;
                    float lum = 0.2126f * guide[gi] + 0.7152f * guide[gi + 1] + 0.0722f * guide[gi + 2];
                    lumMin = std::min(lumMin, lum);
                    lumMax = std::max(lumMax, lum);
                    float d = guide[gi + 3];
                    if (d < 1e29f) {
                        depthMin = std::min(depthMin, d);
                        depthMax = std::max(depthMax, d);
                    }
                    if (guide[gi + 4] != firstObj) objEdge = true;
                }
            }

            float contrast = std::max(0.0f, lumMax - lumMin);
            float depthEdge = 0.0f;
            if (depthMax > depthMin && depthMin < 1e29f)
                depthEdge = std::min(1.0f, (depthMax - depthMin) / std::max(depthMin, 0.1f));
            float importance = std::clamp(0.15f + 1.5f * contrast + 0.4f * (objEdge ? 1.0f : 0.0f) + 0.4f * depthEdge,
                                          0.0f, 1.0f);
            int req = std::clamp((int)std::floor(samplesPerPixel * importance + 0.5f), minS, samplesPerPixel);

            size_t ai = (size_t(ly) * lowW + lx) * 5;
            adaptiveSeed[ai + 2] = (float)req;
            int cx = std::min(width - 1,  (int)((lx + 0.5f) * invScaleX));
            int cy = std::min(height - 1, (int)((ly + 0.5f) * invScaleY));
            pixelSeed[ai + 4] = guide[(size_t(cy) * width + cx) * 5 + 4];
        }
    }
}

template<typename T>
InFlightFrame Octree<T>::beginSuperBlendedRenderFrameVulkan(const Camera& cam, int height, int width, float ptScale,
                frame::colormap colorformat, int samplesPerPixel, int maxBounces, bool globalIllumination,
                bool useLod, int minSamplesPerPixel) {
    TIME_FUNCTION;
    vkCtx.awaitPostPass();
    vkCtx.awaitAllFastFrames();
    updateStreaming(cam);
    // optimize();
    gpuFleet.init();
    Vec3 globalMin, globalMax;
    int emissiveCount = 0;
    prepareWavefrontScene(globalMin, globalMax, emissiveCount);

    float aspect = static_cast<float>(width) / height;
    float fovRad = cam.fovRad();
    float tanHalfFov = tan(fovRad * 0.5f);
    float invFogRange = 1.0f / std::max(0.001f, maxDistance_ - lodMinDistance_);

    size_t skyW, skyH;
    const std::vector<Eigen::Vector4f>& skyData = getCachedSkyData(skyW, skyH);
    vkCtx.updateSkyboxBuffer(skyData);

    int lowW = std::max(1, static_cast<int>(width * ptScale));
    int lowH = std::max(1, static_cast<int>(height * ptScale));

    Vec3 camBasisRight_, camBasisUp_, camBasisFwd_;
    cam.orthonormalBasis(camBasisRight_, camBasisUp_, camBasisFwd_);
    GPUCameraData fastCamData = {
        cam.origin, lodMinDistance_, camBasisFwd_, invLodf, camBasisUp_, 0.1f, camBasisRight_, maxDistance_,
        skylight_, tanHalfFov * aspect, backgroundColor_, tanHalfFov,
        width, height, 1, useLod ? 1 : 0, invFogRange, frameCounter_, (int)skyW, (int)skyH, 0, 1, 2,
        0, (uint32_t)brickLightPoints_.size(), 0, 0, emissiveCount, 1
    };

    size_t fastOutSize = size_t(width) * size_t(height) * 5 * sizeof(float);
    vkCtx.updateCommonBuffers(fastOutSize, fastCamData);

    updateBrickRadianceVolume(cam, globalMin, globalMax);

    fastCamData.tileOffsetX = 0;
    fastCamData.tileOffsetY = 0;
    vkCtx.updateCameraData(fastCamData);
    for (size_t g = 0; g < gpuFleet.count(); ++g)
        gpuFleet.ctx(g).setBrickLod(2.0f * tanHalfFov / float(height), useLod ? BRICK_LOD_LEVELS : 0u);
    const uint32_t guideSlot = vkCtx.submitFastFullFrame(width, height, fastOutSize);
    const int minS = std::clamp(minSamplesPerPixel, 1, samplesPerPixel);

    // Single GPU: the guide stays on the GPU and the sample plan is computed there.
    // Several GPUs: the others need the plan too, so it is built on the CPU and uploaded.
    const bool planOnGpu = gpuFleet.count() <= 1 && vkCtx.keepGuideOnGpu(fastOutSize);
    std::vector<float> guide, adaptiveSeed, pixelSeed;
    if (!planOnGpu) {
        vkCtx.awaitFastFullFrame(guideSlot);
        guide.resize(size_t(width) * size_t(height) * 5);
        const float* raw = vkCtx.readbackSlot(guideSlot);
        if (raw) memcpy(guide.data(), raw, fastOutSize);
        planSamplesOnCpu(guide, width, height, lowW, lowH, samplesPerPixel, minS, adaptiveSeed, pixelSeed);
    }

    GPUCameraData pbrCamData = {
        cam.origin, lodMinDistance_, camBasisFwd_, invLodf, camBasisUp_, 0.1f, camBasisRight_, maxDistance_,
        skylight_, tanHalfFov * aspect, backgroundColor_, tanHalfFov,
        lowW, lowH, maxBounces, useLod ? 1 : 0, invFogRange, frameCounter_++,
        (int)skyW, (int)skyH, 0, 0, globalIllumination ? 1 : 0,
        0, (uint32_t)brickLightPoints_.size(), 0, 0, emissiveCount, samplesPerPixel,
        SELL_LUT_WAVELENGTHS, SELL_LUT_SECONDARY
    };

    size_t pixFloats = lowW * lowH * 5;
    size_t pbrOutSize = pixFloats * sizeof(float);

    float wcCell = brickWorld_.voxelSize > 0.0f ? brickWorld_.voxelSize : 1.0f;
    pbrCamData.wcEnabled = globalIllumination ? 1 : 0;
    pbrCamData.wcOrigin = nodeAt(root_)->bounds().first;
    pbrCamData.wcInvCellSize = 1.0f / wcCell;
    pbrCamData.wcCapacity = WC_CAPACITY;
    pbrCamData.wcFrame = frameCounter_;
    pbrCamData.wcMaxAge = WC_MAX_AGE;

    Vec3 ddgiOrigin, ddgiSpacing;
    Eigen::Vector3i ddgiScroll;
    placeProbeGrid(cam, globalMin, globalMax, ddgiOrigin, ddgiSpacing, ddgiScroll);
    pbrCamData.ddgiEnabled = (globalIllumination) ? 1.0f : 0.0f;
    pbrCamData.ddgiOrigin = ddgiOrigin;
    pbrCamData.ddgiSpacing = ddgiSpacing;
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

    for (size_t g = 0; g < gpuFleet.count(); ++g) {
        auto& ctx = gpuFleet.ctx(g);
        uploadFogVolumes(ctx, pbrCamData, fogVolumes_);
        ctx.updateCommonBuffers(pbrOutSize, pbrCamData);
        if (g > 0) ctx.updateSkyboxBuffer(skyData);
        if (!planOnGpu) {
            ctx.uploadToBuffer(ctx.adaptiveBuffer, adaptiveSeed.data(), adaptiveSeed.size() * sizeof(float));
            ctx.uploadToBuffer(ctx.outBuffer, pixelSeed.data(), pixelSeed.size() * sizeof(float));
        }
    }
    if (planOnGpu) vkCtx.planSamplesOnGpu(width, height, lowW, lowH, samplesPerPixel, minS);

    if (globalIllumination) {
        vkCtx.ensureWorldCache(WC_CAPACITY);
        vkCtx.ensureReservoirs(WC_CAPACITY);
        vkCtx.ensureDDGIBuffers(uint32_t(DDGI_PROBES_X * DDGI_PROBES_Y * DDGI_PROBES_Z));
        vkCtx.writeWavefrontDescriptors();
        vkCtx.dispatchDDGIUpdate(uint32_t(DDGI_PROBES_X * DDGI_PROBES_Y * DDGI_PROBES_Z));
    }

    runWavefrontTilesMultiGPU(lowW, lowH, pbrCamData, samplesPerPixel, maxBounces, 1, pixFloats, pbrOutSize, true);

    if (!vkCtx.svgfEnabled || !vkCtx.submitSVGF(lowW, lowH, samplesPerPixel, pbrCamData, false)) {
        vkCtx.dispatchSmoothPasses(lowW, lowH, samplesPerPixel, 2, false);
    }
    vkCtx.ensureLowResBuffer(pbrOutSize);
    vkCtx.copyBuffer(vkCtx.device, vkCtx.outBuffer, vkCtx.lowResOutBuffer, pbrOutSize);

    vkCtx.updateCommonBuffers(fastOutSize, fastCamData);
    if (planOnGpu) vkCtx.restoreGuideFromGpu(fastOutSize);
    else vkCtx.uploadToBuffer(vkCtx.outBuffer, guide.data(), fastOutSize);

    vkCtx.dispatchBlend(width, height, lowW, lowH, ptScale, 1, true);

    InFlightFrame pending;
    pending.width = width;
    pending.height = height;
    pending.outSize = fastOutSize;
    pending.colorformat = colorformat;
    pending.pending = true;
    pending.postSlot = vkCtx.lastPostSlot;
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


// =====================================================================================
// Brick geometry source
// =====================================================================================
template<typename T>
void Octree<T>::markReusablePalette(BrickGPUData& g) const {
    for (GPUPaletteEntry& p : g.palette) {
        p.flags &= ~uint32_t(PALETTE_FLAG_REUSE);
        if (!(p.flags & PALETTE_FLAG_STATIC)) continue;
        const float alpha = float(p.colorRGBA8 >> 24) / 255.0f;
        const RenderMaterial m = renderMaterials_.get(p.renderMatIdx);
        if (1.0f - alpha > 0.05f) continue;                      // transmissive
        if (m.roughness < 0.25f) continue;                       // glossy
        if (m.metallic > 0.5f && m.roughness < 0.5f) continue;   // shiny metal
        p.flags |= PALETTE_FLAG_REUSE;
    }
}

template<typename T>
void Octree<T>::rebuildBricks(float voxelSize) {
    TIME_FUNCTION;
    brickWorld_ = buildBrickWorld(voxelSize, &brickStats_);
    brickGpu_ = brickFlatten(brickWorld_);
    markReusablePalette(brickGpu_);
    vkCtx.init();
    if (gpuFleet.count() > 0) {
        for (size_t g = 0; g < gpuFleet.count(); ++g) gpuFleet.ctx(g).uploadBricksFull(brickGpu_);
    } else {
        vkCtx.uploadBricksFull(brickGpu_);
    }
    for (auto& kv : brickWorld_.objects) {
        for (auto& b : kv.second.bricks) b.dirty = false;
    }
    rebuildBrickLights();
    bricksDirty_ = false;
    bricksUploaded_ = true;
}

template<typename T>
void Octree<T>::brickSetVoxel(int objectId, const Vec3& worldPos, uint8_t paletteIdx) {
    if (!bricksUploaded_) return;
    auto it = brickWorld_.objects.find(objectId);
    if (it == brickWorld_.objects.end()) return;
    Eigen::Vector3i c = it->second.toLattice(worldPos);
    size_t brickCountBefore = it->second.bricks.size();
    it->second.setVoxel(c.x(), c.y(), c.z(), paletteIdx);
    // a new brick changes the BLAS primitive set, which needs a full rebuild
    if (it->second.bricks.size() != brickCountBefore) bricksDirty_ = true;
}

///@brief Expand the emissive voxels of the brick world into the point-array format so the
///       fast shader's light sampling (pickLight / emissiveIndices) is unchanged.
template<typename T>
void Octree<T>::rebuildBrickLights() {
    std::vector<RenderMaterial> materials;
    {
        s_lock matLock(renderMaterials_.mutex);
        materials = renderMaterials_.materials;
    }
    brickLightPoints_.clear();
    brickLightIndices_.clear();
    brickExpand(brickWorld_, [&](const VoxelSource& v) {
        if (v.renderMatIdx >= materials.size()) return;
        if (materials[v.renderMatIdx].chromaticity == 0u) return;
        brickLightPoints_.push_back({v.position, v.size, v.colorRGBA8, v.renderMatIdx, v.objectId, EXTENT_UNIT});
    });
    mergeEmissiveProxies(brickLightPoints_, materials, brickLightIndices_);
    sortLightsByPower(brickLightPoints_, materials, brickLightIndices_);
}

template<typename T>
void Octree<T>::ensureBricksUploaded(Vec3& boundsMin, Vec3& boundsMax) {
    TIME_FUNCTION;
    brickUploadWasFull_ = false;
    brickUploadTouched_.clear();
    if (bricksDirty_ || !bricksUploaded_) {
        rebuildBricks(0.0f);
        brickUploadWasFull_ = true;
    } else {
        brickUploadTouched_ = brickFlattenDirty(brickWorld_, brickGpu_);
        if (!brickUploadTouched_.empty()) {
            if (gpuFleet.count() > 0) {
                for (size_t g = 0; g < gpuFleet.count(); ++g) {
                    gpuFleet.ctx(g).uploadBricksDirty(brickGpu_, brickUploadTouched_);
                }
            } else {
                vkCtx.uploadBricksDirty(brickGpu_, brickUploadTouched_);
            }
            rebuildBrickLights();
        }
    }
    // A GPU that joined the fleet after the bricks were first uploaded (the fast paths only
    // touch vkCtx) has no brick world yet; give it the full copy.
    for (size_t g = 0; g < gpuFleet.count(); ++g) {
        auto& ctx = gpuFleet.ctx(g);
        if (ctx.brickCount != brickGpu_.headers.size() || !ctx.brickAsValid) {
            ctx.uploadBricksFull(brickGpu_);
        }
    }

    boundsMin = Vec3::Constant(std::numeric_limits<float>::max());
    boundsMax = Vec3::Constant(std::numeric_limits<float>::lowest());
    for (const GPUAabb& a : brickGpu_.aabbs) {
        boundsMin = boundsMin.cwiseMin(Vec3(a.minX, a.minY, a.minZ));
        boundsMax = boundsMax.cwiseMax(Vec3(a.maxX, a.maxY, a.maxZ));
    }
    if (brickGpu_.aabbs.empty()) {
        boundsMin = Vec3::Zero();
        boundsMax = Vec3::Ones();
    }
}

template<typename T>
void Octree<T>::prepareBrickFrame(const Camera& cam, int& emissiveCount) {
    Vec3 boundsMin, boundsMax;
    ensureBricksUploaded(boundsMin, boundsMax);

    const std::vector<GPUMaterial>* gpuMaterials = nullptr;
    const std::vector<float>* sellLUT = nullptr;
    size_t sellRows = 0;
    renderMaterials_.retrieveGPUMaterials(buildGPUMaterialCache, gpuMaterials, sellLUT, sellRows);
    vkCtx.updateMaterialBuffer(*gpuMaterials);
    vkCtx.updateSellmeierBuffer(*sellLUT, SELL_LUT_WAVELENGTHS, sellRows);

    // the shader indexes these buffers unconditionally, so keep one dummy entry when empty
    emissiveCount = (int)brickLightIndices_.size();
    std::vector<GPURenderData> lightPoints = brickLightPoints_;
    std::vector<uint32_t> lightIndices = brickLightIndices_;
    if (lightPoints.empty()) lightPoints.push_back(GPURenderData{});
    if (lightIndices.empty()) lightIndices.push_back(0);
    vkCtx.updateEmissiveProxyBuffer(lightPoints);
    vkCtx.updateLightBuffer(lightIndices);

    updateBrickRadianceVolume(cam, boundsMin, boundsMax);
}

template<typename T>
bool Octree<T>::prepareWavefrontScene(Vec3& boundsMin, Vec3& boundsMax, int& emissiveCount) {
    TIME_FUNCTION;
    ensureBricksUploaded(boundsMin, boundsMax);
    const bool sceneChanged = brickUploadWasFull_ || !brickUploadTouched_.empty();

    const std::vector<GPUMaterial>* gpuMaterials = nullptr;
    const std::vector<float>* sellLUT = nullptr;
    size_t sellRows = 0;
    renderMaterials_.retrieveGPUMaterials(buildGPUMaterialCache, gpuMaterials, sellLUT, sellRows);

    // the shaders index these buffers unconditionally, so keep one dummy entry when empty
    emissiveCount = (int)brickLightIndices_.size();
    std::vector<GPURenderData> lightPoints = brickLightPoints_;
    std::vector<uint32_t> lightIndices = brickLightIndices_;
    if (lightPoints.empty()) lightPoints.push_back(GPURenderData{});
    if (lightIndices.empty()) lightIndices.push_back(0);

    for (size_t g = 0; g < gpuFleet.count(); ++g) {
        auto& ctx = gpuFleet.ctx(g);
        ctx.updateMaterialBuffer(*gpuMaterials);
        ctx.updateSellmeierBuffer(*sellLUT, SELL_LUT_WAVELENGTHS, sellRows);
        if (sceneChanged || !ctx.pbrPointsResident) {
            ctx.updateEmissiveProxyBuffer(lightPoints);
            ctx.updateLightBuffer(lightIndices);
            ctx.pbrPointsResident = true;
        }
    }
    return sceneChanged;
}

template<typename T>
void Octree<T>::updateBrickRadianceVolume(const Camera& cam, const Vec3& boundsMin, const Vec3& boundsMax) {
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
    vkCtx.vctBuildVolumeBricks(volMin, side, true, brickGpu_, brickUploadWasFull_, brickUploadTouched_);
}

template<typename T>
void Octree<T>::placeProbeGrid(const Camera& cam, const Vec3& sceneMin, const Vec3& sceneMax,
                               Vec3& origin, Vec3& spacing, Eigen::Vector3i& scroll) const {
    const int counts[3] = {DDGI_PROBES_X, DDGI_PROBES_Y, DDGI_PROBES_Z};
    for (int a = 0; a < 3; ++a) {
        const int n = counts[a];
        const float ext = std::max(sceneMax[a] - sceneMin[a], 1e-3f);
        if (ext <= float(n - 1) * giProbeSpacing_) {
            spacing[a] = ext / float(n - 1);
            origin[a] = sceneMin[a];
            scroll[a] = 0;
        } else {
            const float sp = giProbeSpacing_;
            const int lo = int(std::floor(sceneMin[a] / sp));
            const int hi = int(std::ceil(sceneMax[a] / sp)) - (n - 1);
            const int cell = std::clamp(int(std::floor(cam.origin[a] / sp)) - (n - 1) / 2, lo, std::max(lo, hi));
            spacing[a] = sp;
            origin[a] = float(cell) * sp;
            scroll[a] = cell;
        }
    }
}

}