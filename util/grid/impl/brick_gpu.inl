struct alignas(16) GPUBrickParams {
    float voxelSize;
    uint32_t brickCount;
    float lodPixelAngle = 0.0f;
    uint32_t lodMaxLevel = 0;
};

GpuBuffer gpuBricks;
GpuBuffer gpuObjectHeaders;
GpuBuffer brickMats;
GpuBuffer brickOccs;
GpuBuffer brickPalette;
GpuBuffer brickAabbs;
GpuBuffer brickParamBuffer;
uint32_t brickCount = 0;

struct BrickBlas {
    VkAccelerationStructureKHR as = VK_NULL_HANDLE;
    VkDeviceAddress address = 0;
    uint32_t primitives = 0;
};
std::vector<BrickRegion> brickRegions;
std::vector<BrickBlas> brickBlases;
std::vector<uint8_t> brickRegionLevel;
///@property Distance out to which regions drew in full detail last frame (selectBrickRegions)
float brickFullDetailDistance = 0.0f;
///@brief Orders region indices by distance, nearest first
struct BrickRegionNearer {
    const std::vector<float>* dist;
    bool operator()(uint32_t a, uint32_t b) const { return (*dist)[a] < (*dist)[b]; }
};
bool brickTlasDirty = true;
VkAccelerationStructureKHR brickTlas = VK_NULL_HANDLE;
GpuBuffer brickBlasStorage;
GpuBuffer brickTlasStorage;
GpuBuffer brickScratch;
GpuBuffer brickTlasScratch;
GpuBuffer brickInstanceBuffer;
bool brickAsValid = false;
uint32_t brickAsPrimCount = 0;

bool brickInitialized = false;

///@brief Ensure `b` holds at least `bytes`, growing by half again so a world that grows a little
///       each frame does not reallocate (and wait) every frame. Reallocation invalidates the AS.
void ensureBrickBuffer(GpuBuffer& b, VkDeviceSize bytes, VkBufferUsageFlags usage, bool withAddress) {
    usage |= VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (withAddress) usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    bytes = std::max<VkDeviceSize>(bytes, 256);
    if (b.buffer && bytes <= b.capacity) return;
    if (ensureBuffer(b, bytes + bytes / 2, usage)) {
        brickAsValid = false;
        wfDescStale = true;
    }
}

///@brief One region copy into a device buffer through a temporary staging buffer
struct BrickCopy {
    VkBuffer dst;
    VkDeviceSize dstOffset;
    const void* src;
    VkDeviceSize size;
};

///@brief Records the copy of several regions through one staging buffer, in queue order
///       (frames still running keep reading the old contents); the staging buffer is freed
///       once the copy has run
void uploadBrickRegions(const std::vector<BrickCopy>& copies) {
    VkDeviceSize total = 0;
    for (const BrickCopy& c : copies) total += c.size;
    if (total == 0) return;

    VkCommandBuffer cmd = rec();   // before stage(): starting a recording never submits
    const StagingSlice src = stage(total);
    std::vector<VkBufferCopy> regions(copies.size());
    VkDeviceSize offset = 0;
    for (size_t i = 0; i < copies.size(); ++i) {
        memcpy(src.data + offset, copies[i].src, copies[i].size);
        regions[i] = VkBufferCopy{src.offset + offset, copies[i].dstOffset, copies[i].size};
        offset += copies[i].size;
    }

    const int timer = gpuTimerBegin(cmd);
    passBarrier(cmd);
    for (size_t i = 0; i < copies.size(); ++i) {
        if (copies[i].size) vkCmdCopyBuffer(cmd, src.buffer, copies[i].dst, 1, &regions[i]);   // a copy of nothing is invalid
    }
    gpuTimerEnd(cmd, timer, "brick upload");
}

GPUBrickParams brickParams;

///@brief Sends brickParams to the GPU in queue order
void writeBrickParams() {
    uploadDeviceLocal(brickParamBuffer, &brickParams, sizeof(brickParams), sizeof(brickParams),
                      VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true);
}

///@brief Sets how far away bricks switch to their coarser levels
///@param pixelAngle World size of one output pixel per unit of distance (2 tan(fov/2) / height)
///@param maxLevel Coarsest level allowed, 0 to always trace full detail
void setBrickLod(float pixelAngle, uint32_t maxLevel) {
    maxLevel = std::min(maxLevel, BRICK_LOD_LEVELS);
    if (brickParams.lodPixelAngle == pixelAngle && brickParams.lodMaxLevel == maxLevel) return;
    brickParams.lodPixelAngle = pixelAngle;
    brickParams.lodMaxLevel = maxLevel;
    writeBrickParams();
}

void initBrickBuffers() {
    if (brickInitialized) return;
    writeBrickParams();
    brickInitialized = true;
}

///@brief Full upload of a flattened brick world + (re)build of its BLAS/TLAS.
void uploadBricksFull(const BrickGPUData& g) {
    initBrickBuffers();
    if (!brickInitialized || g.bricks.empty()) return;

    const VkDeviceSize brickBytes = g.bricks.size() * sizeof(GPUBrick);
    const VkDeviceSize objectHeaderBytes = g.objectHeaders.size() * sizeof(GPUObjectHeader);
    const VkDeviceSize matBytes = g.matWords.size() * sizeof(uint32_t);
    const VkDeviceSize occBytes = g.occWords.size() * sizeof(uint32_t);
    const VkDeviceSize paletteBytes = g.palette.size() * sizeof(GPUPaletteEntry);
    const VkDeviceSize aabbBytes = g.aabbs.size() * sizeof(GPUAabb);
    const VkBufferUsageFlags storage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    const VkBufferUsageFlags asInput = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | storage;

    ensureBrickBuffer(gpuBricks, brickBytes, storage, false);
    ensureBrickBuffer(gpuObjectHeaders, objectHeaderBytes, storage, false);
    ensureBrickBuffer(brickMats, matBytes, storage, false);
    ensureBrickBuffer(brickOccs, occBytes, storage, false);
    ensureBrickBuffer(brickPalette, paletteBytes, storage, false);
    ensureBrickBuffer(brickAabbs, aabbBytes, asInput, true);

    uploadBrickRegions({
        {gpuBricks.buffer, 0, g.bricks.data(), brickBytes},
        {gpuObjectHeaders.buffer, 0, g.objectHeaders.data(), objectHeaderBytes},
        {brickMats.buffer, 0, g.matWords.data(), matBytes},
        {brickOccs.buffer, 0, g.occWords.data(), occBytes},
        {brickPalette.buffer, 0, g.palette.data(), paletteBytes},
        {brickAabbs.buffer, 0, g.aabbs.data(), aabbBytes},
    });

    brickParams.voxelSize = g.voxelSize;
    brickParams.brickCount = static_cast<uint32_t>(g.bricks.size());
    writeBrickParams();

    brickCount = static_cast<uint32_t>(g.bricks.size());
    brickRegions = g.regions;
    brickRegionLevel.assign(brickRegions.size(), 0u);
    buildBrickAccelerationStructures();
}

///@brief Partial upload: only the bricks listed in `touched` (from brickFlattenDirty)
void uploadBricksDirty(const BrickGPUData& g, const std::vector<uint32_t>& touched, bool boxGrew) {
    if (!brickInitialized || touched.empty()) return;
    // a brick whose palette data outgrew its slot moved past the end of the buffer's room
    if (g.bricks.size() != brickCount || g.matWords.size() * sizeof(uint32_t) > brickMats.capacity) {
        uploadBricksFull(g);
        return;
    }
    std::vector<BrickCopy> copies;
    copies.reserve(touched.size() * 4 + 1);
    copies.push_back({gpuObjectHeaders.buffer, 0, g.objectHeaders.data(),
                      g.objectHeaders.size() * sizeof(GPUObjectHeader)});   // moving objects' origins
    for (uint32_t i : touched) {
        const GPUBrick& h = g.bricks[i];
        copies.push_back({gpuBricks.buffer, i * sizeof(GPUBrick), &h, sizeof(GPUBrick)});
        if (g.matSize[i] > 0) {
            copies.push_back({brickMats.buffer, h.matWordOffset * sizeof(uint32_t),
                              &g.matWords[h.matWordOffset], g.matSize[i] * sizeof(uint32_t)});
        }
        copies.push_back({brickOccs.buffer, size_t(i) * BRICK_OCC_STRIDE * sizeof(uint32_t),
                          &g.occWords[size_t(i) * BRICK_OCC_STRIDE], BRICK_OCC_STRIDE * sizeof(uint32_t)});
    }
    std::vector<uint8_t> regionTouched;
    if (boxGrew) {
        regionTouched.assign(brickRegions.size(), 0u);
        for (uint32_t i : touched) {
            copies.push_back({brickAabbs.buffer, i * sizeof(GPUAabb), &g.aabbs[i], sizeof(GPUAabb)});
            regionTouched[brickRegionOf(i)] = 1u;
        }
    }
    uploadBrickRegions(copies);
    if (boxGrew) buildBrickAccelerationStructures(&regionTouched);
}

///@brief The region holding a brick: regions lie one after another, each its bricks then its
///       far bricks, so it is the last region starting at or before the brick
uint32_t brickRegionOf(uint32_t brick) const {
    uint32_t lo = 0, hi = uint32_t(brickRegions.size());
    while (hi - lo > 1) {
        const uint32_t mid = (lo + hi) / 2;
        if (brickRegions[mid].first[0] <= brick) lo = mid;
        else hi = mid;
    }
    return lo;
}

void createBrickAccelerationStructure(VkAccelerationStructureTypeKHR type, VkDeviceSize size,
                                      GpuBuffer& storage, VkAccelerationStructureKHR& as) {
    // an existing structure that is big enough is rebuilt in place, in queue order
    if (as && size <= storage.capacity) return;
    if (as) {
        finish();   // recorded or running work may still trace it
        pfn_vkDestroyAccelerationStructureKHR(device, as, nullptr);
        as = VK_NULL_HANDLE;
        wfDescStale = true;
    }
    destroyBuffer(storage);
    size += size / 2;   // room to grow without recreating
    ensureBuffer(storage, size, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);

    VkAccelerationStructureCreateInfoKHR createInfo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
    createInfo.buffer = storage.buffer;
    createInfo.size = size;
    createInfo.type = type;
    pfn_vkCreateAccelerationStructureKHR(device, &createInfo, nullptr, &as);
}

///@brief Builds the BLASes of every region and level (one batched build), then the TLAS. The
///       BLASes are rebuilt in place when the layout matches the last one (an edit grew a box)
///@param onlyRegions If given and the layout matches, only regions flagged non-zero are rebuilt
void buildBrickAccelerationStructures(const std::vector<uint8_t>* onlyRegions = nullptr) {
    const uint32_t levels = BRICK_FAR_LEVELS + 1;
    const size_t slots = brickRegions.size() * levels;
    bool sameLayout = brickBlases.size() == slots;
    for (size_t i = 0; sameLayout && i < slots; ++i)
        sameLayout = brickBlases[i].primitives == brickRegions[i / levels].count[i % levels];

    std::vector<VkAccelerationStructureGeometryKHR> geoms;
    std::vector<VkAccelerationStructureBuildGeometryInfoKHR> builds;
    std::vector<VkAccelerationStructureBuildRangeInfoKHR> ranges;
    std::vector<VkAccelerationStructureBuildSizesInfoKHR> sizes;
    std::vector<size_t> slotOf;
    geoms.reserve(slots);
    builds.reserve(slots);
    ranges.reserve(slots);
    sizes.reserve(slots);
    slotOf.reserve(slots);
    const VkDeviceAddress aabbBase = getBufferDeviceAddress(brickAabbs.buffer);
    for (size_t i = 0; i < slots; ++i) {
        const BrickRegion& r = brickRegions[i / levels];
        const uint32_t level = uint32_t(i % levels);
        if (r.count[level] == 0) continue;
        if (sameLayout && onlyRegions && !(*onlyRegions)[i / levels]) continue;
        VkAccelerationStructureGeometryKHR geom{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
        geom.geometryType = VK_GEOMETRY_TYPE_AABBS_KHR;
        geom.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
        geom.geometry.aabbs.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR;
        geom.geometry.aabbs.data.deviceAddress = aabbBase + VkDeviceAddress(r.first[level]) * sizeof(GPUAabb);
        geom.geometry.aabbs.stride = sizeof(GPUAabb);
        geoms.push_back(geom);
        VkAccelerationStructureBuildRangeInfoKHR range{};
        range.primitiveCount = r.count[level];
        ranges.push_back(range);
        slotOf.push_back(i);
    }
    for (size_t k = 0; k < geoms.size(); ++k) {
        VkAccelerationStructureBuildGeometryInfoKHR build{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
        build.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        build.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        build.geometryCount = 1;
        build.pGeometries = &geoms[k];
        builds.push_back(build);
        VkAccelerationStructureBuildSizesInfoKHR sz{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
        pfn_vkGetAccelerationStructureBuildSizesKHR(device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                                    &builds.back(), &ranges[k].primitiveCount, &sz);
        sizes.push_back(sz);
    }

    if (!sameLayout) {
        // a new layout: new structures, packed into one storage buffer
        bool any = false;
        for (const BrickBlas& bb : brickBlases) any |= bb.as != VK_NULL_HANDLE;
        if (any) finish();   // recorded or running work may still trace them
        for (BrickBlas& bb : brickBlases)
            if (bb.as) pfn_vkDestroyAccelerationStructureKHR(device, bb.as, nullptr);
        brickBlases.assign(slots, BrickBlas{});
        VkDeviceSize total = 0;
        std::vector<VkDeviceSize> offsets(sizes.size());
        for (size_t k = 0; k < sizes.size(); ++k) {
            offsets[k] = total;
            total += (sizes[k].accelerationStructureSize + 255) & ~VkDeviceSize(255);
        }
        if (total > brickBlasStorage.capacity) {
            destroyBuffer(brickBlasStorage);
            ensureBuffer(brickBlasStorage, std::max<VkDeviceSize>(total + total / 4, 256),
                         VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
        }
        for (size_t k = 0; k < sizes.size(); ++k) {
            VkAccelerationStructureCreateInfoKHR ci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
            ci.buffer = brickBlasStorage.buffer;
            ci.offset = offsets[k];
            ci.size = sizes[k].accelerationStructureSize;
            ci.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
            BrickBlas& bb = brickBlases[slotOf[k]];
            pfn_vkCreateAccelerationStructureKHR(device, &ci, nullptr, &bb.as);
            bb.primitives = ranges[k].primitiveCount;
        }
        for (size_t i = 0; i < slots; ++i)
            if (brickBlases[i].as == VK_NULL_HANDLE) brickBlases[i].primitives = brickRegions[i / levels].count[i % levels];
    }

    VkDeviceSize scratchTotal = 0;
    std::vector<VkDeviceSize> scratchOffsets(sizes.size());
    for (size_t k = 0; k < sizes.size(); ++k) {
        scratchOffsets[k] = scratchTotal;
        scratchTotal += (sizes[k].buildScratchSize + 255) & ~VkDeviceSize(255);
    }
    ensureBrickBuffer(brickScratch, scratchTotal + 256, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);   // + room to align
    const VkDeviceAddress scratchBase = (getBufferDeviceAddress(brickScratch.buffer) + 255) & ~VkDeviceAddress(255);
    std::vector<const VkAccelerationStructureBuildRangeInfoKHR*> rangePtrs(ranges.size());
    for (size_t k = 0; k < builds.size(); ++k) {
        builds[k].dstAccelerationStructure = brickBlases[slotOf[k]].as;
        builds[k].scratchData.deviceAddress = scratchBase + scratchOffsets[k];
        rangePtrs[k] = &ranges[k];
    }
    if (!builds.empty()) {
        VkCommandBuffer cmd = rec();
        const int timer = gpuTimerBegin(cmd);
        passBarrier(cmd);
        pfn_vkCmdBuildAccelerationStructuresKHR(cmd, uint32_t(builds.size()), builds.data(), rangePtrs.data());
        VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        barrier.srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
        barrier.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                             VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, 0, 1, &barrier, 0, nullptr, 0, nullptr);
        gpuTimerEnd(cmd, timer, "accel build");
    }
    for (BrickBlas& bb : brickBlases) {
        if (!bb.as) continue;
        VkAccelerationStructureDeviceAddressInfoKHR ai{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
        ai.accelerationStructure = bb.as;
        bb.address = pfn_vkGetAccelerationStructureDeviceAddressKHR(device, &ai);
    }
    brickAsValid = true;
    brickAsPrimCount = brickCount;
    brickTlasDirty = true;
    buildBrickTlas();
}

///@brief Builds the TLAS: one instance per region, of the level brickRegionLevel holds for it
void buildBrickTlas() {
    const uint32_t levels = BRICK_FAR_LEVELS + 1;
    std::vector<VkAccelerationStructureInstanceKHR> instances;
    instances.reserve(brickRegions.size());
    for (size_t r = 0; r < brickRegions.size(); ++r) {
        int level = brickRegionLevel.empty() ? 0 : int(brickRegionLevel[r]);
        while (level > 0 && brickRegions[r].count[level] == 0) --level;
        const BrickBlas& bb = brickBlases[r * levels + size_t(level)];
        if (!bb.as) continue;
        VkAccelerationStructureInstanceKHR inst{};
        inst.transform = {1.0f, 0.0f, 0.0f, 0.0f,
                          0.0f, 1.0f, 0.0f, 0.0f,
                          0.0f, 0.0f, 1.0f, 0.0f};
        inst.instanceCustomIndex = brickRegions[r].first[level];
        inst.mask = 0xFF;
        inst.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
        inst.accelerationStructureReference = bb.address;
        instances.push_back(inst);
    }
    if (instances.empty()) return;
    uploadDeviceLocal(brickInstanceBuffer, instances.data(), instances.size() * sizeof(VkAccelerationStructureInstanceKHR),
                      std::max<size_t>(brickRegions.size(), 1) * sizeof(VkAccelerationStructureInstanceKHR),
                      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                      true);

    VkAccelerationStructureGeometryKHR tlasGeom{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    tlasGeom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    tlasGeom.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
    tlasGeom.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    tlasGeom.geometry.instances.data.deviceAddress = getBufferDeviceAddress(brickInstanceBuffer);

    VkAccelerationStructureBuildGeometryInfoKHR tlasBuild{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    tlasBuild.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    tlasBuild.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    tlasBuild.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    tlasBuild.geometryCount = 1;
    tlasBuild.pGeometries = &tlasGeom;

    uint32_t maxInstances = uint32_t(std::max<size_t>(brickRegions.size(), 1));
    VkAccelerationStructureBuildSizesInfoKHR tlasSizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    pfn_vkGetAccelerationStructureBuildSizesKHR(device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                                &tlasBuild, &maxInstances, &tlasSizes);
    createBrickAccelerationStructure(VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
                                     tlasSizes.accelerationStructureSize, brickTlasStorage, brickTlas);
    ensureBrickBuffer(brickTlasScratch, tlasSizes.buildScratchSize + 256, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);

    VkCommandBuffer cmd = rec();
    passBarrier(cmd);
    VkMemoryBarrier before{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    before.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    before.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                         VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, 0, 1, &before, 0, nullptr, 0, nullptr);
    tlasBuild.dstAccelerationStructure = brickTlas;
    tlasBuild.scratchData.deviceAddress = (getBufferDeviceAddress(brickTlasScratch.buffer) + 255) & ~VkDeviceAddress(255);
    VkAccelerationStructureBuildRangeInfoKHR tlasRange{};
    tlasRange.primitiveCount = uint32_t(instances.size());
    const VkAccelerationStructureBuildRangeInfoKHR* pTlasRange = &tlasRange;
    pfn_vkCmdBuildAccelerationStructuresKHR(cmd, 1, &tlasBuild, &pTlasRange);
    VkMemoryBarrier after{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    after.srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    after.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                         0, 1, &after, 0, nullptr, 0, nullptr);
    brickTlasDirty = false;
}

///@brief Chooses each region's level of detail for this camera and rebuilds the TLAS if any
///       choice changed.
///@param camPos Camera position
///@param minDistance Without a budget, regions nearer than this always draw in full (Octree::setLODMinDistance)
///@param budgetBytes Bytes of full-detail brick data allowed, 0 for no budget
void selectBrickRegions(const Vec3& camPos, float minDistance, uint64_t budgetBytes) {
    if (brickRegions.empty()) return;
    const float pixelAngle = brickParams.lodPixelAngle;
    const bool enabled = brickParams.lodMaxLevel > 0 && pixelAngle > 0.0f;
    std::vector<float> dist(brickRegions.size());
    for (size_t r = 0; r < brickRegions.size(); ++r) {
        const BrickRegion& reg = brickRegions[r];
        float d2 = 0.0f;
        for (int k = 0; k < 3; ++k) {
            const float v = camPos[k] < reg.lo[k] ? reg.lo[k] - camPos[k] : (camPos[k] > reg.hi[k] ? camPos[k] - reg.hi[k] : 0.0f);
            d2 += v * v;
        }
        dist[r] = std::sqrt(d2);
    }
    brickFullDetailDistance = minDistance;
    std::vector<uint8_t> overBudget(brickRegions.size(), 0u);
    if (enabled && budgetBytes > 0) {
        std::vector<uint32_t> order(brickRegions.size());
        for (uint32_t r = 0; r < order.size(); ++r) order[r] = r;
        std::sort(order.begin(), order.end(), BrickRegionNearer{&dist});
        uint64_t spent = 0;
        for (const BrickRegion& reg : brickRegions)
            if (reg.dynamic) spent += reg.fullBytes;
        brickFullDetailDistance = std::numeric_limits<float>::infinity();
        bool full = true;
        for (uint32_t r : order) {
            const BrickRegion& reg = brickRegions[r];
            if (reg.dynamic) continue;
            if (full && spent + reg.fullBytes > budgetBytes) {
                full = false;
                brickFullDetailDistance = dist[r];
            }
            if (full) spent += reg.fullBytes;
            else overBudget[r] = 1u;
        }
    }
    bool changed = brickTlasDirty;
    for (size_t r = 0; r < brickRegions.size(); ++r) {
        const BrickRegion& reg = brickRegions[r];
        uint8_t level = 0;
        const bool pastFull = budgetBytes > 0 ? overBudget[r] != 0u : dist[r] > minDistance;
        if (enabled && !reg.dynamic && pastFull) {
            if (overBudget[r] && reg.count[1] > 0) level = 1;
            float cell = reg.brickSize;   // level 1's cell
            for (uint8_t l = 0; l < level; ++l) cell *= float(BRICK_DIM);
            while (level < BRICK_FAR_LEVELS && reg.count[level + 1] > 0 && cell < dist[r] * pixelAngle) {
                ++level;
                cell *= float(BRICK_DIM);
            }
        }
        if (brickRegionLevel[r] != level) {
            brickRegionLevel[r] = level;
            changed = true;
        }
    }
    if (changed) buildBrickTlas();
}

void writeFastDescriptors() {
    writeSet(fastLayout, frameSet(fastLayout), {
        {0, nodeBuffer}, {1, fastPointBuffer}, {2, outBuffer}, {3, uboBuffer}, {4, skyboxBuffer}, {5, lightBuffer},
        {6, &brickTlas}, {7, adaptiveBuffer}, {8, materialBuffer},
        {9, VkDescriptorImageInfo{vctSampler, vctSampleView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}},
        {10, vctParamBuf}, {11, gpuBricks}, {12, brickMats}, {13, brickOccs}, {14, brickPalette},
        {15, brickParamBuffer}, {16, guideBuffer}, {18, gpuObjectHeaders},
        {17, fogBuffer ? fogBuffer.buffer : materialBuffer.buffer}   // fog volumes (the guide folds in their transmittance)
    });
}
