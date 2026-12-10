struct alignas(16) GPUBrickParams {
    float voxelSize;
    uint32_t brickCount;
    float lodPixelAngle = 0.0f;
    uint32_t lodMaxLevel = 0;
};

GpuBuffer brickHeaders;
GpuBuffer brickMats;
GpuBuffer brickOccs;
GpuBuffer brickPalette;
GpuBuffer brickAabbs;
GpuBuffer brickParamBuffer;
uint32_t brickCount = 0;

// acceleration structures, separate from the per-voxel ones so both paths coexist
VkAccelerationStructureKHR brickBlas = VK_NULL_HANDLE;
VkAccelerationStructureKHR brickTlas = VK_NULL_HANDLE;
GpuBuffer brickBlasStorage;
GpuBuffer brickTlasStorage;
GpuBuffer brickScratch;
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
        vkCmdCopyBuffer(cmd, src.buffer, copies[i].dst, 1, &regions[i]);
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
    if (!brickInitialized || g.headers.empty()) return;

    const VkDeviceSize headerBytes = g.headers.size() * sizeof(GPUBrickHeader);
    const VkDeviceSize matBytes = g.matWords.size() * sizeof(uint32_t);
    const VkDeviceSize occBytes = g.occWords.size() * sizeof(uint32_t);
    const VkDeviceSize paletteBytes = g.palette.size() * sizeof(GPUPaletteEntry);
    const VkDeviceSize aabbBytes = g.aabbs.size() * sizeof(GPUAabb);
    const VkBufferUsageFlags storage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    const VkBufferUsageFlags asInput = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | storage;

    ensureBrickBuffer(brickHeaders, headerBytes, storage, false);
    ensureBrickBuffer(brickMats, matBytes, storage, false);
    ensureBrickBuffer(brickOccs, occBytes, storage, false);
    ensureBrickBuffer(brickPalette, paletteBytes, storage, false);
    ensureBrickBuffer(brickAabbs, aabbBytes, asInput, true);

    uploadBrickRegions({
        {brickHeaders.buffer, 0, g.headers.data(), headerBytes},
        {brickMats.buffer, 0, g.matWords.data(), matBytes},
        {brickOccs.buffer, 0, g.occWords.data(), occBytes},
        {brickPalette.buffer, 0, g.palette.data(), paletteBytes},
        {brickAabbs.buffer, 0, g.aabbs.data(), aabbBytes},
    });

    brickParams.voxelSize = g.voxelSize;
    brickParams.brickCount = static_cast<uint32_t>(g.headers.size());
    writeBrickParams();

    brickCount = static_cast<uint32_t>(g.headers.size());
    buildBrickAccelerationStructures(brickCount);
}

///@brief Partial upload: only the bricks listed in `touched` (from brickFlattenDirty).  No AS rebuild:
///       brick AABBs are fixed, only their contents changed.
void uploadBricksDirty(const BrickGPUData& g, const std::vector<uint32_t>& touched) {
    if (!brickInitialized || touched.empty()) return;
    if (g.headers.size() != brickCount) {
        uploadBricksFull(g);
        return;
    }
    std::vector<BrickCopy> copies;
    copies.reserve(touched.size() * 3);
    for (uint32_t i : touched) {
        const GPUBrickHeader& h = g.headers[i];
        copies.push_back({brickHeaders.buffer, i * sizeof(GPUBrickHeader), &h, sizeof(GPUBrickHeader)});
        copies.push_back({brickMats.buffer, h.matWordOffset * sizeof(uint32_t),
                          &g.matWords[h.matWordOffset], BRICK_MAT_STRIDE * sizeof(uint32_t)});
        copies.push_back({brickOccs.buffer, h.occWordOffset * sizeof(uint32_t),
                          &g.occWords[h.occWordOffset], BRICK_OCC_STRIDE * sizeof(uint32_t)});
    }
    uploadBrickRegions(copies);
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

///@brief Build a BLAS with one AABB per brick and a single-instance TLAS over it
void buildBrickAccelerationStructures(uint32_t numPrimitives) {
    if (numPrimitives == 0) return;

    VkAccelerationStructureGeometryKHR blasGeom{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    blasGeom.geometryType = VK_GEOMETRY_TYPE_AABBS_KHR;
    blasGeom.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
    blasGeom.geometry.aabbs.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR;
    blasGeom.geometry.aabbs.data.deviceAddress = getBufferDeviceAddress(brickAabbs.buffer);
    blasGeom.geometry.aabbs.stride = sizeof(GPUAabb);

    VkAccelerationStructureBuildGeometryInfoKHR blasBuild{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    blasBuild.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    blasBuild.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    blasBuild.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    blasBuild.geometryCount = 1;
    blasBuild.pGeometries = &blasGeom;

    VkAccelerationStructureBuildSizesInfoKHR blasSizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    pfn_vkGetAccelerationStructureBuildSizesKHR(device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                                &blasBuild, &numPrimitives, &blasSizes);
    createBrickAccelerationStructure(VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
                                     blasSizes.accelerationStructureSize, brickBlasStorage, brickBlas);

    VkAccelerationStructureDeviceAddressInfoKHR blasAddrInfo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
    blasAddrInfo.accelerationStructure = brickBlas;

    VkAccelerationStructureInstanceKHR instance{};
    instance.transform = {1.0f, 0.0f, 0.0f, 0.0f,
                          0.0f, 1.0f, 0.0f, 0.0f,
                          0.0f, 0.0f, 1.0f, 0.0f};
    instance.mask = 0xFF;
    instance.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
    instance.accelerationStructureReference = pfn_vkGetAccelerationStructureDeviceAddressKHR(device, &blasAddrInfo);
    uploadDeviceLocal(brickInstanceBuffer, &instance, sizeof(instance), sizeof(instance),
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

    uint32_t numInstances = 1;
    VkAccelerationStructureBuildSizesInfoKHR tlasSizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    pfn_vkGetAccelerationStructureBuildSizesKHR(device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                                &tlasBuild, &numInstances, &tlasSizes);
    createBrickAccelerationStructure(VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
                                     tlasSizes.accelerationStructureSize, brickTlasStorage, brickTlas);

    VkDeviceSize scratchBytes = std::max(blasSizes.buildScratchSize, tlasSizes.buildScratchSize);
    ensureBrickBuffer(brickScratch, scratchBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
    VkDeviceAddress scratchAddress = getBufferDeviceAddress(brickScratch.buffer);

    {
        VkCommandBuffer cmd = rec();
        const int timer = gpuTimerBegin(cmd);
        passBarrier(cmd);   // after the uploads it reads and the frames still tracing the old one
        blasBuild.dstAccelerationStructure = brickBlas;
        blasBuild.scratchData.deviceAddress = scratchAddress;
        VkAccelerationStructureBuildRangeInfoKHR blasRange{};
        blasRange.primitiveCount = numPrimitives;
        VkAccelerationStructureBuildRangeInfoKHR* pBlasRange = &blasRange;
        pfn_vkCmdBuildAccelerationStructuresKHR(cmd, 1, &blasBuild, &pBlasRange);

        VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        barrier.srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
        barrier.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                             VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                             0, 1, &barrier, 0, nullptr, 0, nullptr);

        tlasBuild.dstAccelerationStructure = brickTlas;
        tlasBuild.scratchData.deviceAddress = scratchAddress;
        VkAccelerationStructureBuildRangeInfoKHR tlasRange{};
        tlasRange.primitiveCount = numInstances;
        VkAccelerationStructureBuildRangeInfoKHR* pTlasRange = &tlasRange;
        pfn_vkCmdBuildAccelerationStructuresKHR(cmd, 1, &tlasBuild, &pTlasRange);
        gpuTimerEnd(cmd, timer, "accel build");
    }

    brickAsValid = true;
    brickAsPrimCount = numPrimitives;
}

void writeFastDescriptors() {
    writeSet(fastLayout, frameSet(fastLayout), {
        {0, nodeBuffer}, {1, fastPointBuffer}, {2, outBuffer}, {3, uboBuffer}, {4, skyboxBuffer}, {5, lightBuffer},
        {6, &brickTlas}, {7, adaptiveBuffer}, {8, materialBuffer},
        {9, VkDescriptorImageInfo{vctSampler, vctSampleView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}},
        {10, vctParamBuf}, {11, brickHeaders}, {12, brickMats}, {13, brickOccs}, {14, brickPalette},
        {15, brickParamBuffer}, {16, guideBuffer}
    });
}
