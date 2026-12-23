static constexpr uint32_t VCT_RES = 128;

VkImage        vctImage      = VK_NULL_HANDLE;
VkDeviceMemory vctImageMem   = VK_NULL_HANDLE;
VkImageView    vctSampleView = VK_NULL_HANDLE;
std::vector<VkImageView> vctMipViews;
VkSampler      vctSampler    = VK_NULL_HANDLE;
uint32_t       vctMipLevels  = 1;

GpuBuffer vctParamBuf;
VCTParams vctParams{};

ComputeLayout vctBrickVoxLayout;
VkPipeline vctBrickVoxPipe = VK_NULL_HANDLE;
ComputeLayout vctResolveLayout;
VkPipeline vctResolvePipe = VK_NULL_HANDLE;
GpuBuffer vctAccumBuf;
static constexpr VkDeviceSize VCT_ACCUM_STRIDE = 5;

GpuBuffer vctBrickListBuf[FRAME_SLOTS];

bool vctHasContents = false;
Vec3 vctBuiltMin = Vec3::Zero();
Vec3 vctBuiltExtent = Vec3::Zero();

///@brief Work queued by vctBuildVolumeBricks, recorded into the next fast frame's command
///       buffer by vctRecordPending so the volume build never waits on its own fence.
struct VCTPending {
    bool active = false;
    bool full = false;
    Eigen::Vector3i regionMin = Eigen::Vector3i::Zero();
    Eigen::Vector3i regionSize = Eigen::Vector3i::Zero();
    std::vector<uint32_t> list;
} vctPending;

ComputeLayout vctMipLayout;
VkPipeline vctMipPipe = VK_NULL_HANDLE;
///@brief One set per mip step (level i to i + 1); vctMipLayout.sets[0] is unused
std::vector<VkDescriptorSet> vctMipSets;

void vctCreateImage() {
    vctMipLevels = vctMipCount(VCT_RES);

    VkImageCreateInfo ic{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ic.imageType = VK_IMAGE_TYPE_3D;
    ic.format = VK_FORMAT_R16G16B16A16_SFLOAT;
    ic.extent = { VCT_RES, VCT_RES, VCT_RES };
    ic.mipLevels = vctMipLevels;
    ic.arrayLayers = 1;
    ic.samples = VK_SAMPLE_COUNT_1_BIT;
    ic.tiling = VK_IMAGE_TILING_OPTIMAL;
    ic.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
               VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ic.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ic.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    vkCreateImage(device, &ic, nullptr, &vctImage);

    VkMemoryRequirements mr;
    vkGetImageMemoryRequirements(device, vctImage, &mr);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = findMemoryType(primaryDevice, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    vkAllocateMemory(device, &ai, nullptr, &vctImageMem);
    vkBindImageMemory(device, vctImage, vctImageMem, 0);

    // full-chain sampling view
    VkImageViewCreateInfo vc{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vc.image = vctImage;
    vc.viewType = VK_IMAGE_VIEW_TYPE_3D;
    vc.format = ic.format;
    vc.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, vctMipLevels, 0, 1 };
    vkCreateImageView(device, &vc, nullptr, &vctSampleView);

    // per-mip storage views
    vctMipViews.resize(vctMipLevels);
    for (uint32_t m = 0; m < vctMipLevels; ++m) {
        VkImageViewCreateInfo mvc{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        mvc.image = vctImage;
        mvc.viewType = VK_IMAGE_VIEW_TYPE_3D;
        mvc.format = ic.format;
        mvc.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, m, 1, 0, 1 };
        vkCreateImageView(device, &mvc, nullptr, &vctMipViews[m]);
    }

    VkSamplerCreateInfo sc{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sc.magFilter = VK_FILTER_LINEAR;
    sc.minFilter = VK_FILTER_LINEAR;
    sc.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    sc.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    sc.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    sc.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    sc.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    sc.minLod = 0.0f;
    sc.maxLod = float(vctMipLevels);
    vkCreateSampler(device, &sc, nullptr, &vctSampler);
}

void vctInit() {
    vctCreateImage();

    uploadDeviceLocal(vctParamBuf, &vctParams, sizeof(VCTParams), sizeof(VCTParams), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true);

    const VkDescriptorType IMAGE = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    const VkDeviceSize accumBytes = VkDeviceSize(VCT_RES) * VCT_RES * VCT_RES * VCT_ACCUM_STRIDE * sizeof(uint32_t);
    ensureBuffer(vctAccumBuf, accumBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    {
        VkCommandBuffer cmd = rec();
        vkCmdFillBuffer(cmd, vctAccumBuf, 0, VK_WHOLE_SIZE, 0u);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }
    vctResolveLayout = makeComputeLayout(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, {{0, IMAGE}}, sizeof(VCTRegionPush), false);
    vctResolvePipe = makeComputePipeline(vctResolveLayout, "./bin/vct_resolve_region.spv");

    // brick voxelizer: 0 bricks, 1 mat words, 2 occupancy, 3 palette, 4 materials,
    // 5 volume image, 6 VCT params, 7 brick params, 8 brick index list, 9 sums,
    // 10 object headers
    vctBrickVoxLayout = makeComputeLayout(11, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                          {{5, IMAGE}, {6, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER},
                                           {7, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER}}, sizeof(VCTVoxelizePush), true, {0, 1, 2, 10});

    vctMipLayout = makeComputeLayout(2, IMAGE, {}, sizeof(VCTMipPush), false);
    vctMipPipe = makeComputePipeline(vctMipLayout, "./bin/vct_mip.spv");

    vctMipSets.resize(vctMipLevels > 0 ? vctMipLevels - 1 : 0);
    for (size_t i = 0; i < vctMipSets.size(); ++i) {
        vctMipSets[i] = allocateDescriptorSet(vctMipLayout.setLayout);
        writeSet(vctMipLayout, vctMipSets[i], {
            {0, VkDescriptorImageInfo{VK_NULL_HANDLE, vctMipViews[i], VK_IMAGE_LAYOUT_GENERAL}},
            {1, VkDescriptorImageInfo{VK_NULL_HANDLE, vctMipViews[i + 1], VK_IMAGE_LAYOUT_GENERAL}}
        });
    }
    const VkDescriptorImageInfo level0{VK_NULL_HANDLE, vctMipViews[0], VK_IMAGE_LAYOUT_GENERAL};
    writeSet(vctResolveLayout, vctResolveLayout.sets[0], {{0, level0}, {1, vctAccumBuf}});
    for (VkDescriptorSet set : vctBrickVoxLayout.sets) writeSet(vctBrickVoxLayout, set, {{5, level0}, {6, vctParamBuf}, {9, vctAccumBuf}});

    vctReady = true;
}

void vctImageBarrier(VkCommandBuffer cmd, VkImageLayout oldL, VkImageLayout newL,
                     VkAccessFlags src, VkAccessFlags dst,
                     VkPipelineStageFlags srcStage, VkPipelineStageFlags dstStage,
                     uint32_t baseMip, uint32_t mipCount) {
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.oldLayout = oldL;
    b.newLayout = newL;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = vctImage;
    b.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, baseMip, mipCount, 0, 1 };
    b.srcAccessMask = src;
    b.dstAccessMask = dst;
    vkCmdPipelineBarrier(cmd, srcStage, dstStage, 0, 0, nullptr, 0, nullptr, 1, &b);
}

///@brief Mip level 0 cell range covered by a world-space box (clamped to the grid)
void vctCellRange(const Vec3& lo, const Vec3& hi, Eigen::Vector3i& cmin, Eigen::Vector3i& cmax) const {
    for (int a = 0; a < 3; ++a) {
        cmin[a] = std::clamp(int(std::floor((lo[a] - vctParams.volMin[a]) * vctParams.invVoxelSize)), 0, int(VCT_RES) - 1);
        cmax[a] = std::clamp(int(std::floor((hi[a] - vctParams.volMin[a]) * vctParams.invVoxelSize)), 0, int(VCT_RES) - 1);
    }
}

void vctUploadBrickList(uint32_t slot, const std::vector<uint32_t>& list) {
    const VkDeviceSize bytes = std::max<VkDeviceSize>(list.size() * sizeof(uint32_t), sizeof(uint32_t));
    ensureBuffer(vctBrickListBuf[slot], bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, GpuMemory::Host);
    if (!list.empty()) writeMapped(vctBrickListBuf[slot], list.data(), list.size() * sizeof(uint32_t));
}

///@brief Queues a radiance volume update for a cubic region of the world
///@param volMin Minimum corner of the volume
///@param side Edge length of the volume; cells are side / VCT_RES on every axis
///@param enabled False to leave the volume empty (cone tracing then adds nothing)
///@param bricks The uploaded brick world
///@param bricksRebuilt True when the brick list was rebuilt, forcing a full revoxelization
///@param dirtyBricks Bricks changed since the last update, when not rebuilt
void vctBuildVolumeBricks(const Vec3& volMin, float side, bool enabled,
                          const BrickGPUData& bricks, bool bricksRebuilt, const std::vector<uint32_t>& dirtyBricks,
                          const std::vector<GPUAabb>& vacated) {
    if (!vctReady) return;
    if (!vctBrickVoxPipe || !vctBrickVoxLayout.sets[0] || !vctResolvePipe || brickCount == 0) enabled = false;

    side = std::max(side, 1e-3f);
    const Vec3 vmin = volMin;
    const Vec3 vext = Vec3::Constant(side);

    const bool boundsChanged = !vctHasContents || (vmin - vctBuiltMin).cwiseAbs().maxCoeff() > 1e-5f
                            || (vext - vctBuiltExtent).cwiseAbs().maxCoeff() > 1e-5f;

    vctParams.volMin = vmin;
    vctParams.volExtent = vext;
    vctParams.voxelSize = side / float(VCT_RES);
    vctParams.invVoxelSize = 1.0f / vctParams.voxelSize;
    vctParams.gridRes = Eigen::Vector3i(VCT_RES, VCT_RES, VCT_RES);
    vctParams.maxMip = int(vctMipLevels) - 1;
    vctParams.lightDir = Vec3(0.0f, 0.0f, 1.0f);
    vctParams.enabled = enabled ? 1.0f : 0.0f;

    uploadDeviceLocal(vctParamBuf, &vctParams, sizeof(VCTParams), sizeof(VCTParams), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true);

    if (!enabled) return;

    if (boundsChanged || bricksRebuilt) {
        vctPending.list.clear();
        const Vec3 vmax = vmin + vext;
        for (uint32_t i = 0; i < brickCount; ++i) {
            if (brickFarLevelOf(bricks.bricks[i]) != 0) continue;
            const GPUAabb& a = bricks.aabbs[i];
            if (a.maxX < vmin.x() || a.maxY < vmin.y() || a.maxZ < vmin.z() ||
                a.minX > vmax.x() || a.minY > vmax.y() || a.minZ > vmax.z()) continue;
            vctPending.list.push_back(i);
        }
        vctPending.active = true;
        vctPending.full = true;
        vctBuiltMin = vmin;
        vctBuiltExtent = vext;
        return;
    }
    if (dirtyBricks.empty()) return;

    // region: cells covered by the dirty bricks, grown by one cell so a voxel straddling
    // the boundary is re-evaluated on both sides
    Eigen::Vector3i rmin = Eigen::Vector3i::Constant(int(VCT_RES));
    Eigen::Vector3i rmax = Eigen::Vector3i::Constant(-1);
    const Vec3 vmax = vmin + vext;
    std::vector<GPUAabb> boxes;
    boxes.reserve(dirtyBricks.size() + vacated.size());
    for (uint32_t i : dirtyBricks) boxes.push_back(bricks.aabbs[i]);
    boxes.insert(boxes.end(), vacated.begin(), vacated.end());
    for (const GPUAabb& a : boxes) {
        if (a.maxX < vmin.x() || a.maxY < vmin.y() || a.maxZ < vmin.z() ||
            a.minX > vmax.x() || a.minY > vmax.y() || a.minZ > vmax.z()) continue;
        Eigen::Vector3i cmin, cmax;
        vctCellRange(Vec3(a.minX, a.minY, a.minZ), Vec3(a.maxX, a.maxY, a.maxZ), cmin, cmax);
        rmin = rmin.cwiseMin(cmin);
        rmax = rmax.cwiseMax(cmax);
    }
    if ((rmax.array() < 0).any()) return;
    rmin = (rmin - Eigen::Vector3i::Ones()).cwiseMax(Eigen::Vector3i::Zero());
    rmax = (rmax + Eigen::Vector3i::Ones()).cwiseMin(Eigen::Vector3i::Constant(int(VCT_RES) - 1));

    std::vector<uint32_t>& touching = vctPending.list;
    touching.clear();
    touching.reserve(dirtyBricks.size() * 4);
    for (uint32_t i = 0; i < brickCount; ++i) {
        if (brickFarLevelOf(bricks.bricks[i]) != 0) continue;
        const GPUAabb& a = bricks.aabbs[i];
        Eigen::Vector3i cmin, cmax;
        vctCellRange(Vec3(a.minX, a.minY, a.minZ), Vec3(a.maxX, a.maxY, a.maxZ), cmin, cmax);
        if ((cmax.array() < rmin.array()).any() || (cmin.array() > rmax.array()).any()) continue;
        touching.push_back(i);
    }
    vctPending.active = true;
    vctPending.full = false;
    vctPending.regionMin = rmin;
    vctPending.regionSize = rmax - rmin + Eigen::Vector3i::Ones();
}

void vctWriteBrickVoxDescriptors(uint32_t slot) {
    writeSet(vctBrickVoxLayout, frameSet(vctBrickVoxLayout), {
        {3, brickPalette}, {4, materialBuffer},
        {7, brickParamBuffer}, {8, vctBrickListBuf[slot]}
    });
}

///@brief Host side of the queued volume update: uploads the slot's brick list and points the
///       voxelizer at it. Call before recording starts, since growing the list buffer submits.
void vctPreparePending(uint32_t frame) {
    if (!vctPending.active) return;
    std::vector<uint32_t> placed;
    placed.reserve(vctPending.list.size());
    std::unordered_set<size_t> stoodIn;
    for (uint32_t i : vctPending.list) {
        const size_t index = brickSlotOf(i);
        const BrickSlot& slot = brickSlots[index];
        if (slot.loaded) {
            placed.push_back(uint32_t(slot.bricks.at) + i - slotFirst(index));
        } else if (stoodIn.insert(index).second && brickSlots[index + 1].loaded) {
            const BrickSlot& far = brickSlots[index + 1];
            for (uint32_t k = 0; k < far.bricks.units; ++k) placed.push_back(uint32_t(far.bricks.at) + k);
        }
    }
    vctPending.list.swap(placed);
    vctUploadBrickList(frame, vctPending.list);
    vctWriteBrickVoxDescriptors(frame);
}

///@brief Record the queued volume update into the frame slot's command buffer, before the
///       pass that samples it. The slot's fence guarantees its list buffer is free.
void vctRecordPending(VkCommandBuffer cmd, uint32_t slot) {
    if (!vctPending.active) return;
    vctPending.active = false;
    const uint32_t listCount = uint32_t(vctPending.list.size());

    const VkImageLayout from = vctHasContents ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
    vctImageBarrier(cmd, from, VK_IMAGE_LAYOUT_GENERAL,
                    VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0, vctMipLevels);

    Eigen::Vector3i regionMin = vctPending.regionMin;
    Eigen::Vector3i regionSize = vctPending.regionSize;
    if (vctPending.full) {
        regionMin = Eigen::Vector3i::Zero();
        regionSize = Eigen::Vector3i::Constant(int(VCT_RES));
    }

    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    const Eigen::Vector3i regionMax = regionMin + regionSize - Eigen::Vector3i::Ones();
    VCTVoxelizePush vpc{listCount, 0, 0, 0, {regionMin.x(), regionMin.y(), regionMin.z(), 0},
                        {regionMax.x(), regionMax.y(), regionMax.z(), 0}};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vctBrickVoxPipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vctBrickVoxLayout.layout, 0, 1, &frameSet(vctBrickVoxLayout), 0, nullptr);
    constexpr uint32_t BRICKS_PER_DISPATCH = 65535 / (BRICK_VOXELS / 64);
    for (uint32_t first = 0; first < listCount; first += BRICKS_PER_DISPATCH) {
        vpc.first = first;
        vkCmdPushConstants(cmd, vctBrickVoxLayout.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(vpc), &vpc);
        vkCmdDispatch(cmd, std::min(listCount - first, BRICKS_PER_DISPATCH) * (BRICK_VOXELS / 64), 1, 1);
    }

    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);
    VCTRegionPush rpc{{regionMin.x(), regionMin.y(), regionMin.z()}, int(VCT_RES),
                      {regionSize.x(), regionSize.y(), regionSize.z()}, 0};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vctResolvePipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vctResolveLayout.layout, 0, 1, &vctResolveLayout.sets[0], 0, nullptr);
    vkCmdPushConstants(cmd, vctResolveLayout.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rpc), &rpc);
    vkCmdDispatch(cmd, (regionSize.x() + 3) / 4, (regionSize.y() + 3) / 4, (regionSize.z() + 3) / 4);

    // mip chain over the region only; each level halves the region's cell range
    uint32_t res = VCT_RES;
    Eigen::Vector3i lo = regionMin;
    Eigen::Vector3i hi = regionMin + regionSize - Eigen::Vector3i::Ones();
    for (uint32_t i = 0; i + 1 < vctMipLevels; ++i) {
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);

        uint32_t dstRes = std::max(1u, res >> 1);
        lo = lo / 2;
        hi = hi / 2;
        Eigen::Vector3i size = hi - lo + Eigen::Vector3i::Ones();
        VCTMipPush pc{{int(dstRes), int(dstRes), int(dstRes)}, 0, {lo.x(), lo.y(), lo.z()}, 0};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vctMipPipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vctMipLayout.layout, 0, 1, &vctMipSets[i], 0, nullptr);
        vkCmdPushConstants(cmd, vctMipLayout.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(VCTMipPush), &pc);
        vkCmdDispatch(cmd, (size.x() + 3) / 4, (size.y() + 3) / 4, (size.z() + 3) / 4);
        res = dstRes;
    }

    vctImageBarrier(cmd, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0, vctMipLevels);
    vctHasContents = true;
}
