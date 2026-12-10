#pragma once
#include <vulkan/vulkan.h>
#include <cstdlib>
#include <chrono>

namespace Grid {

struct InFlightFrame {
    int width = 0;
    int height = 0;
    size_t outSize = 0;
    frame::colormap colorformat = frame::colormap::RGB;
    bool pending = false;
    uint32_t slot = 0;
    uint32_t postSlot = 0;
};

struct alignas(16) GPURenderData {
    Vec3 position;
    float size;
    uint32_t color;
    uint32_t materialIdx;
    int objectId;
    uint32_t extent = EXTENT_UNIT;
};

struct alignas(16) GPUBrickHeader {
    int32_t bx;
    int32_t by;
    int32_t bz;
    uint32_t objectId;
    uint32_t matWordOffset;
    uint32_t occWordOffset;
    uint32_t paletteOffset;
    uint32_t voxelCount;
    float originX;          // object lattice origin; brick min = origin + key * 8 * voxelSize
    float originY;
    float originZ;
    uint32_t pad;
};

struct alignas(16) GPUPaletteEntry {
    uint32_t colorRGBA8;
    uint32_t renderMatIdx;
    uint32_t physMatIdx;
    uint32_t flags;
};

struct GPUAabb {
    float minX;
    float minY;
    float minZ;
    float maxX;
    float maxY;
    float maxZ;
};

struct BrickGPUData {
    float voxelSize = 0.0f;
    std::vector<GPUBrickHeader> headers;
    std::vector<uint32_t> matWords;
    std::vector<uint32_t> occWords;
    std::vector<GPUPaletteEntry> palette;
    std::vector<GPUAabb> aabbs;
    ///@brief objectId -> (first header index, brick count)
    std::unordered_map<int, std::pair<uint32_t, uint32_t>> objectBrickRange;

    size_t bytes() const {
        return headers.size() * sizeof(GPUBrickHeader)
             + matWords.size() * sizeof(uint32_t)
             + occWords.size() * sizeof(uint32_t)
             + palette.size() * sizeof(GPUPaletteEntry)
             + aabbs.size() * sizeof(GPUAabb);
    }
};

///@brief Writes one brick's GPU words: voxel palette bytes and occupancy, then the coarse levels
///@param b The brick
///@param matOut BRICK_MAT_STRIDE words of palette bytes
///@param occOut BRICK_OCC_STRIDE words of occupancy bits
inline void brickWriteWords(const Brick& b, uint32_t* matOut, uint32_t* occOut) {
    std::memset(matOut, 0, BRICK_MAT_STRIDE * sizeof(uint32_t));
    std::memset(occOut, 0, BRICK_OCC_STRIDE * sizeof(uint32_t));
    std::memcpy(matOut, b.mat.data(), BRICK_VOXELS);
    for (uint32_t w = 0; w < BRICK_OCC_WORDS; ++w) {
        occOut[w * 2] = static_cast<uint32_t>(b.occ[w] & 0xFFFFFFFFull);
        occOut[w * 2 + 1] = static_cast<uint32_t>(b.occ[w] >> 32);
    }

    uint8_t* bytes = reinterpret_cast<uint8_t*>(matOut);
    uint32_t& occL1lo = occOut[BRICK_OCC_WORDS * 2];
    uint32_t& occL1hi = occOut[BRICK_OCC_WORDS * 2 + 1];
    uint32_t& occL23 = occOut[BRICK_OCC_WORDS * 2 + 2];   // bits 0..7 level 2, bit 8 level 3
    for (uint32_t level = 1; level <= BRICK_LOD_LEVELS; ++level) {
        const int dim = BRICK_DIM >> level;
        const int span = 1 << level;
        for (int cz = 0; cz < dim; ++cz)
        for (int cy = 0; cy < dim; ++cy)
        for (int cx = 0; cx < dim; ++cx) {
            uint16_t counts[256] = {};
            uint8_t best = BRICK_EMPTY;
            uint16_t bestCount = 0;
            for (int z = cz * span; z < (cz + 1) * span; ++z)
            for (int y = cy * span; y < (cy + 1) * span; ++y)
            for (int x = cx * span; x < (cx + 1) * span; ++x) {
                if (!b.get(x, y, z)) continue;
                const uint8_t p = b.matAt(x, y, z);
                if (++counts[p] > bestCount) { bestCount = counts[p]; best = p; }
            }
            if (bestCount == 0) continue;
            const uint32_t cell = uint32_t(cx + cy * dim + cz * dim * dim);
            bytes[BRICK_LOD_BYTE_BASE[level] + cell] = best;
            if (level == 1) (cell < 32 ? occL1lo : occL1hi) |= 1u << (cell & 31);
            else if (level == 2) occL23 |= 1u << cell;
            else occL23 |= 1u << 8;
        }
    }
}

inline BrickGPUData brickFlatten(const BrickWorld& world) {
    BrickGPUData g;
    g.voxelSize = world.voxelSize;
    const size_t brickCount = world.totalBricks();
    g.headers.reserve(brickCount);
    g.aabbs.reserve(brickCount);
    g.matWords.resize(brickCount * BRICK_MAT_STRIDE);
    g.occWords.resize(brickCount * BRICK_OCC_STRIDE);

    std::vector<int> ids;
    ids.reserve(world.objects.size());
    for (const auto& kv : world.objects) ids.push_back(kv.first);
    std::sort(ids.begin(), ids.end());

    for (int id : ids) {
        const BrickObject& obj = world.objects.at(id);
        uint32_t palOff = static_cast<uint32_t>(g.palette.size());
        for (const PaletteEntry& p : obj.palette) {
            g.palette.push_back(GPUPaletteEntry{p.colorRGBA8, p.renderMatIdx, p.physMatIdx, p.flags});
        }

        uint32_t first = static_cast<uint32_t>(g.headers.size());
        for (const Brick& b : obj.bricks) {
            uint32_t i = static_cast<uint32_t>(g.headers.size());
            GPUBrickHeader h;
            h.bx = b.key.x;
            h.by = b.key.y;
            h.bz = b.key.z;
            h.objectId = static_cast<uint32_t>(obj.objectId);
            h.matWordOffset = i * BRICK_MAT_STRIDE;
            h.occWordOffset = i * BRICK_OCC_STRIDE;
            h.paletteOffset = palOff;
            h.voxelCount = b.count;
            h.originX = obj.origin.x();
            h.originY = obj.origin.y();
            h.originZ = obj.origin.z();
            h.pad = 0;
            g.headers.push_back(h);
            brickWriteWords(b, &g.matWords[h.matWordOffset], &g.occWords[h.occWordOffset]);

            Vec3 lo = obj.brickMin(b.key);
            Vec3 hi = obj.brickMax(b.key);
            g.aabbs.push_back(GPUAabb{lo.x(), lo.y(), lo.z(), hi.x(), hi.y(), hi.z()});
        }
        g.objectBrickRange[id] = {first, static_cast<uint32_t>(obj.bricks.size())};
    }
    return g;
}

///@brief Re-flatten only dirty bricks into an existing BrickGPUData (brick set must be unchanged).
///@return Header indices that were rewritten, for a partial upload.
inline std::vector<uint32_t> brickFlattenDirty(BrickWorld& world, BrickGPUData& g) {
    std::vector<uint32_t> touched;
    for (auto& kv : world.objects) {
        auto rit = g.objectBrickRange.find(kv.first);
        if (rit == g.objectBrickRange.end()) continue;
        BrickObject& obj = kv.second;
        const uint32_t first = rit->second.first;
        const uint32_t count = std::min<uint32_t>(rit->second.second, static_cast<uint32_t>(obj.bricks.size()));
        for (uint32_t i = 0; i < count; ++i) {
            Brick& b = obj.bricks[i];
            if (!b.dirty) continue;
            GPUBrickHeader& h = g.headers[first + i];
            h.voxelCount = b.count;
            brickWriteWords(b, &g.matWords[h.matWordOffset], &g.occWords[h.occWordOffset]);
            b.dirty = false;
            touched.push_back(first + i);
        }
    }
    return touched;
}

static PFN_vkGetAccelerationStructureBuildSizesKHR pfn_vkGetAccelerationStructureBuildSizesKHR = nullptr;
static PFN_vkCreateAccelerationStructureKHR pfn_vkCreateAccelerationStructureKHR = nullptr;
static PFN_vkCmdBuildAccelerationStructuresKHR pfn_vkCmdBuildAccelerationStructuresKHR = nullptr;
static PFN_vkDestroyAccelerationStructureKHR pfn_vkDestroyAccelerationStructureKHR = nullptr;
static PFN_vkGetAccelerationStructureDeviceAddressKHR pfn_vkGetAccelerationStructureDeviceAddressKHR = nullptr;
static constexpr uint32_t VCT_RES = 128;
///@brief Floats per guide pixel: r, g, b, depth, object id, normal xyz (guide_gbuffer.comp)
static constexpr uint32_t GUIDE_STRIDE = 8;
static constexpr uint32_t WF_PATH_STRIDE = 6 * 4 * sizeof(float);
static constexpr uint32_t WF_PATHHIT_STRIDE= 2 * 4 * sizeof(float);
static constexpr uint32_t WF_SHADOW_STRIDE = 4 * 4 * sizeof(float);
static constexpr uint32_t WF_COUNTER_SIZE = 16 * sizeof(uint32_t);
static constexpr VkDeviceSize WF_OFF_EXTEND_ARGS = 16;
static constexpr VkDeviceSize WF_OFF_SHADE_ARGS  = 32;
static constexpr VkDeviceSize WF_OFF_SHADOW_ARGS = 48;

struct alignas(16) GPUCameraData {
    Vec3 origin = Vec3::Zero();
    float lodMinDist;
    Vec3 dir = Vec3::Zero();
    float invLodf;
    Vec3 up = Vec3::Zero();
    float minVisibility;
    Vec3 right = Vec3::Zero();
    float maxDist;
    Vec3 skylight = Vec3::Zero();
    float tanfovx;
    Vec3 bgColor = Vec3::Zero();
    float tanfovy;
    int width;
    int height;
    int maxBounces;
    int useLod;
    float invFogRange;
    uint32_t frameCount;
    int skyWidth;
    int skyHeight;
    int currentSampleOffset;
    int dispatchSamples;
    int globalIllumination;
    uint32_t nodeCount;
    uint32_t pointCount;
    int tileOffsetX;
    int tileOffsetY;
    int emissiveCount;
    int targetSamples;
    int sellWidth;
    int sellSecondary;
    int fogVolumeCount;
    int tileW;
    int tileH;
    int wcEnabled;
    uint32_t wcCapacity;
    uint32_t wcFrame;
    int wcMaxAge;
    int wcPad0;
    int wcPad1;
    Vec3 wcOrigin = Vec3::Zero();
    float wcInvCellSize;
    Vec3 ddgiOrigin = Vec3::Zero();
    float ddgiEnabled;
    Vec3 ddgiSpacing = Vec3::Zero();
    float ddgiNormalBias;
    int ddgiProbesX;
    int ddgiProbesY;
    int ddgiProbesZ;
    int ddgiIrrRes;
    int ddgiDepthRes;
    float ddgiDepthSharpness;
    int ddgiScrollX;
    int ddgiScrollY;
    int ddgiScrollZ;
};
static_assert(offsetof(GPUCameraData, origin) % 16 == 0);
static_assert(offsetof(GPUCameraData, dir) % 16 == 0);
static_assert(offsetof(GPUCameraData, up) % 16 == 0);
static_assert(offsetof(GPUCameraData, right) % 16 == 0);
static_assert(offsetof(GPUCameraData, skylight) % 16 == 0);
static_assert(offsetof(GPUCameraData, bgColor) % 16 == 0);
static_assert(offsetof(GPUCameraData, wcOrigin) % 16 == 0);
static_assert(offsetof(GPUCameraData, ddgiOrigin) % 16 == 0);
static_assert(offsetof(GPUCameraData, ddgiSpacing) % 16 == 0);
#include "dispatchprobe.inl"

struct alignas(16) GPUWorldCacheEntry {
    uint32_t key;
    uint32_t frame;
    uint32_t sampleCount;
    uint32_t pad0;
    Vec3 irradiance;
    float pad1;
};

struct alignas(16) GPUReservoir {
    uint32_t key;
    uint32_t lightIdx;
    float wSum;
    float M;
    float W;
    float targetPdf;
    uint32_t frame;
    uint32_t nrmPacked;
    float posX;
    float posY;
    float posZ;
    float roughness;
    uint32_t albedoPacked;
    uint32_t metalPacked;
    float varLight;
    float varBsdf;
};

struct alignas(16) GPUFogVolume {
    Vec3 minB;
    float density;
    Vec3 maxB;
    float pad0;
    Vec3 scatter;
    float pad1;
    Vec3 absorb;
    float pad2;
};

struct alignas(16) VCTParams {
    Vec3 volMin;
    float voxelSize;
    Vec3 volExtent;
    float invVoxelSize;
    Eigen::Vector3i gridRes;
    int maxMip;
    Vec3 lightDir;
    float enabled;
};

struct VCTMipPush {
    int dstRes[3];
    int pad0;
    int dstOffset[3];
    int pad1;
};

struct VCTRegionPush {
    int offset[3];
    int pad0;
    int size[3];
    int pad1;
};

static uint32_t vctMipCount(uint32_t res) {
    uint32_t m = 1;
    while (res > 1) {
        res >>= 1;
        ++m;
    }
    return m;
}

///@brief A Vulkan buffer and its memory. Host-visible buffers stay mapped while they exist.
struct GpuBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    ///@brief Bytes asked for when the buffer was created
    VkDeviceSize capacity = 0;
    ///@brief The whole buffer on the host, or nullptr for device memory
    void* mapped = nullptr;
    ///@brief False when host writes need a flush and host reads an invalidate
    bool coherent = true;
    ///@brief Hash of the last upload that asked to skip repeats; 0 when unknown
    uint64_t contentHash = 0;
    operator VkBuffer() const { return buffer; }
};

///@brief Memory a GpuBuffer lives in
enum class GpuMemory {
    Device,     ///< device local, not mapped
    Host,       ///< host visible and coherent, mapped
    HostCached, ///< host visible, cached when the device offers it, mapped: for reading back
};

static constexpr uint32_t GPU_FRAME_SLOTS = 2;
struct ComputeLayout {
    VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorSet sets[GPU_FRAME_SLOTS] = {};
    std::vector<VkDescriptorType> types;
};

///@brief What one binding of a descriptor set points at: a buffer, an acceleration structure or an image
struct DescriptorSource {
    uint32_t binding;
    VkBuffer buffer = VK_NULL_HANDLE;
    const VkAccelerationStructureKHR* tlas = nullptr;
    VkDescriptorImageInfo image{};
    VkDeviceSize range = VK_WHOLE_SIZE;
    DescriptorSource(uint32_t b, VkBuffer buf) : binding(b), buffer(buf) {}
    DescriptorSource(uint32_t b, VkBuffer buf, VkDeviceSize r) : binding(b), buffer(buf), range(r) {}
    DescriptorSource(uint32_t b, const VkAccelerationStructureKHR* as) : binding(b), tlas(as) {}
    DescriptorSource(uint32_t b, VkDescriptorImageInfo img) : binding(b), image(img) {}
};

struct GpuContext {
    VkInstance instance = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkPhysicalDevice primaryDevice = VK_NULL_HANDLE;
    VkPhysicalDeviceType deviceType = VK_PHYSICAL_DEVICE_TYPE_OTHER;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queueFamilyIndex = 0;
    VkCommandPool commandPool = VK_NULL_HANDLE;

    VkSemaphore timeline = VK_NULL_HANDLE;
    uint64_t lastTicket = 0;
    struct RingEntry {
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        uint64_t ticket = 0;
    };
    std::vector<RingEntry> cmdRing;
    int recordingEntry = -1;

    static constexpr uint32_t FRAME_SLOTS = GPU_FRAME_SLOTS;
    uint32_t frameSlot = FRAME_SLOTS - 1;
    uint64_t slotTicket[FRAME_SLOTS] = {0, 0};

    ComputeLayout fastLayout;
    ComputeLayout smoothLayout;
    ComputeLayout blendLayout;
    ComputeLayout presentLayout;
    ComputeLayout guidedCoeffLayout;
    ComputeLayout samplePlanLayout;
    ComputeLayout wfLayout;
    ComputeLayout svgfReprojectLayout;
    ComputeLayout svgfMomentsLayout;

    VkPipeline fastPipeline = VK_NULL_HANDLE;
    VkPipeline guidePipeline = VK_NULL_HANDLE;
    VkPipeline smoothPipeline = VK_NULL_HANDLE;
    VkPipeline blendPipeline = VK_NULL_HANDLE;
    VkPipeline presentPipeline = VK_NULL_HANDLE;
    VkPipeline guidedCoeffPipeline = VK_NULL_HANDLE;
    VkPipeline samplePlanPipeline = VK_NULL_HANDLE;
    VkPipeline wfInitPipe = VK_NULL_HANDLE;
    VkPipeline wfArgsPipe = VK_NULL_HANDLE;
    VkPipeline wfExtendPipe = VK_NULL_HANDLE;
    VkPipeline wfShadePipe = VK_NULL_HANDLE;
    VkPipeline wfShadowPipe = VK_NULL_HANDLE;
    VkPipeline wfFinalizePipe = VK_NULL_HANDLE;
    VkPipeline ddgiUpdatePipe = VK_NULL_HANDLE;
    VkPipeline svgfReprojectPipe = VK_NULL_HANDLE;
    VkPipeline svgfMomentsPipe = VK_NULL_HANDLE;

    GpuBuffer frameStaging[FRAME_SLOTS];
    GpuBuffer wfPathBuf;
    GpuBuffer wfPathHitBuf;
    GpuBuffer wfExtendABuf;
    GpuBuffer wfExtendBBuf;
    GpuBuffer wfShadeBuf;
    GpuBuffer wfShadowBuf;
    GpuBuffer wfCounterBuf;
    GpuBuffer guidedCoeffBuffer;
    GpuBuffer guideBuffer;
    GpuBuffer nodeBuffer;
    GpuBuffer outBuffer;
    GpuBuffer uboBuffer;
    GpuBuffer fastPointBuffer;
    GpuBuffer skyboxBuffer;
    GpuBuffer lightBuffer;
    GpuBuffer fogBuffer;
    GpuBuffer finalOutBuffer[FRAME_SLOTS];
    GpuBuffer presentBuffer[FRAME_SLOTS];   ///< superblended output as 8-bit sRGB RGB, read by the host
    GpuBuffer finalScratchBuffer;
    GpuBuffer lowResOutBuffer;
    GpuBuffer adaptiveBuffer;
    GpuBuffer materialBuffer;
    GpuBuffer xferStagingBuffer;
    GpuBuffer smoothScratchBuffer;
    GpuBuffer sellmeierBuffer;
    GpuBuffer worldCacheBuffer;
    GpuBuffer ddgiIrradianceBuffer;
    GpuBuffer ddgiDepthBuffer;
    GpuBuffer gbufferBuffer;
    GpuBuffer reservoirBuffer;
    GpuBuffer placeholderBuffer;
    GpuBuffer ptCameraBuffer;
    VkDeviceSize ptCameraStride = 0;
    std::vector<uint8_t> ptCameraHost;
    bool wfDescStale = true;
    std::vector<VkDescriptorSet> smoothSets[FRAME_SLOTS];

    VkDescriptorPool descriptorPool = VK_NULL_HANDLE;

    uint32_t sellmeierWidth = 0;
    uint32_t sellmeierRows = 0;
    static constexpr int SVGF_HIST_STRIDE = 12;
    GpuBuffer svgfHistBuffer[2];
    GpuBuffer svgfVarBuffer[2];
    int svgfHistSlot = 0;
    bool svgfHistValid = false;
    uint32_t svgfWidth = 0, svgfHeight = 0;
    struct {
        float origin[3] = {0, 0, 0};
        float invDir[3] = {0, 0, 1};
        float invRight[3] = {1, 0, 0};
        float invUp[3] = {0, 1, 0};
        float tanfovx = 1.0f;
        float tanfovy = 1.0f;
    } svgfPrevCam;

    float svgfAlpha = 0.1f;
    float svgfMomentsAlpha = 0.1f;
    int svgfMaxHistory = 32;
    int svgfIterations = 7;
    bool svgfEnabled = true;

    bool initialized = false;
    bool vctReady = false;

    uint32_t findMemoryType(VkPhysicalDevice& phDevice, uint32_t typeFilter, VkMemoryPropertyFlags properties) {
        VkPhysicalDeviceMemoryProperties memProperties;
        vkGetPhysicalDeviceMemoryProperties(phDevice, &memProperties);
        for (uint32_t i = 0; i < memProperties.memoryTypeCount; i++) {
            if ((typeFilter & (1 << i)) && (memProperties.memoryTypes[i].propertyFlags & properties) == properties)
                return i;
        }
        return 0;
    }

    uint32_t findMemoryTypePreferred(VkPhysicalDevice& phDevice, uint32_t typeFilter, VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred, bool& gotPreferred) {
        VkPhysicalDeviceMemoryProperties memProperties;
        vkGetPhysicalDeviceMemoryProperties(phDevice, &memProperties);
        for (uint32_t i = 0; i < memProperties.memoryTypeCount; i++) {
            VkMemoryPropertyFlags f = memProperties.memoryTypes[i].propertyFlags;
            if ((typeFilter & (1 << i)) && ((f & (required | preferred)) == (required | preferred))) {
                gotPreferred = true;
                return i;
            }
        }
        for (uint32_t i = 0; i < memProperties.memoryTypeCount; i++) {
            VkMemoryPropertyFlags f = memProperties.memoryTypes[i].propertyFlags;
            if ((typeFilter & (1 << i)) && ((f & required) == required)) {
                gotPreferred = false;
                return i;
            }
        }
        gotPreferred = false;
        return 0;
    }

    ///@brief Highest ticket the GPU has finished
    uint64_t completedTicket() {
        uint64_t v = 0;
        vkGetSemaphoreCounterValue(device, timeline, &v);
        return v;
    }

    ///@brief True when the submit with this ticket has finished; ticket 0 is always done
    bool isDone(uint64_t ticket) { return ticket == 0 || completedTicket() >= ticket; }

    ///@brief Waits until the submit with this ticket has finished
    void waitFor(uint64_t ticket) {
        if (isDone(ticket)) return;
        VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
        wi.semaphoreCount = 1;
        wi.pSemaphores = &timeline;
        wi.pValues = &ticket;
        vkWaitSemaphores(device, &wi, UINT64_MAX);
    }

    ///@brief The command buffer being recorded
    VkCommandBuffer rec() {
        if (recordingEntry >= 0) return cmdRing[recordingEntry].cmd;
        const uint64_t done = completedTicket();
        for (size_t i = 0; i < cmdRing.size(); ++i) {
            if (cmdRing[i].ticket <= done) {
                recordingEntry = int(i);
                break;
            }
        }
        if (recordingEntry < 0) {
            VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            ai.commandPool = commandPool;
            ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            ai.commandBufferCount = 1;
            RingEntry e;
            vkAllocateCommandBuffers(device, &ai, &e.cmd);
            cmdRing.push_back(e);
            recordingEntry = int(cmdRing.size()) - 1;
        }
        VkCommandBuffer cmd = cmdRing[recordingEntry].cmd;
        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bi);
        return cmd;
    }

    ///@brief Ticket the open recording will get when it is submitted
    uint64_t pendingTicket() const { return lastTicket + 1; }

    uint64_t submit() {
        if (recordingEntry < 0) return lastTicket;
        RingEntry& e = cmdRing[recordingEntry];
        recordingEntry = -1;
        vkEndCommandBuffer(e.cmd);
        e.ticket = ++lastTicket;
        VkTimelineSemaphoreSubmitInfo ts{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
        ts.signalSemaphoreValueCount = 1;
        ts.pSignalSemaphoreValues = &e.ticket;
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.pNext = &ts;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &e.cmd;
        si.signalSemaphoreCount = 1;
        si.pSignalSemaphores = &timeline;
        vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
        return e.ticket;
    }

    ///@brief Submits anything recorded and waits for all work sent so far
    void finish() { waitFor(submit()); }

    uint32_t beginFrame() {
        frameSlot = (frameSlot + 1) % FRAME_SLOTS;
        waitFor(slotTicket[frameSlot]);
        slotTicket[frameSlot] = 0;
        return frameSlot;
    }

    ///@brief Sends what the frame recorded so far; its slot stays busy until that has run
    void submitFrame() { slotTicket[frameSlot] = submit(); }

    ///@brief Waits until the frame that used a slot has finished, e.g. before reading its output
    void awaitSlot(uint32_t slot) {
        if (slot < FRAME_SLOTS) waitFor(slotTicket[slot]);
    }

    ///@brief This frame's descriptor set of a layout
    VkDescriptorSet& frameSet(ComputeLayout& l) { return l.sets[frameSlot]; }

    ///@brief Records a full memory barrier: everything recorded or submitted before it finishes
    ///       its writes before anything after it starts. Every recorded pass begins with one.
    void passBarrier(VkCommandBuffer cmd) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    ///@brief Records a copy between two device buffers, ordered after earlier work
    void recordCopy(VkBuffer src, VkBuffer dst, VkDeviceSize size, const char* gpuLabel = nullptr) {
        VkCommandBuffer cmd = rec();
        const int timer = gpuLabel ? gpuTimerBegin(cmd) : -1;
        passBarrier(cmd);
        VkBufferCopy region{0, 0, size};
        vkCmdCopyBuffer(cmd, src, dst, 1, &region);
        gpuTimerEnd(cmd, timer, gpuLabel);
    }

    ///@brief Makes room for count path tracing camera records, keeping those already written
    void ensurePathTraceCameras(uint32_t count) {
        if (!ptCameraStride) {
            VkPhysicalDeviceProperties props;
            vkGetPhysicalDeviceProperties(primaryDevice, &props);
            const VkDeviceSize align = std::max<VkDeviceSize>(props.limits.minUniformBufferOffsetAlignment, 16);
            ptCameraStride = (sizeof(GPUCameraData) + align - 1) / align * align;
        }
        const VkDeviceSize bytes = ptCameraStride * count;
        if (ptCameraBuffer && bytes <= ptCameraBuffer.capacity) return;
        const VkDeviceSize grown = std::max(bytes * 2, ptCameraStride * 8);
        ptCameraHost.resize(grown, 0);
        uploadDeviceLocal(ptCameraBuffer, ptCameraHost.data(), grown, grown, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, false);
        wfDescStale = true;
    }

    ///@brief Sets one path tracing camera record, in queue order: work recorded earlier keeps
    ///       reading the previous value
    ///@param index 0 for the frame camera, 1 and up for tiles
    void setPathTraceCamera(uint32_t index, const GPUCameraData& cd) {
        ensurePathTraceCameras(index + 1);
        const VkDeviceSize offset = VkDeviceSize(index) * ptCameraStride;
        memcpy(ptCameraHost.data() + offset, &cd, sizeof(GPUCameraData));
        uploadDeviceLocal(ptCameraBuffer, &cd, sizeof(GPUCameraData), ptCameraBuffer.capacity,
                          VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, false, offset);
    }

    ///@brief Creates b holding at least bytes, or recreates it when it is smaller; contents
    ///       are not kept. Recreating first submits and waits for everything, since earlier
    ///       work may still use the old buffer. Usage with VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT gets
    ///       memory that has a device address.
    ///@param b Buffer to create or grow
    ///@param bytes Bytes it must hold
    ///@param usage Usage flags
    ///@param kind Memory it lives in; host memory is mapped for the buffer's lifetime
    ///@return True when the buffer was created, so its contents and descriptors are stale
    bool ensureBuffer(GpuBuffer& b, VkDeviceSize bytes, VkBufferUsageFlags usage,
                      GpuMemory kind = GpuMemory::Device) {
        if (b.buffer && bytes <= b.capacity) return false;
        if (b.buffer) {
            finish();   // recorded or running work may still use the old buffer
            destroyBuffer(b);
        }
        VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bufferInfo.size = bytes;
        bufferInfo.usage = usage;
        bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        vkCreateBuffer(device, &bufferInfo, nullptr, &b.buffer);

        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(device, b.buffer, &req);
        uint32_t type = 0;
        if (kind == GpuMemory::HostCached) {
            bool cached = false;
            type = findMemoryTypePreferred(primaryDevice, req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                                           VK_MEMORY_PROPERTY_HOST_CACHED_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, cached);
        } else {
            type = findMemoryType(primaryDevice, req.memoryTypeBits,
                                  kind == GpuMemory::Host ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                                                          : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        }
        VkMemoryAllocateFlagsInfo addressFlags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        addressFlags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo allocInfo{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        if (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) allocInfo.pNext = &addressFlags;
        allocInfo.allocationSize = req.size;
        allocInfo.memoryTypeIndex = type;
        vkAllocateMemory(device, &allocInfo, nullptr, &b.memory);
        vkBindBufferMemory(device, b.buffer, b.memory, 0);

        VkPhysicalDeviceMemoryProperties memProps;
        vkGetPhysicalDeviceMemoryProperties(primaryDevice, &memProps);
        b.coherent = (memProps.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
        if (kind != GpuMemory::Device) vkMapMemory(device, b.memory, 0, VK_WHOLE_SIZE, 0, &b.mapped);
        b.capacity = bytes;
        b.contentHash = 0;
        return true;
    }

    ///@brief Frees b and resets it to empty; does not wait for the GPU
    void destroyBuffer(GpuBuffer& b) {
        if (!b.buffer) return;
        if (b.mapped) vkUnmapMemory(device, b.memory);
        vkDestroyBuffer(device, b.buffer, nullptr);
        vkFreeMemory(device, b.memory, nullptr);
        b = GpuBuffer{};
    }

    ///@brief Makes host writes to a mapped buffer visible to the device
    void flushBuffer(const GpuBuffer& b) {
        if (b.coherent || !b.mapped) return;
        VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
        range.memory = b.memory;
        range.size = VK_WHOLE_SIZE;
        vkFlushMappedMemoryRanges(device, 1, &range);
    }

    ///@brief Makes device writes to a mapped buffer visible to the host
    void invalidateBuffer(const GpuBuffer& b) {
        if (b.coherent || !b.mapped) return;
        VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
        range.memory = b.memory;
        range.size = VK_WHOLE_SIZE;
        vkInvalidateMappedMemoryRanges(device, 1, &range);
    }

    ///@brief Copies bytes into a mapped buffer
    ///@param b Host buffer to write
    ///@param data Bytes to copy
    ///@param bytes Number of bytes
    ///@param offset Byte offset into the buffer
    void writeMapped(GpuBuffer& b, const void* data, VkDeviceSize bytes, VkDeviceSize offset = 0) {
        if (!b.mapped || bytes == 0) return;
        memcpy(static_cast<char*>(b.mapped) + offset, data, bytes);
        flushBuffer(b);
    }

    ///@brief Allocates another descriptor set of a layout's set layout
    VkDescriptorSet allocateDescriptorSet(VkDescriptorSetLayout setLayout) {
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = descriptorPool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &setLayout;
        VkDescriptorSet set = VK_NULL_HANDLE;
        if (vkAllocateDescriptorSets(device, &ai, &set) != VK_SUCCESS) {
            std::cerr << "failed to allocate a descriptor set" << std::endl;
            return VK_NULL_HANDLE;
        }
        return set;
    }

    ///@brief Creates a descriptor set layout, a pipeline layout over it, and one set of it
    ///@param count Number of bindings, numbered from 0
    ///@param type Descriptor type of every binding not listed in others
    ///@param others Bindings of another type, as {binding, type}
    ///@param pushBytes Size of the push constant block, 0 for none
    ///@param perFrame True for a set per frame slot (written every frame), false for one set
    ///       written once
    ComputeLayout makeComputeLayout(uint32_t count, VkDescriptorType type,
                                    std::initializer_list<std::pair<uint32_t, VkDescriptorType>> others,
                                    uint32_t pushBytes, bool perFrame = true) {
        std::vector<VkDescriptorSetLayoutBinding> bindings(count);
        for (uint32_t i = 0; i < count; ++i) bindings[i] = {i, type, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        for (const auto& o : others) bindings[o.first].descriptorType = o.second;

        ComputeLayout l;
        for (const VkDescriptorSetLayoutBinding& b : bindings) l.types.push_back(b.descriptorType);
        VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        li.bindingCount = count;
        li.pBindings = bindings.data();
        vkCreateDescriptorSetLayout(device, &li, nullptr, &l.setLayout);

        VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, pushBytes};
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &l.setLayout;
        pli.pushConstantRangeCount = pushBytes ? 1 : 0;
        pli.pPushConstantRanges = pushBytes ? &push : nullptr;
        vkCreatePipelineLayout(device, &pli, nullptr, &l.layout);

        for (uint32_t i = 0; i < (perFrame ? FRAME_SLOTS : 1u); ++i) l.sets[i] = allocateDescriptorSet(l.setLayout);
        return l;
    }

    ///@brief Points bindings of a descriptor set at buffers, acceleration structures or images.
    ///       A null buffer binds placeholderBuffer; a null acceleration structure leaves its
    ///       binding as it was.
    ///@param l Layout the set was allocated from; gives each binding's type
    ///@param set Set to update
    ///@param sources Bindings to write
    void writeSet(const ComputeLayout& l, VkDescriptorSet set, std::initializer_list<DescriptorSource> sources) {
        std::vector<VkWriteDescriptorSet> writes;
        std::vector<VkDescriptorBufferInfo> buffers;
        std::vector<VkDescriptorImageInfo> images;
        std::vector<VkWriteDescriptorSetAccelerationStructureKHR> structures;
        writes.reserve(sources.size());
        buffers.reserve(sources.size());
        images.reserve(sources.size());
        structures.reserve(sources.size());
        for (const DescriptorSource& src : sources) {
            VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w.dstSet = set;
            w.dstBinding = src.binding;
            w.descriptorCount = 1;
            w.descriptorType = l.types[src.binding];
            if (w.descriptorType == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR) {
                if (!src.tlas || !*src.tlas) continue;
                VkWriteDescriptorSetAccelerationStructureKHR as{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
                as.accelerationStructureCount = 1;
                as.pAccelerationStructures = src.tlas;
                structures.push_back(as);
                w.pNext = &structures.back();
            } else if (w.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
                       w.descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) {
                images.push_back(src.image);
                w.pImageInfo = &images.back();
            } else {
                buffers.push_back({src.buffer ? src.buffer : placeholderBuffer.buffer, 0, src.buffer ? src.range : VK_WHOLE_SIZE});
                w.pBufferInfo = &buffers.back();
            }
            writes.push_back(w);
        }
        if (!writes.empty()) vkUpdateDescriptorSets(device, uint32_t(writes.size()), writes.data(), 0, nullptr);
    }

    ///@brief Creates a compute pipeline from a SPIR-V file
    ///@param l Layout the shader was written for
    ///@param spvPath Path of the compiled shader
    ///@return The pipeline, or VK_NULL_HANDLE when the shader is missing
    VkPipeline makeComputePipeline(const ComputeLayout& l, const char* spvPath) {
        VkShaderModule module = createShaderModule(device, spvPath);
        if (!module) return VK_NULL_HANDLE;
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.pName = "main";
        ci.stage.module = module;
        ci.layout = l.layout;
        VkPipeline pipeline = VK_NULL_HANDLE;
        vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &ci, nullptr, &pipeline);
        vkDestroyShaderModule(device, module, nullptr);
        return pipeline;
    }

    ///@brief Bytes of a presented frame: 3 per pixel, written 4 pixels (3 words) at a time
    static VkDeviceSize presentBytes(uint32_t pixels) {
        return VkDeviceSize((pixels + 3u) / 4u) * 12u;
    }

    ///@brief Makes sure a host-readable buffer can hold a presented frame of this many pixels
    void ensurePresentTarget(GpuBuffer& dst, uint32_t pixels) {
        ensureBuffer(dst, presentBytes(pixels), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, GpuMemory::HostCached);
    }

    ///@brief Records the present pass: linear float colour (rgb first, stride floats per pixel)
    ///       to 8-bit sRGB RGB bytes in dst, then makes dst visible to the host. dst must already
    ///       be sized with ensurePresentTarget
    void recordPresent(VkCommandBuffer cmd, VkBuffer src, uint32_t stride, uint32_t pixels, GpuBuffer& dst) {
        writeSet(presentLayout, frameSet(presentLayout), {{0, src}, {1, dst}});
        passBarrier(cmd);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, presentPipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, presentLayout.layout, 0, 1, &frameSet(presentLayout), 0, nullptr);
        uint32_t pc[2] = {pixels, stride};
        vkCmdPushConstants(cmd, presentLayout.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
        vkCmdDispatch(cmd, ((pixels + 3u) / 4u + 63u) / 64u, 1, 1);

        VkBufferMemoryBarrier toHost{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
        toHost.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        toHost.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        toHost.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toHost.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toHost.buffer = dst;
        toHost.offset = 0;
        toHost.size = VK_WHOLE_SIZE;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0,
                             0, nullptr, 1, &toHost, 0, nullptr);
    }

    VkShaderModule createShaderModule(VkDevice& device, const std::string& path) {
        std::ifstream file(path, std::ios::ate | std::ios::binary);
        if (!file.is_open()) {
            std::cerr << "FAILED TO LOAD " << path << "!\n";
            return VK_NULL_HANDLE;
        }
        uint32_t fileSize = (uint32_t) file.tellg();
        std::vector<char> buffer(fileSize);
        file.seekg(0);
        file.read(buffer.data(), fileSize);
        file.close();
        VkShaderModuleCreateInfo moduleInfo{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        moduleInfo.codeSize = buffer.size();
        moduleInfo.pCode = reinterpret_cast<const uint32_t*>(buffer.data());
        VkShaderModule shaderModule = VK_NULL_HANDLE;
        if (vkCreateShaderModule(device, &moduleInfo, nullptr, &shaderModule) != VK_SUCCESS) return VK_NULL_HANDLE;
        return shaderModule;
    }

    static int scorePhysicalDevice(VkPhysicalDevice pd) {
        uint32_t qCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &qCount, nullptr);
        std::vector<VkQueueFamilyProperties> qProps(qCount);
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &qCount, qProps.data());
        bool hasCompute = false;
        for (const auto& q : qProps) {
            if (q.queueFlags & VK_QUEUE_COMPUTE_BIT) {
                hasCompute = true;
                break;
            }
        }
        if (!hasCompute) return -1;

        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(pd, &props);
        switch (props.deviceType) {
            case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return 4;
            case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return 3;
            case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return 2;
            case VK_PHYSICAL_DEVICE_TYPE_CPU: return 1;
            default: return 1;
        }
    }
    
    ///@brief Creates the instance and a device on the best-scoring GPU; does nothing once done
    void init() {
        uint32_t extCount;
        if (initialized) return;

        if (instance == VK_NULL_HANDLE) {
            VkApplicationInfo appInfo{VK_STRUCTURE_TYPE_APPLICATION_INFO};
            appInfo.apiVersion = VK_API_VERSION_1_3;
            vkEnumerateInstanceExtensionProperties(nullptr, &extCount, nullptr);
            VkInstanceCreateInfo createInfo{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
            createInfo.pApplicationInfo = &appInfo;
            vkCreateInstance(&createInfo, nullptr, &instance);
        }

        {
            uint32_t deviceCount = 0;
            vkEnumeratePhysicalDevices(instance, &deviceCount, nullptr);
            std::vector<VkPhysicalDevice> devices(deviceCount);
            vkEnumeratePhysicalDevices(instance, &deviceCount, devices.data());
            // Pick the best-scoring device (discrete GPU > integrated > virtual > cpu)
            // instead of blindly taking devices[0].
            int bestScore = -1;
            for (auto d : devices) {
                int s = scorePhysicalDevice(d);
                if (s > bestScore) {
                    bestScore = s;
                    primaryDevice = d;
                }
            }
            if (primaryDevice == VK_NULL_HANDLE && deviceCount > 0) primaryDevice = devices[0];
        }

        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(primaryDevice, &props);
        deviceType = props.deviceType;

        uint32_t queueFamilyCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(primaryDevice, &queueFamilyCount, nullptr);
        std::vector<VkQueueFamilyProperties> queueFamilies(queueFamilyCount);
        vkGetPhysicalDeviceQueueFamilyProperties(primaryDevice, &queueFamilyCount, queueFamilies.data());
        for (uint32_t i = 0; i < queueFamilies.size(); i++) {
            if (queueFamilies[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                queueFamilyIndex = i;
                break;
            }
        }

        float queuePriority = 1.0f;
        VkDeviceQueueCreateInfo queueCreateInfo{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        queueCreateInfo.queueFamilyIndex = queueFamilyIndex;
        queueCreateInfo.queueCount = 1;
        queueCreateInfo.pQueuePriorities = &queuePriority;
        
        vkEnumerateDeviceExtensionProperties(primaryDevice, nullptr, &extCount, nullptr);
        std::vector<VkExtensionProperties> availableExts(extCount);
        vkEnumerateDeviceExtensionProperties(primaryDevice, nullptr, &extCount, availableExts.data());

        VkPhysicalDeviceRayQueryFeaturesKHR rqFeatures{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
        VkPhysicalDeviceAccelerationStructureFeaturesKHR asFeatures{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR, &rqFeatures};
        VkPhysicalDeviceVulkan12Features features12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &asFeatures};
        VkPhysicalDeviceFeatures2 deviceFeatures2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &features12};
        
        std::vector<const char*> deviceExtensions;

        deviceFeatures2.pNext = &features12;
        deviceExtensions.push_back(VK_KHR_RAY_QUERY_EXTENSION_NAME);
        deviceExtensions.push_back(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
        deviceExtensions.push_back(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
        features12.pNext = &asFeatures;
        asFeatures.pNext = &rqFeatures;
        asFeatures.accelerationStructure = VK_TRUE;
        rqFeatures.rayQuery = VK_TRUE;
        features12.bufferDeviceAddress = VK_TRUE;
        features12.timelineSemaphore = VK_TRUE;

        VkDeviceCreateInfo deviceCreateInfo{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        deviceCreateInfo.pNext = &deviceFeatures2;
        deviceCreateInfo.queueCreateInfoCount = 1;
        deviceCreateInfo.pQueueCreateInfos = &queueCreateInfo;
        deviceCreateInfo.enabledExtensionCount = static_cast<uint32_t>(deviceExtensions.size());
        deviceCreateInfo.ppEnabledExtensionNames = deviceExtensions.data();
        vkCreateDevice(primaryDevice, &deviceCreateInfo, nullptr, &device);
        vkGetDeviceQueue(device, queueFamilyIndex, 0, &queue);

        pfn_vkGetAccelerationStructureBuildSizesKHR = (PFN_vkGetAccelerationStructureBuildSizesKHR)vkGetDeviceProcAddr(device, "vkGetAccelerationStructureBuildSizesKHR");
        pfn_vkCreateAccelerationStructureKHR = (PFN_vkCreateAccelerationStructureKHR)vkGetDeviceProcAddr(device, "vkCreateAccelerationStructureKHR");
        pfn_vkCmdBuildAccelerationStructuresKHR = (PFN_vkCmdBuildAccelerationStructuresKHR)vkGetDeviceProcAddr(device, "vkCmdBuildAccelerationStructuresKHR");
        pfn_vkDestroyAccelerationStructureKHR = (PFN_vkDestroyAccelerationStructureKHR)vkGetDeviceProcAddr(device, "vkDestroyAccelerationStructureKHR");
        pfn_vkGetAccelerationStructureDeviceAddressKHR = (PFN_vkGetAccelerationStructureDeviceAddressKHR)vkGetDeviceProcAddr(device, "vkGetAccelerationStructureDeviceAddressKHR");

        VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        poolInfo.queueFamilyIndex = queueFamilyIndex;
        vkCreateCommandPool(device, &poolInfo, nullptr, &commandPool);

        VkSemaphoreTypeCreateInfo timelineType{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
        timelineType.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        VkSemaphoreCreateInfo semInfo{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &timelineType};
        vkCreateSemaphore(device, &semInfo, nullptr, &timeline);

        VkDescriptorPoolSize poolSizes[] = { 
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 512},
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 48},
            {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 12},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 64},
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 8},
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 8}
        };
        VkDescriptorPoolCreateInfo poolCreateInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        poolCreateInfo.poolSizeCount = 6;
        poolCreateInfo.pPoolSizes = poolSizes;
        poolCreateInfo.maxSets = 128;
        vkCreateDescriptorPool(device, &poolCreateInfo, nullptr, &descriptorPool);

        ensureBuffer(placeholderBuffer, 256, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                                             VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        executeSingleTimeCommands([&](VkCommandBuffer cmd) { vkCmdFillBuffer(cmd, placeholderBuffer, 0, 256, 0u); });

        const VkDescriptorType UBO = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        const VkDescriptorType SSBO = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        // fast frame and guide: 0-5 scene, 6 TLAS, 7 adaptive, 8 materials, 9-10 radiance volume,
        // 11-15 brick world, 16 guide output
        fastLayout = makeComputeLayout(17, SSBO, {{3, UBO}, {6, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR},
                                                  {9, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER}, {10, UBO}, {15, UBO}}, 0);
        smoothLayout = makeComputeLayout(7, SSBO, {}, sizeof(int) * 8);
        blendLayout = makeComputeLayout(4, SSBO, {}, sizeof(int) * 5 + sizeof(float));
        presentLayout = makeComputeLayout(2, SSBO, {}, sizeof(uint32_t) * 2);
        // guided-filter coefficients: guide (full), PT (low), coeff out
        guidedCoeffLayout = makeComputeLayout(3, SSBO, {}, sizeof(int) * 5);
        samplePlanLayout = makeComputeLayout(4, SSBO, {}, sizeof(int) * 7);
        // SVGF reproject: 7 storage buffers and the current camera at binding 7
        svgfReprojectLayout = makeComputeLayout(8, SSBO, {{7, UBO}}, sizeof(float) * 16 + sizeof(int) * 5);
        svgfMomentsLayout = makeComputeLayout(6, SSBO, {}, sizeof(int) * 2 + sizeof(float) * 3);

        fastPipeline = makeComputePipeline(fastLayout, "./bin/fast_raytrace_hw.spv");
        guidePipeline = makeComputePipeline(fastLayout, "./bin/guide_gbuffer.spv");
        smoothPipeline = makeComputePipeline(smoothLayout, "./bin/smooth.spv");
        blendPipeline = makeComputePipeline(blendLayout, "./bin/blend.spv");
        presentPipeline = makeComputePipeline(presentLayout, "./bin/present.spv");
        guidedCoeffPipeline = makeComputePipeline(guidedCoeffLayout, "./bin/guided_coeff.spv");
        samplePlanPipeline = makeComputePipeline(samplePlanLayout, "./bin/sample_plan.spv");
        svgfReprojectPipe = makeComputePipeline(svgfReprojectLayout, "./bin/svgf_reproject.spv");
        svgfMomentsPipe = makeComputePipeline(svgfMomentsLayout, "./bin/svgf_moments.spv");

        initWavefront();

        vctInit();

        initGpuTimers();

        initialized = true;
    }
    
    ///@brief Records action after whatever is being recorded, submits it all and waits
    ///@param action Records the commands
    ///@param gpuLabel When set, the GPU time of the commands is recorded under this name
    void executeSingleTimeCommands(std::function<void(VkCommandBuffer)> action, const char* gpuLabel = nullptr) {
        VkCommandBuffer cmd = rec();
        const int timer = gpuLabel ? gpuTimerBegin(cmd) : -1;
        action(cmd);
        gpuTimerEnd(cmd, timer, gpuLabel);
        finish();
    }

    ///@brief Copies size bytes from src to dst on the GPU and waits for it
    void copyBuffer(VkBuffer src, VkBuffer dst, VkDeviceSize size) {
        executeSingleTimeCommands([&](VkCommandBuffer cmd) {
            VkBufferCopy copyRegion{};
            copyRegion.size = size;
            vkCmdCopyBuffer(cmd, src, dst, 1, &copyRegion);
        });
    }

    ///@brief Makes sure the shared transfer staging buffer holds at least size bytes
    void ensureXferStaging(VkDeviceSize size) {
        ensureBuffer(xferStagingBuffer, size,
                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                     GpuMemory::HostCached);
    }

    ///@brief Copies host bytes into a device buffer and waits for the copy
    void uploadToBuffer(VkBuffer dst, const void* src, uint32_t size) {
        if (!src || size == 0) return;
        ensureXferStaging(size);
        writeMapped(xferStagingBuffer, src, size);
        copyBuffer(xferStagingBuffer, dst, size);
    }

    ///@brief A mapped host buffer that uploads take slices of; reused once every copy out of it ran
    struct StagingChunk {
        GpuBuffer buffer;
        VkDeviceSize used = 0;
        ///@brief Submit that carries the last copy out of this chunk
        uint64_t ticket = 0;
    };
    std::vector<StagingChunk> stagingChunks;
    ///@brief Chunk new slices come from, or -1
    int stagingCurrent = -1;
    static constexpr VkDeviceSize STAGING_CHUNK_BYTES = VkDeviceSize(4) << 20;

    ///@brief Part of a staging chunk to copy from
    struct StagingSlice {
        VkBuffer buffer;
        VkDeviceSize offset;
        uint8_t* data;
    };

    ///@brief Takes bytes of staging memory for a copy that is recorded next (before any submit)
    StagingSlice stage(VkDeviceSize bytes) {
        bytes = (bytes + 15) & ~VkDeviceSize(15);
        if (stagingCurrent >= 0) {
            StagingChunk& c = stagingChunks[stagingCurrent];
            if (c.used + bytes > c.buffer.capacity) stagingCurrent = -1;
        }
        if (stagingCurrent < 0) {
            for (size_t i = 0; i < stagingChunks.size(); ++i) {
                StagingChunk& c = stagingChunks[i];
                if (c.ticket <= lastTicket && isDone(c.ticket) && bytes <= c.buffer.capacity) {
                    c.used = 0;
                    stagingCurrent = int(i);
                    break;
                }
            }
        }
        if (stagingCurrent < 0) {
            StagingChunk c;
            ensureBuffer(c.buffer, std::max(bytes, STAGING_CHUNK_BYTES), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, GpuMemory::Host);
            stagingChunks.push_back(c);
            stagingCurrent = int(stagingChunks.size()) - 1;
        }
        StagingChunk& c = stagingChunks[stagingCurrent];
        StagingSlice slice{c.buffer, c.used, static_cast<uint8_t*>(c.buffer.mapped) + c.used};
        c.used += bytes;
        c.ticket = pendingTicket();
        return slice;
    }

    ///@brief 64-bit FNV-1a over the bytes, eight at a time
    static uint64_t hashBytes(const void* data, size_t size) {
        const uint8_t* p = static_cast<const uint8_t*>(data);
        uint64_t h = 1469598103934665603ull ^ uint64_t(size);
        size_t i = 0;
        for (; i + 8 <= size; i += 8) {
            uint64_t w;
            std::memcpy(&w, p + i, 8);
            h = (h ^ w) * 1099511628211ull;
        }
        for (; i < size; ++i) h = (h ^ p[i]) * 1099511628211ull;
        return h;
    }

    ///@brief Makes sure a device-local buffer exists and holds data. The copy is recorded and
    ///       goes to the GPU with the next submit: a barrier before it lets earlier GPU work
    ///       finish with the old contents, and one after it makes the new contents visible to
    ///       everything after it.
    ///@param b Destination, created or grown here
    ///@param data Bytes to upload, or nullptr to only make sure the buffer exists
    ///@param dataBytes Number of bytes to upload
    ///@param allocBytes Capacity the buffer needs
    ///@param usage Usage flags besides TRANSFER_DST
    ///@param skipUnchanged Skip the copy when data is identical to the last upload into b
    ///       (whole-buffer uploads only)
    ///@param dstOffset Byte offset in b to copy to
    void uploadDeviceLocal(GpuBuffer& b, const void* data, VkDeviceSize dataBytes, VkDeviceSize allocBytes,
                           VkBufferUsageFlags usage, bool skipUnchanged, VkDeviceSize dstOffset = 0) {
        ensureBuffer(b, allocBytes, usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        if (!data || dataBytes == 0) return;
        if (skipUnchanged) {
            const uint64_t h = hashBytes(data, dataBytes) | 1ull;   // never 0, which means unknown
            if (b.contentHash == h) return;
            b.contentHash = h;
        }

        VkCommandBuffer cmd = rec();   // before stage(): starting a recording never submits
        const StagingSlice src = stage(dataBytes);
        memcpy(src.data, data, dataBytes);
        const int timer = gpuTimerBegin(cmd);
        VkMemoryBarrier before{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        before.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        before.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &before, 0, nullptr, 0, nullptr);
        VkBufferCopy region{src.offset, dstOffset, dataBytes};
        vkCmdCopyBuffer(cmd, src.buffer, b, 1, &region);
        VkMemoryBarrier after{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        after.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        after.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             0, 1, &after, 0, nullptr, 0, nullptr);
        gpuTimerEnd(cmd, timer, "uploads");
    }

    ///@brief Uploads a vector into a device-local storage buffer of at least 256 bytes,
    ///       skipping the copy when the contents did not change
    template<typename T>
    void uploadVector(GpuBuffer& b, const std::vector<T>& v) {
        const VkDeviceSize bytes = VkDeviceSize(v.size()) * sizeof(T);
        uploadDeviceLocal(b, v.empty() ? nullptr : v.data(), bytes, std::max<VkDeviceSize>(256, bytes),
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
    }

    VkDeviceAddress getBufferDeviceAddress(VkBuffer buffer) {
        VkBufferDeviceAddressInfo info{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        info.buffer = buffer;
        return vkGetBufferDeviceAddress(device, &info);
    }


    ///@brief Records and submits the fast pipeline over the whole frame, no wait.
    ///@return The slot index this frame was submitted on; pass it to awaitFastFullFrame.
    uint32_t submitFastFullFrame(int width, int height) {
        const uint32_t slot = frameSlot;   // beginFrame waited for its previous use
        const uint32_t pixels = uint32_t(width) * uint32_t(height);
        ensurePresentTarget(frameStaging[slot], pixels);
        writeFastDescriptors();
        vctPreparePending(slot);

        VkCommandBuffer cmd = rec();
        passBarrier(cmd);   // after the previous frame's present out of outBuffer
        const int vctTimer = gpuTimerBegin(cmd);
        vctRecordPending(cmd, slot);
        gpuTimerEnd(cmd, vctTimer, "radiance volume");
        const int fastTimer = gpuTimerBegin(cmd);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, fastPipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, fastLayout.layout,
                                0, 1, &frameSet(fastLayout), 0, nullptr);
        vkCmdDispatch(cmd, (width + 7) / 8, (height + 7) / 8, 1);
        gpuTimerEnd(cmd, fastTimer, "fast frame");

        const int presentTimer = gpuTimerBegin(cmd);
        recordPresent(cmd, outBuffer, 5, pixels, frameStaging[slot]);
        gpuTimerEnd(cmd, presentTimer, "present");

        submitFrame();
        return slot;
    }

    ///@brief Waits until no fast frame is running on the GPU. Every fast frame shares the
    ///       camera uniform buffer, the descriptor set and outBuffer, so the next frame may
    ///       only write them once the previous one has finished.

    ///@brief The fast frame presented on slot, as 8-bit sRGB RGB bytes
    const uint8_t* readbackSlot(uint32_t slot) {
        if (slot >= FRAME_SLOTS || !frameStaging[slot].mapped) return nullptr;
        invalidateBuffer(frameStaging[slot]);
        return static_cast<const uint8_t*>(frameStaging[slot].mapped);
    }

    ///@brief The superblended frame presented on slot, as 8-bit sRGB RGB bytes
    const uint8_t* presentedSlot(uint32_t slot) {
        if (slot >= FRAME_SLOTS || !presentBuffer[slot].mapped) return nullptr;
        invalidateBuffer(presentBuffer[slot]);
        return static_cast<const uint8_t*>(presentBuffer[slot].mapped);
    }

    void updateFogBuffer(const std::vector<GPUFogVolume>& vols) { uploadVector(fogBuffer, vols); }
    void updateLightBuffer(const std::vector<uint32_t>& lights) { uploadVector(lightBuffer, lights); }
    void updateMaterialBuffer(const std::vector<GPUMaterial>& materials) { uploadVector(materialBuffer, materials); }

    void updateSellmeierBuffer(const std::vector<float>& lut, uint32_t width, uint32_t rows) {
        sellmeierWidth = width;
        sellmeierRows = rows;
        uploadVector(sellmeierBuffer, lut);
    }

    void updateCommonBuffers(size_t outSize, GPUCameraData& camData) {
        const VkBufferUsageFlags storageXfer = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                               VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        ensureGBuffer(uint32_t(camData.width), uint32_t(camData.height));
        ensureBuffer(nodeBuffer, 256, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        ensureBuffer(outBuffer, outSize, storageXfer);
        ensureBuffer(adaptiveBuffer, outSize, storageXfer);
    }

    ///@brief Sets the fast frame's camera, in queue order: frames still running keep reading
    ///       their own. Path tracing uses setPathTraceCamera.
    void updateCameraData(const GPUCameraData& camData) {
        uploadDeviceLocal(uboBuffer, &camData, sizeof(GPUCameraData), sizeof(GPUCameraData),
                          VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true);
    }

    void updateSkyboxBuffer(const std::vector<Eigen::Vector4f>& skyData) { uploadVector(skyboxBuffer, skyData); }

    ///@brief The fast pipeline's point array only feeds light sampling (emissiveIndices);
    ///       geometry comes from the brick buffers, so no acceleration structure is built here.
    void updateEmissiveProxyBuffer(const std::vector<GPURenderData>& points) { uploadVector(fastPointBuffer, points); }


    ///@brief Records the superblended guide pass into guideBuffer: what every full-resolution
    ///       pixel sees (albedo composited through transparency, depth, object id, normal),
    ///       without lighting and without a readback
    ///@param width Guide width in pixels
    ///@param height Guide height in pixels
    void recordGuide(int width, int height) {
        ensureBuffer(guideBuffer, VkDeviceSize(width) * VkDeviceSize(height) * GUIDE_STRIDE * sizeof(float),
                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        writeFastDescriptors();
        VkCommandBuffer cmd = rec();
        const int timer = gpuTimerBegin(cmd);
        passBarrier(cmd);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, guidePipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, fastLayout.layout,
                                0, 1, &frameSet(fastLayout), 0, nullptr);
        vkCmdDispatch(cmd, (width + 7) / 8, (height + 7) / 8, 1);
        gpuTimerEnd(cmd, timer, "guide");
    }

    ///@brief Plans per-pixel sample counts from guideBuffer: writes adaptiveBuffer and seeds outBuffer
    ///@param width Guide width in pixels
    ///@param height Guide height in pixels
    ///@param lowW Path tracing width in pixels
    ///@param lowH Path tracing height in pixels
    ///@param samplesPerPixel Maximum samples per path traced pixel
    ///@param minSamples Minimum samples per path traced pixel
    void planSamplesOnGpu(int width, int height, int lowW, int lowH, int samplesPerPixel, int minSamples) {
        // the history SVGF wrote last frame, if it describes this resolution
        const bool history = svgfEnabled && svgfHistValid && svgfWidth == uint32_t(lowW) && svgfHeight == uint32_t(lowH);
        writeSet(samplePlanLayout, frameSet(samplePlanLayout), {{0, guideBuffer}, {1, adaptiveBuffer}, {2, outBuffer},
                                                                {3, history ? svgfHistBuffer[1 - svgfHistSlot].buffer : VK_NULL_HANDLE}});
        int pc[7] = {width, height, lowW, lowH, samplesPerPixel, minSamples, history ? 1 : 0};
        VkCommandBuffer cmd = rec();
        const int timer = gpuTimerBegin(cmd);
        passBarrier(cmd);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, samplePlanPipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, samplePlanLayout.layout,
                                0, 1, &frameSet(samplePlanLayout), 0, nullptr);
        vkCmdPushConstants(cmd, samplePlanLayout.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
        vkCmdDispatch(cmd, (lowW + 7) / 8, (lowH + 7) / 8, 1);
        gpuTimerEnd(cmd, timer, "sample plan");
    }

    void ensureLowResBuffer(uint32_t size) {
        ensureBuffer(lowResOutBuffer, size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    }

    void ensureFinalOutSlot(uint32_t slot, uint32_t finalSize) {
        ensureBuffer(finalOutBuffer[slot], finalSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    }

    void dispatchSmoothPasses(int width, int height, int samples, int iters, bool toFinal, bool deferFinalWait = false, int useAlbedo = 1,
                              int varMode = 0, VkBuffer histFeedback = VK_NULL_HANDLE, bool intermediate = false) {
        uint32_t finalSize = width * height * 3 * sizeof(float);
        const uint32_t postSlot = frameSlot;
        VkBuffer finalTarget;
        if (intermediate) {
            ensureBuffer(finalScratchBuffer, finalSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            finalTarget = finalScratchBuffer;
        } else {
            ensureFinalOutSlot(postSlot, finalSize);
            ensurePresentTarget(presentBuffer[postSlot], uint32_t(width) * uint32_t(height));
            finalTarget = finalOutBuffer[postSlot];
        }

        ensureBuffer(smoothScratchBuffer, VkDeviceSize(width) * height * 5 * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        for (GpuBuffer& v : svgfVarBuffer) {
            ensureBuffer(v, VkDeviceSize(width) * height * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        }

        std::vector<VkDescriptorSet>& sets = smoothSets[frameSlot];
        while (sets.size() < size_t(iters)) sets.push_back(allocateDescriptorSet(smoothLayout.setLayout));
        VkBuffer src = outBuffer;
        VkBuffer dst = smoothScratchBuffer;

        for (int it = 0; it < iters; ++it) {
            bool finalPass = toFinal && (it == iters - 1);
            int step = 1 << it;
            VkBuffer outBuf = finalPass ? finalTarget : dst;

            writeSet(smoothLayout, sets[it], {
                {0, src}, {1, outBuf}, {2, adaptiveBuffer},
                {3, gbufferBuffer ? gbufferBuffer.buffer : adaptiveBuffer.buffer},
                {4, svgfVarBuffer[it % 2]}, {5, svgfVarBuffer[(it + 1) % 2]},
                {6, histFeedback ? histFeedback : adaptiveBuffer.buffer}});

            VkCommandBuffer cmd = rec();
            const int timer = gpuTimerBegin(cmd);
            passBarrier(cmd);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, smoothPipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, smoothLayout.layout, 0, 1, &sets[it], 0, nullptr);

            struct { int w, h, s, step, finalPass, useAlbedo, varMode, feedbackHist; } pc = {
                width, height, samples, step, finalPass ? 1 : 0, useAlbedo,
                varMode, (histFeedback && it == 0) ? 1 : 0
            };
            vkCmdPushConstants(cmd, smoothLayout.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cmd, (width + 15) / 16, (height + 15) / 16, 1);
            gpuTimerEnd(cmd, timer, "denoise filter");

            if (finalPass && !intermediate) {
                recordPresent(cmd, finalTarget, 3, uint32_t(width) * uint32_t(height), presentBuffer[postSlot]);
                if (deferFinalWait) submitFrame();
                else finish();
            }

            if (!finalPass) {
                VkBuffer tmp = src;
                src = dst;
                dst = tmp;
            }
        }
    }

    void ensureSVGFBuffers(int width, int height) {
        uint32_t histSize = width * height * SVGF_HIST_STRIDE * sizeof(float);
        if (svgfWidth != uint32_t(width) || svgfHeight != uint32_t(height)) {
            svgfHistValid = false;
            svgfWidth = width;
            svgfHeight = height;
        }
        bool created = false;
        for (GpuBuffer& h : svgfHistBuffer) {
            created |= ensureBuffer(h, histSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        }
        if (!created) return;
        svgfHistValid = false;
        // Zeroed history means historyLength == 0, which every validity test rejects.
        executeSingleTimeCommands([&](VkCommandBuffer cmd) {
            vkCmdFillBuffer(cmd, svgfHistBuffer[0], 0, histSize, 0u);
            vkCmdFillBuffer(cmd, svgfHistBuffer[1], 0, histSize, 0u);
        });
    }

    ///@brief Drops the temporal history, e.g. on a scene or camera cut.
    void resetSVGF() { svgfHistValid = false; }

    ///@brief Records one SVGF compute pass
    void runSVGFPass(VkPipeline pipe, VkPipelineLayout layout, VkDescriptorSet set,
                     const void* push, uint32_t pushSize, int width, int height) {
        VkCommandBuffer cmd = rec();
        const int timer = gpuTimerBegin(cmd);
        passBarrier(cmd);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
        vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pushSize, push);
        vkCmdDispatch(cmd, (width + 15) / 16, (height + 15) / 16, 1);
        gpuTimerEnd(cmd, timer, "svgf temporal");
    }

    ///@brief Temporal half of SVGF: reprojection and moment accumulation.
    ///
    /// Leaves filtered colour in outBuffer and variance in svgfVarBuffer[0],
    /// then hands off to dispatchSmoothPasses for the a-trous iterations.
    ///@return false if the SVGF pipelines are unavailable and nothing was done.
    bool submitSVGF(int width, int height, int samples, const GPUCameraData& camData, bool presented = true) {
        if (!svgfReprojectPipe || !svgfMomentsPipe || !smoothPipeline) return false;
        if (width <= 0 || height <= 0) return false;

        int iters = std::clamp(svgfIterations, 1, 8);
        dispatchSmoothPasses(width, height, samples, 0, false); // allocate scratch/variance
        ensureSVGFBuffers(width, height);
        if (!smoothScratchBuffer) return false;

        int histOutSlot = svgfHistSlot;
        int histInSlot = 1 - svgfHistSlot;
        VkBuffer histIn = svgfHistBuffer[histInSlot];
        VkBuffer histOut = svgfHistBuffer[histOutSlot];
        VkBuffer gbuf = gbufferBuffer ? gbufferBuffer : adaptiveBuffer;

        // Reproject reads outBuffer and writes the scratch; it samples neighbours
        // so it cannot write outBuffer in place.
        writeSet(svgfReprojectLayout, frameSet(svgfReprojectLayout), {
            {0, outBuffer}, {1, gbuf}, {2, histIn}, {3, histOut}, {4, smoothScratchBuffer},
            {5, adaptiveBuffer}, {6, svgfVarBuffer[1]}, {7, ptCameraBuffer, sizeof(GPUCameraData)}});

        struct {
            float prevOx, prevOy, prevOz;
            float prevIDx, prevIDy, prevIDz;
            float prevIRx, prevIRy, prevIRz;
            float prevIUx, prevIUy, prevIUz;
            float prevTanX, prevTanY, alpha, momentsAlpha;
            int w, h, s, reset, maxHist;
        } rp = {
            svgfPrevCam.origin[0], svgfPrevCam.origin[1], svgfPrevCam.origin[2],
            svgfPrevCam.invDir[0], svgfPrevCam.invDir[1], svgfPrevCam.invDir[2],
            svgfPrevCam.invRight[0], svgfPrevCam.invRight[1], svgfPrevCam.invRight[2],
            svgfPrevCam.invUp[0], svgfPrevCam.invUp[1], svgfPrevCam.invUp[2],
            svgfPrevCam.tanfovx, svgfPrevCam.tanfovy, svgfAlpha, svgfMomentsAlpha,
            width, height, samples, svgfHistValid ? 0 : 1, std::max(1, svgfMaxHistory)
        };
        runSVGFPass(svgfReprojectPipe, svgfReprojectLayout.layout, frameSet(svgfReprojectLayout),
                    &rp, sizeof(rp), width, height);

        // Moments moves colour back into outBuffer so the a-trous chain starts
        // where dispatchSmoothPasses always starts.
        writeSet(svgfMomentsLayout, frameSet(svgfMomentsLayout), {
            {0, smoothScratchBuffer}, {1, outBuffer}, {2, histOut}, {3, gbuf}, {4, svgfVarBuffer[1]}, {5, svgfVarBuffer[0]}});

        struct { int w, h; float phiNormal, phiDepth, histThreshold; } mp = {
            width, height, 64.0f, 1.0f, 4.0f
        };
        runSVGFPass(svgfMomentsPipe, svgfMomentsLayout.layout, frameSet(svgfMomentsLayout),
                    &mp, sizeof(mp), width, height);

        // samples == 1: reproject already divided by the sample count.
        dispatchSmoothPasses(width, height, 1, iters, true, true, 1, 1, histOut, !presented);

        // Retain the dual basis of this frame's camera for next frame.
        Vec3 d = camData.dir, r = camData.right, u = camData.up;
        Vec3 rXu = r.cross(u);
        float det = d.dot(rXu);
        bool ok = std::abs(det) > 1e-12f;
        if (ok) {
            float inv = 1.0f / det;
            Vec3 iD = rXu * inv, iR = u.cross(d) * inv, iU = d.cross(r) * inv;
            for (int i = 0; i < 3; ++i) {
                svgfPrevCam.origin[i] = camData.origin[i];
                svgfPrevCam.invDir[i] = iD[i];
                svgfPrevCam.invRight[i] = iR[i];
                svgfPrevCam.invUp[i] = iU[i];
            }
            svgfPrevCam.tanfovx = camData.tanfovx;
            svgfPrevCam.tanfovy = camData.tanfovy;
        }
        svgfHistSlot = histInSlot;
        svgfHistValid = ok;
        return true;
    }

    ///@brief Guided-filter blend of the PT and guide buffers into finalOutBuffer.
    ///@param deferWait Return before the pass completes; collect with awaitPostPass
    void dispatchBlend(int width, int height, int lowW, int lowH, float pbrScale, int samples,
                       bool deferWait = false) {
        uint32_t finalSize = width * height * 3 * sizeof(float);
        const uint32_t postSlot = frameSlot;
        ensureFinalOutSlot(postSlot, finalSize);
        ensurePresentTarget(presentBuffer[postSlot], uint32_t(width) * uint32_t(height));

        ensureBuffer(guidedCoeffBuffer, VkDeviceSize(lowW) * lowH * 24 * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

        writeSet(guidedCoeffLayout, frameSet(guidedCoeffLayout), {{0, guideBuffer}, {1, lowResOutBuffer}, {2, guidedCoeffBuffer}});
        writeSet(blendLayout, frameSet(blendLayout), {
            {0, guideBuffer}, {1, lowResOutBuffer}, {2, finalOutBuffer[postSlot]}, {3, guidedCoeffBuffer}});

        VkCommandBuffer cmd = rec();
        const int blendTimer = gpuTimerBegin(cmd);
        passBarrier(cmd);

        // Pass 1: fit PT ~= a*guide + b per low-res pixel.
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, guidedCoeffPipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, guidedCoeffLayout.layout, 0, 1, &frameSet(guidedCoeffLayout), 0, nullptr);
        struct { int lw, lh, fw, fh, s; } gpc = {lowW, lowH, width, height, samples};
        vkCmdPushConstants(cmd, guidedCoeffLayout.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(gpc), &gpc);
        vkCmdDispatch(cmd, (lowW + 15) / 16, (lowH + 15) / 16, 1);

        VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &barrier, 0, nullptr, 0, nullptr);

        // Pass 2: out_full = a * guide_full + b.
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, blendPipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, blendLayout.layout, 0, 1, &frameSet(blendLayout), 0, nullptr);
        
        struct { int w, h, lw, lh; float ps; int s; } pc = {width, height, lowW, lowH, pbrScale, samples};
        vkCmdPushConstants(cmd, blendLayout.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, (width + 15) / 16, (height + 15) / 16, 1);
        gpuTimerEnd(cmd, blendTimer, "blend");
        const int presentTimer = gpuTimerBegin(cmd);
        recordPresent(cmd, finalOutBuffer[postSlot], 3, uint32_t(width) * uint32_t(height), presentBuffer[postSlot]);
        gpuTimerEnd(cmd, presentTimer, "present");
        if (deferWait) submitFrame();
        else finish();
    }

///@brief Extra extend/shade rounds per sample for refraction and internal reflection
static constexpr int WF_TRANSPARENT_ROUNDS = 12;

struct WFPushConstants {
    int parity;
    int stage;
    int sampleIndex;
    int pad;
};


void initWavefront() {
    // 0..21 wavefront buffers, 22..26 brick world (headers, mat words, occupancy, palette, params)
    wfLayout = makeComputeLayout(27, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                 {{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC},
                                  {5, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR},
                                  {26, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER}},
                                 sizeof(WFPushConstants));
    wfInitPipe = makeComputePipeline(wfLayout, "./bin/wf_init.spv");
    wfArgsPipe = makeComputePipeline(wfLayout, "./bin/wf_args.spv");
    wfExtendPipe = makeComputePipeline(wfLayout, "./bin/wf_extend.spv");
    wfShadePipe = makeComputePipeline(wfLayout, "./bin/wf_shade.spv");
    wfShadowPipe = makeComputePipeline(wfLayout, "./bin/wf_shadow.spv");
    wfFinalizePipe = makeComputePipeline(wfLayout, "./bin/wf_finalize.spv");
    ddgiUpdatePipe = makeComputePipeline(wfLayout, "./bin/ddgi_update.spv");
}

///@brief Makes sure a buffer exists and, when it was just created, fills it with zeros
///@return True when the buffer was created
bool ensureZeroedBuffer(GpuBuffer& b, VkDeviceSize bytes) {
    if (!ensureBuffer(b, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT)) return false;
    executeSingleTimeCommands([&](VkCommandBuffer cmd) {
        vkCmdFillBuffer(cmd, b, 0, bytes, 0u);
    });
    return true;
}

///@brief Rounds up to a power of two
static uint32_t pow2Ceil(uint32_t v) {
    uint32_t p = 1u;
    while (p < v) p <<= 1;
    return p;
}

void ensureWorldCache(uint32_t capacity) {
    wfDescStale |= ensureZeroedBuffer(worldCacheBuffer, VkDeviceSize(pow2Ceil(capacity)) * sizeof(GPUWorldCacheEntry));
}

void clearWorldCache() {
    if (!worldCacheBuffer) return;
    executeSingleTimeCommands([&](VkCommandBuffer cmd) {
        vkCmdFillBuffer(cmd, worldCacheBuffer, 0, worldCacheBuffer.capacity, 0u);
    });
}

void ensureReservoirs(uint32_t capacity) {
    wfDescStale |= ensureZeroedBuffer(reservoirBuffer, VkDeviceSize(pow2Ceil(capacity)) * sizeof(GPUReservoir));
}

void ensureGBuffer(uint32_t fullW, uint32_t fullH) {
    const VkDeviceSize bytes = VkDeviceSize(fullW) * VkDeviceSize(fullH) * 8 * sizeof(float);
    if (bytes > 0) wfDescStale |= ensureZeroedBuffer(gbufferBuffer, bytes);
}

void ensureDDGIBuffers(uint32_t probeCount) {
    wfDescStale |= ensureZeroedBuffer(ddgiIrradianceBuffer, VkDeviceSize(probeCount) * DDGI_IRR_RES * DDGI_IRR_RES * 4 * sizeof(float));
    wfDescStale |= ensureZeroedBuffer(ddgiDepthBuffer, VkDeviceSize(probeCount) * DDGI_DEPTH_RES * DDGI_DEPTH_RES * 2 * sizeof(float));
}

uint32_t ddgiProbeCursor = 0;

///@brief Refresh DDGI_PROBES_PER_FRAME probes starting at a rotating cursor; the probes keep
///       their previous irradiance (hysteresis blend) so a partial pass is a valid state.
void dispatchDDGIUpdate(uint32_t probeCount) {
    if (!ddgiUpdatePipe || probeCount == 0) return;
    const uint32_t budget = std::min<uint32_t>(uint32_t(DDGI_PROBES_PER_FRAME), probeCount);
    const uint32_t first = ddgiProbeCursor % probeCount;
    ddgiProbeCursor = (ddgiProbeCursor + budget) % probeCount;
    if (wfDescStale) {
        finish();
        writeWavefrontDescriptors();
    }
    VkCommandBuffer cmd = rec();
    const int timer = gpuTimerBegin(cmd);
    passBarrier(cmd);
    {
        const uint32_t cameraOffset = 0;   // the frame camera
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ddgiUpdatePipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                wfLayout.layout, 0, 1, &frameSet(wfLayout), 1, &cameraOffset);
        // a window that wraps past the last probe is issued as two dispatches
        const uint32_t firstCount = std::min(budget, probeCount - first);
        WFPushConstants pc{int(first), 0, 0, 0};
        vkCmdPushConstants(cmd, wfLayout.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, firstCount, 1, 1);
        if (firstCount < budget) {
            pc.parity = 0;
            vkCmdPushConstants(cmd, wfLayout.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cmd, budget - firstCount, 1, 1);
        }
    }
    gpuTimerEnd(cmd, timer, "probe update");
}

void ensureWavefrontBuffers(uint32_t maxPaths) {
    const VkBufferUsageFlags store = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    const VkDeviceSize n = maxPaths;
    bool created = false;
    created |= ensureBuffer(wfPathBuf, n * WF_PATH_STRIDE, store);
    created |= ensureBuffer(wfPathHitBuf, n * WF_PATHHIT_STRIDE, store);
    created |= ensureBuffer(wfExtendABuf, n * sizeof(uint32_t), store);
    created |= ensureBuffer(wfExtendBBuf, n * sizeof(uint32_t), store);
    created |= ensureBuffer(wfShadeBuf, n * sizeof(uint32_t), store);
    created |= ensureBuffer(wfShadowBuf, n * WF_SHADOW_STRIDE, store);
    created |= ensureBuffer(wfCounterBuf, WF_COUNTER_SIZE, store | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
    wfDescStale |= created;
}

void writeWavefrontDescriptors() {
    // optional buffers fall back to the material buffer, which the shaders then leave alone
    auto orMaterials = [&](const GpuBuffer& b) { return b ? b.buffer : materialBuffer.buffer; };
    writeSet(wfLayout, frameSet(wfLayout), {
        {0, ptCameraBuffer, sizeof(GPUCameraData)}, {1, fastPointBuffer}, {2, materialBuffer}, {3, skyboxBuffer}, {4, lightBuffer},
        {5, &brickTlas}, {6, outBuffer}, {7, adaptiveBuffer},
        {8, wfPathBuf}, {9, wfExtendABuf}, {10, wfExtendBBuf}, {11, wfShadeBuf}, {12, wfShadowBuf},
        {13, wfCounterBuf}, {14, wfPathHitBuf},
        {15, orMaterials(sellmeierBuffer)}, {16, orMaterials(fogBuffer)}, {17, orMaterials(worldCacheBuffer)},
        {18, orMaterials(ddgiIrradianceBuffer)}, {19, orMaterials(ddgiDepthBuffer)},
        {20, orMaterials(reservoirBuffer)}, {21, orMaterials(gbufferBuffer)},
        {22, brickHeaders}, {23, brickMats}, {24, brickOccs}, {25, brickPalette}, {26, brickParamBuffer}});
    wfDescStale = false;
}

void wfBufBarrier(VkCommandBuffer cmd,
                  const VkBuffer* buffers, uint32_t count,
                  VkAccessFlags src, VkAccessFlags dst,
                  VkPipelineStageFlags dstStage) {
    VkBufferMemoryBarrier bmb[12];
    uint32_t n = 0;
    for (uint32_t i = 0; i < count && n < 12; ++i) {
        if (buffers[i] == VK_NULL_HANDLE) continue;
        bmb[n] = VkBufferMemoryBarrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
        bmb[n].srcAccessMask = src;
        bmb[n].dstAccessMask = dst;
        bmb[n].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bmb[n].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bmb[n].buffer = buffers[i];
        bmb[n].offset = 0;
        bmb[n].size = VK_WHOLE_SIZE;
        ++n;
    }
    if (n == 0) return;
    vkCmdPipelineBarrier(cmd,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, dstStage,
        0, 0, nullptr, n, bmb, 0, nullptr);
}

void wfBarrierArgs(VkCommandBuffer cmd) {
    VkBufferMemoryBarrier bmb{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    bmb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    bmb.dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT |
                        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    bmb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bmb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bmb.buffer = wfCounterBuf;
    bmb.offset = 0;
    bmb.size = VK_WHOLE_SIZE;
    if (wfCounterBuf == VK_NULL_HANDLE) return;
    vkCmdPipelineBarrier(cmd,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 0, nullptr, 1, &bmb, 0, nullptr);
}

void wfBarrierData(VkCommandBuffer cmd) {
    const VkBuffer bufs[9] = {
        wfPathBuf,  wfPathHitBuf,  wfExtendABuf, wfExtendBBuf,
        wfShadeBuf, wfShadowBuf,   gbufferBuffer,
        outBuffer,  adaptiveBuffer
    };
    wfBufBarrier(cmd, bufs, 9,
        VK_ACCESS_SHADER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    const VkBuffer ctr[1] = { wfCounterBuf };
    wfBufBarrier(cmd, ctr, 1,
        VK_ACCESS_SHADER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
}

void wfBarrier(VkCommandBuffer cmd) {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT |
                       VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
    vkCmdPipelineBarrier(cmd,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
        0, 1, &mb, 0, nullptr, 0, nullptr);
}

void wfBind(VkCommandBuffer cmd, VkPipeline pipe) {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
}
void wfPush(VkCommandBuffer cmd, int parity, int stage, int sampleIndex) {
    WFPushConstants pc{parity, stage, sampleIndex, 0};
    vkCmdPushConstants(cmd, wfLayout.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
}

///@brief Path traces one tile, submitting every samplesPerSubmit samples
///@param tileW Tile width in pixels
///@param tileH Tile height in pixels
///@param maxBounces Maximum bounces per path
///@param samplesPerPixel Samples to trace
///@param sampleStart First sample index
///@param cameraIndex Path tracing camera record this tile reads (see setPathTraceCamera)
///@param wait True to wait for the GPU before returning
void dispatchWavefront(int tileW, int tileH, int maxBounces, int samplesPerPixel, int sampleStart = 0,
                       uint32_t cameraIndex = 0, bool wait = true) {
    // TIME_FUNCTION;
    uint32_t maxPaths = uint32_t(tileW) * uint32_t(tileH);
    if (maxPaths == 0 || samplesPerPixel <= 0) return;
    ensureWavefrontBuffers(maxPaths);
    ensureWorldCache(WC_CAPACITY);
    ensureReservoirs(WC_CAPACITY);
    ensureDDGIBuffers(uint32_t(DDGI_PROBES_X * DDGI_PROBES_Y * DDGI_PROBES_Z));
    ensurePathTraceCameras(cameraIndex + 1);
    // a set may not change under a command buffer that has recorded with it: send those first
    if (wfDescStale) {
        finish();
        writeWavefrontDescriptors();
    }
    const uint32_t cameraOffset = uint32_t(VkDeviceSize(cameraIndex) * ptCameraStride);

    const uint32_t WG = 64;
    uint32_t pathGroups = uint32_t((maxPaths + WG - 1) / WG);
    // rounds for the bounces, plus room for refractions and reflections inside transparent
    // objects; a round with no live paths dispatches nothing
    const int maxIters = maxBounces + 2 + WF_TRANSPARENT_ROUNDS;

    const int samplesPerSubmit = 2;

    int sampleEnd = sampleStart + samplesPerPixel;
    int ptTimer = -1;   // begins in the first submission, ends in the last
    for (int s0 = sampleStart; s0 < sampleEnd; s0 += samplesPerSubmit) {
        int s1 = std::min(s0 + samplesPerSubmit, sampleEnd);
        VkCommandBuffer cmd = rec();
        if (s0 == sampleStart) ptTimer = gpuTimerBegin(cmd);
        passBarrier(cmd);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                wfLayout.layout, 0, 1, &frameSet(wfLayout), 1, &cameraOffset);

        for (int s = s0; s < s1; ++s) {
            wfBind(cmd, wfArgsPipe);
            wfPush(cmd, 0, 4, s);
            vkCmdDispatch(cmd, 1, 1, 1);
            wfBarrierData(cmd);
            wfBind(cmd, wfInitPipe);
            wfPush(cmd, 0, 0, s);
            vkCmdDispatch(cmd, pathGroups, 1, 1);
            wfBarrierData(cmd);
            wfBind(cmd, wfArgsPipe);
            wfPush(cmd, 0, 0, s);
            vkCmdDispatch(cmd, 1, 1, 1);
            wfBarrierArgs(cmd);

            int parity = 0;
            for (int it = 0; it < maxIters; ++it) {
                wfBind(cmd, wfExtendPipe);
                wfPush(cmd, parity, 0, s);
                vkCmdDispatchIndirect(cmd, wfCounterBuf, WF_OFF_EXTEND_ARGS);
                wfBarrierData(cmd);
                wfBind(cmd, wfArgsPipe);
                wfPush(cmd, parity, 1, s);
                vkCmdDispatch(cmd, 1, 1, 1);
                wfBarrierArgs(cmd);
                wfBind(cmd, wfShadePipe);
                wfPush(cmd, parity, 0, s);
                vkCmdDispatchIndirect(cmd, wfCounterBuf, WF_OFF_SHADE_ARGS);
                wfBarrierData(cmd);
                wfBind(cmd, wfArgsPipe);
                wfPush(cmd, parity, 5, s);
                vkCmdDispatch(cmd, 1, 1, 1);
                wfBarrierArgs(cmd);
                wfBind(cmd, wfShadowPipe);
                wfPush(cmd, parity, 0, s);
                vkCmdDispatchIndirect(cmd, wfCounterBuf, WF_OFF_SHADOW_ARGS);
                wfBarrierData(cmd);
                parity ^= 1;
            }

            wfBind(cmd, wfFinalizePipe);
            wfPush(cmd, parity, 0, s);
            vkCmdDispatch(cmd, pathGroups, 1, 1);
            wfBarrierData(cmd);
        }

        if (s1 >= sampleEnd) gpuTimerEnd(cmd, ptTimer, "path trace");
        submit();
    }
    if (wait) finish();

}

TileProfile tileProfile;

double probeTileEdge(int edge, const GPUCameraData& cam) {
    GPUCameraData cd = cam;
    cd.tileOffsetX = 0;
    cd.tileOffsetY = 0;
    cd.tileW = edge;
    cd.tileH = edge;
    cd.currentSampleOffset = 0;
    cd.dispatchSamples = 1;
    setPathTraceCamera(1, cd);

    for (int i = 0; i < PROBE_WARMUP; ++i) {
        dispatchWavefront(edge, edge, PROBE_BOUNCES, 1, 0, 1);
    }

    const double mpix = static_cast<double>(edge) * static_cast<double>(edge) / 1.0e6;
    double best = 0.0;
    for (int i = 0; i < PROBE_REPEATS; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        dispatchWavefront(edge, edge, PROBE_BOUNCES, 1, 0, 1);
        const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
        best = std::max(best, mpix / std::max(ms, 1.0e-3));
    }
    return best;
}

void probeTileTarget(const GPUCameraData& cam) {
    if (tileProfile.probed) return;

    const uint64_t key = deviceKeyOf(primaryDevice);
    tileProfileStore.load();
    TileProfile cached;
    if (tileProfileStore.find(key, cached)) {
        tileProfile = cached;
        return;
    }

    const int seed = seedTileTarget(primaryDevice);
    const int ceiling = memoryCeilingTileEdge(primaryDevice);
    const int hiEdge = quantizeTileEdge(std::min(seed * 2, ceiling));

    int lo = TILE_MIN / TILE_QUANTUM;
    int hi = std::max(hiEdge / TILE_QUANTUM, lo + 1);
    int bestQ = lo;
    double bestT = 0.0;

    while (hi - lo > PROBE_BRACKET) {
        const int a = lo + static_cast<int>((hi - lo) * PROBE_LO_SPLIT);
        const int b = lo + static_cast<int>((hi - lo) * PROBE_HI_SPLIT);
        if (a == b) break;
        const double ta = probeTileEdge(a * TILE_QUANTUM, cam);
        const double tb = probeTileEdge(b * TILE_QUANTUM, cam);
        if (ta > bestT) {
            bestT = ta;
            bestQ = a;
        }
        if (tb > bestT) {
            bestT = tb;
            bestQ = b;
        }
        if (ta < tb) lo = a;
        else hi = b;
    }
    for (int q = lo; q <= hi; ++q) {
        const double t = probeTileEdge(q * TILE_QUANTUM, cam);
        if (t > bestT) {
            bestT = t;
            bestQ = q;
        }
    }

    tileProfile.deviceKey = key;
    tileProfile.tileTarget = quantizeTileEdge(bestQ * TILE_QUANTUM);
    tileProfile.mpixPerMs = bestT;
    tileProfile.probed = true;
    tileProfileStore.put(tileProfile);
    tileProfileStore.save();
}

int tileTarget() const {
    if (tileProfile.probed) return tileProfile.tileTarget;
    return seedTileTarget(primaryDevice);
}

#include "vct_host.inl"
#include "brick_gpu.inl"
#include "gpu_timers.inl"

};

inline GpuContext vkCtx;

}