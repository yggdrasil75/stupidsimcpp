struct alignas(16) GPUBrickParams {
    float voxelSize;
    uint32_t brickCount;
    float lodPixelAngle = 0.0f;
    uint32_t lodMaxLevel = 0;
};

static constexpr uint32_t BRICK_MAT_CHUNK = 1u << 20;
static constexpr VkDeviceSize BRICK_AS_ALIGN = 256;
static constexpr VkDeviceSize BRICK_LOAD_BATCH = 64ull << 20;
static constexpr uint64_t BRICK_NO_SPACE = UINT64_MAX;

///@brief Hands out ranges of GPU memory. One bank that grows as far as a buffer may, then more banks
struct BrickPool {
    struct Bank {
        GpuBuffer buffers[3];
        uint64_t base = 0;
        uint64_t size = 0;
    };
    uint64_t bankUnits = 0;
    VkDeviceSize unitBytes[3] = {};
    VkBufferUsageFlags usage = 0;
    size_t maxBanks = 0;
    bool grows = true;
    std::vector<Bank> banks;
    std::map<uint64_t, uint64_t> freeRanges;

    const Bank& bankOf(uint64_t at) const {
        size_t b = banks.size() - 1;
        while (banks[b].base > at) --b;
        return banks[b];
    }

    uint64_t take(uint64_t units) {
        for (std::map<uint64_t, uint64_t>::iterator it = freeRanges.begin(); it != freeRanges.end(); ++it) {
            if (it->second < units) continue;
            const uint64_t at = it->first, left = it->second - units;
            freeRanges.erase(it);
            if (left > 0) freeRanges.emplace(at + units, left);
            return at;
        }
        return BRICK_NO_SPACE;
    }

    void give(uint64_t at, uint64_t units) {
        const Bank& bank = bankOf(at);
        std::map<uint64_t, uint64_t>::iterator next = freeRanges.lower_bound(at);
        if (next != freeRanges.end() && next->first == at + units && next->first < bank.base + bank.size) {
            units += next->second;
            next = freeRanges.erase(next);
        }
        if (next != freeRanges.begin()) {
            std::map<uint64_t, uint64_t>::iterator before = std::prev(next);
            if (before->first >= bank.base && before->first + before->second == at) {
                before->second += units;
                return;
            }
        }
        freeRanges.emplace(at, units);
    }

    uint64_t capacity() const {
        uint64_t sum = 0;
        for (const Bank& b : banks) sum += b.size;
        return sum;
    }
};

struct BrickRange {
    uint64_t at = 0;
    uint64_t units = 0;
};

///@brief What one level of one region holds on the GPU
struct BrickSlot {
    bool loaded = false;
    BrickRange bricks;
    std::vector<BrickRange> mats;
    BrickRange as;
    VkAccelerationStructureKHR blas = VK_NULL_HANDLE;
    VkDeviceAddress address = 0;
    uint64_t bytes = 0;
};

struct BrickRetired {
    uint64_t ticket;
    BrickSlot slot;
};

///@brief One region copy into a device buffer through a temporary staging buffer
struct BrickCopy {
    VkBuffer dst;
    VkDeviceSize dstOffset;
    const void* src;
    VkDeviceSize size;
};

///@brief A region on its way to the GPU in full. The loader builds it and copies it, the renderer finds it room and shows it
struct BrickLoad {
    enum class Step { BUILD, BUILT, COPY, COPIED };
    std::atomic<Step> step{Step::BUILD};
    uint32_t region = 0;
    uint64_t version = 0;
    uint64_t bytes = 0;
    BrickWorld world;
    BrickGPUData part;
    std::array<BrickLevel, BRICK_LEVELS> levels;
    BrickSlot slot;
    std::vector<BrickCopy> copies;
    GpuBuffer staging;
    GpuBuffer boxes;
    ///@property When the copy, and then the structure's build, is done
    uint64_t ticket = 0;
};
///@property Regions on their way at once, and how many of them set out per frame
static constexpr size_t BRICK_LOADS = 4, BRICK_LOAD_STARTS = 2;
std::vector<std::unique_ptr<BrickLoad>> brickLoads;
std::vector<std::pair<uint64_t, GpuBuffer>> brickUsedBuffers;
VkSemaphore brickCopyTimeline = VK_NULL_HANDLE;
VkCommandPool brickCopyPool = VK_NULL_HANDLE;
///@property The copy that the next submit has to wait for
uint64_t brickCopyWait = 0;

///@brief The thread that builds and copies regions
struct BrickLoader {
    std::mutex mutex;
    std::condition_variable wake;
    std::condition_variable moved;
    std::deque<BrickLoad*> queue;
    uint64_t copies = 0;
    bool stop = false;
    std::thread thread;

    ~BrickLoader() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        wake.notify_all();
        if (thread.joinable()) thread.join();
    }
};

BrickPool brickPool, brickMatPool, brickAsPool;
uint32_t brickBanksAllowed = 1;
uint32_t brickBanksUsed = 1;
uint32_t brickBankBits = 25;
uint32_t brickMatBankBits = 29;
GpuBuffer brickPalette;
GpuBuffer brickAabbs;
GpuBuffer brickParamBuffer;
GpuBuffer brickFrameBuffer;

std::vector<BrickSlot> brickSlots;
std::vector<BrickRetired> brickRetired;
std::vector<uint8_t> brickRegionLevel;
uint64_t brickLoadedBytes = 0;
uint64_t brickAsBytes = 0;
uint64_t brickAsBoxes = 0;
uint32_t brickRegionsWaiting = 0;
float brickFullDetailDistance = 0.0f;
bool brickTlasDirty = true;
VkAccelerationStructureKHR brickTlas = VK_NULL_HANDLE;
GpuBuffer brickTlasStorage;
GpuBuffer brickScratch;
GpuBuffer brickTlasScratch;
GpuBuffer brickInstanceBuffer;

bool brickInitialized = false;
BrickLoader brickLoader;

///@brief Ensures b holds at least bytes, with room to grow
void ensureBrickBuffer(GpuBuffer& b, VkDeviceSize bytes, VkBufferUsageFlags usage, bool withAddress) {
    usage |= VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (withAddress) usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    bytes = std::max<VkDeviceSize>(bytes, 256);
    if (b.buffer && bytes <= b.capacity) return;
    if (ensureBuffer(b, bytes + bytes / 2, usage)) wfDescStale = true;
}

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
    const VkBufferUsageFlags data = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    brickPool.bankUnits = 1ull << brickBankBits;
    brickPool.unitBytes[0] = sizeof(GPUBrick);
    brickPool.unitBytes[1] = BRICK_OCC_FINE_WORDS * sizeof(uint32_t);
    brickPool.unitBytes[2] = sizeof(GPUBrickInfo);
    brickPool.usage = data;
    brickPool.maxBanks = brickBanksAllowed;
    brickMatPool.bankUnits = 1ull << brickMatBankBits;
    brickMatPool.unitBytes[0] = sizeof(uint32_t);
    brickMatPool.usage = data;
    brickMatPool.maxBanks = std::min<uint64_t>(brickBanksAllowed, (1ull << 32) >> brickMatBankBits);
    brickAsPool.bankUnits = (64ull << 20) / BRICK_AS_ALIGN;
    brickAsPool.unitBytes[0] = BRICK_AS_ALIGN;
    brickAsPool.usage = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    brickAsPool.maxBanks = SIZE_MAX;
    brickAsPool.grows = false;
    writeBrickParams();
    brickInitialized = true;
}

///@brief Buffer behind one of the shaders' brick arrays: 0 bricks, 1 palette data, 2 occupancy, 3 infos
VkBuffer brickBankBuffer(uint32_t kind, uint32_t bank) const {
    const BrickPool& pool = kind == 1 ? brickMatPool : brickPool;
    return bank < pool.banks.size() ? pool.banks[bank].buffers[kind > 1 ? kind - 1 : 0].buffer : VK_NULL_HANDLE;
}

bool makeBrickBank(const BrickPool& pool, uint64_t units, BrickPool::Bank& bank) {
    bank.size = units;
    for (int k = 0; k < 3; ++k) {
        if (pool.unitBytes[k] == 0 || ensureBuffer(bank.buffers[k], units * pool.unitBytes[k], pool.usage, GpuMemory::Device, true)) continue;
        for (GpuBuffer& b : bank.buffers) destroyBuffer(b);
        return false;
    }
    return true;
}

///@brief Makes a pool's last bank larger, keeping its contents
bool growBrickBank(BrickPool& pool, uint64_t units) {
    settleBrickCopies();
    BrickPool::Bank& old = pool.banks.back();
    BrickPool::Bank bank;
    bank.base = old.base;
    if (!makeBrickBank(pool, units, bank)) return false;
    VkCommandBuffer cmd = rec();
    passBarrier(cmd);
    for (int k = 0; k < 3; ++k) {
        if (pool.unitBytes[k] == 0) continue;
        const VkBufferCopy all{0, 0, old.size * pool.unitBytes[k]};
        vkCmdCopyBuffer(cmd, old.buffers[k].buffer, bank.buffers[k].buffer, 1, &all);
    }
    finish();
    for (GpuBuffer& b : old.buffers) destroyBuffer(b);
    const uint64_t end = old.base + old.size, added = units - old.size;
    old = bank;
    pool.give(end, added);
    wfDescStale = true;
    return true;
}

bool addBrickBank(BrickPool& pool, uint64_t units) {
    if (pool.banks.size() >= pool.maxBanks) return false;
    BrickPool::Bank bank;
    if (!makeBrickBank(pool, units, bank)) return false;
    if (!pool.banks.empty()) bank.base = pool.banks.back().base + std::max(pool.banks.back().size, pool.bankUnits);
    pool.banks.push_back(bank);
    pool.freeRanges.emplace(bank.base, bank.size);
    if (!pool.grows) return true;
    wfDescStale = true;
    if (pool.banks.size() > 1 && brickBanksUsed == 1) {
        finish();
        brickBanksUsed = BRICK_MAX_BANKS;
        makeBrickPipelines();
    }
    return true;
}

///@brief Takes a range from a pool, making the pool larger when nothing has room
uint64_t takeBrickRange(BrickPool& pool, uint64_t units) {
    const uint64_t at = pool.take(units);
    if (at != BRICK_NO_SPACE) return at;
    if (pool.grows && units > pool.bankUnits) return BRICK_NO_SPACE;
    if (pool.grows && !pool.banks.empty()) {
        const uint64_t size = pool.banks.back().size, wanted = size + std::max(units, size / 2);
        if (size + units <= pool.bankUnits && growBrickBank(pool, std::min(wanted, pool.bankUnits))) return pool.take(units);
    }
    if (!addBrickBank(pool, pool.grows ? units : std::max(units, pool.bankUnits))) return BRICK_NO_SPACE;
    return pool.take(units);
}

///@brief Gives an unused pool room for `units` up front, in as few buffers as possible
void sizeBrickPool(BrickPool& pool, uint64_t units) {
    if (pool.capacity() >= units) return;
    for (BrickPool::Bank& bank : pool.banks)
        for (GpuBuffer& b : bank.buffers) destroyBuffer(b);
    pool.banks.clear();
    pool.freeRanges.clear();
    while (units > 0) {
        const uint64_t part = std::min(units, pool.bankUnits);
        if (!addBrickBank(pool, part)) return;
        units -= part;
    }
}

void freeBrickSlot(BrickSlot& slot) {
    if (slot.blas) pfn_vkDestroyAccelerationStructureKHR(device, slot.blas, nullptr);
    if (slot.bricks.units) brickPool.give(slot.bricks.at, slot.bricks.units);
    for (const BrickRange& m : slot.mats) brickMatPool.give(m.at, m.units);
    if (slot.as.units) brickAsPool.give(slot.as.at, slot.as.units);
    slot = BrickSlot{};
}

///@brief Unloads a slot. Its memory comes back once the frames using it are done
void dropBrickSlot(size_t index) {
    BrickSlot& slot = brickSlots[index];
    if (!slot.loaded) return;
    brickLoadedBytes -= slot.bytes;
    brickRetired.push_back(BrickRetired{pendingTicket(), std::move(slot)});
    slot = BrickSlot{};
    brickTlasDirty = true;
}

void freeRetiredBricks() {
    const uint64_t done = completedTicket();
    size_t kept = 0;
    for (size_t i = 0; i < brickRetired.size(); ++i) {
        if (brickRetired[i].ticket <= done) freeBrickSlot(brickRetired[i].slot);
        else if (kept++ != i) brickRetired[kept - 1] = std::move(brickRetired[i]);
    }
    brickRetired.resize(kept);
    kept = 0;
    for (std::pair<uint64_t, GpuBuffer>& used : brickUsedBuffers) {
        if (used.first <= done) destroyBuffer(used.second);
        else brickUsedBuffers[kept++] = used;
    }
    brickUsedBuffers.resize(kept);
}

///@brief Follows the list of regions as it grows
void trackBrickRegions(size_t regions) {
    if (brickRegionLevel.size() == regions) return;
    brickRegionLevel.resize(regions, 0u);
    brickSlots.resize(regions * BRICK_LEVELS);
    brickTlasDirty = true;
}

void ensureBrickBoxes(uint32_t boxes) {
    ensureBrickBuffer(brickAabbs, boxes * sizeof(GPUAabb),
                      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
}

///@brief Finds room for a level's bricks and palette data, and points its bricks at the data
bool reserveBrickSlot(BrickLevel& data, BrickSlot& slot) {
    const uint32_t count = uint32_t(data.bricks.size());
    slot = BrickSlot{};
    slot.bricks = BrickRange{takeBrickRange(brickPool, count), count};
    if (slot.bricks.at == BRICK_NO_SPACE) return false;
    const uint64_t chunk = std::min<uint64_t>(BRICK_MAT_CHUNK, brickMatPool.bankUnits);
    for (uint32_t from = 0; from < count;) {
        uint32_t to = from + 1;
        while (to < count && data.matAt[to + 1] - data.matAt[from] <= chunk) ++to;
        const uint32_t words = data.matAt[to] - data.matAt[from];
        const uint64_t at = words > 0 ? takeBrickRange(brickMatPool, words) : 0;
        if (at == BRICK_NO_SPACE) {
            freeBrickSlot(slot);
            return false;
        }
        if (words > 0) slot.mats.push_back(BrickRange{at, words});
        for (uint32_t k = from; k < to; ++k) {
            const uint32_t mine = uint32_t(at) + data.matAt[k] - data.matAt[from];
            if ((data.bricks[k].coarse[2] >> BRICK_PAL_SHIFT & 7u) != 0u) data.infos[k].matWordOffset = mine;
            if (data.infos[k].detailOffset != BRICK_NO_DETAIL) data.infos[k].detailOffset += mine;
        }
        from = to;
    }
    slot.bytes = data.bytes();
    return true;
}

///@brief Lists what to copy where for a level that has its room
void addBrickCopies(const BrickSlot& slot, const BrickLevel& d, std::vector<BrickCopy>& copies) const {
    const size_t count = d.bricks.size();
    const BrickPool::Bank& bank = brickPool.bankOf(slot.bricks.at);
    const VkDeviceSize to = slot.bricks.at - bank.base, occBytes = BRICK_OCC_FINE_WORDS * sizeof(uint32_t);
    copies.push_back({bank.buffers[0].buffer, to * sizeof(GPUBrick), d.bricks.data(), count * sizeof(GPUBrick)});
    copies.push_back({bank.buffers[1].buffer, to * occBytes, d.occWords.data(), count * occBytes});
    copies.push_back({bank.buffers[2].buffer, to * sizeof(GPUBrickInfo), d.infos.data(), count * sizeof(GPUBrickInfo)});
    size_t from = 0;
    for (const BrickRange& m : slot.mats) {
        const BrickPool::Bank& mats = brickMatPool.bankOf(m.at);
        copies.push_back({mats.buffers[0].buffer, (m.at - mats.base) * sizeof(uint32_t), &d.matWords[from], m.units * sizeof(uint32_t)});
        from += m.units;
    }
}

///@brief Counts a slot whose structure is being built as loaded
void showBrickSlot(BrickSlot& slot) {
    slot.loaded = true;
    slot.bytes += slot.as.units * BRICK_AS_ALIGN;
    brickLoadedBytes += slot.bytes;
    brickTlasDirty = true;
}

///@brief Makes and loads levels of regions: their bricks, palette data and acceleration structures. Takes the place of what they had
///@param indices Slots, those of a region one after another
///@return How many of them fit, from the front of the list
size_t loadBrickSlots(const BrickWorld& world, BrickGPUData& g, const std::vector<size_t>& indices) {
    struct Making {
        uint32_t region;
        uint32_t wanted = 0u;
        std::array<BrickLevel, BRICK_LEVELS> levels;
    };
    size_t done = 0;
    while (done < indices.size()) {
        std::vector<Making> making;
        uint64_t guess = 0;
        size_t end = done;
        for (; end < indices.size(); ++end) {
            const uint32_t r = uint32_t(indices[end] / BRICK_LEVELS);
            if (making.empty() || making.back().region != r) {
                if (guess >= BRICK_LOAD_BATCH) break;
                making.push_back(Making{r});
                guess += g.regions[r].fullBytes;
            }
            making.back().wanted |= 1u << (indices[end] % BRICK_LEVELS);
        }
        #pragma omp parallel for schedule(dynamic, 1) if (making.size() >= size_t(omp_get_max_threads()))
        for (size_t m = 0; m < making.size(); ++m) brickBuildRegion(world, g, making[m].region, making[m].wanted, making[m].levels);

        std::vector<size_t> batch;
        std::vector<const BrickLevel*> data;
        uint32_t boxes = 0;
        bool full = false;
        size_t at = 0;
        for (size_t i = done; i < end && !full; ++i) {
            const size_t index = indices[i];
            while (making[at].region != index / BRICK_LEVELS) ++at;
            BrickLevel& level = making[at].levels[index % BRICK_LEVELS];
            BrickRegion& reg = g.regions[index / BRICK_LEVELS];
            if (index % BRICK_LEVELS == 1) reg.hasFar = !level.bricks.empty();
            if (index % BRICK_LEVELS == 0) reg.fullBytes = level.bytes();
            dropBrickSlot(index);
            if (level.bricks.empty()) {
                ++done;
                continue;
            }
            full = !reserveBrickSlot(level, brickSlots[index]);
            if (full) break;
            batch.push_back(index);
            data.push_back(&level);
            boxes += uint32_t(level.bricks.size());
        }
        if (batch.empty()) {
            if (full) return done;
            continue;
        }
        ensureBrickBoxes(boxes);
        std::vector<BrickCopy> copies;
        size_t brickAt = 0;
        for (size_t b = 0; b < batch.size(); ++b) {
            const BrickSlot& slot = brickSlots[batch[b]];
            const BrickLevel& d = *data[b];
            addBrickCopies(slot, d, copies);
            copies.push_back({brickAabbs, brickAt * sizeof(GPUAabb), d.aabbs.data(), d.aabbs.size() * sizeof(GPUAabb)});
            brickAt += d.aabbs.size();
        }
        uploadBrickRegions(copies);
        std::vector<BrickSlot*> slots;
        for (size_t index : batch) slots.push_back(&brickSlots[index]);
        const size_t built = buildBrickBlases(slots, getBufferDeviceAddress(brickAabbs));
        for (size_t b = built; b < batch.size(); ++b) freeBrickSlot(brickSlots[batch[b]]);
        for (size_t b = 0; b < built; ++b) showBrickSlot(*slots[b]);
        done += built;
        brickTlasDirty = true;
        if (full || built < batch.size()) return done;
        if (done < indices.size()) finish();
    }
    return done;
}

///@brief Builds and copies regions, on a thread of its own
void runBrickLoader() {
    omp_set_num_threads(std::max(1, omp_get_num_procs() / 2));
    std::deque<std::pair<uint64_t, VkCommandBuffer>> running;
    while (true) {
        BrickLoad* load = nullptr;
        {
            std::unique_lock<std::mutex> lock(brickLoader.mutex);
            while (!brickLoader.stop && brickLoader.queue.empty()) brickLoader.wake.wait(lock);
            if (brickLoader.stop) return;
            load = brickLoader.queue.front();
            brickLoader.queue.pop_front();
        }
        const bool building = load->step.load() == BrickLoad::Step::BUILD;
        if (building) {
            brickBuildRegion(load->world, load->part, 0, 1u, load->levels);
            load->world = BrickWorld();
            load->part = BrickGPUData();
        } else {
            copyBrickLoad(*load, running);
        }
        {
            std::lock_guard<std::mutex> lock(brickLoader.mutex);
            load->step.store(building ? BrickLoad::Step::BUILT : BrickLoad::Step::COPIED);
        }
        brickLoader.moved.notify_all();
    }
}

///@brief Sends a built region to its room through the copy queue
///@param running Command buffers of earlier copies, to use again
void copyBrickLoad(BrickLoad& load, std::deque<std::pair<uint64_t, VkCommandBuffer>>& running) {
    uint64_t done = 0;
    vkGetSemaphoreCounterValue(device, brickCopyTimeline, &done);
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (!running.empty() && running.front().first <= done) {
        cmd = running.front().second;
        running.pop_front();
    } else {
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = brickCopyPool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        vkAllocateCommandBuffers(device, &ai, &cmd);
    }
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &bi);
    VkDeviceSize at = 0;
    for (const BrickCopy& c : load.copies) {
        if (c.size == 0) continue;
        std::memcpy(static_cast<uint8_t*>(load.staging.mapped) + at, c.src, c.size);
        const VkBufferCopy region{at, c.dstOffset, c.size};
        vkCmdCopyBuffer(cmd, load.staging, c.dst, 1, &region);
        at += c.size;
    }
    vkEndCommandBuffer(cmd);
    load.ticket = ++brickLoader.copies;
    VkTimelineSemaphoreSubmitInfo ts{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
    ts.signalSemaphoreValueCount = 1;
    ts.pSignalSemaphoreValues = &load.ticket;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, &ts};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &brickCopyTimeline;
    {
        std::lock_guard<std::mutex> lock(copyQueueMutex);
        vkQueueSubmit(copyQueue, 1, &si, VK_NULL_HANDLE);
    }
    running.push_back({load.ticket, cmd});
}

void queueBrickLoad(BrickLoad& load) {
    {
        std::lock_guard<std::mutex> lock(brickLoader.mutex);
        brickLoader.queue.push_back(&load);
    }
    if (!brickLoader.thread.joinable()) brickLoader.thread = std::thread(&GpuContext::runBrickLoader, this);
    brickLoader.wake.notify_one();
}

void startBrickLoad(const BrickWorld& world, const BrickGPUData& g, uint32_t r) {
    std::unique_ptr<BrickLoad>& load = brickLoads.emplace_back(std::make_unique<BrickLoad>());
    load->region = r;
    load->version = g.regions[r].version;
    load->bytes = g.regions[r].fullBytes;
    brickCopyRegion(world, g, g.regions[r], load->world, load->part);
    queueBrickLoad(*load);
}

bool isBrickLoading(uint32_t r) const {
    for (const std::unique_ptr<BrickLoad>& load : brickLoads)
        if (load->region == r) return true;
    return false;
}

///@brief Waits while the loader works on a load
void waitForBrickLoad(BrickLoad& load) {
    std::unique_lock<std::mutex> lock(brickLoader.mutex);
    while (load.step.load() == BrickLoad::Step::BUILD || load.step.load() == BrickLoad::Step::COPY) brickLoader.moved.wait(lock);
}

void waitForBrickCopy(uint64_t ticket) {
    VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    wi.semaphoreCount = 1;
    wi.pSemaphores = &brickCopyTimeline;
    wi.pValues = &ticket;
    vkWaitSemaphores(device, &wi, UINT64_MAX);
}

///@brief Waits for the copies on their way, before the buffers they go to are replaced
void settleBrickCopies() {
    for (std::unique_ptr<BrickLoad>& load : brickLoads) {
        if (load->step.load() == BrickLoad::Step::COPY) waitForBrickLoad(*load);
        if (load->step.load() == BrickLoad::Step::COPIED) waitForBrickCopy(load->ticket);
    }
}

void freeBrickLoad(BrickLoad& load) {
    freeBrickSlot(load.slot);
    brickUsedBuffers.push_back({pendingTicket(), load.staging});
    brickUsedBuffers.push_back({pendingTicket(), load.boxes});
}

void dropBrickLoads() {
    for (std::unique_ptr<BrickLoad>& load : brickLoads) {
        waitForBrickLoad(*load);
        if (load->step.load() == BrickLoad::Step::COPIED) waitForBrickCopy(load->ticket);
        freeBrickLoad(*load);
    }
    brickLoads.clear();
}

///@brief Moves loads on that the loader is done with, and shows the ones that are there
///@return Regions that changed on the way
std::vector<uint32_t> advanceBrickLoads(BrickGPUData& g) {
    std::vector<uint32_t> outdated;
    uint64_t copied = 0;
    if (brickCopyTimeline) vkGetSemaphoreCounterValue(device, brickCopyTimeline, &copied);
    for (size_t i = 0; i < brickLoads.size();) {
        BrickLoad& load = *brickLoads[i];
        const BrickLoad::Step step = load.step.load();
        if (step == BrickLoad::Step::BUILD || step == BrickLoad::Step::COPY || (step == BrickLoad::Step::COPIED && load.ticket > copied)) {
            ++i;
            continue;
        }
        BrickRegion& reg = g.regions[load.region];
        BrickLevel& level = load.levels[0];
        const bool current = reg.version == load.version;
        if (!current) outdated.push_back(load.region);
        if (current && step == BrickLoad::Step::BUILT && !level.bricks.empty() && reserveBrickSlot(level, load.slot)) {
            reg.fullBytes = level.bytes();
            const VkDeviceSize boxBytes = level.aabbs.size() * sizeof(GPUAabb);
            const VkBufferUsageFlags use = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            ensureBuffer(load.boxes, boxBytes, use, GpuMemory::Device, true);
            addBrickCopies(load.slot, level, load.copies);
            load.copies.push_back({load.boxes, 0, level.aabbs.data(), boxBytes});
            if (copyQueue) {
                ensureBuffer(load.staging, level.bytes() + boxBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, GpuMemory::Host, true);
                load.step.store(BrickLoad::Step::COPY);
                queueBrickLoad(load);
                ++i;
                continue;
            }
            uploadBrickRegions(load.copies);
        }
        if (current && load.slot.bricks.units > 0) {
            brickCopyWait = std::max(brickCopyWait, load.ticket);
            if (buildBrickBlases({&load.slot}, getBufferDeviceAddress(load.boxes)) == 1) {
                const size_t index = size_t(load.region) * BRICK_LEVELS;
                dropBrickSlot(index);
                brickSlots[index] = std::exchange(load.slot, BrickSlot{});
                showBrickSlot(brickSlots[index]);
            }
        }
        freeBrickLoad(load);
        brickLoads.erase(brickLoads.begin() + i);
    }
    return outdated;
}

///@brief The levels that are always loaded: far bricks, and full ones of regions without
void loadLastingLevels(const BrickWorld& world, BrickGPUData& g, const std::vector<uint32_t>& regions) {
    std::vector<size_t> lasting;
    for (uint32_t r : regions)
        for (uint32_t level = 1; level < BRICK_LEVELS; ++level) lasting.push_back(size_t(r) * BRICK_LEVELS + level);
    size_t loaded = loadBrickSlots(world, g, lasting);
    std::vector<size_t> whole;
    for (uint32_t r : regions)
        if (!g.regions[r].streams()) whole.push_back(size_t(r) * BRICK_LEVELS);
    loaded += loadBrickSlots(world, g, whole);
    if (loaded < lasting.size() + whole.size())
        std::cerr << "GPU memory full: " << lasting.size() + whole.size() - loaded << " brick regions are missing" << std::endl;
}

///@brief Replaces the brick world on the GPU: far bricks and moving objects load at once, the
///       rest as selectBrickRegions asks for it
///@param budgetBytes Memory for bricks, 0 for automatic
void uploadBricksFull(const BrickWorld& world, BrickGPUData& g, uint64_t budgetBytes) {
    initBrickBuffers();
    dropBrickLoads();
    finish();
    for (BrickSlot& slot : brickSlots) freeBrickSlot(slot);
    for (BrickRetired& r : brickRetired) freeBrickSlot(r.slot);
    brickRetired.clear();
    brickLoadedBytes = 0;
    brickRegionLevel.clear();
    brickSlots.clear();
    trackBrickRegions(g.regions.size());
    brickTlasDirty = true;
    if (g.regions.empty()) return;

    uint64_t bricks = 0, bytes = 0;
    for (const BrickRegion& reg : g.regions) {
        bricks += reg.members.size();
        bytes += reg.fullBytes;
    }
    const double share = std::min(1.125, double(budgetBytes > 0 ? budgetBytes : automaticBrickBudget()) / double(bytes + 1));
    sizeBrickPool(brickPool, uint64_t(double(bricks) * share) + 1);
    sizeBrickPool(brickMatPool, uint64_t(double((bytes - bricks * BRICK_GPU_BYTES) / sizeof(uint32_t)) * share) + 1);

    uploadBrickPalette(g);
    brickParams.voxelSize = g.voxelSize;
    writeBrickParams();
    std::vector<uint32_t> here;
    for (uint32_t r = 0; r < g.regions.size(); ++r)
        if (g.regions[r].away == 0) here.push_back(r);
    loadLastingLevels(world, g, here);
}

void uploadBrickPalette(const BrickGPUData& g) {
    ensureBrickBuffer(brickPalette, g.palette.size() * sizeof(GPUPaletteEntry), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    uploadBrickRegions({{brickPalette, 0, g.palette.data(), g.palette.size() * sizeof(GPUPaletteEntry)}});
}

///@brief Loads regions again whose bricks changed, as far as they were loaded
void uploadBricksDirty(const BrickWorld& world, BrickGPUData& g, const std::vector<uint32_t>& regions) {
    trackBrickRegions(g.regions.size());
    std::vector<size_t> again;
    for (uint32_t r : regions) {
        const size_t slot = size_t(r) * BRICK_LEVELS;
        if (brickSlots[slot].loaded || !g.regions[r].streams()) again.push_back(slot);
        for (uint32_t level = 1; level < BRICK_LEVELS; ++level) again.push_back(slot + level);
    }
    if (loadBrickSlots(world, g, again) < again.size()) return loadLastingLevels(world, g, regions);
    std::vector<size_t> whole;
    for (uint32_t r : regions)
        if (!g.regions[r].streams() && !brickSlots[size_t(r) * BRICK_LEVELS].loaded && !g.regions[r].members.empty()) whole.push_back(size_t(r) * BRICK_LEVELS);
    loadBrickSlots(world, g, whole);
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

///@brief Builds the acceleration structures of slots whose boxes lie at an address, one slot after
///       another. A slot that already has one is rebuilt in place
///@return How many got one, from the front of the list
size_t buildBrickBlases(const std::vector<BrickSlot*>& slots, VkDeviceAddress boxes) {
    std::vector<VkAccelerationStructureGeometryKHR> geoms(slots.size(), {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR});
    std::vector<VkAccelerationStructureBuildGeometryInfoKHR> builds(slots.size(), {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR});
    std::vector<VkAccelerationStructureBuildRangeInfoKHR> ranges(slots.size());
    std::vector<const VkAccelerationStructureBuildRangeInfoKHR*> rangePtrs(slots.size());
    std::vector<VkDeviceSize> scratchAt(slots.size());
    VkDeviceSize boxAt = 0, scratch = 0;
    size_t built = 0;
    for (; built < slots.size(); ++built) {
        const size_t k = built;
        BrickSlot& slot = *slots[k];
        const uint32_t count = uint32_t(slot.bricks.units);
        geoms[k].geometryType = VK_GEOMETRY_TYPE_AABBS_KHR;
        geoms[k].flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
        geoms[k].geometry.aabbs.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR;
        geoms[k].geometry.aabbs.data.deviceAddress = boxes + boxAt * sizeof(GPUAabb);
        geoms[k].geometry.aabbs.stride = sizeof(GPUAabb);
        builds[k].type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        builds[k].flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        builds[k].mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        builds[k].geometryCount = 1;
        builds[k].pGeometries = &geoms[k];
        ranges[k].primitiveCount = count;
        rangePtrs[k] = &ranges[k];
        VkAccelerationStructureBuildSizesInfoKHR size{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
        pfn_vkGetAccelerationStructureBuildSizesKHR(device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &builds[k], &count, &size);
        if (!slot.blas) {
            const uint64_t units = (size.accelerationStructureSize + BRICK_AS_ALIGN - 1) / BRICK_AS_ALIGN;
            const uint64_t at = takeBrickRange(brickAsPool, units);
            if (at == BRICK_NO_SPACE) break;
            slot.as = BrickRange{at, units};
            const BrickPool::Bank& bank = brickAsPool.bankOf(at);
            VkAccelerationStructureCreateInfoKHR ci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
            ci.buffer = bank.buffers[0].buffer;
            ci.offset = (at - bank.base) * BRICK_AS_ALIGN;
            ci.size = size.accelerationStructureSize;
            ci.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
            pfn_vkCreateAccelerationStructureKHR(device, &ci, nullptr, &slot.blas);
            VkAccelerationStructureDeviceAddressInfoKHR ai{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
            ai.accelerationStructure = slot.blas;
            slot.address = pfn_vkGetAccelerationStructureDeviceAddressKHR(device, &ai);
            brickAsBytes += units * BRICK_AS_ALIGN;
            brickAsBoxes += count;
        }
        builds[k].dstAccelerationStructure = slot.blas;
        scratchAt[k] = scratch;
        scratch += (size.buildScratchSize + 255) & ~VkDeviceSize(255);
        boxAt += count;
    }
    if (built == 0) return 0;
    ensureBrickBuffer(brickScratch, scratch + 256, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
    const VkDeviceAddress scratchBase = (getBufferDeviceAddress(brickScratch) + 255) & ~VkDeviceAddress(255);
    for (size_t k = 0; k < built; ++k) builds[k].scratchData.deviceAddress = scratchBase + scratchAt[k];

    VkCommandBuffer cmd = rec();
    const int timer = gpuTimerBegin(cmd);
    passBarrier(cmd);
    pfn_vkCmdBuildAccelerationStructuresKHR(cmd, uint32_t(built), builds.data(), rangePtrs.data());
    passBarrier(cmd);
    gpuTimerEnd(cmd, timer, "accel build");
    return built;
}

void uploadBrickFrames(const BrickGPUData& g) {
    std::vector<GPUFrame> frames(g.lightFrame + 1);
    for (size_t i = 0; i < frames.size(); ++i) {
        const bool region = i < g.regions.size();
        const ViewFrame& view = region ? g.regions[i].view : g.lights;
        GPUFrame& f = frames[i];
        for (int r = 0; r < 3; ++r) {
            Eigen::Map<Eigen::Vector4f>(f.rows[r]) << view.turn.row(r).transpose(), view.at[r];
        }
        f.offset = region ? Vec3(worldMeters(g.regions[i].offset).cast<float>()) : Vec3::Zero();
        f.turned = view.turn.isIdentity(0.0f) ? 0.0f : 1.0f;
    }
    uploadDeviceLocal(brickFrameBuffer, frames.data(), frames.size() * sizeof(GPUFrame), frames.size() * sizeof(GPUFrame),
                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
}

void buildBrickTlas(const BrickGPUData& g) {
    std::vector<VkAccelerationStructureInstanceKHR> instances;
    instances.reserve(brickRegionLevel.size());
    for (size_t r = 0; r < brickRegionLevel.size(); ++r) {
        const size_t index = r * BRICK_LEVELS + brickRegionLevel[r];
        VkAccelerationStructureInstanceKHR& inst = instances.emplace_back(VkAccelerationStructureInstanceKHR{});
        const ViewFrame& view = g.regions[r].view;
        for (int row = 0; row < 3; ++row) Eigen::Map<Eigen::Vector4f>(inst.transform.matrix[row]) << view.turn.row(row).transpose(), view.at[row];
        if (!brickSlots[index].loaded) continue;
        inst.instanceCustomIndex = uint32_t(brickSlots[index].bricks.at) & 0xFFFFFFu;
        inst.instanceShaderBindingTableRecordOffset = uint32_t(brickSlots[index].bricks.at) >> 24;
        inst.mask = 0xFF;
        inst.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
        inst.accelerationStructureReference = brickSlots[index].address;
    }
    if (instances.empty()) return;
    uploadDeviceLocal(brickInstanceBuffer, instances.data(), instances.size() * sizeof(VkAccelerationStructureInstanceKHR),
                      std::max<size_t>(brickRegionLevel.size(), 1) * sizeof(VkAccelerationStructureInstanceKHR),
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

    uint32_t maxInstances = uint32_t(std::max<size_t>(brickRegionLevel.size(), 1));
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

uint64_t gpuMemoryBytes() const {
    VkPhysicalDeviceMemoryProperties memory;
    vkGetPhysicalDeviceMemoryProperties(primaryDevice, &memory);
    uint64_t largest = 0;
    for (uint32_t i = 0; i < memory.memoryHeapCount; ++i)
        if (memory.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) largest = std::max<uint64_t>(largest, memory.memoryHeaps[i].size);
    return largest;
}

uint64_t automaticBrickBudget() const { return gpuMemoryBytes() / 4 * 3; }

///@brief Chooses each region's level of detail, loads what that needs and unloads what is in the way
///@param minDistance Regions nearer than this draw in full while memory lasts
///@param budgetBytes Memory for bricks; 0 for automatic, otherwise it replaces minDistance
///@param loadBytes Most to start loading per call, 0 to load all that is needed before returning
///@param ahead Where the camera will be soon: what is needed there loads next
void selectBrickRegions(const BrickWorld& world, BrickGPUData& g, const Vec3& camPos, const Vec3& ahead, float minDistance, uint64_t budgetBytes, uint64_t loadBytes) {
    if (g.regions.empty()) return;
    freeRetiredBricks();
    std::vector<uint32_t> hurry = advanceBrickLoads(g);
    const float pixelAngle = brickParams.lodPixelAngle;
    const bool enabled = brickParams.lodMaxLevel > 0 && pixelAngle > 0.0f;
    const uint64_t budget = budgetBytes > 0 ? budgetBytes : automaticBrickBudget();
    const uint64_t asPerBrick = brickAsBoxes > 0 ? brickAsBytes / brickAsBoxes : 0;

    std::vector<float> dist(brickRegionLevel.size());
    std::vector<uint8_t> wanted(brickRegionLevel.size(), 0u);
    std::vector<std::pair<float, uint32_t>> order, later;
    uint64_t planned = 0;
    for (size_t r = 0; r < brickRegionLevel.size(); ++r) {
        BrickRegion& reg = g.regions[r];
        reg.waiting = false;
        dist[r] = reg.box.exteriorDistance(reg.view.toLocal(camPos));
        for (uint32_t level = reg.streams() ? 1 : 0; level < BRICK_LEVELS; ++level) planned += brickSlots[r * BRICK_LEVELS + level].bytes;
        if (!reg.streams()) continue;
        const float next = reg.box.exteriorDistance(reg.view.toLocal(ahead));
        const bool finer = budgetBytes > 0 || !enabled || dist[r] <= minDistance || reg.brickSize >= dist[r] * pixelAngle;
        if (finer) order.push_back({dist[r], uint32_t(r)});
        else if (next <= minDistance || reg.brickSize >= next * pixelAngle) later.push_back({next, uint32_t(r)});
    }
    std::sort(order.begin(), order.end());
    std::sort(later.begin(), later.end());
    brickFullDetailDistance = budgetBytes > 0 ? std::numeric_limits<float>::infinity() : minDistance;
    std::vector<uint32_t> missing, early;
    for (const std::pair<float, uint32_t>& o : order) {
        const uint32_t r = o.second;
        const BrickSlot& slot = brickSlots[size_t(r) * BRICK_LEVELS];
        planned += slot.loaded ? slot.bytes : g.regions[r].fullBytes + g.regions[r].members.size() * asPerBrick;
        if (planned > budget) {
            brickFullDetailDistance = std::min(brickFullDetailDistance, dist[r]);
            break;
        }
        wanted[r] = 1u;
        g.regions[r].waiting = !slot.loaded;
        if (!slot.loaded && g.regions[r].away == 0) missing.push_back(r);
    }
    for (const std::pair<float, uint32_t>& o : later) {
        const BrickSlot& slot = brickSlots[size_t(o.second) * BRICK_LEVELS];
        planned += slot.loaded ? slot.bytes : g.regions[o.second].fullBytes + g.regions[o.second].members.size() * asPerBrick;
        if (planned > budget) break;
        wanted[o.second] = 2u;
        if (!slot.loaded && g.regions[o.second].away == 0) early.push_back(o.second);
    }

    if (loadBytes == 0) {
        for (uint32_t r : missing)
            while (isBrickLoading(r)) {
                for (std::unique_ptr<BrickLoad>& load : brickLoads) waitForBrickLoad(*load);
                settleBrickCopies();
                advanceBrickLoads(g);
            }
        hurry.clear();
        for (uint32_t r : missing)
            if (!brickSlots[size_t(r) * BRICK_LEVELS].loaded) hurry.push_back(r);
    }
    std::vector<size_t> load;
    std::vector<uint32_t> start;
    uint64_t loading = 0;
    for (uint32_t r : hurry) {
        if (!wanted[r] || brickSlots[size_t(r) * BRICK_LEVELS].loaded || g.regions[r].away > 0) continue;
        loading += g.regions[r].fullBytes + g.regions[r].members.size() * asPerBrick;
        load.push_back(size_t(r) * BRICK_LEVELS);
    }
    uint64_t sent = 0;
    if (loadBytes > 0) early.insert(early.begin(), missing.begin(), missing.end());
    for (uint32_t r : early) {
        if (brickLoads.size() + start.size() >= BRICK_LOADS || start.size() >= BRICK_LOAD_STARTS) break;
        if (isBrickLoading(r) || std::find(load.begin(), load.end(), size_t(r) * BRICK_LEVELS) != load.end()) continue;
        const uint64_t bytes = g.regions[r].fullBytes + g.regions[r].members.size() * asPerBrick;
        if (loadBytes > 0 && sent > 0 && sent + bytes > loadBytes) break;
        sent += bytes;
        start.push_back(r);
    }
    for (const std::unique_ptr<BrickLoad>& l : brickLoads) loading += l->bytes;
    if (brickLoadedBytes + loading + sent > budget) {
        std::vector<std::pair<float, uint32_t>> spare;
        for (uint32_t r = 0; r < brickRegionLevel.size(); ++r)
            if (!wanted[r] && brickSlots[size_t(r) * BRICK_LEVELS].loaded && g.regions[r].streams()) spare.push_back({dist[r], r});
        std::sort(spare.begin(), spare.end());
        while (brickLoadedBytes + loading + sent > budget && !spare.empty()) {
            dropBrickSlot(size_t(spare.back().second) * BRICK_LEVELS);
            spare.pop_back();
        }
    }
    loadBrickSlots(world, g, load);
    for (uint32_t r : start) startBrickLoad(world, g, r);
    brickRegionsWaiting = 0;
    for (uint32_t r : missing) brickRegionsWaiting += !brickSlots[size_t(r) * BRICK_LEVELS].loaded;

    for (size_t r = 0; r < brickRegionLevel.size(); ++r) {
        const BrickRegion& reg = g.regions[r];
        uint8_t level = 0;
        if (reg.streams() && !(wanted[r] == 1u && brickSlots[r * BRICK_LEVELS].loaded)) {
            level = 1;
            float cell = reg.brickSize * float(BRICK_DIM);
            while (level < BRICK_FAR_LEVELS && brickSlots[r * BRICK_LEVELS + level + 1].loaded && cell < dist[r] * pixelAngle) {
                ++level;
                cell *= float(BRICK_DIM);
            }
        }
        if (brickRegionLevel[r] != level) {
            brickRegionLevel[r] = level;
            brickTlasDirty = true;
        }
    }
    if (brickTlasDirty) buildBrickTlas(g);
}

void writeFastDescriptors() {
    writeSet(fastLayout, frameSet(fastLayout), {
        {0, nodeBuffer}, {1, fastPointBuffer}, {2, outBuffer}, {3, uboBuffer}, {4, skyboxBuffer}, {5, lightBuffer},
        {6, &brickTlas}, {7, adaptiveBuffer}, {8, materialBuffer},
        {9, VkDescriptorImageInfo{vctSampler, vctSampleView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}},
        {10, vctParamBuf}, {14, brickPalette}, {19, brickFrameBuffer},
        {15, brickParamBuffer}, {16, guideBuffer},
        {17, fogBuffer ? fogBuffer.buffer : materialBuffer.buffer}   // fog volumes (the guide folds in their transmittance)
    });
}
