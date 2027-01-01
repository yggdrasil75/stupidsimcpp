struct alignas(16) GPUBrickParams {
    float voxelSize;
    uint32_t brickCount;
    float lodPixelAngle = 0.0f;
    uint32_t lodMaxLevel = 0;
};

static constexpr uint32_t BRICK_MAT_CHUNK = 1u << 16;
static constexpr VkDeviceSize BRICK_AS_ALIGN = 256;
static constexpr VkDeviceSize BRICK_LOAD_BATCH = 64ull << 20;
static constexpr uint64_t BRICK_NO_SPACE = UINT64_MAX;
static constexpr uint32_t BRICK_STREAMED_BITS = (1u << BRICK_STREAMED) - 1u;
static constexpr uint32_t BRICK_FAR_BITS = ((1u << BRICK_LEVELS) - 1u) & ~BRICK_STREAMED_BITS;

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

    uint64_t take(uint64_t units, bool last) {
        for (std::map<uint64_t, uint64_t>::reverse_iterator it = freeRanges.rbegin(); last && it != freeRanges.rend(); ++it) {
            if (it->second < units) continue;
            const uint64_t at = it->first + it->second - units;
            it->second -= units;
            if (it->second == 0) freeRanges.erase(at);
            return at;
        }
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
    bool isNew = false;
    uint32_t count = 0;
    BrickRange bricks;
    std::vector<BrickRange> mats;
    std::unordered_map<uint32_t, BrickRange> changed;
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
    uint32_t wanted = 1u;
    uint64_t version = 0;
    uint64_t bytes = 0;
    BrickWorld world;
    BrickGPUData part;
    std::array<BrickLevel, BRICK_LEVELS> levels;
    std::array<BrickSlot, BRICK_LEVELS> slots;
    std::vector<BrickCopy> copies;
    GpuBuffer staging;
    GpuBuffer boxes;
    VkDeviceSize detailsAt = 0;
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
GpuBuffer brickDetailWords;
GpuBuffer brickDetailScratch;
GpuBuffer brickParamBuffer;
GpuBuffer brickFrameBuffer;

std::vector<BrickSlot> brickSlots;
std::vector<uint64_t> brickSlotBytes;
struct BrickKept {
    BrickLevel level;
    uint64_t version = 0, used = 0, bytes = 0;
    bool wasAway = false;
};
std::unordered_map<size_t, BrickKept> brickKept;
std::map<uint64_t, size_t> brickKeptByUse;
std::atomic<uint64_t> brickKeptBytes = 0;
uint64_t brickKeepLimit = 0, brickKeptUses = 0;
std::vector<BrickRetired> brickRetired;
std::vector<uint8_t> brickRegionLevel;
uint64_t brickLoadedBytes = 0;
uint64_t brickAsBytes = 0;
uint64_t brickAsBoxes = 0;
bool knowsMemoryBudget = false;
uint64_t brickLimit = UINT64_MAX;
std::vector<size_t> brickSpare;
double brickFit = 0.9;
bool brickFitLowered = false;
uint64_t brickGuessedBytes = 1, brickMadeBytes = 1;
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
    brickPool.unitBytes[1] = sizeof(GPUBrickInfo);
    brickPool.usage = data;
    brickPool.maxBanks = brickBanksAllowed;
    brickMatPool.bankUnits = 1ull << brickMatBankBits;
    brickMatPool.unitBytes[0] = sizeof(uint32_t);
    brickMatPool.usage = data | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    brickMatPool.maxBanks = std::min<uint64_t>(brickBanksAllowed, (1ull << 32) >> brickMatBankBits);
    brickAsPool.bankUnits = (64ull << 20) / BRICK_AS_ALIGN;
    brickAsPool.unitBytes[0] = BRICK_AS_ALIGN;
    brickAsPool.usage = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    brickAsPool.maxBanks = SIZE_MAX;
    brickAsPool.grows = false;
    writeBrickParams();
    brickInitialized = true;
}

///@brief Buffer behind one of the shaders' brick arrays: 0 bricks, 1 their data, 2 infos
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

uint64_t brickUnitBytes(const BrickPool& pool) const { return pool.unitBytes[0] + pool.unitBytes[1] + pool.unitBytes[2]; }

uint64_t brickPoolBytes() const {
    uint64_t bytes = 0;
    for (const BrickPool* pool : {&brickPool, &brickMatPool, &brickAsPool}) bytes += pool->capacity() * brickUnitBytes(*pool);
    return bytes;
}

uint64_t takeBrickRange(BrickPool& pool, uint64_t units, bool last = false) {
    constexpr double SMALLEST_FIT = 0.4;
    uint64_t at = pool.take(units, last);
    if (at != BRICK_NO_SPACE) return at;
    if (pool.grows && units > pool.bankUnits) return BRICK_NO_SPACE;
    const uint64_t used = brickPoolBytes(), most = (brickLimit - std::min(brickLimit, used)) / brickUnitBytes(pool);
    while (most < units && !(brickRetired.empty() && brickSpare.empty())) {
        for (size_t left = brickSpare.size() / 8 + 1; left > 0 && !brickSpare.empty(); --left) {
            dropBrickSlot(brickSpare.back());
            brickSpare.pop_back();
        }
        finish();
        for (BrickRetired& r : brickRetired) freeBrickSlot(r.slot);
        brickRetired.clear();
        at = pool.take(units, last);
        if (at != BRICK_NO_SPACE) return at;
    }
    if (most < units) {
        if (!std::exchange(brickFitLowered, true)) brickFit = std::max(brickFit * 0.95, SMALLEST_FIT);
        return BRICK_NO_SPACE;
    }
    if (pool.grows && !pool.banks.empty()) {
        const uint64_t size = pool.banks.back().size, wanted = size + std::max(units, std::min(size / 2, most / 4));
        if (size + units <= pool.bankUnits && growBrickBank(pool, std::min(wanted, pool.bankUnits))) return pool.take(units, last);
    }
    if (!addBrickBank(pool, pool.grows ? units : std::max(units, std::min(pool.bankUnits, most)))) return BRICK_NO_SPACE;
    return pool.take(units, last);
}

void trimBrickPools() {
    for (BrickPool* pool : {&brickAsPool, &brickMatPool, &brickPool})
        for (size_t b = pool->banks.size(); b-- > 1 && brickPoolBytes() > brickLimit;) {
            BrickPool::Bank& bank = pool->banks[b];
            const std::map<uint64_t, uint64_t>::iterator free = pool->freeRanges.find(bank.base);
            if (free == pool->freeRanges.end() || free->second != bank.size) {
                if (pool->grows) break;
                continue;
            }
            settleBrickCopies();
            finish();
            for (GpuBuffer& buffer : bank.buffers) destroyBuffer(buffer);
            pool->freeRanges.erase(free);
            pool->banks.erase(pool->banks.begin() + b);
            wfDescStale = wfDescStale || pool->grows;
        }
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
    for (const std::pair<const uint32_t, BrickRange>& m : slot.changed) brickMatPool.give(m.second.at, m.second.units);
    if (slot.as.units) brickAsPool.give(slot.as.at, slot.as.units);
    slot = BrickSlot{};
}

void forgetKeptLevel(size_t index) {
    const std::unordered_map<size_t, BrickKept>::iterator kept = brickKept.find(index);
    if (kept == brickKept.end()) return;
    brickKeptBytes -= kept->second.bytes;
    brickKeptByUse.erase(kept->second.used);
    brickKept.erase(kept);
}

void keepBrickLevel(const BrickRegion& reg, uint32_t which, BrickLevel&& level) {
    const size_t index = size_t(reg.index) * BRICK_LEVELS + which;
    forgetKeptLevel(index);
    const uint64_t bytes = level.bytesInRam();
    if (which >= BRICK_STREAMED || !reg.streams() || bytes > brickKeepLimit) return;
    while (brickKeptBytes + bytes > brickKeepLimit) forgetKeptLevel(brickKeptByUse.begin()->second);
    level.lift();
    brickKeptBytes += bytes;
    brickKeptByUse.emplace(++brickKeptUses, index);
    brickKept.emplace(index, BrickKept{std::move(level), reg.version, brickKeptUses, bytes, !reg.away.empty()});
}

bool isKept(const BrickRegion& reg, uint32_t which) const {
    const std::unordered_map<size_t, BrickKept>::const_iterator kept = brickKept.find(size_t(reg.index) * BRICK_LEVELS + which);
    return kept != brickKept.end() && kept->second.version == reg.version && (which > 0 || !reg.away.empty() || !kept->second.wasAway);
}

///@brief Unloads a slot. Its memory comes back once the frames using it are done
void dropBrickSlot(size_t index) {
    BrickSlot& slot = brickSlots[index];
    if (!slot.loaded) return;
    brickLoadedBytes -= slot.bytes;
    brickSlotBytes[index] = slot.bytes;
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
    brickSlotBytes.resize(regions * BRICK_LEVELS, 0u);
    brickTlasDirty = true;
}

void ensureBrickBoxes(uint32_t boxes) {
    ensureBrickBuffer(brickAabbs, boxes * sizeof(GPUAabb),
                      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
}

///@brief Finds room for a level's bricks and palette data, and points its bricks at the data
bool reserveBrickSlot(BrickLevel& data, BrickSlot& slot, uint32_t level) {
    const bool isFar = level > 1;
    const uint32_t count = uint32_t(data.bricks.size());
    slot = BrickSlot{};
    slot.count = count;
    slot.bricks = BrickRange{takeBrickRange(brickPool, count, isFar), count};
    if (slot.bricks.at == BRICK_NO_SPACE) return false;
    const uint64_t chunk = std::min<uint64_t>(BRICK_MAT_CHUNK, brickMatPool.bankUnits);
    for (uint32_t from = 0; from < count;) {
        uint32_t to = from + 1;
        while (to < count && data.matAt[to + 1] - data.matAt[from] <= chunk) ++to;
        const uint32_t words = data.matAt[to] - data.matAt[from];
        const uint64_t at = words > 0 ? takeBrickRange(brickMatPool, words, isFar) : 0;
        if (at == BRICK_NO_SPACE) {
            freeBrickSlot(slot);
            return false;
        }
        if (words > 0) slot.mats.push_back(BrickRange{at, words});
        for (uint32_t k = from; k < to; ++k) {
            const uint32_t mine = uint32_t(at) + data.matAt[k] - data.matAt[from];
            data.bricks[k].data = mine;
            if (data.infos[k].detailOffset != BRICK_NO_DETAIL) data.infos[k].detailOffset += mine;
        }
        from = to;
    }
    aimBrickDetails(data);
    slot.bytes = data.bytes();
    return true;
}

void aimBrickDetails(BrickLevel& data) const {
    BrickDetails& details = data.details;
    details.banks = 0;
    for (const std::pair<uint32_t, uint32_t>& t : details.targets) {
        details.words[t.first] += data.infos[t.second].detailOffset;
        details.banks |= 1u << (details.words[t.first] >> brickMatBankBits);
    }
}

struct BrickDetailJob {
    const BrickDetails* details;
    VkDeviceAddress words;
};

struct BrickSpread {
    const BrickDetailJob* job;
    const BrickDetails::Colors* colors;
    BrickDetailPush push;
};

enum BrickSpreadStep : uint32_t { SPREAD_LINK, SPREAD_START, SPREAD_ROUND, SPREAD_REST, SPREAD_MIX };

void dispatchBrickDetail(VkCommandBuffer cmd, const BrickDetailPush& push, uint32_t groups) {
    vkCmdPushConstants(cmd, brickDetailLayout.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
    vkCmdDispatch(cmd, groups, 1, 1);
}

void aimAtBank(BrickDetailPush& push, uint32_t bank) {
    const BrickPool::Bank& to = brickMatPool.banks[bank];
    push.out = getBufferDeviceAddress(to.buffers[0]);
    push.outBase = uint32_t(to.base);
    push.outUnits = uint32_t(to.size);
}

void spreadBrickColors(VkCommandBuffer cmd, std::vector<BrickSpread>& batch, BrickSpreadStep step, uint32_t round = 0) {
    static constexpr uint32_t GROUP = 64;
    passBarrier(cmd);
    for (BrickSpread& s : batch) {
        if (round >= s.colors->rounds) continue;
        s.push.mode = step;
        s.push.first = round;
        s.push.count = s.colors->nodeCount;
        s.push.scratch = getBufferDeviceAddress(brickDetailScratch);
        if (step != SPREAD_MIX) dispatchBrickDetail(cmd, s.push, (s.push.count + GROUP - 1) / GROUP);
        if (step == SPREAD_ROUND) std::swap(s.push.near, s.push.nearNext);
        if (step != SPREAD_MIX) continue;
        for (const std::array<uint32_t, 4>& kind : s.colors->kinds)
            for (uint32_t banks = s.job->details->banks; banks != 0u; banks &= banks - 1u) {
                s.push.kind = kind[0];
                s.push.look = kind[1];
                s.push.first = kind[2];
                s.push.count = kind[3] * BLEND_CORNERS;
                aimAtBank(s.push, uint32_t(std::countr_zero(banks)));
                dispatchBrickDetail(cmd, s.push, (s.push.count + GROUP - 1) / GROUP);
            }
    }
}

void makeBrickDetails(const std::vector<BrickDetailJob>& jobs) {
    static constexpr VkDeviceSize SCRATCH = 64ull << 20;
    static constexpr uint32_t LINK_WORDS = 27, NEAR_WORDS = 12, MOST_GROUPS = 65535;
    std::vector<std::vector<BrickSpread>> batches;
    VkDeviceSize used = 0, most = 0;
    bool any = false;
    for (const BrickDetailJob& job : jobs) {
        any = any || !job.details->normals.empty();
        for (const BrickDetails::Colors& c : job.details->colors) {
            const VkDeviceSize words = VkDeviceSize(c.nodeCount) * (LINK_WORDS + 2 * NEAR_WORDS), bytes = words * sizeof(uint32_t);
            if (batches.empty() || used + bytes > SCRATCH) {
                batches.emplace_back();
                used = 0;
            }
            BrickDetailPush push;
            push.job = job.words;
            push.table = c.table;
            push.tableMask = c.tableMask;
            push.nodes = c.nodes;
            push.nodeCount = c.nodeCount;
            push.items = c.sources;
            push.stride = c.stride;
            push.links = uint32_t(used / sizeof(uint32_t));
            push.near = push.links + c.nodeCount * LINK_WORDS;
            push.nearNext = push.near + c.nodeCount * NEAR_WORDS;
            batches.back().push_back({&job, &c, push});
            used += bytes;
            most = std::max(most, used);
        }
    }
    if (!any && batches.empty()) return;
    if (most > 0) ensureBrickBuffer(brickDetailScratch, most, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
    VkCommandBuffer cmd = rec();
    const int timer = gpuTimerBegin(cmd);
    passBarrier(cmd);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, brickNormalsPipe);
    for (const BrickDetailJob& job : jobs)
        for (const BrickDetails::Normals& n : job.details->normals)
            for (uint32_t banks = job.details->banks; banks != 0u; banks &= banks - 1u) {
                BrickDetailPush push;
                push.job = job.words;
                push.table = n.table;
                push.tableMask = n.tableMask;
                push.nodes = n.nodes;
                push.items = n.items;
                aimAtBank(push, uint32_t(std::countr_zero(banks)));
                for (push.first = 0; push.first < n.count; push.first += MOST_GROUPS) dispatchBrickDetail(cmd, push, std::min(MOST_GROUPS, n.count - push.first));
            }
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, brickColorsPipe);
    for (std::vector<BrickSpread>& batch : batches) {
        uint32_t rounds = 0;
        for (const BrickSpread& s : batch) rounds = std::max(rounds, s.colors->rounds);
        spreadBrickColors(cmd, batch, SPREAD_LINK);
        spreadBrickColors(cmd, batch, SPREAD_START);
        for (uint32_t round = 0; round < rounds; ++round) spreadBrickColors(cmd, batch, SPREAD_ROUND, round);
        spreadBrickColors(cmd, batch, SPREAD_REST);
        spreadBrickColors(cmd, batch, SPREAD_MIX);
    }
    passBarrier(cmd);
    gpuTimerEnd(cmd, timer, "brick details");
}

void uploadBrickDetails(const std::vector<const BrickLevel*>& levels) {
    std::vector<VkDeviceSize> at;
    VkDeviceSize bytes = 0;
    for (const BrickLevel* level : levels) {
        at.push_back(bytes);
        bytes += level->details.words.size() * sizeof(uint32_t);
    }
    if (bytes == 0) return;
    ensureBrickBuffer(brickDetailWords, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
    std::vector<BrickCopy> copies;
    std::vector<BrickDetailJob> jobs;
    for (size_t i = 0; i < levels.size(); ++i) {
        const BrickDetails& details = levels[i]->details;
        copies.push_back({brickDetailWords, at[i], details.words.data(), details.words.size() * sizeof(uint32_t)});
        jobs.push_back({&details, getBufferDeviceAddress(brickDetailWords) + at[i]});
    }
    uploadBrickRegions(copies);
    makeBrickDetails(jobs);
}

///@brief Lists what to copy where for a level that has its room
void addBrickCopies(const BrickSlot& slot, const BrickLevel& d, std::vector<BrickCopy>& copies) const {
    const size_t count = d.bricks.size();
    const BrickPool::Bank& bank = brickPool.bankOf(slot.bricks.at);
    const VkDeviceSize to = slot.bricks.at - bank.base;
    copies.push_back({bank.buffers[0].buffer, to * sizeof(GPUBrick), d.bricks.data(), count * sizeof(GPUBrick)});
    copies.push_back({bank.buffers[1].buffer, to * sizeof(GPUBrickInfo), d.infos.data(), count * sizeof(GPUBrickInfo)});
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
    slot.isNew = true;
    slot.bytes += slot.as.units * BRICK_AS_ALIGN;
    brickLoadedBytes += slot.bytes;
    brickTlasDirty = true;
}

void measureBrickRegion(BrickRegion& reg, const BrickLevel& level) {
    if (!reg.measured) {
        brickGuessedBytes += reg.fullBytes;
        brickMadeBytes += level.bytes();
    }
    reg.measured = true;
    reg.fullBytes = level.bytes();
    reg.fullBricks = uint32_t(level.bricks.size());
    reg.inOrder = reg.inOrder && level.bricks.size() == reg.members.size();
}

uint64_t brickLevelBytes(const BrickGPUData& g, uint32_t r, uint32_t level) const {
    constexpr std::array<double, BRICK_STREAMED> LEVEL_SHARE{1.0, 0.3, 0.1};
    const size_t index = size_t(r) * BRICK_LEVELS + level;
    if (brickSlots[index].loaded) return brickSlots[index].bytes;
    if (brickSlotBytes[index] > 0) return brickSlotBytes[index];
    const BrickRegion& reg = g.regions[r];
    const uint64_t bricks = std::max<uint64_t>(reg.members.size(), reg.fullBricks);
    const double share = reg.measured ? 1.0 : double(brickMadeBytes) / double(brickGuessedBytes);
    return uint64_t((double(reg.fullBytes) * share + (brickAsBoxes > 0 ? double(bricks) * double(brickAsBytes) / double(brickAsBoxes) : 0.0)) * LEVEL_SHARE[level]);
}

uint32_t brickLevelAt(const BrickRegion& reg, float distance, float minDistance, float pixelAngle) const {
    constexpr float STAY = 0.9f;
    const float voxel = reg.brickSize / float(BRICK_DIM);
    for (uint32_t level = 0; level < BRICK_STREAMED; ++level) {
        const float at = brickSlots[size_t(reg.index) * BRICK_LEVELS + level].loaded ? distance * STAY : distance;
        if ((level > 0 || at > minDistance) && voxel * float(BRICK_SPANS[level + 1]) <= at * pixelAngle) continue;
        while (level < BRICK_STREAMED && ((reg.blank >> level) & 1u)) ++level;
        return level;
    }
    return BRICK_STREAMED;
}

size_t loadBrickLevels(BrickGPUData& g, const std::vector<std::pair<size_t, BrickLevel*>>& made, bool& full) {
    size_t done = 0;
    std::vector<size_t> batch;
    std::vector<BrickLevel*> data;
    uint32_t boxes = 0;
    for (const auto& [index, level] : made) {
        BrickRegion& reg = g.regions[index / BRICK_LEVELS];
        const uint32_t which = uint32_t(index % BRICK_LEVELS);
        if (which == BRICK_STREAMED) {
            reg.hasFar = !level->bricks.empty();
            reg.farStale = false;
        }
        if (which > 0 && which < BRICK_STREAMED) reg.blank = uint8_t((reg.blank & ~(1u << which)) | uint32_t(level->bricks.empty()) << which);
        if (index % BRICK_LEVELS == 0) measureBrickRegion(reg, *level);
        dropBrickSlot(index);
        if (level->bricks.empty()) {
            ++done;
            continue;
        }
        full = !reserveBrickSlot(*level, brickSlots[index], which);
        if (full) break;
        batch.push_back(index);
        data.push_back(level);
        boxes += uint32_t(level->bricks.size());
    }
    if (batch.empty()) return done;
    ensureBrickBoxes(boxes);
    std::vector<BrickCopy> copies;
    size_t brickAt = 0;
    for (size_t b = 0; b < batch.size(); ++b) {
        const BrickLevel& d = *data[b];
        addBrickCopies(brickSlots[batch[b]], d, copies);
        copies.push_back({brickAabbs, brickAt * sizeof(GPUAabb), d.aabbs.data(), d.aabbs.size() * sizeof(GPUAabb)});
        brickAt += d.aabbs.size();
    }
    uploadBrickRegions(copies);
    uploadBrickDetails({data.begin(), data.end()});
    std::vector<BrickSlot*> slots;
    for (size_t index : batch) slots.push_back(&brickSlots[index]);
    const size_t built = buildBrickBlases(slots, getBufferDeviceAddress(brickAabbs));
    for (size_t b = built; b < batch.size(); ++b) freeBrickSlot(brickSlots[batch[b]]);
    for (size_t b = 0; b < built; ++b) showBrickSlot(*slots[b]);
    for (size_t b = 0; b < built; ++b) keepBrickLevel(g.regions[batch[b] / BRICK_LEVELS], uint32_t(batch[b] % BRICK_LEVELS), std::move(*data[b]));
    brickTlasDirty = true;
    full = full || built < batch.size();
    return done + built;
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
            const uint32_t level = uint32_t(indices[end] % BRICK_LEVELS);
            if (!isKept(g.regions[r], level)) {
                making.back().wanted |= 1u << level;
                continue;
            }
            making.back().levels[level] = std::move(brickKept.at(indices[end]).level);
            forgetKeptLevel(indices[end]);
        }
        #pragma omp parallel for schedule(dynamic, 1)
        for (size_t m = 0; m < making.size(); ++m) {
            BrickRegion& reg = g.regions[making[m].region];
            const bool full = making[m].wanted & 1u;
            if (making[m].wanted != 0u && (full || !reg.inOrder)) brickOrderRegion(world, reg, full);
        }
        #pragma omp parallel for schedule(dynamic, 1) if (making.size() >= size_t(omp_get_max_threads()))
        for (size_t m = 0; m < making.size(); ++m)
            if (making[m].wanted != 0u) brickBuildRegion(world, g, making[m].region, making[m].wanted, making[m].levels);

        std::vector<std::pair<size_t, BrickLevel*>> made;
        for (size_t i = done, at = 0; i < end; ++i) {
            while (making[at].region != indices[i] / BRICK_LEVELS) ++at;
            made.push_back({indices[i], &making[at].levels[indices[i] % BRICK_LEVELS]});
        }
        bool full = false;
        done += loadBrickLevels(g, made, full);
        if (full) return done;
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
            brickBuildRegion(load->world, load->part, 0, load->wanted, load->levels);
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

void startBrickLoad(const BrickWorld& world, BrickGPUData& g, uint32_t r, uint32_t wanted = 1u) {
    std::unique_ptr<BrickLoad>& load = brickLoads.emplace_back(std::make_unique<BrickLoad>());
    if ((wanted & 1u) || !g.regions[r].inOrder) brickOrderRegion(world, g.regions[r], wanted & 1u);
    load->region = r;
    load->wanted = wanted;
    load->version = g.regions[r].version;
    for (uint32_t level = 0; level < BRICK_STREAMED; ++level) load->bytes += ((wanted >> level) & 1u) ? brickLevelBytes(g, r, level) : 0u;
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
    for (BrickSlot& slot : load.slots) freeBrickSlot(slot);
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

bool placeBrickLoad(BrickLoad& load, VkDeviceSize& bytes) {
    VkDeviceSize boxBytes = 0;
    for (uint32_t l = 0; l < BRICK_LEVELS; ++l) {
        BrickLevel& level = load.levels[l];
        if (level.bricks.empty()) continue;
        if (!reserveBrickSlot(level, load.slots[l], l)) return false;
        boxBytes += level.aabbs.size() * sizeof(GPUAabb);
        bytes += level.bytes();
    }
    if (boxBytes == 0) return true;
    load.detailsAt = boxBytes;
    for (const BrickLevel& level : load.levels) boxBytes += level.details.words.size() * sizeof(uint32_t);
    bytes += boxBytes;
    const VkBufferUsageFlags use = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    ensureBuffer(load.boxes, boxBytes, use, GpuMemory::Device, true);
    VkDeviceSize at = 0;
    for (uint32_t l = 0; l < BRICK_LEVELS; ++l) {
        const BrickLevel& level = load.levels[l];
        if (level.bricks.empty()) continue;
        addBrickCopies(load.slots[l], level, load.copies);
        load.copies.push_back({load.boxes, at, level.aabbs.data(), level.aabbs.size() * sizeof(GPUAabb)});
        at += level.aabbs.size() * sizeof(GPUAabb);
    }
    for (const BrickLevel& level : load.levels) {
        load.copies.push_back({load.boxes, at, level.details.words.data(), level.details.words.size() * sizeof(uint32_t)});
        at += level.details.words.size() * sizeof(uint32_t);
    }
    return true;
}

void showBrickLoad(BrickGPUData& g, BrickLoad& load) {
    BrickRegion& reg = g.regions[load.region];
    std::vector<BrickSlot*> slots;
    for (BrickSlot& slot : load.slots)
        if (slot.count > 0) slots.push_back(&slot);
    brickCopyWait = std::max(brickCopyWait, load.ticket);
    if (!slots.empty()) {
        std::vector<BrickDetailJob> jobs;
        VkDeviceAddress at = getBufferDeviceAddress(load.boxes) + load.detailsAt;
        for (const BrickLevel& level : load.levels) {
            jobs.push_back({&level.details, at});
            at += level.details.words.size() * sizeof(uint32_t);
        }
        makeBrickDetails(jobs);
    }
    if (!slots.empty() && buildBrickBlases(slots, getBufferDeviceAddress(load.boxes)) < slots.size()) return;
    for (uint32_t l = 0; l < BRICK_LEVELS; ++l) {
        if (!((load.wanted >> l) & 1u)) continue;
        if (l > 0 && l < BRICK_STREAMED) reg.blank = uint8_t((reg.blank & ~(1u << l)) | uint32_t(load.levels[l].bricks.empty()) << l);
        BrickSlot& slot = brickSlots[size_t(load.region) * BRICK_LEVELS + l];
        dropBrickSlot(size_t(load.region) * BRICK_LEVELS + l);
        if (load.slots[l].count == 0) continue;
        slot = std::exchange(load.slots[l], BrickSlot{});
        showBrickSlot(slot);
    }
    if (load.wanted & 1u) measureBrickRegion(reg, load.levels[0]);
    if (load.wanted & BRICK_FAR_BITS) {
        reg.hasFar = !load.levels[BRICK_STREAMED].bricks.empty();
        reg.farStale = reg.version != load.version;
    }
    for (uint32_t l = 0; l < BRICK_STREAMED; ++l)
        if (reg.version == load.version && !load.levels[l].bricks.empty()) keepBrickLevel(reg, l, std::move(load.levels[l]));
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
        const bool streamed = load.wanted & BRICK_STREAMED_BITS, gone = g.regions[load.region].members.empty();
        const bool usable = !gone && (!streamed || g.regions[load.region].version == load.version);
        if (streamed && !usable) outdated.push_back(load.region);
        if (usable && step == BrickLoad::Step::BUILT) {
            VkDeviceSize bytes = 0;
            const bool placed = placeBrickLoad(load, bytes);
            if (placed && bytes > 0 && copyQueue) {
                ensureBuffer(load.staging, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, GpuMemory::Host, true);
                load.step.store(BrickLoad::Step::COPY);
                queueBrickLoad(load);
                ++i;
                continue;
            }
            if (placed) {
                uploadBrickRegions(load.copies);
                showBrickLoad(g, load);
            }
        } else if (usable) {
            showBrickLoad(g, load);
        }
        if (!streamed && !g.regions[load.region].streams() && !brickSlots[size_t(load.region) * BRICK_LEVELS].loaded) outdated.push_back(load.region);
        freeBrickLoad(load);
        brickLoads.erase(brickLoads.begin() + i);
    }
    return outdated;
}

///@brief The levels that are always loaded: far bricks, and full ones of regions without
void loadLastingLevels(const BrickWorld& world, BrickGPUData& g, const std::vector<uint32_t>& regions) {
    std::vector<size_t> lasting;
    for (uint32_t r : regions)
        for (uint32_t level = BRICK_STREAMED; level < BRICK_LEVELS; ++level) lasting.push_back(size_t(r) * BRICK_LEVELS + level);
    size_t loaded = loadBrickSlots(world, g, lasting);
    std::vector<size_t> whole;
    for (uint32_t r : regions)
        if (!g.regions[r].streams() && !brickSlots[size_t(r) * BRICK_LEVELS].loaded) whole.push_back(size_t(r) * BRICK_LEVELS);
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
    brickKept.clear();
    brickKeptByUse.clear();
    brickKeptBytes = 0;
    brickRegionLevel.clear();
    brickSlots.clear();
    brickSlotBytes.clear();
    trackBrickRegions(g.regions.size());
    brickTlasDirty = true;
    if (g.regions.empty()) return;

    uint64_t bricks = 0, bytes = 0;
    for (const BrickRegion& reg : g.regions) {
        bricks += reg.members.size();
        bytes += reg.fullBytes;
    }
    constexpr uint64_t AS_BYTES = 128;
    brickLimit = budgetBytes > 0 ? budgetBytes : automaticBrickBudget();
    const double share = std::min(1.125, brickFit * double(brickLimit) / double(bytes + bricks * AS_BYTES + 1));
    sizeBrickPool(brickPool, uint64_t(double(bricks) * share) + 1);
    sizeBrickPool(brickMatPool, uint64_t(double((bytes - bricks * BRICK_GPU_BYTES) / sizeof(uint32_t)) * share) + 1);

    uploadBrickPalette(g);
    brickParams.voxelSize = g.voxelSize;
    writeBrickParams();
    std::vector<uint32_t> here;
    for (uint32_t r = 0; r < g.regions.size(); ++r)
        if (g.regions[r].away.empty()) here.push_back(r);
    loadLastingLevels(world, g, here);
}

void uploadBrickPalette(const BrickGPUData& g) {
    ensureBrickBuffer(brickPalette, g.palette.size() * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    uploadBrickRegions({{brickPalette, 0, g.palette.data(), g.palette.size() * sizeof(uint32_t)}});
}

bool growBrickSlot(BrickSlot& slot, uint32_t count) {
    const uint64_t units = count + count / 4 + 64, at = takeBrickRange(brickPool, units);
    if (at == BRICK_NO_SPACE) return false;
    const BrickPool::Bank& from = brickPool.bankOf(slot.bricks.at);
    const BrickPool::Bank& to = brickPool.bankOf(at);
    VkCommandBuffer cmd = rec();
    passBarrier(cmd);
    for (int k = 0; k < 2; ++k) {
        const VkDeviceSize bytes = brickPool.unitBytes[k];
        const VkBufferCopy all{(slot.bricks.at - from.base) * bytes, (at - to.base) * bytes, slot.count * bytes};
        vkCmdCopyBuffer(cmd, from.buffers[k].buffer, to.buffers[k].buffer, 1, &all);
    }
    BrickSlot old;
    old.bricks = std::exchange(slot.bricks, BrickRange{at, units});
    old.as = std::exchange(slot.as, BrickRange{});
    old.blas = std::exchange(slot.blas, VkAccelerationStructureKHR(VK_NULL_HANDLE));
    brickRetired.push_back(BrickRetired{pendingTicket(), std::move(old)});
    return true;
}

struct BrickEdit {
    uint32_t region;
    BrickLevel made;
    std::vector<uint32_t> places;
    BrickRange words;
    std::vector<GPUAabb> boxes;
};

void makeBrickEdit(const BrickWorld& world, const BrickGPUData& g, BrickEdit& edit) {
    const BrickRegion& reg = g.regions[edit.region];
    if (!reg.again.empty()) {
        std::vector<std::pair<int, uint32_t>> some;
        for (uint32_t place : reg.again) some.push_back(reg.members[place]);
        std::array<BrickLevel, BRICK_LEVELS> levels;
        brickBuildRegion(world, g, edit.region, 1u, levels, &some);
        edit.made = std::move(levels[0]);
    }
    edit.boxes.resize(reg.members.size());
    const Eigen::Vector3d offset = worldMeters(reg.offset);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < edit.boxes.size(); ++i) {
        const BrickObject& obj = world.objects.at(reg.members[i].first);
        brickOccupiedBoxAt(obj.start - offset, obj.voxelSize, obj.bricks[reg.members[i].second], edit.boxes[i]);
    }
}

bool placeBrickEdit(BrickGPUData& g, BrickEdit& edit) {
    BrickRegion& reg = g.regions[edit.region];
    BrickSlot& slot = brickSlots[size_t(edit.region) * BRICK_LEVELS];
    BrickLevel& made = edit.made;
    const uint32_t count = uint32_t(reg.members.size());
    const uint64_t words = made.matWords.size(), at = words > 0 ? takeBrickRange(brickMatPool, words) : 0;
    if (at == BRICK_NO_SPACE) return false;
    if (count > slot.bricks.units && !growBrickSlot(slot, count)) {
        if (words > 0) brickMatPool.give(at, words);
        return false;
    }
    edit.words = BrickRange{at, words};
    BrickSlot old;
    uint64_t dropped = 0;
    for (uint32_t place = count; place < slot.count; ++place) reg.again.push_back(place);
    for (size_t k = 0; k < reg.again.size(); ++k) {
        const std::unordered_map<uint32_t, BrickRange>::iterator had = slot.changed.find(reg.again[k]);
        if (had != slot.changed.end()) {
            old.mats.push_back(had->second);
            dropped += had->second.units;
            slot.changed.erase(had);
        }
        if (k >= made.bricks.size()) continue;
        const BrickRange mine{at + made.matAt[k], made.matAt[k + 1] - made.matAt[k]};
        made.bricks[k].data = uint32_t(mine.at);
        if (made.infos[k].detailOffset != BRICK_NO_DETAIL) made.infos[k].detailOffset += uint32_t(mine.at);
        if (mine.units > 0) slot.changed.emplace(reg.again[k], mine);
    }
    aimBrickDetails(made);
    if (!old.mats.empty()) brickRetired.push_back(BrickRetired{pendingTicket(), std::move(old)});
    slot.count = count;
    const uint64_t bytes = slot.bytes + words * sizeof(uint32_t) - dropped * sizeof(uint32_t);
    brickLoadedBytes += bytes - slot.bytes;
    slot.bytes = bytes;
    edit.places = std::exchange(reg.again, {});
    return true;
}

void addBrickCopies(const BrickEdit& edit, std::vector<BrickCopy>& copies) const {
    const BrickLevel& made = edit.made;
    const BrickRange& bricks = brickSlots[size_t(edit.region) * BRICK_LEVELS].bricks;
    const BrickPool::Bank& bank = brickPool.bankOf(bricks.at);
    for (size_t from = 0, to; from < made.bricks.size(); from = to) {
        for (to = from + 1; to < made.bricks.size() && edit.places[to] == edit.places[to - 1] + 1; ++to) {}
        const VkDeviceSize place = bricks.at - bank.base + edit.places[from];
        copies.push_back({bank.buffers[0].buffer, place * sizeof(GPUBrick), &made.bricks[from], (to - from) * sizeof(GPUBrick)});
        copies.push_back({bank.buffers[1].buffer, place * sizeof(GPUBrickInfo), &made.infos[from], (to - from) * sizeof(GPUBrickInfo)});
    }
    if (edit.words.units == 0) return;
    const BrickPool::Bank& mats = brickMatPool.bankOf(edit.words.at);
    copies.push_back({mats.buffers[0].buffer, (edit.words.at - mats.base) * sizeof(uint32_t), made.matWords.data(), edit.words.units * sizeof(uint32_t)});
}

std::vector<uint32_t> editBrickRegions(const BrickWorld& world, BrickGPUData& g, const std::vector<uint32_t>& regions) {
    std::vector<BrickEdit> edits(regions.size());
    #pragma omp parallel for schedule(dynamic, 1) if (regions.size() >= size_t(omp_get_max_threads()))
    for (size_t e = 0; e < edits.size(); ++e) {
        edits[e].region = regions[e];
        makeBrickEdit(world, g, edits[e]);
    }
    std::vector<uint32_t> left;
    std::vector<const BrickEdit*> placed;
    std::vector<BrickSlot*> slots;
    std::vector<BrickCopy> copies;
    uint32_t boxes = 0;
    for (BrickEdit& edit : edits) {
        if (!placeBrickEdit(g, edit)) {
            left.push_back(edit.region);
            continue;
        }
        placed.push_back(&edit);
        slots.push_back(&brickSlots[size_t(edit.region) * BRICK_LEVELS]);
        boxes += uint32_t(edit.boxes.size());
    }
    if (placed.empty()) return left;
    ensureBrickBoxes(boxes);
    VkDeviceSize at = 0;
    for (const BrickEdit* edit : placed) {
        addBrickCopies(*edit, copies);
        copies.push_back({brickAabbs, at, edit->boxes.data(), edit->boxes.size() * sizeof(GPUAabb)});
        at += edit->boxes.size() * sizeof(GPUAabb);
    }
    uploadBrickRegions(copies);
    std::vector<const BrickLevel*> made;
    for (const BrickEdit* edit : placed) made.push_back(&edit->made);
    uploadBrickDetails(made);
    for (size_t k = buildBrickBlases(slots, getBufferDeviceAddress(brickAabbs)); k < slots.size(); ++k) left.push_back(placed[k]->region);
    brickTlasDirty = true;
    return left;
}

void uploadBricksDirty(const BrickWorld& world, BrickGPUData& g, const std::vector<uint32_t>& regions) {
    trackBrickRegions(g.regions.size());
    std::vector<uint32_t> edited;
    std::vector<size_t> again;
    for (uint32_t r : regions) {
        BrickRegion& reg = g.regions[r];
        const size_t slot = size_t(r) * BRICK_LEVELS;
        reg.farStale = !reg.members.empty();
        reg.quietFor = 0;
        reg.blank = 0;
        for (uint32_t level = 0; level < BRICK_STREAMED; ++level) forgetKeptLevel(slot + level);
        for (uint32_t level = 1; level < BRICK_STREAMED; ++level) dropBrickSlot(slot + level);
        if (reg.members.empty()) {
            reg.hasFar = false;
            for (uint32_t level = 0; level < BRICK_LEVELS; ++level) dropBrickSlot(slot + level);
        } else if (brickSlots[slot].loaded && reg.inOrder && reg.again.size() < reg.members.size() / 4) {
            edited.push_back(r);
        } else if (brickSlots[slot].loaded || !reg.streams()) {
            again.push_back(slot);
        }
    }
    for (uint32_t r : editBrickRegions(world, g, edited)) again.push_back(size_t(r) * BRICK_LEVELS);
    if (loadBrickSlots(world, g, again) < again.size()) loadLastingLevels(world, g, regions);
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
        ranges[k].primitiveCount = slot.count;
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
        boxAt += slot.count;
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

uint64_t automaticBrickBudget() const {
    const uint64_t all = gpuMemoryBytes(), share = all / 4 * 3, spare = all / 16;
    if (!knowsMemoryBudget) return share;
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
    VkPhysicalDeviceMemoryProperties2 memory{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, &budget};
    vkGetPhysicalDeviceMemoryProperties2(primaryDevice, &memory);
    for (uint32_t i = 0; i < memory.memoryProperties.memoryHeapCount; ++i) {
        const VkMemoryHeap& heap = memory.memoryProperties.memoryHeaps[i];
        if (!(heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) || heap.size != all) continue;
        const uint64_t mine = brickPoolBytes(), others = budget.heapUsage[i] - std::min<uint64_t>(budget.heapUsage[i], mine) + spare;
        return std::min(share, budget.heapBudget[i] - std::min<uint64_t>(budget.heapBudget[i], others));
    }
    return share;
}

bool brickCanWait(const BrickRegion& reg, float distance) const {
    const uint32_t shown = brickRegionLevel[reg.index];
    if (!brickSlots[size_t(reg.index) * BRICK_LEVELS + shown].loaded) return false;
    return shown < reg.wants || reg.brickSize / float(BRICK_DIM) * float(BRICK_SPANS[shown]) <= 2.0f * distance * brickParams.lodPixelAngle;
}

///@brief Chooses each region's level of detail, loads what that needs and unloads what is in the way
///@param minDistance Regions nearer than this draw in full while memory lasts
///@param budgetBytes Memory for bricks; 0 for automatic, otherwise it replaces minDistance
///@param loadBytes Most to start loading per call, 0 to load all that is needed before returning
///@param ahead Where the camera will be soon: what is needed there loads next
void selectBrickRegions(const BrickWorld& world, BrickGPUData& g, const Vec3& camPos, const Vec3& ahead, float minDistance, uint64_t budgetBytes, uint64_t loadBytes) {
    if (g.regions.empty()) return;
    struct Need {
        float distance;
        uint32_t region;
        uint32_t level;

        bool operator<(const Need& o) const { return distance < o.distance; }
    };
    freeRetiredBricks();
    std::vector<uint32_t> hurry = advanceBrickLoads(g);
    const float pixelAngle = brickParams.lodPixelAngle;
    const bool enabled = brickParams.lodMaxLevel > 0 && pixelAngle > 0.0f;
    brickLimit = budgetBytes > 0 ? budgetBytes : automaticBrickBudget();
    trimBrickPools();
    brickFitLowered = false;
    const uint64_t budget = uint64_t(double(brickLimit) * brickFit), budgetForNew = budget - budget / 32;
    const float fullTo = budgetBytes > 0 || !enabled ? std::numeric_limits<float>::infinity() : minDistance;

    std::vector<float> dist(brickRegionLevel.size());
    std::vector<uint8_t> wanted(brickRegionLevel.size(), uint8_t(BRICK_STREAMED)), soon(brickRegionLevel.size(), uint8_t(BRICK_STREAMED));
    std::vector<Need> needs, later, missing, early;
    uint64_t planned = 0;
    for (uint32_t r = 0; r < brickRegionLevel.size(); ++r) {
        BrickRegion& reg = g.regions[r];
        reg.waiting = false;
        dist[r] = reg.box.exteriorDistance(reg.view.toLocal(camPos));
        for (uint32_t level = BRICK_STREAMED; level < BRICK_LEVELS; ++level) planned += brickSlots[size_t(r) * BRICK_LEVELS + level].bytes;
        if (!reg.streams()) {
            wanted[r] = 0u;
            planned += brickSlots[size_t(r) * BRICK_LEVELS].bytes;
            continue;
        }
        const float next = reg.box.exteriorDistance(reg.view.toLocal(ahead));
        const uint32_t level = brickLevelAt(reg, dist[r], fullTo, pixelAngle), then = brickLevelAt(reg, next, fullTo, pixelAngle);
        if (level < BRICK_STREAMED) needs.push_back({dist[r], r, level});
        if (then < level) later.push_back({next, r, then});
    }
    std::sort(needs.begin(), needs.end());
    std::sort(later.begin(), later.end());
    brickFullDetailDistance = fullTo;
    uint32_t finest = 0;
    for (const Need& n : needs) {
        BrickRegion& reg = g.regions[n.region];
        uint32_t level = brickSlots[size_t(n.region) * BRICK_LEVELS + n.level].loaded ? n.level : std::max(n.level, finest);
        uint64_t bytes = 0;
        for (; level < BRICK_STREAMED; ++level) {
            bytes = brickLevelBytes(g, n.region, level);
            const bool loaded = brickSlots[size_t(n.region) * BRICK_LEVELS + level].loaded;
            if (!((reg.blank >> level) & 1u) && planned + bytes <= (loaded ? budget : budgetForNew)) break;
        }
        if (level > n.level) {
            finest = std::max(finest, level);
            if (n.level == 0) brickFullDetailDistance = std::min(brickFullDetailDistance, n.distance);
        }
        if (level == BRICK_STREAMED) continue;
        planned += bytes;
        wanted[n.region] = uint8_t(level);
        reg.wants = uint8_t(level);
        reg.waiting = !brickSlots[size_t(n.region) * BRICK_LEVELS + level].loaded;
        if (reg.waiting && (reg.away.empty() || isKept(reg, level))) missing.push_back({n.distance, n.region, level});
    }
    for (const Need& n : later) {
        if (n.level >= wanted[n.region]) continue;
        planned += brickLevelBytes(g, n.region, n.level);
        if (planned > budgetForNew) break;
        soon[n.region] = uint8_t(n.level);
        if (!brickSlots[size_t(n.region) * BRICK_LEVELS + n.level].loaded && g.regions[n.region].away.empty()) early.push_back(n);
    }

    constexpr uint64_t KEPT_PER_FRAME = 64ull << 20;
    uint64_t again = 0;
    std::vector<Need> now;
    std::vector<uint32_t> kept;
    for (const Need& n : missing) {
        const BrickRegion& reg = g.regions[n.region];
        const bool canWait = loadBytes > 0 || brickCanWait(reg, n.distance);
        if (!isKept(reg, n.level) || (again > 0 && canWait && again > (loadBytes > 0 ? loadBytes : KEPT_PER_FRAME))) {
            if (reg.away.empty()) (loadBytes == 0 && canWait ? early : now).push_back(n);
            continue;
        }
        again += brickLevelBytes(g, n.region, n.level);
        kept.push_back(n.region);
    }
    missing.swap(now);
    if (loadBytes == 0) {
        for (const Need& n : missing)
            while (isBrickLoading(n.region)) {
                for (std::unique_ptr<BrickLoad>& load : brickLoads) waitForBrickLoad(*load);
                settleBrickCopies();
                advanceBrickLoads(g);
            }
        hurry.clear();
        for (const Need& n : missing) hurry.push_back(n.region);
    }
    hurry.insert(hurry.end(), kept.begin(), kept.end());
    constexpr uint32_t QUIET = 120;
    std::vector<uint32_t> outdated;
    for (uint32_t r = 0; r < brickRegionLevel.size(); ++r) {
        BrickRegion& reg = g.regions[r];
        reg.quietFor += reg.farStale;
        const bool shown = reg.streams() ? !(wanted[r] < BRICK_STREAMED && brickSlots[size_t(r) * BRICK_LEVELS + wanted[r]].loaded) : enabled && dist[r] > minDistance;
        if (reg.farStale && (shown || (loadBytes > 0 && reg.quietFor > QUIET)) && reg.away.empty() && !reg.members.empty()) outdated.push_back(r);
    }
    if (loadBytes == 0) loadLastingLevels(world, g, outdated);
    std::vector<size_t> load;
    std::vector<Need> start;
    uint64_t loading = 0;
    for (uint32_t r : hurry) {
        const size_t index = size_t(r) * BRICK_LEVELS + wanted[r];
        if (wanted[r] == BRICK_STREAMED || brickSlots[index].loaded || !(g.regions[r].away.empty() || isKept(g.regions[r], wanted[r]))) continue;
        loading += brickLevelBytes(g, r, wanted[r]);
        load.push_back(index);
    }
    uint64_t sent = 0;
    if (loadBytes > 0) early.insert(early.begin(), missing.begin(), missing.end());
    for (const Need& n : early) {
        if (brickLoads.size() + start.size() >= BRICK_LOADS || start.size() >= BRICK_LOAD_STARTS) break;
        if (isBrickLoading(n.region) || std::find(load.begin(), load.end(), size_t(n.region) * BRICK_LEVELS + wanted[n.region]) != load.end()) continue;
        const uint64_t bytes = brickLevelBytes(g, n.region, n.level);
        if (loadBytes > 0 && sent > 0 && sent + bytes > loadBytes) break;
        sent += bytes;
        start.push_back(n);
    }
    for (const std::unique_ptr<BrickLoad>& l : brickLoads) loading += l->bytes;
    if (loadBytes == 0)
        for (const Need& n : needs)
            if (g.regions[n.region].waiting && !g.regions[n.region].away.empty()) loading += brickLevelBytes(g, n.region, wanted[n.region]);
    brickSpare.clear();
    if (loading + sent > 0) {
        std::vector<Need> spare;
        for (uint32_t r = 0; r < brickRegionLevel.size(); ++r)
            for (uint32_t level = 0; level < BRICK_STREAMED && g.regions[r].streams(); ++level)
                if (level != wanted[r] && level != soon[r] && !(g.regions[r].waiting && level == brickRegionLevel[r]) && brickSlots[size_t(r) * BRICK_LEVELS + level].loaded) spare.push_back({dist[r], r, level});
        std::sort(spare.begin(), spare.end());
        for (const Need& n : spare) brickSpare.push_back(size_t(n.region) * BRICK_LEVELS + n.level);
    }
    if (brickLoadedBytes + loading + sent > budget)
        while (brickLoadedBytes + loading + sent > budget - budget / 8 && !brickSpare.empty()) {
            dropBrickSlot(brickSpare.back());
            brickSpare.pop_back();
        }
    loadBrickSlots(world, g, load);
    for (const Need& n : start) startBrickLoad(world, g, n.region, 1u << n.level);
    for (uint32_t r : outdated)
        if (loadBytes > 0 && brickLoads.size() < BRICK_LOADS && !isBrickLoading(r)) startBrickLoad(world, g, r, BRICK_FAR_BITS);
    brickRegionsWaiting = 0;
    for (const Need& n : missing) brickRegionsWaiting += !brickSlots[size_t(n.region) * BRICK_LEVELS + n.level].loaded;

    for (size_t r = 0; r < brickRegionLevel.size(); ++r) {
        const BrickRegion& reg = g.regions[r];
        const BrickSlot* const slots = &brickSlots[r * BRICK_LEVELS];
        uint32_t level = wanted[r];
        if (reg.streams() && level < BRICK_STREAMED) {
            uint32_t other = level;
            while (other > 0 && !slots[other].loaded) --other;
            if (!slots[other].loaded)
                for (other = level; other < BRICK_STREAMED && !slots[other].loaded;) ++other;
            level = other;
        }
        if (level == BRICK_STREAMED && slots[level + 1].loaded && reg.brickSize * float(BRICK_DIM) < dist[r] * pixelAngle) ++level;
        if (brickRegionLevel[r] != level) {
            brickRegionLevel[r] = uint8_t(level);
            brickTlasDirty = true;
        }
    }
    if (brickTlasDirty) buildBrickTlas(g);
}

void writeFastDescriptors() {
    writeSet(fastLayout, frameSet(fastLayout), {
        {0, nodeBuffer}, {1, fastPointBuffer}, {2, outBuffer}, {3, uboBuffer}, {4, skyboxBuffer}, {5, lightBuffer},
        {6, &brickTlas}, {7, adaptiveBuffer}, {8, farViewBuffer},
        {9, VkDescriptorImageInfo{vctSampler, vctSampleView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}},
        {10, vctParamBuf}, {14, brickPalette}, {19, brickFrameBuffer},
        {15, brickParamBuffer}, {16, guideBuffer},
        {17, fogBuffer ? fogBuffer.buffer : brickPalette.buffer},
        {20, finalOutBuffer[frameSlot]}, {21, boltBuffer}, {22, flashBuffer}, {23, guideLayersBuffer}
    });
}
