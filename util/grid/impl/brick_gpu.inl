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
    std::vector<uint32_t> matAt;
    std::vector<uint32_t> matRoom;
    BrickRange as;
    VkAccelerationStructureKHR blas = VK_NULL_HANDLE;
    VkDeviceAddress address = 0;
    uint64_t bytes = 0;
};

struct BrickRetired {
    uint64_t ticket;
    BrickSlot slot;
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
uint32_t brickCount = 0;

std::vector<BrickRegion> brickRegions;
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

///@brief Ensures b holds at least bytes, with room to grow
void ensureBrickBuffer(GpuBuffer& b, VkDeviceSize bytes, VkBufferUsageFlags usage, bool withAddress) {
    usage |= VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (withAddress) usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    bytes = std::max<VkDeviceSize>(bytes, 256);
    if (b.buffer && bytes <= b.capacity) return;
    if (ensureBuffer(b, bytes + bytes / 2, usage)) wfDescStale = true;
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
        if (pool.unitBytes[k] == 0 || ensureBuffer(bank.buffers[k], units * pool.unitBytes[k], pool.usage)) continue;
        for (GpuBuffer& b : bank.buffers) destroyBuffer(b);
        return false;
    }
    return true;
}

///@brief Makes a pool's last bank larger, keeping its contents
bool growBrickBank(BrickPool& pool, uint64_t units) {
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
}

///@brief First brick of a slot in the flattened world
uint32_t slotFirst(size_t index) const { return brickRegions[index / BRICK_LEVELS].first[index % BRICK_LEVELS]; }
uint32_t slotCount(size_t index) const { return brickRegions[index / BRICK_LEVELS].count[index % BRICK_LEVELS]; }

void ensureBrickBoxes(uint32_t boxes) {
    ensureBrickBuffer(brickAabbs, boxes * sizeof(GPUAabb),
                      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
}

///@brief Finds room for a slot's bricks and palette data
bool reserveBrickSlot(const BrickGPUData& g, size_t index) {
    const uint32_t first = slotFirst(index), count = slotCount(index);
    BrickSlot slot;
    slot.bricks = BrickRange{takeBrickRange(brickPool, count), count};
    if (slot.bricks.at == BRICK_NO_SPACE) return false;
    slot.matAt.assign(count, 0u);
    slot.matRoom.assign(count, 0u);
    const uint64_t chunk = std::min<uint64_t>(BRICK_MAT_CHUNK, brickMatPool.bankUnits);
    for (uint32_t from = 0; from < count;) {
        uint32_t words = 0, to = from;
        while (to < count && words + g.matCapacity[first + to] <= chunk) words += g.matCapacity[first + to++];
        if (words > 0) {
            const uint64_t at = takeBrickRange(brickMatPool, words);
            if (at == BRICK_NO_SPACE) {
                freeBrickSlot(slot);
                return false;
            }
            slot.mats.push_back(BrickRange{at, words});
            uint32_t next = uint32_t(at);
            for (uint32_t k = from; k < to; ++k) {
                slot.matAt[k] = next;
                slot.matRoom[k] = g.matCapacity[first + k];
                next += slot.matRoom[k];
            }
            slot.bytes += words * sizeof(uint32_t);
        }
        from = to;
    }
    slot.bytes += count * BRICK_GPU_BYTES;
    brickSlots[index] = std::move(slot);
    return true;
}

///@brief Copies `count` of a slot's bricks from its k-th on, without their palette data
///@param infos Room for their infos, kept until the copies are uploaded
void copyBricks(const BrickGPUData& g, size_t index, uint32_t k, uint32_t count, GPUBrickInfo* infos, std::vector<BrickCopy>& copies) const {
    const BrickSlot& slot = brickSlots[index];
    const uint32_t first = slotFirst(index) + k;
    for (uint32_t i = 0; i < count; ++i) {
        infos[i] = g.infos[first + i];
        if ((g.bricks[first + i].coarse[2] >> BRICK_PAL_SHIFT & 7u) != 0u) infos[i].matWordOffset = slot.matAt[k + i];
        if (infos[i].detailOffset != BRICK_NO_DETAIL) infos[i].detailOffset += slot.matAt[k + i];
    }
    const BrickPool::Bank& bank = brickPool.bankOf(slot.bricks.at);
    const VkDeviceSize at = slot.bricks.at - bank.base + k, occBytes = BRICK_OCC_FINE_WORDS * sizeof(uint32_t);
    copies.push_back({bank.buffers[0].buffer, at * sizeof(GPUBrick), &g.bricks[first], count * sizeof(GPUBrick)});
    copies.push_back({bank.buffers[1].buffer, at * occBytes, &g.occWords[size_t(first) * BRICK_OCC_FINE_WORDS], count * occBytes});
    copies.push_back({bank.buffers[2].buffer, at * sizeof(GPUBrickInfo), infos, count * sizeof(GPUBrickInfo)});
}

///@brief Loads slots: their bricks, palette data and acceleration structures
///@return How many of them fit, from the front of the list
size_t loadBrickSlots(const BrickGPUData& g, const std::vector<size_t>& indices) {
    size_t done = 0;
    while (done < indices.size()) {
        std::vector<size_t> batch;
        VkDeviceSize batchBytes = 0, matBytes = 0;
        uint32_t boxes = 0;
        bool full = false;
        while (done + batch.size() < indices.size() && batchBytes < BRICK_LOAD_BATCH) {
            const size_t index = indices[done + batch.size()];
            if (!reserveBrickSlot(g, index)) {
                full = true;
                break;
            }
            batch.push_back(index);
            batchBytes += brickSlots[index].bytes;
            for (const BrickRange& m : brickSlots[index].mats) matBytes += m.units * sizeof(uint32_t);
            boxes += slotCount(index);
        }
        if (batch.empty()) return done;
        ensureBrickBoxes(boxes);

        std::vector<GPUBrickInfo> infos(boxes);
        std::vector<uint32_t> mats(matBytes / sizeof(uint32_t));
        std::vector<BrickCopy> copies;
        size_t brickAt = 0, matAt = 0;
        for (size_t index : batch) {
            const BrickSlot& slot = brickSlots[index];
            const uint32_t first = slotFirst(index), count = slotCount(index);
            copyBricks(g, index, 0, count, &infos[brickAt], copies);
            copies.push_back({brickAabbs, brickAt * sizeof(GPUAabb), &g.aabbs[first], count * sizeof(GPUAabb)});
            brickAt += count;
            VkDeviceSize from = matAt;
            for (const BrickRange& m : slot.mats) {
                const BrickPool::Bank& bank = brickMatPool.bankOf(m.at);
                copies.push_back({bank.buffers[0].buffer, (m.at - bank.base) * sizeof(uint32_t), &mats[from], m.units * sizeof(uint32_t)});
                from += m.units;
            }
            for (uint32_t k = 0; k < count; ++k) {
                if (g.matSize[first + k] > 0) std::memcpy(&mats[matAt], &g.matWords[g.matSlot[first + k]], g.matSize[first + k] * sizeof(uint32_t));
                matAt += slot.matRoom[k];
            }
        }
        uploadBrickRegions(copies);
        const size_t built = buildBrickBlases(batch);
        for (size_t b = built; b < batch.size(); ++b) freeBrickSlot(brickSlots[batch[b]]);
        for (size_t b = 0; b < built; ++b) {
            BrickSlot& slot = brickSlots[batch[b]];
            slot.loaded = true;
            slot.bytes += slot.as.units * BRICK_AS_ALIGN;
            brickLoadedBytes += slot.bytes;
        }
        done += built;
        brickTlasDirty = true;
        if (full || built < batch.size()) return done;
        if (done < indices.size()) finish();
    }
    return done;
}

///@brief Replaces the brick world on the GPU: far bricks and moving objects load at once, the
///       rest as selectBrickRegions asks for it
///@param budgetBytes Memory for bricks, 0 for automatic
void uploadBricksFull(const BrickGPUData& g, uint64_t budgetBytes) {
    initBrickBuffers();
    finish();
    for (BrickSlot& slot : brickSlots) freeBrickSlot(slot);
    for (BrickRetired& r : brickRetired) freeBrickSlot(r.slot);
    brickRetired.clear();
    brickLoadedBytes = 0;
    brickRegions = g.regions;
    brickRegionLevel.assign(brickRegions.size(), 0u);
    brickSlots.assign(brickRegions.size() * BRICK_LEVELS, BrickSlot{});
    brickCount = static_cast<uint32_t>(g.bricks.size());
    brickTlasDirty = true;
    if (g.bricks.empty()) return;

    const uint64_t matWords = std::accumulate(g.matCapacity.begin(), g.matCapacity.end(), uint64_t(0));
    const double bytes = double(g.bricks.size() * BRICK_GPU_BYTES + matWords * sizeof(uint32_t));
    const double share = std::min(1.125, double(budgetBytes > 0 ? budgetBytes : automaticBrickBudget()) / bytes);
    sizeBrickPool(brickPool, uint64_t(double(g.bricks.size()) * share) + 1);
    sizeBrickPool(brickMatPool, uint64_t(double(matWords) * share) + 1);

    const VkBufferUsageFlags storage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    ensureBrickBuffer(brickPalette, g.palette.size() * sizeof(GPUPaletteEntry), storage, false);
    uploadBrickPalette(g);
    brickParams.voxelSize = g.voxelSize;
    brickParams.brickCount = brickCount;
    writeBrickParams();

    std::vector<size_t> always;
    for (size_t index = 0; index < brickSlots.size(); ++index) {
        const bool needed = index % BRICK_LEVELS > 0 || !brickRegions[index / BRICK_LEVELS].streams();
        if (needed && slotCount(index) > 0) always.push_back(index);
    }
    const size_t loaded = loadBrickSlots(g, always);
    if (loaded < always.size())
        std::cerr << "GPU memory full: " << always.size() - loaded << " brick regions have no far detail" << std::endl;
}

///@brief The slot holding a brick, by its index in the flattened world
size_t brickSlotOf(uint32_t brick) const {
    uint32_t lo = 0, hi = uint32_t(brickRegions.size());
    while (hi - lo > 1) {
        const uint32_t mid = (lo + hi) / 2;
        if (brickRegions[mid].first[0] <= brick) lo = mid;
        else hi = mid;
    }
    uint32_t level = 0;
    while (level < BRICK_FAR_LEVELS && brick >= brickRegions[lo].first[level] + brickRegions[lo].count[level]) ++level;
    return size_t(lo) * BRICK_LEVELS + level;
}

void uploadBrickPalette(const BrickGPUData& g) {
    uploadBrickRegions({{brickPalette, 0, g.palette.data(), g.palette.size() * sizeof(GPUPaletteEntry)}});
}

///@brief Uploads the bricks listed in touched (from brickFlattenDirty), where loaded
void uploadBricksDirty(const BrickGPUData& g, const std::vector<uint32_t>& touched, bool boxGrew) {
    if (!brickInitialized || touched.empty()) return;
    if (g.bricks.size() != brickCount) {
        uploadBricksFull(g, 0);
        return;
    }
    std::map<size_t, bool> slots;
    std::vector<GPUBrickInfo> infos(touched.size());
    std::vector<BrickCopy> copies;
    copies.reserve(touched.size() * 4);
    for (size_t t = 0; t < touched.size(); ++t) {
        const uint32_t i = touched[t];
        const size_t index = brickSlotOf(i);
        const BrickSlot& slot = brickSlots[index];
        if (!slot.loaded) continue;
        const uint32_t k = i - slotFirst(index);
        bool& outgrown = slots[index];
        if (g.matSize[i] > slot.matRoom[k]) outgrown = true;
        if (outgrown) continue;
        copyBricks(g, index, k, 1, &infos[t], copies);
        if (g.matSize[i] > 0) {
            const BrickPool::Bank& matBank = brickMatPool.bankOf(slot.matAt[k]);
            copies.push_back({matBank.buffers[0].buffer, (slot.matAt[k] - matBank.base) * sizeof(uint32_t),
                              &g.matWords[g.matSlot[i]], g.matSize[i] * sizeof(uint32_t)});
        }
    }
    std::vector<size_t> reload, rebuild;
    for (const std::pair<const size_t, bool>& s : slots) (s.second ? reload : rebuild).push_back(s.first);
    uint32_t boxes = 0;
    if (boxGrew) {
        for (size_t index : rebuild) boxes += slotCount(index);
        ensureBrickBoxes(boxes);
        boxes = 0;
        for (size_t index : rebuild) {
            const uint32_t count = slotCount(index);
            copies.push_back({brickAabbs, boxes * sizeof(GPUAabb), &g.aabbs[slotFirst(index)], count * sizeof(GPUAabb)});
            boxes += count;
        }
    }
    uploadBrickRegions(copies);
    if (boxes > 0) {
        buildBrickBlases(rebuild);
        brickTlasDirty = true;
    }
    if (!reload.empty()) {
        for (size_t index : reload) dropBrickSlot(index);
        loadBrickSlots(g, reload);
    }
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

///@brief Builds the acceleration structures of slots whose boxes lie in brickAabbs, one slot after
///       another. A slot that already has one is rebuilt in place
///@return How many got one, from the front of the list
size_t buildBrickBlases(const std::vector<size_t>& indices) {
    std::vector<VkAccelerationStructureGeometryKHR> geoms(indices.size(), {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR});
    std::vector<VkAccelerationStructureBuildGeometryInfoKHR> builds(indices.size(), {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR});
    std::vector<VkAccelerationStructureBuildRangeInfoKHR> ranges(indices.size());
    std::vector<const VkAccelerationStructureBuildRangeInfoKHR*> rangePtrs(indices.size());
    std::vector<VkDeviceSize> scratchAt(indices.size());
    const VkDeviceAddress boxes = getBufferDeviceAddress(brickAabbs);
    VkDeviceSize boxAt = 0, scratch = 0;
    size_t built = 0;
    for (; built < indices.size(); ++built) {
        const size_t k = built;
        BrickSlot& slot = brickSlots[indices[k]];
        const uint32_t count = slotCount(indices[k]);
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
    std::vector<GPUFrame> frames(g.regions.size() + 1);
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
    instances.reserve(brickRegions.size());
    for (size_t r = 0; r < brickRegions.size(); ++r) {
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
///@param loadBytes Most to load per call, 0 for no limit
void selectBrickRegions(const BrickGPUData& g, const Vec3& camPos, float minDistance, uint64_t budgetBytes, uint64_t loadBytes) {
    if (brickRegions.empty()) return;
    freeRetiredBricks();
    const float pixelAngle = brickParams.lodPixelAngle;
    const bool enabled = brickParams.lodMaxLevel > 0 && pixelAngle > 0.0f;
    const uint64_t budget = budgetBytes > 0 ? budgetBytes : automaticBrickBudget();
    const uint64_t asPerBrick = brickAsBoxes > 0 ? brickAsBytes / brickAsBoxes : 0;

    std::vector<float> dist(brickRegions.size());
    std::vector<uint8_t> wanted(brickRegions.size(), 0u);
    std::vector<std::pair<float, uint32_t>> order;
    uint64_t planned = 0;
    for (size_t r = 0; r < brickRegions.size(); ++r) {
        const BrickRegion& reg = g.regions[r];
        dist[r] = reg.box.exteriorDistance(reg.view.toLocal(camPos));
        for (uint32_t level = reg.streams() ? 1 : 0; level < BRICK_LEVELS; ++level) planned += brickSlots[r * BRICK_LEVELS + level].bytes;
        const bool finer = budgetBytes > 0 || !enabled || dist[r] <= minDistance || reg.brickSize >= dist[r] * pixelAngle;
        if (reg.streams() && finer) order.push_back({dist[r], uint32_t(r)});
    }
    std::sort(order.begin(), order.end());
    brickFullDetailDistance = budgetBytes > 0 ? std::numeric_limits<float>::infinity() : minDistance;
    std::vector<uint32_t> missing;
    for (const std::pair<float, uint32_t>& o : order) {
        const uint32_t r = o.second;
        const BrickSlot& slot = brickSlots[size_t(r) * BRICK_LEVELS];
        planned += slot.loaded ? slot.bytes : brickRegions[r].fullBytes + brickRegions[r].count[0] * asPerBrick;
        if (planned > budget) {
            brickFullDetailDistance = std::min(brickFullDetailDistance, dist[r]);
            break;
        }
        wanted[r] = 1u;
        if (!slot.loaded) missing.push_back(r);
    }

    brickRegionsWaiting = 0;
    if (!missing.empty() || brickLoadedBytes > budget) {
        std::vector<std::pair<float, uint32_t>> spare;
        for (uint32_t r = 0; r < brickRegions.size(); ++r)
            if (!wanted[r] && brickSlots[size_t(r) * BRICK_LEVELS].loaded && brickRegions[r].streams()) spare.push_back({dist[r], r});
        std::sort(spare.begin(), spare.end());
        std::vector<size_t> load;
        uint64_t loading = 0;
        for (uint32_t r : missing) {
            const uint64_t bytes = brickRegions[r].fullBytes + brickRegions[r].count[0] * asPerBrick;
            if (loadBytes > 0 && loading > 0 && loading + bytes > loadBytes) break;
            loading += bytes;
            load.push_back(size_t(r) * BRICK_LEVELS);
        }
        while (brickLoadedBytes + loading > budget && !spare.empty()) {
            dropBrickSlot(size_t(spare.back().second) * BRICK_LEVELS);
            spare.pop_back();
        }
        brickRegionsWaiting = uint32_t(missing.size() - loadBrickSlots(g, load));
    }

    for (size_t r = 0; r < brickRegions.size(); ++r) {
        const BrickRegion& reg = brickRegions[r];
        uint8_t level = 0;
        if (reg.streams() && !(wanted[r] && brickSlots[r * BRICK_LEVELS].loaded)) {
            level = 1;
            float cell = reg.brickSize * float(BRICK_DIM);
            while (level < BRICK_FAR_LEVELS && reg.count[level + 1] > 0 && cell < dist[r] * pixelAngle) {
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
