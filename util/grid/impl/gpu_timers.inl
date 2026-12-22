// GPU time per pass, measured with Vulkan timestamp queries; included inside GpuContext.
//
// A pass writes a begin and an end timestamp into whatever command buffer it records,
// however that buffer is later submitted. collectGpuTimers() picks up every pair the GPU has
// finished and records it in FunctionTimer as "<device name>: <label>", next to the CPU timings.
// Pairs that are not done yet stay pending; nothing here waits on the GPU.

static constexpr uint32_t GPU_TIMER_PAIRS = 256;

VkQueryPool gpuTimerPool = VK_NULL_HANDLE;
///@brief Nanoseconds per timestamp tick; 0 when the queue cannot write timestamps
double gpuTickNs = 0.0;
///@brief Row prefix naming this device, so every GPU gets its own rows
std::string gpuTimerPrefix;
uint64_t gpuTimestampMask = ~0ull;
uint32_t gpuTimerNext = 0;
bool gpuTimerBusy[GPU_TIMER_PAIRS] = {};

struct GpuTimerPending {
    const char* label;
    uint32_t pair;
    uint64_t ticket;
};
std::vector<GpuTimerPending> gpuTimerPending;

///@brief Creates the timestamp pool, if this device's queue supports timestamps
void initGpuTimers() {
    if (gpuTimerPool) return;
    uint32_t familyCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(primaryDevice, &familyCount, nullptr);
    std::vector<VkQueueFamilyProperties> families(familyCount);
    vkGetPhysicalDeviceQueueFamilyProperties(primaryDevice, &familyCount, families.data());
    if (queueFamilyIndex >= familyCount) return;
    const uint32_t validBits = families[queueFamilyIndex].timestampValidBits;
    if (validBits == 0) return;
    gpuTimestampMask = validBits >= 64 ? ~0ull : ((1ull << validBits) - 1ull);

    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(primaryDevice, &props);
    gpuTickNs = props.limits.timestampPeriod;
    gpuTimerPrefix = std::string(props.deviceName) + ": ";

    VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    info.queryType = VK_QUERY_TYPE_TIMESTAMP;
    info.queryCount = GPU_TIMER_PAIRS * 2;
    if (vkCreateQueryPool(device, &info, nullptr, &gpuTimerPool) != VK_SUCCESS) {
        gpuTimerPool = VK_NULL_HANDLE;
        gpuTickNs = 0.0;
    }
}

///@brief Starts timing a pass inside cmd
///@param cmd Command buffer the pass is recorded into
///@return Timer handle for gpuTimerEnd, or -1 when timing is unavailable
int gpuTimerBegin(VkCommandBuffer cmd) {
    if (!gpuTimerPool) return -1;
    for (uint32_t tries = 0; tries < GPU_TIMER_PAIRS; ++tries) {
        const uint32_t pair = gpuTimerNext;
        gpuTimerNext = (gpuTimerNext + 1) % GPU_TIMER_PAIRS;
        if (gpuTimerBusy[pair]) continue;
        gpuTimerBusy[pair] = true;
        vkCmdResetQueryPool(cmd, gpuTimerPool, pair * 2, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, gpuTimerPool, pair * 2);
        return int(pair);
    }
    return -1;   // every pair is still waiting to be collected: skip this one
}

///@brief Ends timing a pass; may be recorded in a later command buffer than the begin
///@param cmd Command buffer recording the end of the pass
///@param timer Handle from gpuTimerBegin
///@param label Name the time is recorded under (must outlive collection: use a literal)
void gpuTimerEnd(VkCommandBuffer cmd, int timer, const char* label) {
    if (timer < 0) return;
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, gpuTimerPool, uint32_t(timer) * 2 + 1);
    gpuTimerPending.push_back({label, uint32_t(timer), pendingTicket()});
}

///@brief Records every finished timer pair into FunctionTimer; never waits
void collectGpuTimers() {
    collectGpuStageTimers();
    if (!gpuTimerPool || gpuTimerPending.empty()) return;
    size_t keep = 0;
    for (size_t i = 0; i < gpuTimerPending.size(); ++i) {
        const GpuTimerPending p = gpuTimerPending[i];
        if (p.ticket > lastTicket || !isDone(p.ticket)) {
            gpuTimerPending[keep++] = p;
            continue;
        }
        uint64_t data[4] = {0, 0, 0, 0};   // value, availability, value, availability
        VkResult res = vkGetQueryPoolResults(device, gpuTimerPool, p.pair * 2, 2, sizeof(data), data,
                                             sizeof(uint64_t) * 2,
                                             VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
        const bool ready = (res == VK_SUCCESS || res == VK_NOT_READY) && data[1] != 0 && data[3] != 0;
        if (!ready) {
            gpuTimerPending[keep++] = p;
            continue;
        }
        const uint64_t ticks = ((data[2] & gpuTimestampMask) - (data[0] & gpuTimestampMask)) & gpuTimestampMask;
        FunctionTimer::recordTiming(gpuTimerPrefix + p.label, double(ticks) * gpuTickNs * 1e-9);
        gpuTimerBusy[p.pair] = false;
    }
    gpuTimerPending.resize(keep);
}
static constexpr uint32_t GPU_STAGE_QUERIES = 32768;
static constexpr uint32_t GPU_STAGE_MAX = 16;

VkQueryPool gpuStagePool = VK_NULL_HANDLE;
uint32_t gpuStageNext = 0;

struct GpuStageRun {
    uint32_t first = 0;
    uint32_t capacity = 0;
    uint32_t used = 0;
    uint64_t ticket = 0;
    const char* const* labels = nullptr;
    uint8_t stages[GPU_STAGE_QUERIES / 8];
};
std::vector<GpuStageRun*> gpuStageOpen;
std::vector<GpuStageRun*> gpuStagePending;
std::vector<GpuStageRun*> gpuStageFree;

///@brief True if run r's query block overlaps [first, first + count)
static bool gpuStageOverlaps(const GpuStageRun* r, uint32_t first, uint32_t count) {
    return first < r->first + r->capacity && r->first < first + count;
}

///@brief True if the query block [first, first + count) overlaps a block still in use
bool gpuStageBusy(uint32_t first, uint32_t count) {
    for (const GpuStageRun* r : gpuStageOpen) if (gpuStageOverlaps(r, first, count)) return true;
    for (const GpuStageRun* r : gpuStagePending) if (gpuStageOverlaps(r, first, count)) return true;
    return false;
}

///@brief Starts a stage-timed run inside cmd
///@param maxMarks Most gpuStageMark calls the run will make
///@return Run handle, or nullptr when timing is unavailable or the pool is full (marks then do nothing)
GpuStageRun* gpuStageBegin(VkCommandBuffer cmd, uint32_t maxMarks) {
    if (!gpuTickNs) return nullptr;
    if (!gpuStagePool) {
        VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        info.queryType = VK_QUERY_TYPE_TIMESTAMP;
        info.queryCount = GPU_STAGE_QUERIES;
        if (vkCreateQueryPool(device, &info, nullptr, &gpuStagePool) != VK_SUCCESS) {
            gpuStagePool = VK_NULL_HANDLE;
            return nullptr;
        }
    }
    const uint32_t count = maxMarks + 1;
    if (count > GPU_STAGE_QUERIES / 8) return nullptr;
    uint32_t first = gpuStageNext;
    if (first + count > GPU_STAGE_QUERIES) first = 0;
    if (gpuStageBusy(first, count)) return nullptr;   // skip timing this run rather than wait
    gpuStageNext = first + count;

    GpuStageRun* r;
    if (gpuStageFree.empty()) r = new GpuStageRun();
    else {
        r = gpuStageFree.back();
        gpuStageFree.pop_back();
    }
    r->first = first;
    r->capacity = count;
    r->used = 1;
    r->labels = nullptr;
    vkCmdResetQueryPool(cmd, gpuStagePool, first, count);
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, gpuStagePool, first);
    gpuStageOpen.push_back(r);
    return r;
}

///@brief Marks the end of a pass: the time since the previous mark goes to stage
void gpuStageMark(VkCommandBuffer cmd, GpuStageRun* r, uint32_t stage) {
    if (!r || r->used >= r->capacity) return;
    r->stages[r->used - 1] = uint8_t(stage);
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, gpuStagePool, r->first + r->used);
    ++r->used;
}

///@brief Ends a run; recorded rows are named by labels[stage] (literals: they must outlive collection)
void gpuStageEnd(GpuStageRun* r, const char* const* labels) {
    if (!r) return;
    r->labels = labels;
    r->ticket = pendingTicket();
    gpuStageOpen.erase(std::find(gpuStageOpen.begin(), gpuStageOpen.end(), r));
    gpuStagePending.push_back(r);
}

///@brief Records every finished run; never waits
void collectGpuStageTimers() {
    if (!gpuStagePool) return;
    std::vector<uint64_t> data;
    size_t keep = 0;
    for (size_t i = 0; i < gpuStagePending.size(); ++i) {
        GpuStageRun* r = gpuStagePending[i];
        if (r->ticket > lastTicket || !isDone(r->ticket)) {
            gpuStagePending[keep++] = r;
            continue;
        }
        data.assign(size_t(r->used) * 2, 0);
        VkResult res = vkGetQueryPoolResults(device, gpuStagePool, r->first, r->used, data.size() * sizeof(uint64_t),
                                             data.data(), sizeof(uint64_t) * 2,
                                             VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
        bool ready = (res == VK_SUCCESS || res == VK_NOT_READY);
        for (uint32_t q = 0; ready && q < r->used; ++q) ready = data[q * 2 + 1] != 0;
        if (!ready) {
            gpuStagePending[keep++] = r;
            continue;
        }
        double sum[GPU_STAGE_MAX] = {};
        bool seen[GPU_STAGE_MAX] = {};
        for (uint32_t m = 1; m < r->used; ++m) {
            const uint64_t a = data[(m - 1) * 2] & gpuTimestampMask;
            const uint64_t b = data[m * 2] & gpuTimestampMask;
            const uint32_t s = r->stages[m - 1] % GPU_STAGE_MAX;
            sum[s] += double((b - a) & gpuTimestampMask) * gpuTickNs * 1e-9;
            seen[s] = true;
        }
        for (uint32_t s = 0; s < GPU_STAGE_MAX; ++s) {
            if (seen[s] && r->labels && r->labels[s]) FunctionTimer::recordTiming(gpuTimerPrefix + r->labels[s], sum[s]);
        }
        gpuStageFree.push_back(r);
    }
    gpuStagePending.resize(keep);
}
