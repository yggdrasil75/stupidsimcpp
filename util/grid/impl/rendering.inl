#pragma once
#include <vulkan/vulkan.h>
#include <bitset>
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
    uint32_t chromaticity;
    int objectId;
    uint32_t extent = EXTENT_UNIT;
    uint32_t frame = 0;
    uint32_t pad[3] = {};
};

struct GPUBrick {
    float x;
    float y;
    float z;
    float pitch;
    uint32_t bounds;
    uint32_t coarse[3];
    uint32_t data;
};

struct GPUBrickInfo {
    uint32_t objectId;
    uint32_t paletteOffset;
    uint32_t detailOffset;
    uint32_t frame;
};

static constexpr uint32_t BRICK_SOLID_SHIFT = 18;
static constexpr uint32_t BRICK_BLOCKS_SHIFT = 27;
static constexpr uint32_t BRICK_COUNT_SHIFT = 9;
static constexpr uint32_t BRICK_FAR_SHIFT = 22;
static constexpr uint32_t BRICK_SINGLE_SHIFT = 24;
///@property Palette codes (GPUBrick::coarse): bits per occupied cell 0, 1, 2, 4, 8
static constexpr uint32_t BRICK_PAL_SHIFT = 19;
inline uint32_t brickPaletteBits(uint32_t code) { return code == 0 ? 0u : (1u << (code - 1)); }
inline uint32_t brickPaletteWords(uint32_t code) { 
    return code == 0 ? 0u : std::max(1u, (1u << brickPaletteBits(code)) / 4u);
}
inline uint32_t brickFarLevelOf(const GPUBrick& h) { return (h.coarse[2] >> BRICK_FAR_SHIFT) & 3u; }

static constexpr uint32_t BRICK_LEVELS = 5;
static constexpr uint32_t BRICK_STREAMED = 3;
static constexpr std::array<int32_t, BRICK_LEVELS> BRICK_SPANS{1, 2, 4, 8, 64};
static constexpr std::array<int, 4> BLEND_CELLS{1, 2, 4, 4};
inline uint32_t brickFarMark(uint32_t level) { return level < 2 ? level : level - 1; }
static constexpr uint32_t BRICK_MAX_BANKS = 16;
static constexpr uint32_t BRICK_NO_DETAIL = 0xFFFFFFFFu;
static constexpr uint64_t BRICK_GPU_BYTES = sizeof(GPUBrick) + sizeof(GPUBrickInfo);
static constexpr float BRICK_REGION_VOXELS = 512.0f;
static constexpr float BRICK_REGION_PITCHES = 8.0f;

static constexpr int BRICK_NO_OWNER = std::numeric_limits<int>::max();

///@brief A cube of space, `size` on a side
///@param owner The turned object whose own coordinates it is in, BRICK_NO_OWNER for the world's
struct BrickRegionKey {
    int owner;
    float size;
    int32_t x, y, z;
    bool operator<(const BrickRegionKey& o) const {
        return std::tie(owner, size, x, y, z) < std::tie(o.owner, o.size, o.x, o.y, o.z);
    }
};

struct ViewFrame {
    Eigen::Matrix3f turn = Eigen::Matrix3f::Identity();
    Vec3 at = Vec3::Zero();

    ViewFrame() = default;
    ViewFrame(const Eigen::Matrix3f& turn, const Eigen::Vector3d& corner, const Eigen::Vector3i& viewCell)
        : turn(turn), at((corner - viewCell.cast<double>() * WORLD_CELL).cast<float>()) {}

    bool operator==(const ViewFrame& o) const { return turn == o.turn && at == o.at; }
    Vec3 toView(const Vec3& p) const { return turn * p + at; }
    Vec3 toLocal(const Vec3& p) const { return turn.transpose() * (p - at); }

    Eigen::AlignedBox3f boxToView(const Eigen::AlignedBox3f& box) const {
        const Vec3 center = toView(box.center()), half = turn.cwiseAbs() * (0.5f * box.sizes());
        return Eigen::AlignedBox3f(center - half, center + half);
    }
};

struct alignas(16) GPUFrame {
    float rows[3][4];
    Vec3 offset;
    float turned;
};

struct BrickRegion {
    int owner = BRICK_NO_OWNER;
    WorldPoint offset = WorldPoint::Zero();
    Eigen::Vector3d corner = Eigen::Vector3d::Zero();
    Eigen::Matrix3f turn = Eigen::Matrix3f::Identity();
    ViewFrame view;
    Eigen::AlignedBox3f box;
    float brickSize = 0.0f;
    float size = 0.0f;
    uint64_t fullBytes = 0;
    uint32_t fullBricks = 0;
    bool measured = false;
    uint8_t wants = 0, blank = 0;
    bool hasFar = false;
    bool farStale = false;
    uint32_t quietFor = 0;
    bool stale = false;
    bool inOrder = false;
    std::vector<uint32_t> again;
    bool waiting = false;
    std::vector<std::array<int, 4>> away;
    uint32_t index = 0;
    uint64_t version = 0;
    std::vector<std::pair<int, uint32_t>> members;

    bool streams() const { return hasFar; }
};

struct GPUAabb {
    float minX;
    float minY;
    float minZ;
    float maxX;
    float maxY;
    float maxZ;
};

inline Eigen::AlignedBox3f alignedBox(const GPUAabb& b) {
    return Eigen::AlignedBox3f(Vec3(b.minX, b.minY, b.minZ), Vec3(b.maxX, b.maxY, b.maxZ));
}

struct BrickTable {
    static constexpr uint32_t NONE = UINT32_MAX;
    Eigen::Vector3i low = Eigen::Vector3i::Zero();
    std::vector<uint32_t> keys;
    std::vector<uint32_t> slots = std::vector<uint32_t>(32, NONE);

    uint32_t mask() const { return uint32_t(slots.size() / 2 - 1); }

    uint32_t packed(const Eigen::Vector3i& brick) const {
        const Eigen::Vector3i at = brick - low;
        if ((at.array() < 0).any() || (at.array() > 1022).any()) return NONE;
        return uint32_t(at.x()) | uint32_t(at.y()) << 10 | uint32_t(at.z()) << 20;
    }

    uint32_t slotOf(uint32_t key) const {
        uint32_t h = key * 0x9E3779B1u;
        for (h ^= h >> 16;; ++h) {
            const uint32_t slot = 2 * (h & mask());
            if (slots[slot] == key || slots[slot] == NONE) return slot;
        }
    }

    uint32_t add(uint32_t key) {
        uint32_t slot = slotOf(key);
        if (slots[slot] == key) return slots[slot + 1];
        keys.push_back(key);
        slots[slot] = key;
        slots[slot + 1] = uint32_t(keys.size() - 1);
        if (keys.size() * 4 > slots.size()) {
            slots.assign(slots.size() * 2, NONE);
            for (uint32_t i = 0; i < keys.size(); ++i) {
                slot = slotOf(keys[i]);
                slots[slot] = keys[i];
                slots[slot + 1] = i;
            }
        }
        return uint32_t(keys.size() - 1);
    }
};

struct BrickDetails {
    struct Normals {
        uint32_t table, tableMask, nodes, items, count;
    };
    struct Colors {
        uint32_t table, tableMask, nodes, nodeCount, sources, stride, rounds;
        std::vector<std::array<uint32_t, 4>> kinds;
    };
    std::vector<uint32_t> words;
    std::vector<Normals> normals;
    std::vector<Colors> colors;
    std::vector<std::pair<uint32_t, uint32_t>> targets;
    uint32_t banks = 0;

    template<typename U>
    uint32_t append(const std::vector<U>& data) {
        const uint32_t at = uint32_t(words.size());
        words.resize(at + data.size() * sizeof(U) / sizeof(uint32_t));
        std::memcpy(words.data() + at, data.data(), data.size() * sizeof(U));
        return at;
    }
};

///@brief One level of a region as the GPU gets it. Made when it is loaded and not kept
struct BrickLevel {
    std::vector<GPUBrick> bricks;
    std::vector<GPUBrickInfo> infos;
    std::vector<GPUAabb> aabbs;
    std::vector<uint32_t> matWords;
    ///@property Where each brick's palette data starts, and the end of the last one's
    std::vector<uint32_t> matAt;
    BrickDetails details;

    size_t bytes() const { return bricks.size() * BRICK_GPU_BYTES + matWords.size() * sizeof(uint32_t); }

    size_t bytesInRam() const { return bytes() + aabbs.size() * sizeof(GPUAabb) + (matAt.size() + details.words.size() + 2 * details.targets.size()) * sizeof(uint32_t); }

    void lift() {
        for (const std::pair<uint32_t, uint32_t>& t : details.targets) details.words[t.first] -= infos[t.second].detailOffset;
        for (size_t k = 0; k < bricks.size(); ++k)
            if (infos[k].detailOffset != BRICK_NO_DETAIL) infos[k].detailOffset -= bricks[k].data;
    }
};

static constexpr uint32_t MATERIAL_WORDS = sizeof(GPUMaterial) / sizeof(uint32_t);

struct BrickDetailPush {
    uint64_t job = 0, scratch = 0, out = 0;
    uint32_t outBase = 0, outUnits = 0;
    uint32_t mode = 0, first = 0, count = 0;
    uint32_t table = 0, tableMask = 0, nodes = 0, nodeCount = 0, items = 0, stride = 0;
    uint32_t kind = 0, look = 0, links = 0, near = 0, nearNext = 0;
};

struct BrickPaletteRange {
    uint32_t at = 0;
    uint32_t room = 0;

    uint32_t colorAt(size_t i) const { return at + 2 * uint32_t(i); }
    uint32_t noiseAt(int group) const { return at - 3 * COLOR_GROUPS + uint32_t(group); }
    uint32_t materialAt(uint32_t i) const { return at - 3 * COLOR_GROUPS - (i + 1) * MATERIAL_WORDS; }
};

struct BrickSurroundings {
    static constexpr int BLEND_REACH = 4, SMOOTH_REACH = 2, NO_OBJECT = INT32_MIN;
    struct Cell {
        int object;
        float pitch;
        BrickKey at;

        bool operator==(const Cell& o) const { return object == o.object && pitch == o.pitch && at == o.at; }
    };
    struct CellHash {
        size_t operator()(const Cell& c) const { return BrickKeyHash()(c.at) ^ (std::hash<int>()(c.object) * 0x9E3779B97F4A7C15ull) ^ std::hash<float>()(c.pitch); }
    };
    std::unordered_set<Cell, CellHash> blends;
    std::unordered_set<Cell, CellHash> normals;

    static Cell blendCell(const BrickObject& obj, const BrickKey& k) {
        return Cell{obj.objectId, 0.0f, BrickKey{k.x >> 2, k.y >> 2, k.z >> 2}};
    }

    static Cell normalCell(const BrickObject& obj, const BrickKey& k) {
        const Eigen::Vector3i at = (obj.brickMiddle(k) / double(obj.voxelSize * BRICK_DIM * SMOOTH_REACH)).array().floor().matrix().cast<int>();
        return Cell{obj.turned ? obj.objectId : NO_OBJECT, obj.voxelSize, BrickKey{at.x(), at.y(), at.z()}};
    }

    static void addAround(std::unordered_set<Cell, CellHash>& cells, const Cell& c) {
        for (int n = 0; n < 27; ++n) cells.insert(Cell{c.object, c.pitch, BrickKey{c.at.x + n % 3 - 1, c.at.y + n / 3 % 3 - 1, c.at.z + n / 9 - 1}});
    }

    void add(const BrickObject& obj, bool blended, const BrickKey& k) {
        if (blended) addAround(blends, blendCell(obj, k));
        if (obj.smoothness > 0.0f) addAround(normals, normalCell(obj, k));
    }

    bool reach(const BrickObject& obj, const BrickKey& k) const {
        return (!blends.empty() && blends.contains(blendCell(obj, k))) || (!normals.empty() && obj.smoothness > 0.0f && normals.contains(normalCell(obj, k)));
    }
};

struct BrickGPUData {
    float voxelSize = 0.0f;
    std::vector<uint32_t> palette;
    std::unordered_map<int, BrickPaletteRange> paletteRanges;
    std::map<float, float> regionSizes;
    std::vector<BrickRegion> regions;
    std::map<BrickRegionKey, uint32_t> regionOf;
    ViewFrame lights;
    ///@property The frame of the light voxels, after room for more regions
    uint32_t lightFrame = 0;
    ///@property Left by objects that are gone, for new ones
    std::vector<BrickPaletteRange> sparePalettes;
    std::vector<uint32_t> spareRegions;
    ///@property Regions that lost bricks to them since the last frame
    std::vector<uint32_t> emptied;
    uint64_t versions = 0;
    bool hasNewRegions = false;
    BrickSurroundings touched;
};

inline int32_t brickFloorDiv(int32_t a, int32_t b) {
    return a >= 0 ? a / b : -((-a + b - 1) / b);
}

enum class BlendKind : uint8_t { COLOR = 0, PROPS = 1, ABSORPTION = 2, REFRACTION = 3 };
static constexpr int BLEND_KINDS = 4;

inline Eigen::Vector4f unpackBlend(uint32_t v, BlendKind kind) {
    if (kind == BlendKind::ABSORPTION) return unpackRGB9E5(v).homogeneous();
    if (kind == BlendKind::REFRACTION) return unpackRefraction(v).homogeneous();
    return Eigen::Vector4f(float(v & 0xFFu), float((v >> 8) & 0xFFu), float((v >> 16) & 0xFFu), float(v >> 24)) / 255.0f;
}

inline uint32_t packBlend(const Eigen::Vector4f& v, BlendKind kind) {
    if (kind == BlendKind::ABSORPTION) return packRGB9E5(v.head<3>());
    if (kind == BlendKind::REFRACTION) return packRefraction(v.head<3>());
    return packRGBA8(v);
}

inline uint32_t blendPart(const PaletteEntry& p, const GPUMaterial& m, BlendKind kind) {
    const uint32_t parts[BLEND_KINDS] = {p.colorRGBA8 | 0xFF000000u, m.materialProps, m.absorption, m.refraction};
    return parts[int(kind)];
}

static constexpr uint32_t BLEND_CORNERS = 8;

inline std::array<uint32_t, BLEND_KINDS> brickBlendedGroups(const BrickObject& obj, bool& follows) {
    std::array<uint32_t, BLEND_KINDS> blended{};
    std::array<std::array<int64_t, COLOR_GROUPS>, BLEND_KINDS> one;
    for (std::array<int64_t, COLOR_GROUPS>& o : one) o.fill(-1);
    uint32_t takes = 0u;
    follows = true;
    for (size_t i = 1; i < obj.materialOf.size(); ++i) {
        const PaletteEntry& p = obj.palette[i];
        if (p == PaletteEntry{}) continue;
        follows = follows && materialFollows(p.flags);
        if (colorRoleOf(p.flags) == ColorRole::BLENDED) blended[0] |= 1u << colorGroupOf(p.flags);
        if (materialRoleOf(p.flags) == ColorRole::FIXED) continue;
        const int group = materialGroupOf(p.flags);
        if (materialRoleOf(p.flags) == ColorRole::BLENDED) takes |= 1u << group;
        for (int k = 1; k < BLEND_KINDS; ++k) {
            const uint32_t look = blendPart(p, obj.materials[obj.materialOf[i]], BlendKind(k));
            if (one[k][group] >= 0 && one[k][group] != look) blended[k] |= 1u << group;
            one[k][group] = look;
        }
    }
    for (int k = 1; k < BLEND_KINDS; ++k) blended[k] &= takes;
    return blended;
}

static constexpr uint32_t BRICK_MORE_KINDS = 1u << 24;

inline void brickBlendHeader(uint32_t kinds, std::vector<uint32_t>& words) {
    words.push_back((kinds & 0xFFFFu) << 8 | (kinds >> 16 ? BRICK_MORE_KINDS : 0u));
    if (kinds >> 16) words.push_back(kinds >> 16);
}

struct BlendSet {
    bool material;
    int group;
    std::vector<int> kinds;
};

inline std::vector<BlendSet> brickBlendSets(const BrickObject& obj) {
    bool follows;
    const std::array<uint32_t, BLEND_KINDS> blended = brickBlendedGroups(obj, follows);
    std::vector<BlendSet> sets;
    for (int group = 0; group < COLOR_GROUPS; ++group) {
        BlendSet color{false, group, {}}, material{true, group, {}};
        if ((blended[0] >> group) & 1u) color.kinds.push_back(0);
        for (int k = 1; k < BLEND_KINDS; ++k)
            if ((blended[k] >> group) & 1u) (follows && !color.kinds.empty() ? color : material).kinds.push_back(k);
        if (!color.kinds.empty()) sets.push_back(color);
        if (!material.kinds.empty()) sets.push_back(material);
    }
    return sets;
}

inline std::vector<uint32_t> brickSpreadColors(const BrickObject& obj, const std::vector<uint32_t>& part, const std::vector<uint32_t>& places, uint32_t rounds, BrickDetails& details) {
    constexpr uint32_t HAS_SOURCE = 1u << 30;
    const std::vector<BlendSet> sets = brickBlendSets(obj);
    const size_t inner = places.size();
    std::vector<uint32_t> kinds(inner, 0u);
    BrickTable table;
    table.low.setConstant(INT32_MAX);
    for (uint32_t i : part) table.low = table.low.cwiseMin(Eigen::Vector3i(obj.bricks[i].key.x, obj.bricks[i].key.y, obj.bricks[i].key.z));
    for (uint32_t i : part) table.add(table.packed(Eigen::Vector3i(obj.bricks[i].key.x, obj.bricks[i].key.y, obj.bricks[i].key.z)));
    struct Look {
        uint32_t gives = 0, takes = 0;
        std::array<Eigen::Vector4f, BLEND_KINDS> parts;
    };
    std::vector<Look> looks(obj.palette.size());
    for (size_t p = 1; p < std::min(looks.size(), obj.materialOf.size()); ++p) {
        const PaletteEntry& e = obj.palette[p];
        if (e == PaletteEntry{}) continue;
        for (size_t s = 0; s < sets.size(); ++s) {
            if ((sets[s].material ? materialGroupOf(e.flags) : colorGroupOf(e.flags)) != sets[s].group) continue;
            const ColorRole role = sets[s].material ? materialRoleOf(e.flags) : colorRoleOf(e.flags);
            looks[p].gives |= uint32_t(role == ColorRole::SPREADS) << s;
            looks[p].takes |= uint32_t(role == ColorRole::BLENDED) << s;
        }
        for (int k = 0; k < BLEND_KINDS; ++k) looks[p].parts[k] = unpackBlend(blendPart(e, obj.materials[obj.materialOf[p]], BlendKind(k)), BlendKind(k));
    }
    std::vector<std::vector<uint32_t>> sources(sets.size());
    for (size_t s = 0; s < sets.size(); ++s) sources[s].assign(part.size() * (1 + sets[s].kinds.size()), 0u);
    std::vector<uint32_t> takes(part.size(), 0u);
    #pragma omp parallel for schedule(dynamic, 256)
    for (size_t i = 0; i < part.size(); ++i) {
        const Brick& b = obj.bricks[part[i]];
        std::array<Eigen::Vector4i, BRICK_PALETTE_MAX + 1> sums;
        std::array<uint8_t, BRICK_PALETTE_MAX + 1> used;
        std::bitset<BRICK_PALETTE_MAX + 1> has;
        int count = 0;
        for (int w = 0; w < BRICK_OCC_WORDS; ++w)
            for (uint64_t bits = b.occ[w]; bits != 0u; bits &= bits - 1u) {
                const int cell = std::countr_zero(bits);
                const uint8_t p = b.matAt(w * 64 + cell);
                if (!has[p]) {
                    has[p] = true;
                    sums[p].setZero();
                    used[count++] = p;
                }
                sums[p] += Eigen::Vector4i(cell % BRICK_DIM, cell / BRICK_DIM, w, 1);
            }
        for (int u = 0; u < count; ++u) takes[i] |= looks[used[u]].takes;
        for (size_t s = 0; s < sets.size(); ++s) {
            Eigen::Vector4f at = Eigen::Vector4f::Zero();
            std::array<Eigen::Vector4f, BLEND_KINDS> mean;
            mean.fill(Eigen::Vector4f::Zero());
            for (int u = 0; u < count; ++u) {
                const Look& look = looks[used[u]];
                if (!((look.gives >> s) & 1u)) continue;
                at += sums[used[u]].cast<float>();
                for (int k : sets[s].kinds) mean[k] += look.parts[k] * float(sums[used[u]].w());
            }
            if (at.w() == 0.0f) continue;
            uint32_t* const to = &sources[s][i * (1 + sets[s].kinds.size())];
            const Eigen::Vector3i place = ((at.head<3>() / at.w() + Vec3::Constant(0.5f)) * (1023.0f / BRICK_DIM)).array().round().matrix().cast<int>();
            to[0] = uint32_t(place.x()) | uint32_t(place.y()) << 10 | uint32_t(place.z()) << 20 | HAS_SOURCE;
            for (size_t k = 0; k < sets[s].kinds.size(); ++k) to[1 + k] = packBlend(mean[sets[s].kinds[k]] / at.w(), BlendKind(sets[s].kinds[k]));
        }
    }
    uint32_t any = 0u;
    for (size_t s = 0; s < sets.size(); ++s)
        for (size_t i = 0; i < sources[s].size() && !((any >> s) & 1u); i += 1 + sets[s].kinds.size()) any |= uint32_t(sources[s][i] != 0u) << s;
    for (size_t i = 0; i < inner; ++i)
        for (uint32_t left = takes[i] & any; left != 0u; left &= left - 1u)
            for (int k : sets[std::countr_zero(left)].kinds) kinds[i] |= 1u << (k * COLOR_GROUPS + sets[std::countr_zero(left)].group);
    const uint32_t slots = details.append(table.slots), nodes = details.append(table.keys);
    for (size_t s = 0; s < sets.size(); ++s) {
        BrickDetails::Colors job{slots, table.mask(), nodes, uint32_t(part.size()), 0, uint32_t(1 + sets[s].kinds.size()), rounds, {}};
        for (size_t k = 0; k < sets[s].kinds.size(); ++k) {
            const uint32_t kind = uint32_t(sets[s].kinds[k] * COLOR_GROUPS + sets[s].group), list = uint32_t(details.words.size());
            for (size_t i = 0; i < inner; ++i) {
                if (!((kinds[i] >> kind) & 1u)) continue;
                const uint8_t grain = obj.bricks[part[i]].grain;
                details.words.push_back(uint32_t(i) | uint32_t(grain ? grain : obj.grain) << 24);
                details.targets.push_back({uint32_t(details.words.size()), places[i]});
                details.words.push_back((kinds[i] >> 16 ? 2u : 1u) + BLEND_CORNERS * uint32_t(std::popcount(kinds[i] & ((1u << kind) - 1u))));
            }
            const uint32_t count = (uint32_t(details.words.size()) - list) / 2;
            if (count > 0) job.kinds.push_back({uint32_t(sets[s].kinds[k]), uint32_t(1 + k), list, count});
        }
        if (job.kinds.empty()) continue;
        job.sources = details.append(sources[s]);
        details.colors.push_back(std::move(job));
    }
    return kinds;
}

struct SmoothWindow {
    const BrickObject* lattice;
    Eigen::Vector3i low, high;
    BrickTable table;
    std::vector<std::array<uint64_t, BRICK_OCC_WORDS>> occ;

    SmoothWindow(const BrickObject& obj, const BrickRegion& reg) : lattice(&obj) {
        constexpr int MARGIN = 2;
        const Eigen::Vector3d from = (worldMeters(reg.offset) - obj.start) / double(obj.voxelSize * BRICK_DIM);
        low = from.array().floor().matrix().cast<int>() - Eigen::Vector3i::Constant(MARGIN);
        high = (from.array() + double(reg.size / (obj.voxelSize * BRICK_DIM))).ceil().matrix().cast<int>() + Eigen::Vector3i::Constant(MARGIN);
        table.low = low - Eigen::Vector3i::Constant(MARGIN);
    }

    Eigen::Vector3i cellOf(const BrickObject& obj, const BrickKey& k) const {
        const Eigen::Vector3d shift = (obj.start - lattice->start) / double(lattice->voxelSize);
        return BrickObject::firstCell(k) + shift.array().round().matrix().cast<int>();
    }

    std::array<uint64_t, BRICK_OCC_WORDS>& at(const Eigen::Vector3i& brick) {
        const uint32_t node = table.add(table.packed(brick));
        if (node == occ.size()) occ.push_back({});
        return occ[node];
    }

    void add(const BrickObject& obj, const Brick& b) {
        const Eigen::Vector3i cell = cellOf(obj, b.key),
                              in(cell.x() & 7, cell.y() & 7, cell.z() & 7), brick = (cell - in) / BRICK_DIM;
        if ((brick.array() < low.array()).any() || (brick.array() > high.array()).any()) return;
        if (in.isZero()) {
            std::array<uint64_t, BRICK_OCC_WORDS>& to = at(brick);
            for (int z = 0; z < BRICK_DIM; ++z) to[z] |= b.occ[z];
            return;
        }
        for (int z = 0; z < BRICK_DIM; ++z)
            for (int y = 0; y < BRICK_DIM; ++y) {
                const uint64_t row = (b.occ[z] >> (y * BRICK_DIM) & 0xFFu) << in.x();
                const int toY = y + in.y(), toZ = z + in.z();
                for (int x = 0; x < 2; ++x) {
                    const uint64_t part = row >> (x * BRICK_DIM) & 0xFFu;
                    if (part != 0u) at(brick + Eigen::Vector3i(x, toY >> 3, toZ >> 3))[toZ & 7] |= part << ((toY & 7) * BRICK_DIM);
                }
            }
    }
};

inline std::vector<std::vector<uint32_t>> brickOwnColors(const BrickObject& obj, const std::vector<uint32_t>& bricks) {
    constexpr int KINDS = BLEND_KINDS * COLOR_GROUPS;
    bool follows;
    const std::array<uint32_t, BLEND_KINDS> blended = brickBlendedGroups(obj, follows);
    struct Look {
        uint32_t needs = 0u;
        int color = -1, material = -1;
        std::array<Eigen::Vector4f, BLEND_KINDS> parts;
    };
    std::vector<Look> looks(obj.palette.size());
    for (size_t i = 1; i < std::min(looks.size(), obj.materialOf.size()); ++i) {
        const PaletteEntry& p = obj.palette[i];
        if (p == PaletteEntry{}) continue;
        const int color = colorGroupOf(p.flags), material = materialGroupOf(p.flags);
        for (int k = 0; k < BLEND_KINDS; ++k) {
            const int group = k > 0 ? material : color;
            if ((k > 0 ? materialRoleOf(p.flags) : colorRoleOf(p.flags)) == ColorRole::BLENDED && ((blended[k] >> group) & 1u)) looks[i].needs |= 1u << (k * COLOR_GROUPS + group);
            looks[i].parts[k] = unpackBlend(blendPart(p, obj.materials[obj.materialOf[i]], BlendKind(k)), BlendKind(k));
        }
        if (colorRoleOf(p.flags) == ColorRole::SPREADS) looks[i].color = color;
        if (materialRoleOf(p.flags) == ColorRole::SPREADS) looks[i].material = material;
    }
    struct Means {
        uint32_t has = 0u;
        std::array<Eigen::Vector4f, KINDS> sums;
        std::array<float, KINDS> counts;

        void add(int kind, const Eigen::Vector4f& sum, float count) {
            if (!((has >> kind) & 1u)) {
                sums[kind].setZero();
                counts[kind] = 0.0f;
            }
            has |= 1u << kind;
            sums[kind] += sum;
            counts[kind] += count;
        }
        uint32_t mean(int kind) const { return packBlend(sums[kind] / counts[kind], BlendKind(kind / COLOR_GROUPS)); }
    };
    constexpr std::array<int, 5> WIDER{1, 2, 4, 6, 31};
    std::array<std::unordered_map<BrickKey, Means, BrickKeyHash>, WIDER.size()> cells;
    std::vector<uint32_t> needs(bricks.size(), 0u);
    std::vector<Means> own(bricks.size());
    std::vector<std::vector<uint32_t>> out(bricks.size());
    for (size_t i = 0; i < bricks.size(); ++i) {
        const Brick& b = obj.bricks[bricks[i]];
        std::array<uint16_t, BRICK_PALETTE_MAX + 1> votes{};
        if (b.isPlain()) votes[b.matAt(0)] = b.count;
        else
            for (int w = 0; w < BRICK_OCC_WORDS; ++w)
                for (uint64_t bits = b.occ[w]; bits != 0u; bits &= bits - 1u) ++votes[b.matAt(w * 64 + std::countr_zero(bits))];
        for (size_t p = 1; p < looks.size(); ++p) {
            if (votes[p] == 0) continue;
            needs[i] |= looks[p].needs;
            for (int k = 0; k < BLEND_KINDS; ++k) {
                const int group = k > 0 ? looks[p].material : looks[p].color;
                if (group >= 0) own[i].add(k * COLOR_GROUPS + group, looks[p].parts[k] * float(votes[p]), float(votes[p]));
            }
        }
        for (size_t w = 0; w < WIDER.size(); ++w) {
            const int shift = WIDER[w];
            Means& cell = cells[w][BrickKey{b.key.x >> shift, b.key.y >> shift, b.key.z >> shift}];
            for (uint32_t kinds = own[i].has; kinds != 0u; kinds &= kinds - 1u) cell.add(std::countr_zero(kinds), own[i].sums[std::countr_zero(kinds)], own[i].counts[std::countr_zero(kinds)]);
        }
    }
    for (size_t i = 0; i < bricks.size(); ++i) {
        const BrickKey& k = obj.bricks[bricks[i]].key;
        uint32_t kinds = needs[i] & own[i].has;
        std::vector<uint32_t> means;
        for (uint32_t left = needs[i]; left != 0u; left &= left - 1u) {
            const int kind = std::countr_zero(left);
            if ((own[i].has >> kind) & 1u) {
                means.push_back(own[i].mean(kind));
                continue;
            }
            const Means* cell = nullptr;
            for (size_t w = 0; w < WIDER.size() && !cell; ++w) {
                const Means& wide = cells[w].at(BrickKey{k.x >> WIDER[w], k.y >> WIDER[w], k.z >> WIDER[w]});
                if ((wide.has >> kind) & 1u) cell = &wide;
            }
            if (!cell) continue;
            kinds |= 1u << kind;
            means.push_back(cell->mean(kind));
        }
        if (kinds == 0u) continue;
        brickBlendHeader(kinds, out[i]);
        for (uint32_t mean : means) out[i].insert(out[i].end(), BLEND_CORNERS, mean);
    }
    return out;
}

using BrickColors = std::unordered_map<BrickKey, std::vector<uint32_t>, BrickKeyHash>;

inline BrickColors brickFarColors(const BrickObject& obj, const std::vector<uint32_t>& bricks, size_t inner, const std::vector<std::vector<uint32_t>>& details, uint32_t level) {
    BrickColors colors;
    if (details.empty()) return colors;
    constexpr int KINDS = BLEND_KINDS * COLOR_GROUPS;
    using Sum = Eigen::Matrix<float, 5, 1>;
    using Sums = std::unordered_map<BrickKey, Sum, BrickKeyHash>;
    const int32_t span = BRICK_SPANS[level], cells = BLEND_CELLS[brickFarMark(level)], step = span / cells;
    Sums corners, whole;
    std::unordered_map<BrickKey, uint32_t, BrickKeyHash> kindsOf;
    for (size_t i = 0; i < bricks.size(); ++i) {
        const std::vector<uint32_t>& stored = details[i];
        if (stored.empty()) continue;
        const BrickKey& k = obj.bricks[bricks[i]].key;
        const BrickKey fk{brickFloorDiv(k.x, span), brickFloorDiv(k.y, span), brickFloorDiv(k.z, span)};
        const bool more = (stored[0] & BRICK_MORE_KINDS) != 0u;
        const uint32_t kinds = ((stored[0] >> 8) & 0xFFFFu) | (more ? stored[1] << 16 : 0u);
        if (i < inner) kindsOf[fk] |= kinds;
        size_t at = more ? 2 : 1;
        for (int kind = 0; kind < KINDS; ++kind) {
            if (!((kinds >> kind) & 1u)) continue;
            for (uint32_t c = 0; c < BLEND_CORNERS; ++c, ++at) {
                Sum color;
                color << unpackBlend(stored[at], BlendKind(kind / COLOR_GROUPS)), 1.0f;
                if (i < inner) whole.try_emplace(BrickKey{fk.x, fk.y, fk.z * KINDS + kind}, Sum::Zero()).first->second += color;
                const Eigen::Vector3i p(k.x + int(c & 1), k.y + int((c >> 1) & 1), k.z + int(c >> 2));
                const Eigen::Vector3i cell(brickFloorDiv(p.x(), step), brickFloorDiv(p.y(), step), brickFloorDiv(p.z(), step));
                const Vec3 f = (p - cell * step).cast<float>() / float(step);
                for (int n = 0; n < 8; ++n) {
                    const int x = n & 1, y = (n >> 1) & 1, z = n >> 2;
                    const float weight = (x ? f.x() : 1.0f - f.x()) * (y ? f.y() : 1.0f - f.y()) * (z ? f.z() : 1.0f - f.z());
                    if (weight > 0.0f) corners.try_emplace(BrickKey{cell.x() + x, cell.y() + y, (cell.z() + z) * KINDS + kind}, Sum::Zero()).first->second += color * weight;
                }
            }
        }
    }
    for (const std::pair<const BrickKey, uint32_t>& far : kindsOf) {
        const BrickKey& k = far.first;
        std::vector<uint32_t>& words = colors[k];
        brickBlendHeader(far.second, words);
        for (int kind = 0; kind < KINDS; ++kind) {
            if (!((far.second >> kind) & 1u)) continue;
            const Sum& all = whole.at(BrickKey{k.x, k.y, k.z * KINDS + kind});
            for (int z = 0; z <= cells; ++z)
                for (int y = 0; y <= cells; ++y)
                    for (int x = 0; x <= cells; ++x) {
                        const Sums::const_iterator at = corners.find(BrickKey{k.x * cells + x, k.y * cells + y, (k.z * cells + z) * KINDS + kind});
                        const Sum& v = at == corners.end() ? all : at->second;
                        words.push_back(packBlend(Eigen::Vector4f(v.head<4>() / v[4]), BlendKind(kind / COLOR_GROUPS)));
                    }
        }
    }
    return colors;
}

inline bool sameSmoothBody(const BrickObject& a, const BrickObject& b) {
    if ((a.turned || b.turned) && &a != &b) return false;
    return b.smoothness > 0.0f && std::abs(a.voxelSize - b.voxelSize) < 1e-3f * a.voxelSize;
}

///@brief Writes a brick's occupancy words (level 0, then the coarse levels) and works out each
///       occupied coarse cell's palette entry (the one most of its voxels use)
///@param occOut BRICK_OCC_STRIDE words of occupancy bits
///@param coarse Receives the palette entry of every coarse cell, at BRICK_LOD_BYTE_BASE[level] - 512 + cell
inline void brickWriteOcc(const Brick& b, uint32_t* occOut, uint8_t coarse[73]) {
    std::memset(occOut, 0, BRICK_OCC_STRIDE * sizeof(uint32_t));
    for (uint32_t w = 0; w < BRICK_OCC_WORDS; ++w) {
        occOut[w * 2] = static_cast<uint32_t>(b.occ[w] & 0xFFFFFFFFull);
        occOut[w * 2 + 1] = static_cast<uint32_t>(b.occ[w] >> 32);
    }
    uint32_t& occL1lo = occOut[BRICK_OCC_WORDS * 2];
    uint32_t& occL1hi = occOut[BRICK_OCC_WORDS * 2 + 1];
    uint32_t& occL23 = occOut[BRICK_OCC_WORDS * 2 + 2];   // bits 0..7 level 2, bit 8 level 3
    uint16_t counts[256] = {};
    for (uint32_t level = 1; level <= BRICK_LOD_LEVELS; ++level) {
        const int dim = BRICK_DIM >> level;
        const int span = 1 << level;
        for (int cz = 0; cz < dim; ++cz)
        for (int cy = 0; cy < dim; ++cy)
        for (int cx = 0; cx < dim; ++cx) {
            uint8_t best = BRICK_EMPTY, met[BRICK_VOXELS];
            uint16_t bestCount = 0;
            int found = 0;
            for (int z = cz * span; z < (cz + 1) * span; ++z)
            for (int y = cy * span; y < (cy + 1) * span; ++y)
            for (int x = cx * span; x < (cx + 1) * span; ++x) {
                if (!b.get(x, y, z)) continue;
                const uint8_t p = b.matAt(x, y, z);
                met[found++] = p;
                if (++counts[p] > bestCount) { bestCount = counts[p]; best = p; }
            }
            for (int i = 0; i < found; ++i) counts[met[i]] = 0;
            const uint32_t cell = uint32_t(cx + cy * dim + cz * dim * dim);
            coarse[BRICK_LOD_BYTE_BASE[level] - BRICK_VOXELS + cell] = best;
            if (bestCount == 0) continue;
            if (level == 1) (cell < 32 ? occL1lo : occL1hi) |= 1u << (cell & 31);
            else if (level == 2) occL23 |= 1u << cell;
            else occL23 |= 1u << 8;
        }
    }
}

///@brief Encodes a brick's voxels: a byte for each occupied 2x2x2 cell, then the palette entry of each voxel and occupied coarse cell
///@param occ The brick's occupancy words (brickWriteOcc)
///@param coarse The coarse cells' entries (brickWriteOcc)
///@param words Receives the data
///@param single Receives the one entry it uses when the code is 0
///@return The palette code (bits per index: 0, 1, 2, 4, 8 for codes 0..4)
inline uint32_t brickEncodePalette(const Brick& b, const uint32_t* occ, const uint8_t coarse[73],
                                   std::vector<uint32_t>& words, uint32_t& single) {
    words.clear();
    uint8_t cells[BRICK_VOXELS + 73];
    uint32_t n = 0, masks = 0;
    for (int c = 0; c < 64; ++c) {
        if (!((occ[BRICK_OCC_WORDS * 2 + (c >> 5)] >> (c & 31)) & 1u)) continue;
        if (masks % 4 == 0) words.push_back(0u);
        for (int k = 0; k < 8; ++k) {
            const int x = c % 4 * 2 + (k & 1), y = c / 4 % 4 * 2 + (k >> 1 & 1), z = c / 16 * 2 + (k >> 2);
            if (!b.get(x, y, z)) continue;
            words.back() |= 1u << (masks % 4 * 8 + k);
            cells[n++] = b.matAt(x, y, z);
        }
        ++masks;
    }
    for (uint32_t level = 1; level <= BRICK_LOD_LEVELS; ++level) {
        const uint32_t dim = BRICK_DIM >> level;
        for (uint32_t c = 0; c < dim * dim * dim; ++c) {
            bool occupied;
            if (level == 1) occupied = (occ[BRICK_OCC_WORDS * 2 + (c >> 5)] >> (c & 31)) & 1u;
            else if (level == 2) occupied = (occ[BRICK_OCC_WORDS * 2 + 2] >> c) & 1u;
            else occupied = (occ[BRICK_OCC_WORDS * 2 + 2] >> 8) & 1u;
            if (occupied) cells[n++] = coarse[BRICK_LOD_BYTE_BASE[level] - BRICK_VOXELS + c];
        }
    }
    int16_t local[256];
    std::fill(local, local + 256, int16_t(-1));
    uint8_t used[256];
    uint32_t k = 0;
    for (uint32_t i = 0; i < n; ++i) {
        if (local[cells[i]] >= 0) continue;
        local[cells[i]] = int16_t(k);
        used[k++] = cells[i];
    }
    single = k ? used[0] : 0u;
    if (k <= 1) return 0;
    const uint32_t code = k <= 2 ? 1u : (k <= 4 ? 2u : (k <= 16 ? 3u : 4u));
    const uint32_t bits = brickPaletteBits(code);
    const uint32_t paletteWords = brickPaletteWords(code);
    const uint32_t start = uint32_t(words.size());
    words.resize(start + paletteWords + (n * bits + 31) / 32, 0u);
    for (uint32_t i = 0; i < k; ++i) words[start + (i >> 2)] |= uint32_t(used[i]) << ((i & 3) * 8);
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t bit = i * bits;
        words[start + paletteWords + (bit >> 5)] |= uint32_t(local[cells[i]]) << (bit & 31);
    }
    return code;
}

///@brief World position of a brick's lowest corner
inline Vec3 brickMinAt(const Eigen::Vector3d& origin, float pitch, const Brick& b) {
    return (origin + Eigen::Vector3d(b.key.x, b.key.y, b.key.z) * (double(pitch) * BRICK_DIM)).cast<float>();
}

///@brief A brick's occupied box for a lattice with the given origin and pitch
///@param box Receives the world-space box of the occupied cells
///@return lo xyz in bits 0-8, hi - 1 xyz in bits 9-17 (3 bits each)
inline uint32_t brickOccupiedBoxAt(const Eigen::Vector3d& origin, float pitch, const Brick& b, GPUAabb& box) {
    int lo[3], hi[3];
    b.occupiedBounds(lo, hi);
    const Vec3 base = brickMinAt(origin, pitch, b);
    box = GPUAabb{base.x() + lo[0] * pitch, base.y() + lo[1] * pitch, base.z() + lo[2] * pitch,
                  base.x() + hi[0] * pitch, base.y() + hi[1] * pitch, base.z() + hi[2] * pitch};
    return uint32_t(lo[0]) | (uint32_t(lo[1]) << 3) | (uint32_t(lo[2]) << 6)
         | (uint32_t(hi[0] - 1) << 9) | (uint32_t(hi[1] - 1) << 12) | (uint32_t(hi[2] - 1) << 15);
}

inline bool brickSameStuff(const BrickObject& obj, uint8_t a, uint8_t b) {
    const PaletteEntry& p = obj.palette[a];
    const PaletteEntry& q = obj.palette[b];
    if ((p.colorRGBA8 >> 24) != (q.colorRGBA8 >> 24)) return false;
    if (p.renderMatIdx == q.renderMatIdx) return true;
    return materialRoleOf(p.flags) != ColorRole::FIXED && materialRoleOf(q.flags) != ColorRole::FIXED && materialGroupOf(p.flags) == materialGroupOf(q.flags)
        && (obj.materials[obj.materialOf[a]].chromaticity | obj.materials[obj.materialOf[b]].chromaticity) == 0u;
}

inline uint32_t brickUniformPalette(const BrickObject& obj, const Brick& b) {
    if (b.count == 0) return 0;
    int lo[3], hi[3];
    b.occupiedBounds(lo, hi);
    if (b.count != uint32_t((hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2]))) return 0;
    const uint8_t first = b.matAt(Brick::idx(lo[0], lo[1], lo[2]));
    uint8_t best = first;
    bool one = true;
    for (int i = 0; i < BRICK_VOXELS; ++i) {
        if (!((b.occ[i >> 6] >> (i & 63)) & 1ull) || b.matAt(i) == first) continue;
        if (!brickSameStuff(obj, first, b.matAt(i))) return 0;
        one = one && obj.palette[b.matAt(i)].renderMatIdx == obj.palette[first].renderMatIdx;
        if (materialRoleOf(obj.palette[b.matAt(i)].flags) == ColorRole::BLENDED) best = b.matAt(i);
    }
    if (!one && materialRoleOf(obj.palette[best].flags) != ColorRole::BLENDED) return 0;
    return 1u + best;
}

inline bool brickBlocks(const BrickObject& obj, const Brick& b) {
    for (int w = 0; w < BRICK_OCC_WORDS; ++w)
        for (uint64_t bits = b.occ[w]; bits != 0u; bits &= bits - 1u) {
            const uint8_t p = b.matAt(w * 64 + std::countr_zero(bits));
            if ((obj.palette[p].colorRGBA8 >> 24) < 254u || obj.materials[obj.materialOf[p]].chromaticity != 0u) return false;
        }
    return true;
}

///@brief The palette entry most of a brick's voxels use (BRICK_EMPTY for an empty brick)
inline uint8_t brickMajorityPalette(const Brick& b) {
    uint32_t counts[256] = {};
    uint8_t best = BRICK_EMPTY;
    uint32_t bestCount = 0;
    for (int i = 0; i < BRICK_VOXELS; ++i) {
        if (!((b.occ[i >> 6] >> (i & 63)) & 1ull)) continue;
        if (++counts[b.matAt(i)] > bestCount) {
            bestCount = counts[b.matAt(i)];
            best = b.matAt(i);
        }
    }
    return best;
}

///@brief Share of a brick's 64 columns along each axis that hold a voxel
inline Vec3 brickCoverage(const Brick& b) {
    uint64_t along[3] = {};
    for (int z = 0; z < BRICK_DIM; ++z)
        for (int y = 0; y < BRICK_DIM; ++y)
            for (int x = 0; x < BRICK_DIM; ++x) {
                if (!b.get(x, y, z)) continue;
                along[0] |= 1ull << (y * BRICK_DIM + z);
                along[1] |= 1ull << (x * BRICK_DIM + z);
                along[2] |= 1ull << (x * BRICK_DIM + y);
            }
    return Vec3(float(std::popcount(along[0])), float(std::popcount(along[1])), float(std::popcount(along[2]))) / 64.0f;
}

///@brief Whether a far cell is drawn: always for surfaces, by chance for sparse things like grass
inline bool brickKeepFarCell(float coverage, int32_t x, int32_t y, int32_t z) {
    if (coverage >= 0.5f) return true;
    const float chance = coverage < 0.25f ? coverage : 0.25f + 3.0f * (coverage - 0.25f);
    const int32_t key[3] = {x, y, z};
    uint64_t h = hashBytes(key, sizeof(key));
    h ^= h >> 32;
    return float(h & 0xFFFFu) < chance * 65536.0f;
}

///@brief Builds one object's far bricks at a level: each spans 8^level bricks per axis, colored by majority
///@param bricks The object's bricks
///@param members Indices into bricks of the ones to cover
///@param majority Each member's majority palette entry (brickMajorityPalette)
///@param out Receives the far bricks, keyed in the far level's own lattice
inline void brickBuildFar(const std::deque<Brick>& bricks, const std::vector<uint32_t>& members,
                          const std::vector<uint8_t>& majority, uint32_t level, std::deque<Brick>& out) {
    out.clear();
    int32_t cellSpan = 1;
    for (uint32_t i = 1; i < level; ++i) cellSpan *= BRICK_DIM;
    const int32_t span = cellSpan * BRICK_DIM;
    std::unordered_map<BrickKey, uint32_t, BrickKeyHash> index;
    // per far brick and cell: votes of palette entries, weighted by voxel count
    std::vector<std::unordered_map<uint32_t, uint32_t>> votes;
    std::vector<std::array<Vec3, BRICK_VOXELS>> covered;
    for (size_t m = 0; m < members.size(); ++m) {
        const Brick& c = bricks[members[m]];
        if (c.count == 0) continue;
        const BrickKey fk{brickFloorDiv(c.key.x, span), brickFloorDiv(c.key.y, span), brickFloorDiv(c.key.z, span)};
        std::unordered_map<BrickKey, uint32_t, BrickKeyHash>::iterator it = index.find(fk);
        if (it == index.end()) {
            it = index.emplace(fk, uint32_t(out.size())).first;
            out.emplace_back();
            out.back().key = fk;
            out.back().grain = c.grain;
            votes.emplace_back();
            covered.emplace_back();
            covered.back().fill(Vec3::Zero());
        }
        const int cx = brickFloorDiv(c.key.x, cellSpan) - fk.x * BRICK_DIM;
        const int cy = brickFloorDiv(c.key.y, cellSpan) - fk.y * BRICK_DIM;
        const int cz = brickFloorDiv(c.key.z, cellSpan) - fk.z * BRICK_DIM;
        const uint32_t cell = uint32_t(Brick::idx(cx, cy, cz));
        votes[it->second][cell * 256u + majority[m]] += c.count;
        covered[it->second][cell] += brickCoverage(c) / float(cellSpan * cellSpan);
    }
    for (size_t f = 0; f < out.size(); ++f) {
        Brick& fb = out[f];
        uint32_t bestCount[BRICK_VOXELS] = {};
        uint8_t most[BRICK_VOXELS] = {};
        for (std::unordered_map<uint32_t, uint32_t>::const_iterator v = votes[f].begin(); v != votes[f].end(); ++v) {
            const uint32_t cell = v->first >> 8;
            if (v->second <= bestCount[cell]) continue;
            bestCount[cell] = v->second;
            most[cell] = uint8_t(v->first & 0xFFu);
        }
        for (int i = 0; i < BRICK_VOXELS; ++i) {
            if (bestCount[i] == 0) continue;
            const int32_t cx = fb.key.x * BRICK_DIM + i % BRICK_DIM, cy = fb.key.y * BRICK_DIM + (i / BRICK_DIM) % BRICK_DIM;
            const int32_t cz = fb.key.z * BRICK_DIM + i / (BRICK_DIM * BRICK_DIM);
            if (!brickKeepFarCell(covered[f][i].maxCoeff(), cx, cy, cz)) continue;
            fb.set(i % BRICK_DIM, i / BRICK_DIM % BRICK_DIM, i / (BRICK_DIM * BRICK_DIM), most[i]);
        }
        fb.dirty = false;
    }
    size_t kept = 0;
    for (size_t f = 0; f < out.size(); ++f) {
        if (out[f].count == 0) continue;
        if (kept != f) out[kept] = std::move(out[f]);
        ++kept;
    }
    out.resize(kept);
}

inline void brickBuildMedium(const std::deque<Brick>& bricks, const std::vector<uint32_t>& members, int32_t span, std::deque<Brick>& out) {
    out.clear();
    const int cells = BRICK_DIM / span;
    std::unordered_map<BrickKey, uint32_t, BrickKeyHash> index;
    std::array<uint8_t, 64> found;
    const uint32_t side = (1u << span) - 1u;
    for (uint32_t m : members) {
        const Brick& b = bricks[m];
        if (b.count == 0) continue;
        const BrickKey key{brickFloorDiv(b.key.x, span), brickFloorDiv(b.key.y, span), brickFloorDiv(b.key.z, span)};
        const Eigen::Vector3i first((b.key.x - key.x * span) * cells, (b.key.y - key.y * span) * cells, (b.key.z - key.z * span) * cells);
        const bool plain = b.isPlain();
        uint32_t to = INVALID_IDX;
        for (int i = 0; i < cells * cells * cells; ++i) {
            const Eigen::Vector3i c(i % cells, i / cells % cells, i / (cells * cells));
            uint32_t alongX = 0, alongZ = 0;
            int alongY = 0, count = 0;
            for (int z = 0; z < span; ++z) {
                const int layer = c.z() * span + z;
                uint32_t rows = 0;
                for (int y = 0; y < span; ++y) {
                    const uint32_t row = uint32_t(b.occ[layer] >> ((c.y() * span + y) * BRICK_DIM + c.x() * span)) & side;
                    if (row == 0u) continue;
                    ++alongX;
                    rows |= row;
                    alongZ |= row << (y * span);
                    for (uint32_t bits = plain ? 0u : row; bits != 0u; bits &= bits - 1u) found[count++] = b.matAt(c.x() * span + std::countr_zero(bits), c.y() * span + y, layer);
                }
                alongY += std::popcount(rows);
            }
            if (alongX == 0) continue;
            if (plain) found[count++] = b.matAt(0);
            const float covered = float(std::max({int(alongX), alongY, std::popcount(alongZ)})) / float(span * span);
            if (!brickKeepFarCell(covered, b.key.x * cells + c.x(), b.key.y * cells + c.y(), b.key.z * cells + c.z())) continue;
            std::sort(found.begin(), found.begin() + count);
            uint8_t most = found[0];
            for (int from = 0, best = 0, k = 1; k <= count; ++k) {
                if (k < count && found[k] == found[from]) continue;
                if (k - from > best) {
                    best = k - from;
                    most = found[from];
                }
                from = k;
            }
            if (to == INVALID_IDX) {
                to = index.try_emplace(key, uint32_t(out.size())).first->second;
                if (to == out.size()) {
                    out.emplace_back().key = key;
                    out.back().grain = b.grain;
                }
            }
            out[to].set(first.x() + c.x(), first.y() + c.y(), first.z() + c.z(), most);
        }
    }
    for (Brick& b : out) b.dirty = false;
}

struct BrickToWrite {
    const BrickObject* obj;
    const Brick* brick;
    uint32_t paletteAt;
    std::vector<uint32_t> detail;
};

///@brief Writes one brick of a level, with its palette data at the end of words
inline void brickWriteSlot(BrickLevel& out, size_t k, const BrickToWrite& w, const WorldPoint& offset, uint32_t frame, uint32_t farLevel,
                       std::vector<uint32_t>& words, std::vector<uint32_t>& scratch) {
    const BrickObject& obj = *w.obj;
    const Brick& b = *w.brick;
    GPUBrick& h = out.bricks[k];
    GPUBrickInfo& info = out.infos[k];
    uint8_t coarse[73];
    uint32_t occ[BRICK_OCC_STRIDE];
    brickWriteOcc(b, occ, coarse);
    uint32_t single = 0;
    const uint32_t code = brickEncodePalette(b, occ, coarse, scratch, single);
    const uint32_t detailAt = static_cast<uint32_t>(scratch.size());
    words.insert(words.end(), scratch.begin(), scratch.end());
    words.insert(words.end(), w.detail.begin(), w.detail.end());
    info = GPUBrickInfo{uint32_t(obj.objectId), w.paletteAt, w.detail.empty() ? BRICK_NO_DETAIL : detailAt, frame | uint32_t(b.grain ? b.grain : obj.grain) << 24};
    const Eigen::Vector3d origin = obj.start - worldMeters(offset);
    const float pitch = obj.voxelSize;
    const Vec3 base = brickMinAt(origin, pitch, b);
    h.x = base.x();
    h.y = base.y();
    h.z = base.z();
    h.pitch = pitch;
    h.bounds = brickOccupiedBoxAt(origin, pitch, b, out.aabbs[k]) | (brickUniformPalette(obj, b) << BRICK_SOLID_SHIFT) | (uint32_t(brickBlocks(obj, b)) << BRICK_BLOCKS_SHIFT);
    h.coarse[0] = occ[BRICK_OCC_WORDS * 2];
    h.coarse[1] = occ[BRICK_OCC_WORDS * 2 + 1];
    h.coarse[2] = occ[BRICK_OCC_WORDS * 2 + 2] | (b.count << BRICK_COUNT_SHIFT) | (code << BRICK_PAL_SHIFT) | (farLevel << BRICK_FAR_SHIFT) | (single << BRICK_SINGLE_SHIFT);
}

inline void brickEmit(BrickLevel& out, const std::vector<BrickToWrite>& list, const WorldPoint& offset, uint32_t frame, uint32_t farLevel) {
    constexpr size_t CHUNK = 256;
    const size_t count = list.size(), chunks = (count + CHUNK - 1) / CHUNK;
    out.bricks.resize(count);
    out.infos.resize(count);
    out.aabbs.resize(count);
    out.matAt.resize(count + 1);
    std::vector<std::vector<uint32_t>> words(chunks);
    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t c = 0; c < chunks; ++c) {
        std::vector<uint32_t> scratch;
        for (size_t k = c * CHUNK; k < std::min(count, (c + 1) * CHUNK); ++k) {
            out.matAt[k] = uint32_t(words[c].size());
            brickWriteSlot(out, k, list[k], offset, frame, farLevel, words[c], scratch);
        }
    }
    uint32_t at = 0;
    for (size_t c = 0; c < chunks; ++c) {
        for (size_t k = c * CHUNK; k < std::min(count, (c + 1) * CHUNK); ++k) out.matAt[k] += at;
        at += uint32_t(words[c].size());
    }
    out.matAt[count] = at;
    out.matWords.reserve(at);
    for (const std::vector<uint32_t>& w : words) out.matWords.insert(out.matWords.end(), w.begin(), w.end());
}

///@brief A region's far bricks of one level as objects of their own
///@param byObject The region's bricks of each object
inline std::unordered_map<int, BrickObject> brickFarObjects(const BrickWorld& world, const std::map<int, std::vector<uint32_t>>& byObject, uint32_t level) {
    std::unordered_map<int, BrickObject> objects;
    for (std::map<int, std::vector<uint32_t>>::const_iterator o = byObject.begin(); o != byObject.end(); ++o) {
        const BrickObject& obj = world.objects.at(o->first);
        BrickObject& far = objects[o->first];
        far.objectId = obj.objectId;
        far.start = obj.start;
        far.palette = obj.palette;
        far.materials = obj.materials;
        far.materialOf = obj.materialOf;
        far.smoothness = obj.smoothness;
        far.grain = obj.grain;
        far.turned = obj.turned;
        far.voxelSize = obj.voxelSize * float(BRICK_SPANS[level]);
        if (level < BRICK_STREAMED) {
            brickBuildMedium(obj.bricks, o->second, BRICK_SPANS[level], far.bricks);
        } else {
            std::vector<uint8_t> majority;
            majority.reserve(o->second.size());
            for (uint32_t m : o->second) majority.push_back(brickMajorityPalette(obj.bricks[m]));
            brickBuildFar(obj.bricks, o->second, majority, level - BRICK_STREAMED + 1, far.bricks);
        }
    }
    return objects;
}

///@brief Region size for each voxel pitch: 512 voxels of the coarsest pitch no more than 8 times its own
inline std::map<float, float> brickRegionSizes(const BrickWorld& world) {
    std::map<float, float> sizes;
    for (const std::pair<const int, BrickObject>& o : world.objects)
        sizes[o.second.voxelSize] = 0.0f;
    float coarsest = 0.0f;
    for (std::map<float, float>::reverse_iterator s = sizes.rbegin(); s != sizes.rend(); ++s) {
        if (s->first * BRICK_REGION_PITCHES < coarsest * 0.999f || coarsest == 0.0f) coarsest = s->first;
        s->second = coarsest * BRICK_REGION_VOXELS;
    }
    return sizes;
}

///@brief Spreads the low 21 bits of v so each is followed by two zeros
inline uint64_t mortonSpread(uint64_t v) {
    v &= 0x1FFFFF;
    v = (v | v << 32) & 0x1F00000000FFFFull;
    v = (v | v << 16) & 0x1F0000FF0000FFull;
    v = (v | v << 8) & 0x100F00F00F00F00Full;
    v = (v | v << 4) & 0x10C30C30C30C30C3ull;
    return (v | v << 2) & 0x1249249249249249ull;
}

///@brief Orders a region's bricks along a Morton curve, so bricks near each other are near in memory
inline void brickSortRegion(const BrickWorld& world, BrickRegion& reg) {
    std::vector<std::pair<int, uint32_t>>& members = reg.members;
    const Eigen::Vector3d corner = worldMeters(reg.offset);
    const float cells = BRICK_REGION_VOXELS / reg.size;
    std::vector<std::pair<uint64_t, std::pair<int, uint32_t>>> order;
    order.reserve(members.size());
    for (const std::pair<int, uint32_t>& m : members) {
        const BrickObject& obj = world.objects.at(m.first);
        const Vec3 c = (obj.brickMiddle(obj.bricks[m.second].key) - corner).cast<float>() * cells;
        const uint64_t code = mortonSpread(uint64_t(std::max(c.x(), 0.0f))) | mortonSpread(uint64_t(std::max(c.y(), 0.0f))) << 1
                            | mortonSpread(uint64_t(std::max(c.z(), 0.0f))) << 2;
        order.push_back({code, m});
    }
    std::sort(order.begin(), order.end());
    for (size_t i = 0; i < order.size(); ++i) members[i] = order[i].second;
}

inline void brickOrderRegion(const BrickWorld& world, BrickRegion& reg, bool loading) {
    brickSortRegion(world, reg);
    reg.inOrder = loading;
    reg.again.clear();
}

inline BrickRegionKey brickRegionKeyOf(const BrickGPUData& g, const BrickObject& obj, const BrickKey& k) {
    const float size = g.regionSizes.at(obj.voxelSize);
    const Eigen::Vector3i at = (obj.brickMiddle(k) / double(size)).array().floor().matrix().cast<int>();
    return BrickRegionKey{obj.turned ? obj.objectId : BRICK_NO_OWNER, size, at.x(), at.y(), at.z()};
}

inline void brickTurnRegion(BrickRegion& reg, const BrickObject& obj) {
    reg.turn = obj.turn;
    reg.corner = worldMeters(obj.objectOrigin) + obj.turn.cast<double>() * worldMeters(reg.offset);
}

///@brief The region a brick belongs to, a new one if there is none yet
inline uint32_t brickRegionFor(BrickGPUData& g, const BrickObject& obj, const BrickKey& k) {
    const BrickRegionKey key = brickRegionKeyOf(g, obj, k);
    const std::pair<std::map<BrickRegionKey, uint32_t>::iterator, bool> at = g.regionOf.emplace(key, uint32_t(g.regions.size()));
    if (!at.second) return at.first->second;
    if (!g.spareRegions.empty()) {
        at.first->second = g.spareRegions.back();
        g.spareRegions.pop_back();
        g.regions[at.first->second] = BrickRegion();
    } else {
        g.regions.emplace_back();
    }
    BrickRegion& reg = g.regions[at.first->second];
    g.hasNewRegions = true;
    reg.index = at.first->second;
    reg.version = ++g.versions;
    reg.owner = key.owner;
    reg.size = key.size;
    reg.offset = worldPoint(Eigen::Vector3d(key.x, key.y, key.z) * double(key.size));
    reg.corner = worldMeters(reg.offset);
    if (reg.owner != BRICK_NO_OWNER) brickTurnRegion(reg, obj);
    return at.first->second;
}

inline Eigen::AlignedBox3f brickBoxIn(const BrickRegion& reg, const BrickObject& obj, const Brick& b) {
    GPUAabb box;
    brickOccupiedBoxAt(obj.start - worldMeters(reg.offset), obj.voxelSize, b, box);
    return alignedBox(box);
}

inline uint32_t brickMaskBytes(const Brick& b) {
    uint32_t n = 0;
    for (int z = 0; z < BRICK_OCC_WORDS; z += 2) {
        uint64_t cells = b.occ[z] | b.occ[z + 1];
        cells |= cells >> 8;
        cells |= cells >> 1;
        n += uint32_t(std::popcount(cells & 0x0055005500550055ull));
    }
    return (n + 3) / 4 * 4;
}

inline uint64_t brickBytesGuess(const BrickObject& obj, const Brick& b) {
    return BRICK_GPU_BYTES + brickMaskBytes(b) + (b.isPlain() ? 0 : 8 + b.count / 4) + (obj.smoothness > 0.0f ? 4 + b.count : 0);
}

inline void brickAddToRegion(BrickRegion& reg, BrickObject& obj, uint32_t brick) {
    Brick& b = obj.bricks[brick];
    if (reg.inOrder) reg.again.push_back(uint32_t(reg.members.size()));
    reg.members.push_back({obj.objectId, brick});
    reg.box.extend(brickBoxIn(reg, obj, b));
    reg.brickSize = std::max(reg.brickSize, obj.voxelSize * BRICK_DIM);
    reg.fullBytes += brickBytesGuess(obj, b);
    b.listed = true;
}

///@brief After the last part of a region came from disk
inline void brickRegionWhole(const BrickWorld& world, BrickRegion& reg) {
    reg.fullBytes = 0;
    reg.measured = false;
    for (const std::pair<int, uint32_t>& m : reg.members) reg.fullBytes += brickBytesGuess(world.objects.at(m.first), world.objects.at(m.first).bricks[m.second]);
}

inline void brickTakeOut(BrickRegion& reg, size_t place) {
    if (reg.inOrder) reg.again.push_back(uint32_t(place));
    reg.members[place] = reg.members.back();
    reg.members.pop_back();
}

///@brief Room for an object's colors in the palette, with more for colors to come
inline void brickPlacePalette(BrickGPUData& g, const BrickObject& obj, bool roomy) {
    BrickPaletteRange& range = g.paletteRanges[obj.objectId];
    if (roomy && !g.sparePalettes.empty()) {
        range = g.sparePalettes.back();
        g.sparePalettes.pop_back();
        return;
    }
    range.room = roomy ? BRICK_PALETTE_MAX + 1 : uint32_t(std::bit_ceil(obj.palette.size() * 2));
    range.at = uint32_t(g.palette.size()) + 3 * COLOR_GROUPS + range.room * MATERIAL_WORDS;
    g.palette.resize((range.at + 2 * range.room + 3u) & ~3u);
}

///@brief Takes the bricks of an object that is about to go out of their regions
inline void brickForget(BrickGPUData& g, const BrickObject& obj) {
    std::unordered_set<uint32_t> in;
    for (const Brick& b : obj.bricks) {
        if (!b.listed) continue;
        in.insert(g.regionOf.at(brickRegionKeyOf(g, obj, b.key)));
        g.touched.add(obj, false, b.key);
    }
    for (uint32_t r : in) {
        BrickRegion& reg = g.regions[r];
        for (size_t i = 0; i < reg.members.size();) {
            if (reg.members[i].first == obj.objectId) brickTakeOut(reg, i);
            else ++i;
        }
        g.emptied.push_back(r);
    }
    const std::unordered_map<int, BrickPaletteRange>::iterator range = g.paletteRanges.find(obj.objectId);
    if (range == g.paletteRanges.end()) return;
    if (range->second.room > BRICK_PALETTE_MAX) g.sparePalettes.push_back(range->second);
    g.paletteRanges.erase(range);
}

///@brief Sorts all bricks into regions
inline BrickGPUData brickFlatten(BrickWorld& world) {
    constexpr size_t ROOMY = 4096;
    BrickGPUData g;
    g.voxelSize = world.voxelSize;
    g.regionSizes = brickRegionSizes(world);
    world.onGpu = true;
    for (std::pair<const int, BrickObject>& o : world.objects) {
        brickPlacePalette(g, o.second, world.objects.size() < ROOMY);
        for (uint32_t i = 0; i < o.second.bricks.size(); ++i)
            if (!o.second.bricks[i].empty()) brickAddToRegion(g.regions[brickRegionFor(g, o.second, o.second.bricks[i].key)], o.second, i);
        o.second.onGpu = true;
        o.second.changed.clear();
        o.second.colorsUploaded = o.second.palette.size();
        for (Brick& b : o.second.bricks) b.dirty = false;
    }
    return g;
}

using SmoothBody = std::vector<const BrickObject*>;

///@brief The objects a region's smooth objects can be smoothed with
inline SmoothBody brickBodyIn(const BrickWorld& world, const BrickRegion& reg, const BrickObject& obj) {
    SmoothBody body;
    const Eigen::Vector3d lo = worldMeters(reg.offset), hi = lo + Eigen::Vector3d::Constant(reg.size);
    const Eigen::Vector3d margin = Eigen::Vector3d::Constant(2.0 * BRICK_DIM * obj.voxelSize);
    for (const std::pair<const int, BrickObject>& o : world.objects) {
        if (o.second.bricks.empty() || !sameSmoothBody(obj, o.second)) continue;
        if (((o.second.brickMiddle(o.second.keyMin) - margin).array() > hi.array()).any() || ((o.second.brickMiddle(o.second.keyMax) + margin).array() < lo.array()).any()) continue;
        body.push_back(&o.second);
    }
    return body;
}

inline std::vector<uint32_t> brickColorsIn(const BrickWorld& world, const BrickGPUData& g, const BrickObject& obj, const std::vector<uint32_t>& bricks, const std::vector<uint32_t>& places, bool all, BrickDetails& details) {
    constexpr int NEAR = 12, FAR = 64;
    constexpr size_t FEW = 2000;
    Eigen::Vector3i lo = Eigen::Vector3i::Constant(INT32_MAX), hi = Eigen::Vector3i::Constant(INT32_MIN);
    for (uint32_t i : bricks) {
        const Eigen::Vector3i k(obj.bricks[i].key.x, obj.bricks[i].key.y, obj.bricks[i].key.z);
        lo = lo.cwiseMin(k);
        hi = hi.cwiseMax(k);
    }
    const BrickRegionKey here = brickRegionKeyOf(g, obj, obj.bricks[bricks[0]].key);
    std::unordered_set<uint32_t> known;
    if (!all) known.insert(bricks.begin(), bricks.end());
    std::vector<uint32_t> part = bricks, beyond;
    for (int n = 0; n < 27; ++n) {
        const BrickRegionKey key{here.owner, here.size, here.x + n % 3 - 1, here.y + n / 3 % 3 - 1, here.z + n / 9 - 1};
        const std::map<BrickRegionKey, uint32_t>::const_iterator at = g.regionOf.find(key);
        if ((all && n == 13) || at == g.regionOf.end()) continue;
        for (const std::pair<int, uint32_t>& m : g.regions[at->second].members) {
            if (m.first != obj.objectId) continue;
            const Eigen::Vector3i k(obj.bricks[m.second].key.x, obj.bricks[m.second].key.y, obj.bricks[m.second].key.z);
            const int away = (lo - k).cwiseMax(k - hi).maxCoeff();
            if (away > FAR || (n == 13 && known.contains(m.second))) continue;
            (away <= NEAR ? part : beyond).push_back(m.second);
        }
    }
    const bool few = part.size() < FEW;
    if (few) part.insert(part.end(), beyond.begin(), beyond.end());
    return brickSpreadColors(obj, part, places, few ? FAR : NEAR, details);
}

inline void brickSmoothLevel(const BrickRegion& reg, std::vector<BrickToWrite>& list, std::vector<SmoothWindow>& windows, BrickDetails& details) {
    for (SmoothWindow& window : windows) {
        BrickDetails::Normals job{details.append(window.table.slots), window.table.mask(), details.append(window.occ), uint32_t(details.words.size()), 0};
        for (uint32_t k = 0; k < list.size(); ++k) {
            const BrickObject& obj = *list[k].obj;
            if (obj.smoothness <= 0.0f || !sameSmoothBody(*window.lattice, obj)) continue;
            std::vector<uint32_t>& detail = list[k].detail;
            if (detail.empty()) detail.push_back(0u);
            const uint32_t smoothness = uint32_t(std::lround(obj.smoothness * 255.0f));
            detail[0] |= smoothness;
            uint64_t cells = 0u;
            for (int z = 0; z < BRICK_DIM; ++z)
                for (uint64_t bits = list[k].brick->occ[z]; bits != 0u; bits &= bits - 1u) {
                    const int cell = std::countr_zero(bits);
                    cells |= uint64_t(1) << ((cell % BRICK_DIM >> 1) + (cell / BRICK_DIM >> 1) * 4 + (z >> 1) * 16);
                }
            const Eigen::Vector3i at = window.cellOf(obj, list[k].brick->key) - window.table.low * BRICK_DIM;
            details.words.insert(details.words.end(), {uint32_t(at.x()) | uint32_t(at.y()) << 16, uint32_t(at.z()) | smoothness << 16, uint32_t(cells), uint32_t(cells >> 32), uint32_t(detail.size())});
            details.targets.push_back({uint32_t(details.words.size() - 1), k});
            detail.resize(detail.size() + (std::popcount(cells) + 1) / 2, 0u);
            ++job.count;
        }
        if (job.count > 0) details.normals.push_back(job);
    }
}

inline std::map<int, std::vector<uint32_t>> brickBricksAround(const BrickWorld& world, const BrickGPUData& g, const BrickRegion& reg, const std::map<int, std::vector<uint32_t>>& bricks) {
    constexpr double REACH = 8.0;
    std::map<int, std::vector<uint32_t>> around;
    if (bricks.empty()) return around;
    const BrickObject& any = world.objects.at(bricks.begin()->first);
    const BrickRegionKey here = brickRegionKeyOf(g, any, any.bricks[bricks.begin()->second[0]].key);
    const Eigen::Vector3d lo = worldMeters(reg.offset), hi = lo + Eigen::Vector3d::Constant(reg.size);
    for (int n = 0; n < 27; ++n) {
        const std::map<BrickRegionKey, uint32_t>::const_iterator at = g.regionOf.find(BrickRegionKey{here.owner, here.size, here.x + n % 3 - 1, here.y + n / 3 % 3 - 1, here.z + n / 9 - 1});
        if (n == 13 || at == g.regionOf.end()) continue;
        for (const std::pair<int, uint32_t>& m : g.regions[at->second].members) {
            const BrickObject& obj = world.objects.at(m.first);
            if (obj.smoothness <= 0.0f && !bricks.contains(m.first)) continue;
            const Eigen::Vector3d middle = obj.brickMiddle(obj.bricks[m.second].key);
            const Eigen::Array3d margin = Eigen::Array3d::Constant(REACH * BRICK_DIM * obj.voxelSize);
            if ((middle.array() + margin < lo.array()).any() || (middle.array() - margin > hi.array()).any()) continue;
            around[m.first].push_back(m.second);
        }
    }
    return around;
}

///@brief Cubes of 2 or 4 full bricks of one color, deep inside their object, become one brick with larger voxels
///@param cubes Receives them. Has to stay while the list is used
inline void brickJoinFull(std::vector<BrickToWrite>& list, std::map<std::pair<const BrickObject*, int>, BrickObject>& cubes, BrickDetails& details) {
    constexpr size_t WORTH = 4;
    std::map<const BrickObject*, std::unordered_map<BrickKey, uint32_t, BrickKeyHash>> full;
    size_t count = 0;
    for (uint32_t k = 0; k < list.size(); ++k) {
        const Brick& b = *list[k].brick;
        if (b.count != BRICK_VOXELS || !b.isPlain() || !list[k].detail.empty() || list[k].obj->materials[list[k].obj->materialOf[b.single]].chromaticity != 0u) continue;
        full[list[k].obj].emplace(b.key, k);
        ++count;
    }
    if (count * WORTH < list.size()) return;
    std::vector<uint8_t> joins(list.size(), 0), gone(list.size(), 0);
    size_t dropped = 0;
    for (const auto& [obj, bricks] : full)
        for (const auto& [key, k] : bricks)
            joins[k] = bricks.contains({key.x - 1, key.y, key.z}) && bricks.contains({key.x + 1, key.y, key.z}) && bricks.contains({key.x, key.y - 1, key.z})
                    && bricks.contains({key.x, key.y + 1, key.z}) && bricks.contains({key.x, key.y, key.z - 1}) && bricks.contains({key.x, key.y, key.z + 1});
    std::vector<uint32_t> cube;
    for (const auto& [obj, bricks] : full)
        for (int span : {4, 2})
            for (const auto& [key, k] : bricks) {
                if (((key.x | key.y | key.z) & (span - 1)) != 0 || !joins[k]) continue;
                cube.clear();
                for (int i = 0; i < span * span * span; ++i) {
                    const auto at = bricks.find({key.x + i % span, key.y + i / span % span, key.z + i / (span * span)});
                    if (at == bricks.end() || !joins[at->second] || list[at->second].brick->single != list[k].brick->single) break;
                    cube.push_back(at->second);
                }
                if (cube.size() != size_t(span * span * span)) continue;
                const auto [made, isNew] = cubes.try_emplace({obj, span});
                BrickObject& of = made->second;
                if (isNew) {
                    of.copyAllButBricks(*obj);
                    of.voxelSize = obj->voxelSize * float(span);
                }
                Brick& b = of.bricks.emplace_back(*list[k].brick);
                b.key = BrickKey{key.x / span, key.y / span, key.z / span};
                for (uint32_t i : cube) joins[i] = 0, gone[i] = 1;
                gone[k] = 0;
                dropped += cube.size() - 1;
                list[k].obj = &of;
                list[k].brick = &b;
            }
    if (dropped == 0) return;
    std::vector<uint32_t> now(list.size(), 0u);
    uint32_t kept = 0;
    for (uint32_t k = 0; k < list.size(); ++k) {
        if (gone[k]) continue;
        now[k] = kept;
        if (kept != k) list[kept] = std::move(list[k]);
        ++kept;
    }
    list.resize(kept);
    for (std::pair<uint32_t, uint32_t>& t : details.targets) t.second = now[t.second];
}

///@brief Makes levels of a region for the GPU: its bricks, and its far bricks
///@param wanted One bit per level
///@param some The bricks to make of the first level, if not all
inline void brickBuildRegion(const BrickWorld& world, const BrickGPUData& g, uint32_t r, uint32_t wanted, std::array<BrickLevel, BRICK_LEVELS>& out,
                             const std::vector<std::pair<int, uint32_t>>* some = nullptr) {
    const BrickRegion& reg = g.regions[r];
    const std::vector<std::pair<int, uint32_t>>& members = some ? *some : reg.members;
    std::map<int, std::vector<uint32_t>> bricks, places;
    std::vector<BrickToWrite> list;
    std::vector<SmoothWindow> windows;
    for (uint32_t k = 0; k < members.size(); ++k) {
        bricks[members[k].first].push_back(members[k].second);
        if (wanted & 1u) places[members[k].first].push_back(k);
    }
    if (wanted & 1u) {
        const BrickObject* obj = nullptr;
        uint32_t palette = 0;
        list.reserve(members.size());
        for (const std::pair<int, uint32_t>& m : members) {
            if (!obj || obj->objectId != m.first) {
                obj = &world.objects.at(m.first);
                palette = g.paletteRanges.at(m.first).at;
            }
            list.push_back({obj, &obj->bricks[m.second], palette, {}});
        }
        for (const std::pair<const int, std::vector<uint32_t>>& o : bricks) {
            const BrickObject& of = world.objects.at(o.first);
            if (!of.blends()) continue;
            const std::vector<uint32_t>& at = places.at(o.first);
            const std::vector<uint32_t> kinds = brickColorsIn(world, g, of, o.second, at, !some, out[0].details);
            for (size_t i = 0; i < kinds.size(); ++i) {
                if (kinds[i] == 0u) continue;
                std::vector<uint32_t>& detail = list[at[i]].detail;
                brickBlendHeader(kinds[i], detail);
                detail.resize(detail.size() + std::popcount(kinds[i]) * BLEND_CORNERS, 0u);
            }
        }
        for (const std::pair<const int, std::vector<uint32_t>>& o : bricks) {
            const BrickObject& of = world.objects.at(o.first);
            bool known = of.smoothness <= 0.0f;
            for (const SmoothWindow& w : windows) known = known || sameSmoothBody(*w.lattice, of);
            if (!known) windows.emplace_back(of, reg);
        }
        for (SmoothWindow& window : windows) {
            if (some) {
                const SmoothBody body = brickBodyIn(world, reg, *window.lattice);
                std::unordered_set<const Brick*> added;
                for (const std::pair<int, uint32_t>& m : members) {
                    const BrickObject& of = world.objects.at(m.first);
                    if (of.smoothness <= 0.0f || !sameSmoothBody(*window.lattice, of)) continue;
                    for (const BrickObject* other : body) {
                        const Eigen::Vector3i cell = BrickObject::firstCell(of.bricks[m.second].key) + ((of.start - other->start) / double(of.voxelSize)).array().round().matrix().cast<int>();
                        for (int n = 0; n < 64; ++n) {
                            const Eigen::Vector3i near = cell + Eigen::Vector3i(n % 4 - 1, n / 4 % 4 - 1, n / 16 - 1) * BRICK_DIM;
                            const Brick* const b = other->findBrick(BrickObject::keyOf(near));
                            if (b && added.insert(b).second) window.add(*other, *b);
                        }
                    }
                }
                continue;
            }
            const BrickRegionKey here = brickRegionKeyOf(g, *window.lattice, window.lattice->bricks[bricks.at(window.lattice->objectId)[0]].key);
            for (int n = 0; n < 27; ++n) {
                const std::map<BrickRegionKey, uint32_t>::const_iterator at = g.regionOf.find(BrickRegionKey{here.owner, here.size, here.x + n % 3 - 1, here.y + n / 3 % 3 - 1, here.z + n / 9 - 1});
                if (at == g.regionOf.end()) continue;
                const BrickObject* of = nullptr;
                bool same = false;
                for (const std::pair<int, uint32_t>& m : g.regions[at->second].members) {
                    if (!of || of->objectId != m.first) {
                        of = &world.objects.at(m.first);
                        same = sameSmoothBody(*window.lattice, *of);
                    }
                    if (same) window.add(*of, of->bricks[m.second]);
                }
            }
        }
        std::map<std::pair<const BrickObject*, int>, BrickObject> cubes;
        if (!some) brickJoinFull(list, cubes, out[0].details);
        brickSmoothLevel(reg, list, windows, out[0].details);
        brickEmit(out[0], list, reg.offset, reg.index, 0);
    }
    if (!(wanted & ~1u)) return;
    std::map<int, std::vector<uint32_t>> all = brickBricksAround(world, g, reg, bricks), smooth;
    std::map<int, std::vector<std::vector<uint32_t>>> details;
    for (const std::pair<const int, std::vector<uint32_t>>& o : bricks) {
        std::vector<uint32_t>& with = all[o.first];
        with.insert(with.begin(), o.second.begin(), o.second.end());
        const BrickObject& obj = world.objects.at(o.first);
        if (obj.blends()) details[o.first] = brickOwnColors(obj, with);
    }
    for (const std::pair<const int, std::vector<uint32_t>>& o : all)
        if (world.objects.at(o.first).smoothness > 0.0f) smooth.insert(o);
    for (uint32_t level = 1; level < BRICK_LEVELS; ++level) {
        if (!((wanted >> level) & 1u)) continue;
        const std::unordered_map<int, BrickObject> objects = brickFarObjects(world, bricks, level), body = brickFarObjects(world, smooth, level);
        list.clear();
        windows.clear();
        for (const std::pair<const int, std::vector<uint32_t>>& o : bricks) {
            const BrickObject& far = objects.at(o.first);
            bool known = far.smoothness <= 0.0f;
            for (const SmoothWindow& w : windows) known = known || sameSmoothBody(*w.lattice, far);
            if (!known) windows.emplace_back(far, reg);
            BrickColors of = brickFarColors(world.objects.at(o.first), all.at(o.first), o.second.size(), details[o.first], level);
            for (const Brick& fb : far.bricks) list.push_back({&far, &fb, g.paletteRanges.at(o.first).at, std::move(of[fb.key])});
        }
        for (SmoothWindow& window : windows)
            for (const std::pair<const int, BrickObject>& o : body)
                if (sameSmoothBody(*window.lattice, o.second) || o.first == window.lattice->objectId)
                    for (const Brick& b : o.second.bricks) window.add(o.second, b);
        std::map<std::pair<const BrickObject*, int>, BrickObject> cubes;
        brickJoinFull(list, cubes, out[level].details);
        brickSmoothLevel(reg, list, windows, out[level].details);
        brickEmit(out[level], list, reg.offset, reg.index, brickFarMark(level));
    }
}

struct AwayBricks {
    BrickWorld world;
    BrickGPUData part;
    std::vector<BrickRegionKey> keys;
    std::vector<std::array<int, 4>> places;
    std::map<int, std::vector<Eigen::AlignedBox3d>> reach;

    BrickObject& copyOf(const BrickGPUData& all, const BrickObject& obj) {
        const std::pair<std::unordered_map<int, BrickObject>::iterator, bool> made = world.objects.try_emplace(obj.objectId);
        if (made.second) {
            made.first->second.copyAllButBricks(obj);
            part.paletteRanges.emplace(obj.objectId, all.paletteRanges.at(obj.objectId));
        }
        return made.first->second;
    }

    void add(BrickObject& copy, Brick&& b) {
        const std::map<int, std::vector<Eigen::AlignedBox3d>>::const_iterator boxes = reach.find(copy.turned ? copy.objectId : BRICK_NO_OWNER);
        if (b.empty() || boxes == reach.end()) return;
        const Eigen::Vector3d middle = copy.brickMiddle(b.key);
        bool near = false;
        for (const Eigen::AlignedBox3d& box : boxes->second) near = near || box.contains(middle);
        if (!near) return;
        Brick& to = copy.brickAt(b.key);
        if (!to.empty()) b.showAlso(to);
        to = std::move(b);
    }
};

///@brief Copies a region and the bricks around it that its colors and normals depend on, to build it elsewhere
///@param part Receives the region as its first
inline void brickCopyRegion(const BrickWorld& world, const BrickGPUData& g, const BrickRegion& reg, BrickWorld& bricks, BrickGPUData& part) {
    constexpr int BLEND_REACH = 12, FAR_REACH = 64, SMOOTH_REACH = 8;
    constexpr size_t FEW = 2000;
    part.regionSizes = g.regionSizes;
    std::unordered_map<int, size_t> count;
    for (const std::pair<int, uint32_t>& m : reg.members) ++count[m.first];
    const std::pair<int, uint32_t>& any = reg.members[0];
    const BrickRegionKey here = brickRegionKeyOf(g, world.objects.at(any.first), world.objects.at(any.first).bricks[any.second].key);
    const Eigen::Vector3d lo = worldMeters(reg.offset), hi = lo + Eigen::Vector3d::Constant(reg.size);
    for (int k = 0; k < 27; ++k) {
        const int n = (k + 13) % 27;
        const BrickRegionKey key{here.owner, here.size, here.x + n % 3 - 1, here.y + n / 3 % 3 - 1, here.z + n / 9 - 1};
        const std::map<BrickRegionKey, uint32_t>::const_iterator at = g.regionOf.find(key);
        if (at == g.regionOf.end()) continue;
        const BrickRegion& from = g.regions[at->second];
        BrickRegion& to = part.regions.emplace_back();
        part.regionOf.emplace(key, uint32_t(part.regions.size() - 1));
        to.owner = from.owner;
        to.offset = from.offset;
        to.size = from.size;
        to.index = from.index;
        const BrickObject* of = nullptr;
        BrickObject* copy = nullptr;
        Eigen::Vector3d margin = Eigen::Vector3d::Zero();
        for (const std::pair<int, uint32_t>& m : from.members) {
            if (!of || of->objectId != m.first) {
                of = &world.objects.at(m.first);
                const std::pair<std::unordered_map<int, BrickObject>::iterator, bool> made = bricks.objects.try_emplace(m.first);
                copy = &made.first->second;
                if (made.second) {
                    copy->copyAllButBricks(*of);
                    part.paletteRanges.emplace(m.first, g.paletteRanges.at(m.first));
                }
                const int reach = of->blends() ? (count[m.first] < FEW ? FAR_REACH : BLEND_REACH) : SMOOTH_REACH;
                margin.setConstant(double(reach * BRICK_DIM) * of->voxelSize);
            }
            const Brick& b = of->bricks[m.second];
            if (k > 0) {
                const Eigen::Vector3d middle = of->brickMiddle(b.key);
                if (((middle + margin).array() < lo.array()).any() || ((middle - margin).array() > hi.array()).any()) continue;
            }
            const uint32_t i = copy->addBrick(b.key);
            copy->bricks[i] = b;
            to.members.push_back({m.first, i});
        }
    }
}

inline std::vector<uint32_t> brickFlattenDirty(BrickWorld& world, BrickGPUData& g, std::vector<std::pair<uint32_t, Eigen::AlignedBox3f>>& boxes) {
    std::vector<uint32_t> stale;
    for (std::pair<const int, BrickObject>& o : world.objects) {
        BrickObject& obj = o.second;
        if (obj.changed.empty()) continue;
        const bool blended = obj.blends();
        const int reach = blended ? BrickSurroundings::BLEND_REACH : obj.smoothness > 0.0f ? 1 : 0;
        for (uint32_t i : obj.changed) {
            const Brick& b = obj.bricks[i];
            const uint32_t r = brickRegionFor(g, obj, b.key);
            BrickRegion& reg = g.regions[r];
            if (!b.empty()) {
                if (b.listed) reg.box.extend(brickBoxIn(reg, obj, b));
                else brickAddToRegion(reg, obj, i);
            }
            const Vec3 low = brickMinAt(obj.start - worldMeters(reg.offset), obj.voxelSize, b);
            boxes.push_back({r, Eigen::AlignedBox3f(low, low + Vec3::Constant(obj.voxelSize * BRICK_DIM))});
            g.touched.add(obj, blended, b.key);
            for (int n = 0; n < (reach > 0 ? 8 : 1); ++n) {
                const BrickKey k{b.key.x + (n & 1 ? reach : -reach), b.key.y + (n & 2 ? reach : -reach), b.key.z + (n & 4 ? reach : -reach)};
                const std::map<BrickRegionKey, uint32_t>::const_iterator at = g.regionOf.find(brickRegionKeyOf(g, obj, k));
                if (at == g.regionOf.end() || g.regions[at->second].stale) continue;
                g.regions[at->second].stale = true;
                stale.push_back(at->second);
            }
            if (!g.regions[r].stale) {
                g.regions[r].stale = true;
                stale.push_back(r);
            }
        }
    }
    for (uint32_t r : std::exchange(g.emptied, {})) {
        if (!std::exchange(g.regions[r].stale, true)) stale.push_back(r);
        boxes.push_back({r, g.regions[r].box});
    }
    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t s = 0; s < stale.size(); ++s) {
        BrickRegion& reg = g.regions[stale[s]];
        for (uint32_t i = 0; i < reg.members.size();) {
            const std::unordered_map<int, BrickObject>::iterator of = world.objects.find(reg.members[i].first);
            Brick* b = of == world.objects.end() ? nullptr : &of->second.bricks[reg.members[i].second];
            if (!b || b->empty()) {
                if (b) b->listed = false;
                brickTakeOut(reg, i);
                continue;
            }
            if (reg.inOrder && (b->dirty || g.touched.reach(of->second, b->key))) reg.again.push_back(i);
            ++i;
        }
        std::sort(reg.again.begin(), reg.again.end());
        reg.again.erase(std::unique(reg.again.begin(), reg.again.end()), reg.again.end());
        reg.again.erase(std::lower_bound(reg.again.begin(), reg.again.end(), uint32_t(reg.members.size())), reg.again.end());
    }
    g.touched = BrickSurroundings();
    for (std::pair<const int, BrickObject>& o : world.objects) {
        for (uint32_t i : o.second.changed) o.second.bricks[i].dirty = false;
        o.second.changed.clear();
    }
    for (uint32_t r : stale) {
        g.regions[r].stale = false;
        g.regions[r].version = ++g.versions;
        if (g.regions[r].owner == BRICK_NO_OWNER || !g.regions[r].members.empty() || !g.regions[r].away.empty()) continue;
        for (std::map<BrickRegionKey, uint32_t>::iterator at = g.regionOf.begin(); at != g.regionOf.end(); ++at)
            if (at->second == r) {
                g.regionOf.erase(at);
                g.spareRegions.push_back(r);
                break;
            }
    }
    return stale;
}

static PFN_vkGetAccelerationStructureBuildSizesKHR pfn_vkGetAccelerationStructureBuildSizesKHR = nullptr;
static PFN_vkCreateAccelerationStructureKHR pfn_vkCreateAccelerationStructureKHR = nullptr;
static PFN_vkCmdBuildAccelerationStructuresKHR pfn_vkCmdBuildAccelerationStructuresKHR = nullptr;
static PFN_vkDestroyAccelerationStructureKHR pfn_vkDestroyAccelerationStructureKHR = nullptr;
static PFN_vkGetAccelerationStructureDeviceAddressKHR pfn_vkGetAccelerationStructureDeviceAddressKHR = nullptr;
static constexpr uint32_t VCT_RES = 128;
static constexpr uint32_t FAR_VIEW_RES = 32;
static constexpr uint32_t GROUND_SIZE = 64;
static constexpr int GROUND_LEVELS = 7;
static constexpr double GROUND_CELL = 160.0;
static constexpr uint32_t GROUND_RAYS = 256;
static constexpr uint32_t GROUND_CELLS = (4 * GROUND_SIZE * GROUND_SIZE - 1) / 3;
static constexpr uint32_t EXPOSURE_SPOTS = 64 * 32;
static constexpr int SKY_GRID_W = 256;
static constexpr int SKY_GRID_H = 128;
static constexpr int FAR_VIEW_FIRST = 16;
static constexpr uint32_t GUIDE_STRIDE = 9;
static constexpr uint32_t WF_PATH_STRIDE = 6 * 4 * sizeof(float);
static constexpr uint32_t WF_PATHHIT_STRIDE= 2 * 4 * sizeof(float);
static constexpr uint32_t WF_SHADOW_STRIDE = 4 * 4 * sizeof(float);
static constexpr uint32_t WF_COUNTER_SIZE = 16 * sizeof(uint32_t);
static constexpr VkDeviceSize WF_OFF_EXTEND_ARGS = 16;
static constexpr VkDeviceSize WF_OFF_SHADE_ARGS  = 32;
static constexpr VkDeviceSize WF_OFF_SHADOW_ARGS = 48;

static constexpr int MAX_SKY_LIGHTS = 2;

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
    int fogVolumeCount;
    int tileW;
    int tileH;
    int wcEnabled;
    uint32_t wcCapacity;
    uint32_t wcFrame;
    int wcMaxAge;
    int guideWidth;
    int guideHeight;
    int padGuide[2] = {};
    Vec3 viewOrigin = Vec3::Zero();
    float pad0;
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
    int skyLightCount;
    int pixelListMode = 0;
    int fogGridCells = 0;
    alignas(16) float skyLightDir[MAX_SKY_LIGHTS][4] = {};
    alignas(16) float skyLightE[MAX_SKY_LIGHTS][4] = {};
    alignas(16) float skyRotation[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    alignas(16) float skyUp[4] = {};
    alignas(16) float skyEast[4] = {};
    alignas(16) float skyImpRotation[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    alignas(16) float skyLightDisc[MAX_SKY_LIGHTS][4] = {};
    Vec3 ddgiFineOrigin = Vec3::Zero();
    float ddgiFineEnabled = 0.0f;
    Vec3 ddgiFineSpacing = Vec3::Zero();
    float ddgiFineNormalBias = 0.0f;
    int ddgiFineScroll[3] = {};
    int padFine = 0;
};
static_assert(offsetof(GPUCameraData, ddgiFineOrigin) % 16 == 0);
static_assert(offsetof(GPUCameraData, skyLightDir) % 16 == 0);
static_assert(offsetof(GPUCameraData, origin) % 16 == 0);
static_assert(offsetof(GPUCameraData, dir) % 16 == 0);
static_assert(offsetof(GPUCameraData, up) % 16 == 0);
static_assert(offsetof(GPUCameraData, right) % 16 == 0);
static_assert(offsetof(GPUCameraData, skylight) % 16 == 0);
static_assert(offsetof(GPUCameraData, bgColor) % 16 == 0);
static_assert(offsetof(GPUCameraData, viewOrigin) % 16 == 0);
static_assert(offsetof(GPUCameraData, ddgiOrigin) % 16 == 0);
static_assert(offsetof(GPUCameraData, ddgiSpacing) % 16 == 0);
#include "dispatchprobe.inl"

///@brief One cell of the world cache (WorldCacheEntry in world_cache.glsl)
struct alignas(16) GPUWorldCacheEntry {
    uint32_t key;
    uint32_t frame;
    uint32_t frames;
    uint32_t sumN;
    uint32_t sumR;
    uint32_t sumG;
    uint32_t sumB;
    uint32_t pad;
    float irradiance[4];
};

///@brief World cache parameters (WorldCacheParams in world_cache.glsl)
struct alignas(16) GPUWorldCacheParams {
    int viewCell[3];
    int pad0;
    uint32_t capacity;
    uint32_t frame;
    uint32_t enabled;
    uint32_t maxAge;
    uint32_t touchedCapacity;
    uint32_t lightingFrame;
    uint32_t pad[2];
    float fog[4];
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
    float anisotropy;   // Henyey-Greenstein g
    Vec3 scatter;
    float invNoiseScale;   // 1 / wisp size; 0 = uniform
    Vec3 absorb;
    float noiseAmount;
    Vec3 drift;            // wisp movement per frame
    float heightScale;     // 0 = no falloff
    int gridDim[3];        // cells of the volume's light grid per axis
    int gridOffset;        // its first cell in fogLightBuffer
};

///@brief A group of nearby light proxies, sampled as one light when choosing what to sample
struct alignas(16) GPULightCluster {
    Vec3 center;          // power-weighted centre of the members
    float radius;         // bounding sphere around the members' boxes
    Vec3 intensity;       // summed emitted radiance x face area (irradiance x distance^2, roughly)
    float reach;          // distance past which its light is below the reach threshold
    uint32_t first;       // first member in the light index list
    uint32_t count;       // members
    uint32_t flicker = 0;
    uint32_t pad = 0;
};

static constexpr float LIGHT_CLUSTER_RADIUS = 1.0f;
///@property Clusters of small voxels are smaller: this many voxels
static constexpr float LIGHT_CLUSTER_VOXELS = 40.0f;
static constexpr float LIGHT_REACH_FRACTION = 0.01f;
static constexpr float LIGHT_REACH_FLOOR = 2e-4f;
///@property How much stronger daylight hides flicker than its brightness here says, as real sunlight outshines a fire far more
static constexpr float FLICKER_DAYLIGHT = 32.0f;
static constexpr float FLICKER_LEAST = 0.01f;
static constexpr float LIGHT_GRID_MIN_CELL = 1.0f;
static constexpr int LIGHT_GRID_MAX_AXIS = 64;
static constexpr uint32_t LIGHT_GRID_CELL_CAP = 32;
static constexpr uint32_t LIGHT_GRID_HEADER = 8;
///@property Cells near clusters smaller than they are split this many ways per axis, this often
static constexpr int LIGHT_GRID_SPLIT = 4;
static constexpr int LIGHT_GRID_SPLITS = 4;
static constexpr uint32_t LIGHT_GRID_SPLIT_BIT = 1u << 31;

static constexpr float FOG_GRID_CELL = 0.25f;
///@property Small volumes have at least this many cells along their longest side
static constexpr float FOG_GRID_MIN_CELLS = 32.0f;
static constexpr int FOG_GRID_MAX_AXIS = 128;
static constexpr uint32_t FOG_GRID_MAX_CELLS = 262144;
static constexpr int FOG_GRID_VEC4S = 4;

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
    int resolution;
    int size[3];
    int pad1;
};

struct VCTVoxelizePush {
    uint32_t listCount;
    uint32_t first, pad1, pad2;
    int regionMin[4];
    int regionMax[4];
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
    Device,
    Host,
    HostCached,
};

///@property Frames in flight: each slot has its own command buffer, descriptor sets and output buffers.
///       2 overlaps one frame's readback with the next frame's rendering; 3 leaves room for one more
///       stage (e.g. physics on a second GPU) without stalling. Any count of 2 or more works
static constexpr uint32_t GPU_FRAME_SLOTS = 2;

///@brief Unpacks a frame packed by pack_size / pack_scan / pack_write (format in pack_common.glsl)
///       into top-down 8-bit RGB. Tiles unpack independently, so they are spread over all cores
///@param words Packed stream
///@param count Words in it
///@param rgb Receives width * height * 3 bytes
///@return False if the stream does not have the length its tile headers give
inline bool unpackPresentTiles(const uint32_t* words, size_t count, uint32_t width, uint32_t height, uint8_t* rgb) {
    TIME_FUNCTION;
    constexpr uint32_t T = 8;
    const uint32_t tilesX = (width + T - 1) / T;
    const uint32_t tiles = tilesX * ((height + T - 1) / T);
    if (count < tiles) return false;
    for (uint32_t t = 0; t < tiles; ++t) {
        const size_t o = words[t];
        if (o < tiles || o + 2 > count) return false;
        const uint32_t h = words[o];
        if (o + 2 + 2 * ((h & 15u) + ((h >> 4) & 15u) + ((h >> 8) & 15u)) > count) return false;
    }
    // Tiles decode in groups of L, one tile per lane: the predictor's chain runs along each tile's
    // rows, so lanes (tiles) are independent and the inner loops vectorize across them
    constexpr uint32_t L = 8;
    const int64_t groups = int64_t((tiles + L - 1) / L);
    #pragma omp parallel for schedule(static)
    for (int64_t g = 0; g < groups; ++g) {
        const uint32_t t0 = uint32_t(g) * L;
        const uint32_t n = std::min(L, tiles - t0);
        alignas(32) int32_t r[3][T * T][L] = {};
        alignas(32) int32_t v[3][T * T][L];
        alignas(32) int32_t corner[3][L] = {};
        for (uint32_t k = 0; k < n; ++k) {
            const uint32_t* w = words + words[t0 + k];
            const uint32_t header = w[0], first = w[1];
            const uint32_t* data = w + 2;
            for (uint32_t c = 0; c < 3; ++c) {
                corner[c][k] = int32_t((first >> (8 * c)) & 0xFFu);
                // residuals: 64 values of b bits, LSB-first, read through a 64-bit window
                const uint32_t b = (header >> (4 * c)) & 15u;
                if (b == 0) continue;
                const uint64_t mask = (uint64_t(1) << b) - 1;
                for (uint32_t i = 0, pos = 0; i < T * T; ++i, pos += b) {
                    const uint32_t wi = pos >> 5;
                    const uint64_t window = uint64_t(data[wi]) | (wi + 1 < 2 * b ? uint64_t(data[wi + 1]) << 32 : 0);
                    const uint32_t z = uint32_t((window >> (pos & 31u)) & mask);
                    r[c][i][k] = int32_t(z >> 1) ^ -int32_t(z & 1u);   // zigzag: 0,1,2,3 -> 0,-1,1,-2
                }
                data += 2 * b;
            }
        }
        // same in-tile predictor as pack.comp: raw corner, left on the first row, top on the
        // first column, MED (as a clamp of a + u - d to [min(a,u), max(a,u)]) elsewhere
        for (uint32_t c = 0; c < 3; ++c) {
            int32_t (*vc)[L] = v[c];
            const int32_t (*rc)[L] = r[c];
            for (uint32_t k = 0; k < L; ++k) vc[0][k] = corner[c][k];
            for (uint32_t x = 1; x < T; ++x)
                for (uint32_t k = 0; k < L; ++k) vc[x][k] = (vc[x - 1][k] + rc[x][k]) & 255;
            for (uint32_t y = 1; y < T; ++y) {
                const uint32_t i0 = y * T;
                for (uint32_t k = 0; k < L; ++k) vc[i0][k] = (vc[i0 - T][k] + rc[i0][k]) & 255;
                for (uint32_t x = 1; x < T; ++x) {
                    const uint32_t i = i0 + x;
                    for (uint32_t k = 0; k < L; ++k) {
                        const int32_t a = vc[i - 1][k], u = vc[i - T][k], d = vc[i - T - 1][k];
                        const int32_t hi = std::max(a, u), lo = std::min(a, u);
                        const int32_t p = std::max(lo, std::min(hi, a + u - d));
                        vc[i][k] = (p + rc[i][k]) & 255;
                    }
                }
            }
        }
        for (uint32_t k = 0; k < n; ++k) {
            const uint32_t t = t0 + k;
            const uint32_t x0 = (t % tilesX) * T, y0 = (t / tilesX) * T;
            const uint32_t nx = std::min(T, width - x0), ny = std::min(T, height - y0);
            for (uint32_t ly = 0; ly < ny; ++ly) {
                uint8_t* dst = rgb + (size_t(y0 + ly) * width + x0) * 3;
                for (uint32_t lx = 0; lx < nx; ++lx) {
                    const uint32_t i = ly * T + lx;
                    dst[3 * lx] = uint8_t(v[0][i][k]);
                    dst[3 * lx + 1] = uint8_t(v[1][i][k]);
                    dst[3 * lx + 2] = uint8_t(v[2][i][k]);
                }
            }
        }
    }
    return true;
}
struct ComputeLayout {
    VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorSet sets[GPU_FRAME_SLOTS] = {};
    std::vector<VkDescriptorType> types;
    std::vector<uint32_t> brickBindings;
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

///@brief Clusters uploaded at least: the shaders loop over the whole buffer, so unused ones must be zero
static constexpr size_t LIGHT_CLUSTERS_MIN = 8;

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
    uint64_t slotTicket[FRAME_SLOTS] = {};

    ComputeLayout fastLayout;
    ComputeLayout smoothLayout;
    ComputeLayout blendLayout;
    ComputeLayout presentLayout;
    ComputeLayout packLayout;
    VkPipeline packPipeline = VK_NULL_HANDLE;
    uint32_t copyQueueFamily = UINT32_MAX;
    VkQueue copyQueue = VK_NULL_HANDLE;
    VkCommandPool copyPool = VK_NULL_HANDLE;
    VkSemaphore copyTimeline = VK_NULL_HANDLE;
    uint64_t copyValue = 0;
    std::mutex copyQueueMutex;
    GpuBuffer presentDevice[GPU_FRAME_SLOTS];
    GpuBuffer packedDevice[GPU_FRAME_SLOTS];
    GpuBuffer packedHost[GPU_FRAME_SLOTS];
    GpuBuffer packTotal[GPU_FRAME_SLOTS];
    GpuBuffer packUsed;
    uint32_t packWidth[GPU_FRAME_SLOTS] = {};
    uint32_t packHeight[GPU_FRAME_SLOTS] = {};
    ComputeLayout guidedCoeffLayout;
    ComputeLayout samplePlanLayout;
    ComputeLayout detailImportanceLayout;
    ComputeLayout detailSelectLayout;
    ComputeLayout detailAccumLayout;
    ComputeLayout outputTemporalLayout;
    ComputeLayout surfaceLightLayout;
    ComputeLayout bloomLayout;
    ComputeLayout exposureLayout;
    ComputeLayout wcResolveLayout;
    VkPipeline wcResolvePipeline = VK_NULL_HANDLE;
    ComputeLayout brickDetailLayout;
    VkPipeline brickNormalsPipe = VK_NULL_HANDLE, brickColorsPipe = VK_NULL_HANDLE;
    GpuBuffer wcTouchedBuffer;
    GpuBuffer wcParamsBuffer[GPU_FRAME_SLOTS];
    ComputeLayout wfLayout;
    ComputeLayout svgfReprojectLayout;
    ComputeLayout svgfMomentsLayout;

    VkPipeline fastPipeline = VK_NULL_HANDLE;
    VkPipeline guidePipeline = VK_NULL_HANDLE;
    VkPipeline guideLayersPipeline = VK_NULL_HANDLE;
    VkPipeline lightningPipeline = VK_NULL_HANDLE;
    VkPipeline smoothPipeline = VK_NULL_HANDLE;
    VkPipeline blendPipeline = VK_NULL_HANDLE;
    VkPipeline presentPipeline = VK_NULL_HANDLE;

    // Showing frames in a window (naturewalk): the frame goes to displayImage on the GPU and the
    // window samples it, with no readback. presentInstanceExtensions and presentSurface are set
    // before init (requestPresentation, createInstance, setPresentSurface)
    std::vector<const char*> presentInstanceExtensions;
    VkSurfaceKHR presentSurface = VK_NULL_HANDLE;
    bool displayDirect = false;
    float guideSupersample = 0.0f;
    VkImage displayImage = VK_NULL_HANDLE;
    VkDeviceMemory displayMemory = VK_NULL_HANDLE;
    VkImageView displayView = VK_NULL_HANDLE;
    uint32_t displayWidth = 0;
    uint32_t displayHeight = 0;
    uint64_t displayGeneration = 0;
    ComputeLayout displayLayout;
    VkPipeline displayPipeline = VK_NULL_HANDLE;
    VkPipeline guidedCoeffPipeline = VK_NULL_HANDLE;
    VkPipeline samplePlanPipeline = VK_NULL_HANDLE;
    VkPipeline detailImportancePipeline = VK_NULL_HANDLE;
    VkPipeline detailSelectPipeline = VK_NULL_HANDLE;
    VkPipeline detailAccumPipeline = VK_NULL_HANDLE;
    VkPipeline outputTemporalPipeline = VK_NULL_HANDLE;
    VkPipeline surfaceLightPipeline = VK_NULL_HANDLE;
    VkPipeline bloomPipeline = VK_NULL_HANDLE;
    VkPipeline exposurePipeline = VK_NULL_HANDLE;
    ///@property Whether any steady object spreads light under its surface
    bool surfaceEffects = false;
    ///@property Where light flickers enough to see
    Eigen::AlignedBox3f firelit;
    ///@property How much light on a surface it takes for flicker to show half as much
    float daylight = 0.0f;
    Vec3 skyward = Vec3::UnitY();
    VkPipeline wfInitPipe = VK_NULL_HANDLE;
    VkPipeline wfArgsPipe = VK_NULL_HANDLE;
    VkPipeline wfExtendPipe = VK_NULL_HANDLE;
    VkPipeline wfExtendPrimaryPipe = VK_NULL_HANDLE;
    VkPipeline wfShadePipe = VK_NULL_HANDLE;
    VkPipeline wfShadowPipe = VK_NULL_HANDLE;
    VkPipeline wfFinalizePipe = VK_NULL_HANDLE;
    VkPipeline ddgiUpdatePipe = VK_NULL_HANDLE;
    VkPipeline farViewPipe = VK_NULL_HANDLE;
    VkPipeline farViewFastPipe = VK_NULL_HANDLE;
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
    GpuBuffer wfShadowLightBuf;
    GpuBuffer guidedCoeffBuffer;
    GpuBuffer guideBuffer;
    GpuBuffer guideLayersBuffer;

    // Detail pass: sparse full-resolution samples where the low-resolution base cannot resolve
    // the lighting (see planDetail)
    GpuBuffer detailImportanceBuffer;
    GpuBuffer detailStatsBuffer;
    GpuBuffer detailListBuffer;
    GpuBuffer detailAdaptiveBuffer;
    GpuBuffer detailPixelBuffer;
    GpuBuffer detailGBuffer;
    GpuBuffer detailSlotBuffer;
    GpuBuffer detailHistBuffer[2];
    VkDescriptorSet wfDetailSet[FRAME_SLOTS] = {};
    uint32_t detailCapacity = 0;
    uint32_t detailHistSlot = 0;
    bool detailHistValid = false;
    bool detailActive = false;
    struct PrevCamera {
        float origin[3] = {0, 0, 0};
        float invDir[3] = {0, 0, 1};
        float invRight[3] = {1, 0, 0};
        float invUp[3] = {0, 1, 0};
        float tanfovx = 1.0f;
        float tanfovy = 1.0f;
    };
    PrevCamera detailPrevCam;

    // Full-resolution history after the blend (output_temporal.comp)
    GpuBuffer blendFoundBuffer;
    GpuBuffer outputHistBuffer[2];
    uint32_t outputHistSlot = 0;
    bool outputHistValid = false;
    uint32_t outputHistWidth = 0, outputHistHeight = 0;
    /// the previous frame's camera as a dual basis, for reprojecting a world position into it
    PrevCamera outputPrevCam;

    void shiftHistory(const Vec3& by) {
        for (PrevCamera* c : {&svgfPrevCam, &detailPrevCam, &outputPrevCam})
            for (int i = 0; i < 3; ++i) c->origin[i] -= by[i];
        vctBuiltMin -= by;
    }

    ///@brief Stores a camera's dual basis (rows that turn a world offset into its forward, right
    ///       and up coordinates) for reprojection next frame
    ///@return False for a degenerate camera
    static bool storeDualBasis(const GPUCameraData& c, PrevCamera& out) {
        const Vec3 d = c.dir, r = c.right, u = c.up;
        const Vec3 rXu = r.cross(u);
        const float det = d.dot(rXu);
        if (std::abs(det) <= 1e-12f) return false;
        const float inv = 1.0f / det;
        const Vec3 iD = rXu * inv, iR = u.cross(d) * inv, iU = d.cross(r) * inv;
        for (int i = 0; i < 3; ++i) {
            out.origin[i] = c.origin[i];
            out.invDir[i] = iD[i];
            out.invRight[i] = iR[i];
            out.invUp[i] = iU[i];
        }
        out.tanfovx = c.tanfovx;
        out.tanfovy = c.tanfovy;
        return true;
    }
    GpuBuffer nodeBuffer;
    GpuBuffer outBuffer;
    GpuBuffer uboBuffer;
    GpuBuffer fastPointBuffer;
    GpuBuffer skyboxBuffer;
    GpuBuffer skyImportanceBuffer;
    GpuBuffer lightBuffer;
    GpuBuffer fogBuffer;
    GpuBuffer boltBuffer;
    GpuBuffer flashBuffer;
    bool lightning = false;
    uint64_t uploadedSkyId = 0;
    ComputeLayout skyMapLayout;
    VkPipeline skyMapPipeline = VK_NULL_HANDLE;
    GpuBuffer airTableBuffer;
    uint64_t uploadedTables = 0;
    GpuBuffer airImportanceBuffer;
    bool airFresh = true;
    bool hasAir = false;
    uint32_t airFrame = 0;
    uint32_t airPart = 0;
    float exposure = 0.0f;
    float mostExposure = 0.0f;
    float saturation = 1.3f;
    float contrast = 1.35f;
    bool exposureFresh = true;
    float frameSeconds = 1.0f / 60.0f;
    GpuBuffer exposureBuffer;
    float bloom = 0.02f;
    GpuBuffer bloomBuffer;
    float brightest() const { return exposure > 0.0f ? 8.0f : 1.0f; }
    bool adaptsExposure() const { return exposure > 0.0f && mostExposure > exposure; }
    GpuBuffer lightClusterBuffer;
    GpuBuffer lightGridBuffer;
    GpuBuffer lightClusterOfBuffer;
    GpuBuffer fogLightBuffer;
    bool fogGridValid = false;
    uint64_t fogGridSignature = 0;
    VkPipeline fogLightPipe = VK_NULL_HANDLE;
    GpuBuffer finalOutBuffer[FRAME_SLOTS];
    GpuBuffer finalScratchBuffer;
    GpuBuffer lowResOutBuffer;
    GpuBuffer adaptiveBuffer;
    GpuBuffer xferStagingBuffer;
    GpuBuffer smoothScratchBuffer;
    GpuBuffer worldCacheBuffer;
    GpuBuffer ddgiIrradianceBuffer;
    GpuBuffer ddgiDepthBuffer;
    GpuBuffer farViewBuffer;
    int farViewFrames = 0;
    VkPipeline groundColorPipe = VK_NULL_HANDLE;
    bool groundFresh = true;
    uint32_t groundNext = 0;
    VkPipeline farViewFrom = VK_NULL_HANDLE;
    GpuBuffer gbufferBuffer;
    GpuBuffer reservoirBuffer;
    GpuBuffer placeholderBuffer;
    GpuBuffer ptCameraBuffer;
    VkDeviceSize ptCameraStride = 0;
    std::vector<uint8_t> ptCameraHost;
    bool wfDescStale = true;
    std::vector<VkDescriptorSet> smoothSets[FRAME_SLOTS];

    VkDescriptorPool descriptorPool = VK_NULL_HANDLE;

    static constexpr int SVGF_HIST_STRIDE = 12;
    GpuBuffer svgfHistBuffer[2];
    GpuBuffer svgfVarBuffer[2];
    int svgfHistSlot = 0;
    bool svgfHistValid = false;
    uint32_t svgfWidth = 0, svgfHeight = 0;
    PrevCamera svgfPrevCam;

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
        const uint64_t copied = std::exchange(brickCopyWait, 0);
        const VkPipelineStageFlags anywhere = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        VkTimelineSemaphoreSubmitInfo ts{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
        ts.waitSemaphoreValueCount = copied ? 1 : 0;
        ts.pWaitSemaphoreValues = &copied;
        ts.signalSemaphoreValueCount = 1;
        ts.pSignalSemaphoreValues = &e.ticket;
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.pNext = &ts;
        si.waitSemaphoreCount = copied ? 1 : 0;
        si.pWaitSemaphores = &brickCopyTimeline;
        si.pWaitDstStageMask = &anywhere;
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
    ///@param shared Used by the copy queue too (concurrent sharing when it is another family)
    bool ensureBuffer(GpuBuffer& b, VkDeviceSize bytes, VkBufferUsageFlags usage,
                      GpuMemory kind = GpuMemory::Device, bool shared = false) {
        if (b.buffer && bytes <= b.capacity) return false;
        if (b.buffer) {
            finish();   // recorded or running work may still use the old buffer
            destroyBuffer(b);
        }
        VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bufferInfo.size = bytes;
        bufferInfo.usage = usage;
        bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        const uint32_t families[2] = {queueFamilyIndex, copyQueueFamily};
        if (shared && copyQueue && copyQueueFamily != queueFamilyIndex) {
            bufferInfo.sharingMode = VK_SHARING_MODE_CONCURRENT;
            bufferInfo.queueFamilyIndexCount = 2;
            bufferInfo.pQueueFamilyIndices = families;
        }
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
        if (vkAllocateMemory(device, &allocInfo, nullptr, &b.memory) != VK_SUCCESS) {
            std::cerr << "GPU memory: no room for a buffer of " << bytes / 1048576 << " MB" << std::endl;
            vkDestroyBuffer(device, b.buffer, nullptr);
            b = GpuBuffer{};
            return false;
        }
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
    ///@param brickBindings The brick arrays, in brickBankBuffer order, which writeSet fills in by itself
    ComputeLayout makeComputeLayout(uint32_t count, VkDescriptorType type,
                                    std::initializer_list<std::pair<uint32_t, VkDescriptorType>> others,
                                    uint32_t pushBytes, bool perFrame = true, const std::vector<uint32_t>& brickBindings = {}) {
        std::vector<VkDescriptorSetLayoutBinding> bindings(count);
        for (uint32_t i = 0; i < count; ++i) bindings[i] = {i, type, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        for (const auto& o : others) bindings[o.first].descriptorType = o.second;
        for (uint32_t b : brickBindings) bindings[b].descriptorCount = BRICK_MAX_BANKS;

        ComputeLayout l;
        l.brickBindings = brickBindings;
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
        std::vector<VkDescriptorBufferInfo> banks(l.brickBindings.size() * BRICK_MAX_BANKS);
        for (uint32_t k = 0; k < l.brickBindings.size(); ++k) {
            for (uint32_t i = 0; i < BRICK_MAX_BANKS; ++i) {
                const VkBuffer b = brickBankBuffer(k, i);
                banks[k * BRICK_MAX_BANKS + i] = {b ? b : placeholderBuffer.buffer, 0, VK_WHOLE_SIZE};
            }
            VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w.dstSet = set;
            w.dstBinding = l.brickBindings[k];
            w.descriptorCount = BRICK_MAX_BANKS;
            w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w.pBufferInfo = &banks[k * BRICK_MAX_BANKS];
            writes.push_back(w);
        }
        if (!writes.empty()) vkUpdateDescriptorSets(device, uint32_t(writes.size()), writes.data(), 0, nullptr);
    }

    ///@brief Creates a compute pipeline from a SPIR-V file
    ///@param l Layout the shader was written for
    ///@param spvPath Path of the compiled shader
    ///@param variant Value of the shader's constant 3
    ///@return The pipeline, or VK_NULL_HANDLE when the shader is missing
    VkPipeline makeComputePipeline(const ComputeLayout& l, const char* spvPath, uint32_t variant = 0) {
        VkShaderModule module = createShaderModule(device, spvPath);
        if (!module) return VK_NULL_HANDLE;
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.pName = "main";
        ci.stage.module = module;
        const uint32_t constants[4] = {brickBanksUsed, brickBankBits, brickMatBankBits, variant};
        const VkSpecializationMapEntry entries[4] = {{0, 0, 4}, {1, 4, 4}, {2, 8, 4}, {3, 12, 4}};
        const VkSpecializationInfo brickConstants{4, entries, sizeof(constants), constants};
        if (!l.brickBindings.empty()) ci.stage.pSpecializationInfo = &brickConstants;
        ci.layout = l.layout;
        VkPipeline pipeline = VK_NULL_HANDLE;
        vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &ci, nullptr, &pipeline);
        vkDestroyShaderModule(device, module, nullptr);
        return pipeline;
    }

    struct PipelineSource {
        VkPipeline* to;
        const ComputeLayout* layout;
        const char* spvPath;
        uint32_t variant = 0;
    };

    void makeComputePipelines(const std::vector<PipelineSource>& sources) {
        #pragma omp parallel for schedule(dynamic, 1)
        for (size_t i = 0; i < sources.size(); ++i) *sources[i].to = makeComputePipeline(*sources[i].layout, sources[i].spvPath, sources[i].variant);
    }

    ///@brief Bytes of a presented frame: 3 per pixel, written 4 pixels (3 words) at a time
    static VkDeviceSize presentBytes(uint32_t pixels) {
        return VkDeviceSize((pixels + 3u) / 4u) * 12u;
    }

    ///@brief Makes sure a host-readable buffer can hold a presented frame of this many pixels
    ///@brief Makes displayImage width x height (8-bit RGBA, storage and sampled, always in GENERAL
    ///       layout). Recreating it waits for the GPU, since the window may still be drawing the old one
    void ensureDisplayImage(uint32_t width, uint32_t height) {
        if (displayImage && displayWidth == width && displayHeight == height) return;
        if (displayImage) {
            vkDeviceWaitIdle(device);
            vkDestroyImageView(device, displayView, nullptr);
            vkDestroyImage(device, displayImage, nullptr);
            vkFreeMemory(device, displayMemory, nullptr);
        }
        VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = VK_FORMAT_R8G8B8A8_UNORM;
        ii.extent = {width, height, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_OPTIMAL;
        ii.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        vkCreateImage(device, &ii, nullptr, &displayImage);
        VkMemoryRequirements req;
        vkGetImageMemoryRequirements(device, displayImage, &req);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = findMemoryType(primaryDevice, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        vkAllocateMemory(device, &ai, nullptr, &displayMemory);
        vkBindImageMemory(device, displayImage, displayMemory, 0);
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = displayImage;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = ii.format;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCreateImageView(device, &vi, nullptr, &displayView);

        VkImageMemoryBarrier toGeneral{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        toGeneral.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        toGeneral.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        toGeneral.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toGeneral.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toGeneral.image = displayImage;
        toGeneral.subresourceRange = vi.subresourceRange;
        toGeneral.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(rec(), VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                             0, nullptr, 0, nullptr, 1, &toGeneral);
        displayWidth = width;
        displayHeight = height;
        ++displayGeneration;
    }

    ///@brief Records the frame's present into displayImage: linear float color (stride floats per
    ///       pixel) to 8-bit sRGB. The window draws it later on the same queue; the barriers order
    ///       this write after the window's last read and before its next one
    void recordPresentDisplay(VkCommandBuffer cmd, VkBuffer src, uint32_t stride, uint32_t width, uint32_t height) {
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = displayImage;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        b.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;   // the window's sampling of the previous frame
        b.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        passBarrier(cmd);
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                             0, nullptr, 0, nullptr, 1, &b);
        VkDescriptorImageInfo img{VK_NULL_HANDLE, displayView, VK_IMAGE_LAYOUT_GENERAL};
        writeSet(displayLayout, frameSet(displayLayout), {{0, src}, {1, img}, {2, exposureBuffer}});
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, displayPipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, displayLayout.layout, 0, 1, &frameSet(displayLayout), 0, nullptr);
        const struct { 
            uint32_t width, height, stride; 
            float exposure; 
            uint32_t adaptive; 
            float saturation; 
            float contrast; 
        } pc = {width, height, stride, exposure, adaptsExposure(), saturation, contrast};
        vkCmdPushConstants(cmd, displayLayout.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, (width + 7) / 8, (height + 7) / 8, 1);
        b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0,
                             0, nullptr, 0, nullptr, 1, &b);
    }

    ///@brief Sizes the buffers of a packed present on slot (presentDevice, packing, host copy)
    void ensurePackTargets(uint32_t slot, uint32_t width, uint32_t height) {
        const uint32_t tiles = ((width + 7) / 8) * ((height + 7) / 8);
        ensureBuffer(presentDevice[slot], presentBytes(width * height), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        ensureBuffer(packUsed, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        const VkDeviceSize worst = VkDeviceSize(tiles) * (3 + 2 * 24) * 4;   // every residual 8 bits
        if (copyQueue) {
            ensureBuffer(packedDevice[slot], worst, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                         GpuMemory::Device, true);
            ensureBuffer(packedHost[slot], worst, VK_BUFFER_USAGE_TRANSFER_DST_BIT, GpuMemory::HostCached, true);
        } else {
            // no queue to copy on alongside the next frame: pack_write writes the packed words straight to
            // the host, which moves no more bytes than the copy would and needs no copy or wait
            ensureBuffer(packedDevice[slot], worst, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, GpuMemory::HostCached);
        }
        ensureBuffer(packTotal[slot], 16, VK_BUFFER_USAGE_TRANSFER_DST_BIT, GpuMemory::Host);
        packWidth[slot] = width;
        packHeight[slot] = height;
    }

    ///@brief Records the packed present: linear float color to 8-bit sRGB in presentDevice[slot]
    ///       (in device memory: fast), then the packing passes into packedDevice[slot], with the
    ///       stream's length in packTotal[slot]. readPackedFrame brings it to the host
    void recordPresentPacked(VkCommandBuffer cmd, VkBuffer src, uint32_t stride, uint32_t slot) {
        const uint32_t width = packWidth[slot], height = packHeight[slot];
        const uint32_t pixels = width * height;
        writeSet(presentLayout, frameSet(presentLayout), {{0, src}, {1, presentDevice[slot]}, {2, exposureBuffer}});
        passBarrier(cmd);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, presentPipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, presentLayout.layout, 0, 1, &frameSet(presentLayout), 0, nullptr);
        const struct { 
            uint32_t pixels, stride; 
            float exposure; 
            uint32_t adaptive; 
            float saturation; 
            float contrast; 
        } ppc = {pixels, stride, exposure, adaptsExposure(), saturation, contrast};
        vkCmdPushConstants(cmd, presentLayout.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ppc), &ppc);
        vkCmdDispatch(cmd, ((pixels + 3u) / 4u + 63u) / 64u, 1, 1);

        const uint32_t tiles = ((width + 7) / 8) * ((height + 7) / 8);
        vkCmdFillBuffer(cmd, packUsed, 0, sizeof(uint32_t), tiles);
        passBarrier(cmd);
        writeSet(packLayout, frameSet(packLayout), {{0, presentDevice[slot]}, {1, packedDevice[slot]}, {2, packUsed}});
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, packPipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, packLayout.layout, 0, 1, &frameSet(packLayout), 0, nullptr);
        const uint32_t size[2] = {width, height};
        vkCmdPushConstants(cmd, packLayout.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(size), size);
        vkCmdDispatch(cmd, (tiles + 63) / 64, 1, 1);
        passBarrier(cmd);
        const VkBufferCopy total{0, 0, sizeof(uint32_t)};
        vkCmdCopyBuffer(cmd, packUsed, packTotal[slot], 1, &total);

        // packTotal (and, without a copy queue, the packed words) are read by the host
        VkMemoryBarrier toHost{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        toHost.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        toHost.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &toHost, 0, nullptr, 0, nullptr);
    }

    ///@brief Brings the frame packed on slot to the host and unpacks it. The frame must have
    ///       finished (awaitSlot). The copy runs on the copy queue when there is one, alongside
    ///       whatever the render queue is doing (the next frame), and moves only the packed words
    ///@param rgb Receives the frame as top-down 8-bit RGB
    ///@return False if there is nothing packed on slot or the stream is damaged
    bool readPackedFrame(uint32_t slot, std::vector<uint8_t>& rgb) {
        if (slot >= GPU_FRAME_SLOTS || !packTotal[slot].mapped) return false;
        invalidateBuffer(packTotal[slot]);
        const uint32_t words = static_cast<const uint32_t*>(packTotal[slot].mapped)[0];
        const VkDeviceSize bytes = VkDeviceSize(words) * 4;
        if (bytes == 0 || bytes > packedDevice[slot].capacity) return false;
        if (copyQueue) {
            VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            ai.commandPool = copyPool;
            ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            ai.commandBufferCount = 1;
            VkCommandBuffer cmd;
            vkAllocateCommandBuffers(device, &ai, &cmd);
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vkBeginCommandBuffer(cmd, &bi);
            VkBufferCopy region{0, 0, bytes};
            vkCmdCopyBuffer(cmd, packedDevice[slot], packedHost[slot], 1, &region);
            VkBufferMemoryBarrier toHost{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
            toHost.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            toHost.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            toHost.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            toHost.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            toHost.buffer = packedHost[slot];
            toHost.size = VK_WHOLE_SIZE;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1, &toHost, 0, nullptr);
            vkEndCommandBuffer(cmd);
            // waits on the frame's render ticket (already reached): orders the packing's writes before the copy
            const uint64_t waitValue = slotTicket[slot];
            const uint64_t signalValue = ++copyValue;
            VkTimelineSemaphoreSubmitInfo ts{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
            ts.waitSemaphoreValueCount = waitValue ? 1 : 0;
            ts.pWaitSemaphoreValues = &waitValue;
            ts.signalSemaphoreValueCount = 1;
            ts.pSignalSemaphoreValues = &signalValue;
            const VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, &ts};
            si.waitSemaphoreCount = waitValue ? 1 : 0;
            si.pWaitSemaphores = &timeline;
            si.pWaitDstStageMask = &waitStage;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cmd;
            si.signalSemaphoreCount = 1;
            si.pSignalSemaphores = &copyTimeline;
            {
                std::lock_guard<std::mutex> lock(copyQueueMutex);
                vkQueueSubmit(copyQueue, 1, &si, VK_NULL_HANDLE);
            }
            VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
            wi.semaphoreCount = 1;
            wi.pSemaphores = &copyTimeline;
            wi.pValues = &signalValue;
            vkWaitSemaphores(device, &wi, UINT64_MAX);
            vkFreeCommandBuffers(device, copyPool, 1, &cmd);
            invalidateBuffer(packedHost[slot]);
        }
        const GpuBuffer& packed = copyQueue ? packedHost[slot] : packedDevice[slot];
        if (!copyQueue) invalidateBuffer(packedDevice[slot]);
        rgb = frame::spareData(size_t(packWidth[slot]) * packHeight[slot] * 3);
        return unpackPresentTiles(static_cast<const uint32_t*>(packed.mapped), words,
                                  packWidth[slot], packHeight[slot], rgb.data());
    }

    void ensurePresentTarget(GpuBuffer& dst, uint32_t pixels) {
        ensureBuffer(dst, presentBytes(pixels), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, GpuMemory::HostCached);
    }

    ///@brief Records the present pass: linear float color (rgb first, stride floats per pixel)
    ///       to 8-bit sRGB RGB bytes in dst, then makes dst visible to the host. dst must already
    ///       be sized with ensurePresentTarget
    void recordPresent(VkCommandBuffer cmd, VkBuffer src, uint32_t stride, uint32_t pixels, GpuBuffer& dst) {
        // Written straight into host memory. A device-local copy plus vkCmdCopyBuffer measured
        // slower on RADV (9.7 vs 7.0 ms at 4K): on this queue the copy is another shader pass
        writeSet(presentLayout, frameSet(presentLayout), {{0, src}, {1, dst}, {2, exposureBuffer}});
        passBarrier(cmd);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, presentPipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, presentLayout.layout, 0, 1, &frameSet(presentLayout), 0, nullptr);
        const struct { 
            uint32_t pixels, stride; 
            float exposure; 
            uint32_t adaptive; 
            float saturation; 
            float contrast; 
        } pc = {pixels, stride, exposure, adaptsExposure(), saturation, contrast};
        vkCmdPushConstants(cmd, presentLayout.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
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
    ///@brief Asks for a context that can show frames in a window: the window system's instance
    ///       extensions now, a surface (setPresentSurface) before init
    ///@param extensions Instance extensions the window system needs (glfwGetRequiredInstanceExtensions)
    ///@param count How many
    void requestPresentation(const char* const* extensions, uint32_t count) {
        presentInstanceExtensions.assign(extensions, extensions + count);
    }

    ///@brief Creates the instance if there is none yet (init calls it; a window calls it first to
    ///       make its surface)
    void createInstance() {
        if (instance != VK_NULL_HANDLE) return;
        VkApplicationInfo appInfo{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        appInfo.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo createInfo{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        createInfo.pApplicationInfo = &appInfo;
        createInfo.enabledExtensionCount = uint32_t(presentInstanceExtensions.size());
        createInfo.ppEnabledExtensionNames = presentInstanceExtensions.empty() ? nullptr : presentInstanceExtensions.data();
        vkCreateInstance(&createInfo, nullptr, &instance);
    }

    ///@brief The surface frames will be shown on: init then picks a render queue that can present
    ///       to it and enables swapchains. Call before init
    void setPresentSurface(VkSurfaceKHR surface) { presentSurface = surface; }

    void init() {
        uint32_t extCount;
        if (initialized) return;

        createInstance();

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
        queueFamilyIndex = UINT32_MAX;
        for (uint32_t i = 0; i < queueFamilies.size(); i++) {
            if (!(queueFamilies[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) continue;
            if (presentSurface) {
                // a window draws (graphics) and presents on the render queue
                VkBool32 canPresent = VK_FALSE;
                vkGetPhysicalDeviceSurfaceSupportKHR(primaryDevice, i, presentSurface, &canPresent);
                if (!canPresent || !(queueFamilies[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) continue;
            }
            queueFamilyIndex = i;
            break;
        }
        if (queueFamilyIndex == UINT32_MAX) {
            if (presentSurface) std::fprintf(stderr, "Vulkan: %s cannot present to this window\n", props.deviceName);
            presentSurface = VK_NULL_HANDLE;
            for (uint32_t i = 0; i < queueFamilies.size() && queueFamilyIndex == UINT32_MAX; i++)
                if (queueFamilies[i].queueFlags & VK_QUEUE_COMPUTE_BIT) queueFamilyIndex = i;
        }

        // A queue for copying finished frames to the host while the next one renders: a copy-only
        // family (the DMA engine) if the driver offers one, else a compute-only family, else a
        // second queue of the render family. None: copies run on the render queue
        uint32_t copyIndex = 0;
        for (uint32_t pass = 0; pass < 2 && copyQueueFamily == UINT32_MAX; ++pass) {
            for (uint32_t i = 0; i < queueFamilies.size(); i++) {
                const VkQueueFlags f = queueFamilies[i].queueFlags;
                if (i == queueFamilyIndex || queueFamilies[i].queueCount == 0) continue;
                const bool copyOnly = (f & VK_QUEUE_TRANSFER_BIT) && !(f & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT));
                const bool computeOnly = (f & VK_QUEUE_COMPUTE_BIT) && !(f & VK_QUEUE_GRAPHICS_BIT);
                if ((pass == 0 && copyOnly) || (pass == 1 && computeOnly)) {
                    copyQueueFamily = i;
                    break;
                }
            }
        }
        if (copyQueueFamily == UINT32_MAX && queueFamilies[queueFamilyIndex].queueCount > 1) {
            copyQueueFamily = queueFamilyIndex;
            copyIndex = 1;
        }

        const float queuePriorities[2] = {1.0f, 1.0f};
        VkDeviceQueueCreateInfo queueCreateInfos[2] = {{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO},
                                                       {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}};
        uint32_t queueCreateCount = 1;
        queueCreateInfos[0].queueFamilyIndex = queueFamilyIndex;
        queueCreateInfos[0].queueCount = copyQueueFamily == queueFamilyIndex ? 2 : 1;
        queueCreateInfos[0].pQueuePriorities = queuePriorities;
        if (copyQueueFamily != UINT32_MAX && copyQueueFamily != queueFamilyIndex) {
            queueCreateInfos[1].queueFamilyIndex = copyQueueFamily;
            queueCreateInfos[1].queueCount = 1;
            queueCreateInfos[1].pQueuePriorities = queuePriorities;
            queueCreateCount = 2;
        }
        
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
        if (presentSurface) deviceExtensions.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
        for (const VkExtensionProperties& e : availableExts) 
            knowsMemoryBudget = knowsMemoryBudget || std::strcmp(e.extensionName, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME) == 0;
        if (knowsMemoryBudget) deviceExtensions.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
        features12.pNext = &asFeatures;
        asFeatures.pNext = &rqFeatures;
        asFeatures.accelerationStructure = VK_TRUE;
        rqFeatures.rayQuery = VK_TRUE;
        features12.bufferDeviceAddress = VK_TRUE;
        features12.timelineSemaphore = VK_TRUE;
        VkPhysicalDeviceVulkan12Features supported12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        VkPhysicalDeviceFeatures2 supported{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &supported12};
        vkGetPhysicalDeviceFeatures2(primaryDevice, &supported);
        VkPhysicalDeviceProperties deviceProperties;
        vkGetPhysicalDeviceProperties(primaryDevice, &deviceProperties);
        const uint64_t range = deviceProperties.limits.maxStorageBufferRange;
        brickBankBits = std::min<uint32_t>(brickBankBits, std::bit_width(range / sizeof(GPUBrick)) - 1);
        brickMatBankBits = std::min<uint32_t>(brickMatBankBits, std::bit_width(range / sizeof(uint32_t)) - 1);
        brickBanksAllowed = supported12.shaderStorageBufferArrayNonUniformIndexing ? BRICK_MAX_BANKS : 1u;
        features12.shaderStorageBufferArrayNonUniformIndexing = supported12.shaderStorageBufferArrayNonUniformIndexing;
        deviceFeatures2.features.shaderStorageBufferArrayDynamicIndexing = supported.features.shaderStorageBufferArrayDynamicIndexing;

        VkDeviceCreateInfo deviceCreateInfo{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        deviceCreateInfo.pNext = &deviceFeatures2;
        deviceCreateInfo.queueCreateInfoCount = queueCreateCount;
        deviceCreateInfo.pQueueCreateInfos = queueCreateInfos;
        deviceCreateInfo.enabledExtensionCount = static_cast<uint32_t>(deviceExtensions.size());
        deviceCreateInfo.ppEnabledExtensionNames = deviceExtensions.data();
        vkCreateDevice(primaryDevice, &deviceCreateInfo, nullptr, &device);

        vkGetDeviceQueue(device, queueFamilyIndex, 0, &queue);
        if (copyQueueFamily != UINT32_MAX) vkGetDeviceQueue(device, copyQueueFamily, copyIndex, &copyQueue);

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
        if (copyQueue) {
            vkCreateSemaphore(device, &semInfo, nullptr, &copyTimeline);
            VkCommandPoolCreateInfo copyPoolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
            copyPoolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
            copyPoolInfo.queueFamilyIndex = copyQueueFamily;
            vkCreateCommandPool(device, &copyPoolInfo, nullptr, &copyPool);
            vkCreateSemaphore(device, &semInfo, nullptr, &brickCopyTimeline);
            vkCreateCommandPool(device, &copyPoolInfo, nullptr, &brickCopyPool);
        }

        VkDescriptorPoolSize poolSizes[] = { 
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4096},
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 96},
            {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 12},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 64},
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 8},
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 8}
        };
        VkDescriptorPoolCreateInfo poolCreateInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        poolCreateInfo.poolSizeCount = 6;
        poolCreateInfo.pPoolSizes = poolSizes;
        poolCreateInfo.maxSets = 256;
        vkCreateDescriptorPool(device, &poolCreateInfo, nullptr, &descriptorPool);

        ensureBuffer(placeholderBuffer, 256, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                                             VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        executeSingleTimeCommands([&](VkCommandBuffer cmd) { vkCmdFillBuffer(cmd, placeholderBuffer, 0, 256, 0u); });

        ensureZeroedBuffer(exposureBuffer, (1 + EXPOSURE_SPOTS) * sizeof(float));
        ensureZeroedBuffer(farViewBuffer, (FAR_VIEW_RES * FAR_VIEW_RES + GROUND_CELLS) * 4 * sizeof(float));

        const VkDescriptorType UBO = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        const VkDescriptorType SSBO = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        // fast frame and guide: 0-5 scene, 6 TLAS, 7 adaptive, 8 materials, 9-10 radiance volume,
        // 11-15 brick world, 16 guide output, 20-22 lightning, 23 tiles for the guide's layered pass
        fastLayout = makeComputeLayout(24, SSBO, {{3, UBO}, {6, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR},
                                                  {9, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER}, {10, UBO}, {15, UBO}}, sizeof(float), true, {11, 12, 18});
        smoothLayout = makeComputeLayout(7, SSBO, {}, sizeof(int) * 8);
        blendLayout = makeComputeLayout(7, SSBO, {}, sizeof(int) * 7 + sizeof(float) * 2);
        outputTemporalLayout = makeComputeLayout(9, SSBO, {}, sizeof(float) * 32);
        surfaceLightLayout = makeComputeLayout(9, SSBO, {}, sizeof(float) * 28);
        bloomLayout = makeComputeLayout(2, SSBO, {}, sizeof(BloomPush));
        skyMapLayout = makeComputeLayout(4, SSBO, {}, sizeof(SkyMapPush));
        exposureLayout = makeComputeLayout(3, SSBO, {}, sizeof(ExposurePush));
        wcResolveLayout = makeComputeLayout(3, SSBO, {}, 0);
        brickDetailLayout = makeComputeLayout(0, SSBO, {}, sizeof(BrickDetailPush));
        presentLayout = makeComputeLayout(3, SSBO, {}, sizeof(uint32_t) * 6);
        packLayout = makeComputeLayout(3, SSBO, {}, sizeof(uint32_t) * 2);
        displayLayout = makeComputeLayout(3, SSBO, {{1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE}}, sizeof(uint32_t) * 7);
        // guided-filter coefficients: guide (full), PT (low), coeff out
        guidedCoeffLayout = makeComputeLayout(4, SSBO, {}, sizeof(int) * 5);
        samplePlanLayout = makeComputeLayout(4, SSBO, {}, sizeof(int) * 8);
        detailImportanceLayout = makeComputeLayout(3, SSBO, {}, sizeof(int) * 4);
        detailSelectLayout = makeComputeLayout(7, SSBO, {}, sizeof(int) * 5);
        detailAccumLayout = makeComputeLayout(5, SSBO, {}, sizeof(float) * 32);
        // SVGF reproject: 7 storage buffers and the current camera at binding 7
        svgfReprojectLayout = makeComputeLayout(11, SSBO, {{7, UBO}}, sizeof(float) * 16 + sizeof(int) * 5);
        svgfMomentsLayout = makeComputeLayout(6, SSBO, {}, sizeof(int) * 2 + sizeof(float) * 3);

        makeComputePipelines({
            {&smoothPipeline, &smoothLayout, "./bin/smooth.spv"},
            {&blendPipeline, &blendLayout, "./bin/blend.spv"},
            {&presentPipeline, &presentLayout, "./bin/present.spv"},
            {&packPipeline, &packLayout, "./bin/pack.spv"},
            {&displayPipeline, &displayLayout, "./bin/present_image.spv"},
            {&guidedCoeffPipeline, &guidedCoeffLayout, "./bin/guided_coeff.spv"},
            {&samplePlanPipeline, &samplePlanLayout, "./bin/sample_plan.spv"},
            {&detailImportancePipeline, &detailImportanceLayout, "./bin/detail_importance.spv"},
            {&detailSelectPipeline, &detailSelectLayout, "./bin/detail_select.spv"},
            {&detailAccumPipeline, &detailAccumLayout, "./bin/detail_accum.spv"},
            {&outputTemporalPipeline, &outputTemporalLayout, "./bin/output_temporal.spv"},
            {&surfaceLightPipeline, &surfaceLightLayout, "./bin/surface_light.spv"},
            {&bloomPipeline, &bloomLayout, "./bin/bloom.spv"},
            {&exposurePipeline, &exposureLayout, "./bin/exposure.spv"},
            {&skyMapPipeline, &skyMapLayout, "./bin/sky_map.spv"},
            {&wcResolvePipeline, &wcResolveLayout, "./bin/wc_resolve.spv"},
            {&brickNormalsPipe, &brickDetailLayout, "./bin/brick_normals.spv"},
            {&brickColorsPipe, &brickDetailLayout, "./bin/brick_colors.spv"},
            {&svgfReprojectPipe, &svgfReprojectLayout, "./bin/svgf_reproject.spv"},
            {&svgfMomentsPipe, &svgfMomentsLayout, "./bin/svgf_moments.spv"}
        });

        initWavefront();

        vctInit();

        makeBrickPipelines();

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
    ///@param fog Whether anything is far enough away for the distance fog
    uint32_t submitFastFullFrame(int width, int height, bool fog) {
        const uint32_t slot = frameSlot;   // beginFrame waited for its previous use
        const uint32_t pixels = uint32_t(width) * uint32_t(height);
        if (displayDirect) ensureDisplayImage(uint32_t(width), uint32_t(height));
        else ensurePresentTarget(frameStaging[slot], pixels);
        ensureBloom(width, height);
        writeFastDescriptors();
        vctPreparePending(slot);

        VkCommandBuffer cmd = rec();
        passBarrier(cmd);   // after the previous frame's present out of outBuffer
        const int vctTimer = gpuTimerBegin(cmd);
        vctRecordPending(cmd, slot);
        gpuTimerEnd(cmd, vctTimer, "radiance volume");
        if (fog) recordFarView(farViewFastPipe, fastLayout, 0);
        else farViewFrames = 0;
        const int fastTimer = gpuTimerBegin(cmd);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, fastPipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, fastLayout.layout,
                                0, 1, &frameSet(fastLayout), 0, nullptr);
        vkCmdDispatch(cmd, (width + 7) / 8, (height + 7) / 8, 1);
        gpuTimerEnd(cmd, fastTimer, "fast frame");
        recordExposure(cmd, outBuffer, 5, width, height);
        recordBloom(cmd, outBuffer, 5, width, height);

        const int presentTimer = gpuTimerBegin(cmd);
        if (displayDirect) recordPresentDisplay(cmd, outBuffer, 5, uint32_t(width), uint32_t(height));
        else recordPresent(cmd, outBuffer, 5, pixels, frameStaging[slot]);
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

    void updateFogBuffer(const std::vector<GPUFogVolume>& vols) { uploadVector(fogBuffer, vols); }
    ///@brief Uploads the light clusters, the light grid and the cluster of every light proxy
    void updateLightGrid(const std::vector<GPULightCluster>& clusters, const std::vector<uint32_t>& grid,
                         const std::vector<uint32_t>& clusterOf) {
        std::vector<GPULightCluster> padded = clusters;
        padded.resize(std::max<size_t>({clusters.size(), LIGHT_CLUSTERS_MIN, size_t(lightClusterBuffer.capacity / sizeof(GPULightCluster))}));
        uploadVector(lightClusterBuffer, padded);
        uploadVector(lightGridBuffer, grid);
        uploadVector(lightClusterOfBuffer, clusterOf);
    }
    void updateLightBuffer(const std::vector<uint32_t>& lights) { uploadVector(lightBuffer, lights); }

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

    ///@param id Changes whenever skyData does
    void updateSkyboxBuffer(const std::vector<Eigen::Vector4f>& skyData, uint64_t id) {
        if (id == uploadedSkyId && skyboxBuffer) return;
        uploadedSkyId = id;
        airFresh = true;
        const VkDeviceSize bytes = skyData.size() * sizeof(Eigen::Vector4f);
        uploadDeviceLocal(skyboxBuffer, skyData.data(), bytes, bytes + Atmosphere::WIDTH * Atmosphere::HEIGHT * sizeof(Eigen::Vector4f),
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    }

    struct SkyMapPush {
        int stage;
        int skyWidth;
        int skyHeight;
        int stride;
        int offset[2];
        int bodies;
        int level;
        float anchor[2];
        float pad[2];
        float toBody[MAX_SKY_LIGHTS][4];
        float light[MAX_SKY_LIGHTS][4];
        float rotation[4];
    };

    void setAir(bool on) {
        if (std::exchange(hasAir, on) != on) wfDescStale = true;
    }

    void recordSkyMap(SkyMapPush push, const Atmosphere& air, bool moving) {
        enum Stage { BLUR, MAP, ROWS, TOTAL };
        constexpr int PARTS = 4;
        constexpr uint32_t REST = 4;
        constexpr uint32_t ORDER[PARTS * PARTS] = {0, 10, 2, 8, 5, 15, 7, 13, 1, 11, 3, 9, 4, 14, 6, 12};
        constexpr VkDeviceSize IMPORTANCE = (4 + (SKY_GRID_H + 1) + SKY_GRID_H * (SKY_GRID_W + 1)) * sizeof(float);
        if (std::exchange(uploadedTables, air.tablesId) != air.tablesId) {
            uploadVector(airTableBuffer, air.tables);
            airFresh = true;
        }
        wfDescStale |= ensureZeroedBuffer(airImportanceBuffer, IMPORTANCE);
        const bool all = airFresh || airFrame++ % REST == 0;
        if (!all && !moving) return;
        writeSet(skyMapLayout, frameSet(skyMapLayout), {{0, skyboxBuffer}, {1, airTableBuffer}, {2, farViewBuffer}, {3, airImportanceBuffer}});
        const bool whole = std::exchange(airFresh, false);
        const uint32_t part = ORDER[airPart++ % (PARTS * PARTS)];
        push.stride = whole ? 1 : PARTS;
        push.offset[0] = whole ? 0 : int(part % PARTS);
        push.offset[1] = whole ? 0 : int(part / PARTS);
        VkCommandBuffer cmd = rec();
        const int timer = gpuTimerBegin(cmd);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, skyMapPipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, skyMapLayout.layout, 0, 1, &frameSet(skyMapLayout), 0, nullptr);
        for (int level = 1; all && level < GROUND_LEVELS; ++level) {
            push.level = level;
            recordSkyStage(cmd, push, BLUR, ((GROUND_SIZE >> level) + 7) / 8, ((GROUND_SIZE >> level) + 7) / 8);
        }
        recordSkyStage(cmd, push, MAP, Atmosphere::WIDTH / push.stride / 8, Atmosphere::HEIGHT / push.stride / 8);
        if (all) {
            recordSkyStage(cmd, push, ROWS, SKY_GRID_H / 8, 1);
            recordSkyStage(cmd, push, TOTAL, 1, 1);
        }
        passBarrier(cmd);
        gpuTimerEnd(cmd, timer, "sky map");
    }

    void recordSkyStage(VkCommandBuffer cmd, SkyMapPush& push, int stage, uint32_t groupsX, uint32_t groupsY) {
        push.stage = stage;
        passBarrier(cmd);
        vkCmdPushConstants(cmd, skyMapLayout.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
        vkCmdDispatch(cmd, groupsX, groupsY, 1);
    }

    ///@brief Uploads the sky's sampling distribution (buildSkyImportance); unchanged ones are skipped
    void updateSkyImportance(const std::vector<float>& dist) {
        const bool had = bool(skyImportanceBuffer);
        uploadVector(skyImportanceBuffer, dist);
        if (!had) wfDescStale = true;
    }

    ///@brief The fast pipeline's point array only feeds light sampling (emissiveIndices);
    ///       geometry comes from the brick buffers, so no acceleration structure is built here.
    void updateEmissiveProxyBuffer(const std::vector<GPURenderData>& points) { uploadVector(fastPointBuffer, points); }


    ///@brief Records the superblended guide pass into guideBuffer: what every full-resolution
    ///       pixel sees (albedo composited through transparency, depth, object id, normal),
    ///       without lighting and without a readback
    ///@param width Guide width in pixels
    ///@param height Guide height in pixels
    void recordGuide(int width, int height) {
        constexpr uint32_t NO_LAYERS[4] = {64, 0, 1, 0};
        ensureBuffer(guideLayersBuffer, sizeof(NO_LAYERS) + VkDeviceSize((width + 7) / 8) * ((height + 7) / 8) * sizeof(uint32_t),
                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
        ensureBuffer(guideBuffer, VkDeviceSize(width) * VkDeviceSize(height) * GUIDE_STRIDE * sizeof(float),
                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        if (lightning) {
            ensureFinalOutSlot(frameSlot, uint32_t(width * height * 3 * sizeof(float)));
            ensureBuffer(flashBuffer, VkDeviceSize(width) * height * 4 * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        }
        writeFastDescriptors();
        VkCommandBuffer cmd = rec();
        int timer = gpuTimerBegin(cmd);
        passBarrier(cmd);
        vkCmdUpdateBuffer(cmd, guideLayersBuffer, 0, sizeof(NO_LAYERS), NO_LAYERS);
        passBarrier(cmd);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, guidePipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, fastLayout.layout,
                                0, 1, &frameSet(fastLayout), 0, nullptr);
        vkCmdPushConstants(cmd, fastLayout.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(float), &guideSupersample);
        vkCmdDispatch(cmd, (width + 7) / 8, (height + 7) / 8, 1);
        gpuTimerEnd(cmd, timer, "guide");
        passBarrier(cmd);
        timer = gpuTimerBegin(cmd);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, guideLayersPipeline);
        vkCmdDispatchIndirect(cmd, guideLayersBuffer, 0);
        gpuTimerEnd(cmd, timer, "guide layers");
    }

    ///@brief Plans per-pixel sample counts from guideBuffer: writes adaptiveBuffer and seeds outBuffer
    ///@param width Guide width in pixels
    ///@param height Guide height in pixels
    ///@param lowW Path tracing width in pixels
    ///@param lowH Path tracing height in pixels
    ///@param samplesPerPixel Maximum samples per path traced pixel
    ///@param minSamples Minimum samples per path traced pixel
    ///@param detail Whether the detail pass covers geometry edges at full resolution this frame
    void planSamplesOnGpu(int width, int height, int lowW, int lowH, int samplesPerPixel, int minSamples, bool detail) {
        // the history SVGF wrote last frame, if it describes this resolution
        const bool history = svgfEnabled && svgfHistValid && svgfWidth == uint32_t(lowW) && svgfHeight == uint32_t(lowH);
        writeSet(samplePlanLayout, frameSet(samplePlanLayout), {{0, guideBuffer}, {1, adaptiveBuffer}, {2, outBuffer},
                                                                {3, history ? svgfHistBuffer[1 - svgfHistSlot].buffer : VK_NULL_HANDLE}});
        int pc[8] = {width, height, lowW, lowH, samplesPerPixel, minSamples, history ? 1 : 0, detail ? 1 : 0};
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

    ///@brief Detail pass planning: rates every full-resolution pixel from the guide and picks this
    ///       frame's pixels into the pixel list (about budget * width * height of them)
    ///@param reach One base pixel, in full-resolution pixels
    ///@param budget Detail samples per full-resolution pixel per frame
    ///@return List entries available to the path tracer (0 = no detail pass)
    uint32_t planDetail(int width, int height, int reach, float budget) {
        const uint32_t pixels = uint32_t(width) * uint32_t(height);
        const float target = budget * float(pixels);
        if (target < 1.0f) return 0;
        if (uint32_t(width) != detailWidth || uint32_t(height) != detailHeight) {
            detailHistValid = false;   // the history describes another resolution
            detailWidth = uint32_t(width);
            detailHeight = uint32_t(height);
        }
        detailCapacity = uint32_t(target * 1.5f) + 1024u;
        const VkBufferUsageFlags store = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bool created = false;
        created |= ensureBuffer(detailListBuffer, VkDeviceSize(detailCapacity + 1u) * sizeof(uint32_t), store);
        created |= ensureBuffer(detailAdaptiveBuffer, VkDeviceSize(detailCapacity) * 5 * sizeof(float), store);
        created |= ensureBuffer(detailPixelBuffer, VkDeviceSize(detailCapacity) * 5 * sizeof(float), store);
        created |= ensureBuffer(detailGBuffer, VkDeviceSize(detailCapacity) * 8 * sizeof(float), store);
        ensureBuffer(detailImportanceBuffer, VkDeviceSize(pixels) * sizeof(float), store);
        ensureBuffer(detailStatsBuffer, 16, store);
        ensureBuffer(detailSlotBuffer, VkDeviceSize(pixels) * sizeof(uint32_t), store);
        for (GpuBuffer& h : detailHistBuffer) {
            if (ensureBuffer(h, VkDeviceSize(pixels) * 7 * sizeof(float), store)) detailHistValid = false;
        }
        wfDescStale |= created;
        if (wfDescStale) {
            finish();
            writeWavefrontDescriptors();
        } else {
            writeDetailWavefrontSet();
        }

        writeSet(detailImportanceLayout, frameSet(detailImportanceLayout),
                 {{0, guideBuffer}, {1, detailImportanceBuffer}, {2, detailStatsBuffer}});
        writeSet(detailSelectLayout, frameSet(detailSelectLayout),
                 {{0, detailImportanceBuffer}, {1, detailStatsBuffer}, {2, detailListBuffer}, {3, detailAdaptiveBuffer},
                  {4, detailPixelBuffer}, {5, detailSlotBuffer}, {6, guideBuffer}});

        VkCommandBuffer cmd = rec();
        const int timer = gpuTimerBegin(cmd);
        passBarrier(cmd);
        vkCmdFillBuffer(cmd, detailStatsBuffer, 0, 16, 0u);
        vkCmdFillBuffer(cmd, detailListBuffer, 0, sizeof(uint32_t), 0u);
        VkMemoryBarrier fill{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        fill.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        fill.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &fill, 0, nullptr, 0, nullptr);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, detailImportancePipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, detailImportanceLayout.layout,
                                0, 1, &frameSet(detailImportanceLayout), 0, nullptr);
        struct { int w, h, reach; float floorImp; } ipc = {width, height, reach, 0.02f};
        vkCmdPushConstants(cmd, detailImportanceLayout.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ipc), &ipc);
        vkCmdDispatch(cmd, (width + 15) / 16, (height + 15) / 16, 1);
        passBarrier(cmd);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, detailSelectPipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, detailSelectLayout.layout,
                                0, 1, &frameSet(detailSelectLayout), 0, nullptr);
        struct { int w, h; float target; uint32_t capacity, frame; } spc = {width, height, target, detailCapacity, detailFrame++};
        vkCmdPushConstants(cmd, detailSelectLayout.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc), &spc);
        vkCmdDispatch(cmd, (width + 15) / 16, (height + 15) / 16, 1);
        gpuTimerEnd(cmd, timer, "detail plan");
        return detailCapacity;
    }

    uint32_t detailFrame = 0;
    uint32_t detailWidth = 0, detailHeight = 0;

    ///@brief Folds this frame's detail samples into the full-resolution detail history
    ///@param camData This frame's camera (only its basis and field of view are used)
    void accumulateDetail(int width, int height, const GPUCameraData& camData) {
        const uint32_t out = 1u - detailHistSlot;
        writeSet(detailAccumLayout, frameSet(detailAccumLayout),
                 {{0, guideBuffer}, {1, detailSlotBuffer}, {2, detailPixelBuffer},
                  {3, detailHistBuffer[detailHistSlot]}, {4, detailHistBuffer[out]}});
        float pc[32] = {
            detailPrevCam.origin[0], detailPrevCam.origin[1], detailPrevCam.origin[2],
            detailPrevCam.invDir[0], detailPrevCam.invDir[1], detailPrevCam.invDir[2],
            detailPrevCam.invRight[0], detailPrevCam.invRight[1], detailPrevCam.invRight[2],
            detailPrevCam.invUp[0], detailPrevCam.invUp[1], detailPrevCam.invUp[2],
            detailPrevCam.tanfovx, detailPrevCam.tanfovy,
            camData.origin[0], camData.origin[1], camData.origin[2],
            camData.dir[0], camData.dir[1], camData.dir[2],
            camData.right[0], camData.right[1], camData.right[2],
            camData.up[0], camData.up[1], camData.up[2],
            camData.tanfovx, camData.tanfovy, 0, 0, 0, 0};
        int ints[3] = {width, height, detailHistValid ? 1 : 0};
        std::memcpy(&pc[28], ints, sizeof(ints));
        pc[31] = 16.0f;   // most samples a pixel's detail history averages over

        VkCommandBuffer cmd = rec();
        const int timer = gpuTimerBegin(cmd);
        passBarrier(cmd);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, detailAccumPipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, detailAccumLayout.layout,
                                0, 1, &frameSet(detailAccumLayout), 0, nullptr);
        vkCmdPushConstants(cmd, detailAccumLayout.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
        vkCmdDispatch(cmd, (width + 15) / 16, (height + 15) / 16, 1);
        gpuTimerEnd(cmd, timer, "detail history");

        // keep this camera's dual basis for reprojecting next frame
        const Vec3 d = camData.dir, r = camData.right, u = camData.up;
        const Vec3 rXu = r.cross(u);
        const float det = d.dot(rXu);
        if (std::abs(det) > 1e-12f) {
            const float inv = 1.0f / det;
            const Vec3 iD = rXu * inv, iR = u.cross(d) * inv, iU = d.cross(r) * inv;
            for (int i = 0; i < 3; ++i) {
                detailPrevCam.origin[i] = camData.origin[i];
                detailPrevCam.invDir[i] = iD[i];
                detailPrevCam.invRight[i] = iR[i];
                detailPrevCam.invUp[i] = iU[i];
            }
            detailPrevCam.tanfovx = camData.tanfovx;
            detailPrevCam.tanfovy = camData.tanfovy;
            detailHistValid = true;
        } else {
            detailHistValid = false;
        }
        detailHistSlot = out;
        detailActive = true;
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
            // only a pass that presents sizes the present's targets (the sizing-only call before
            // SVGF runs at the path tracing resolution and would resize them every frame)
            if (toFinal && iters > 0) {
                if (displayDirect) ensureDisplayImage(uint32_t(width), uint32_t(height));
                else ensurePackTargets(postSlot, uint32_t(width), uint32_t(height));
            }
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
                recordExposure(cmd, finalTarget, 3, width, height);
                if (displayDirect) recordPresentDisplay(cmd, finalTarget, 3, uint32_t(width), uint32_t(height));
                else recordPresentPacked(cmd, finalTarget, 3, postSlot);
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
    void resetSVGF() {
        svgfHistValid = false;
        fogGridValid = false;
        detailHistValid = false;
        outputHistValid = false;
    }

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
    /// Leaves filtered color in outBuffer and variance in svgfVarBuffer[0],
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
        writeWorldCacheParams(camData);
        writeSet(svgfReprojectLayout, frameSet(svgfReprojectLayout), {
            {0, outBuffer}, {1, gbuf}, {2, histIn}, {3, histOut}, {4, smoothScratchBuffer},
            {5, adaptiveBuffer}, {6, svgfVarBuffer[1]}, {7, ptCameraBuffer, sizeof(GPUCameraData)},
            {8, worldCacheBuffer ? worldCacheBuffer.buffer : histIn}, {9, wcTouchedBuffer}, {10, wcParamsBuffer[frameSlot]}});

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

        // Moments moves color back into outBuffer so the a-trous chain starts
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

    ///@brief Tells this frame's passes how to look things up in the world cache
    void writeWorldCacheParams(const GPUCameraData& camData) {
        const VkDeviceSize pixels = VkDeviceSize(camData.guideWidth) * camData.guideHeight;
        ensureZeroedBuffer(wcTouchedBuffer, (pixels + 1) * sizeof(uint32_t));
        GPUWorldCacheParams wcp{};
        for (int i = 0; i < 3; ++i) wcp.viewCell[i] = int(std::lround(camData.viewOrigin[i] / WORLD_CELL));
        wcp.capacity = worldCacheBuffer ? uint32_t(worldCacheBuffer.capacity / sizeof(GPUWorldCacheEntry)) : 0u;
        wcp.frame = camData.wcFrame;
        wcp.enabled = (camData.wcEnabled != 0 && worldCacheBuffer) ? 1u : 0u;
        wcp.maxAge = uint32_t(WC_MAX_AGE);
        wcp.touchedCapacity = uint32_t(pixels);
        wcp.lightingFrame = lightingFrame;
        wcp.fog[0] = camData.lodMinDist;
        wcp.fog[1] = camData.invFogRange;
        wcp.fog[2] = 1.0f - camData.minVisibility;
        ensureBuffer(wcParamsBuffer[frameSlot], 256, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, GpuMemory::Host);
        std::memcpy(wcParamsBuffer[frameSlot].mapped, &wcp, sizeof(wcp));
    }

    ///@brief Guided-filter blend of the PT and guide buffers into finalOutBuffer.
    ///@param deferWait Return before the pass completes; collect with awaitPostPass
    ///@param camData This frame's camera (its basis and field of view), for the full-resolution history
    ///@param reuseLighting No path trace this frame: the full-resolution history carries the last
    ///       lighting over onto this frame's guide, the blend only fills pixels the history and the
    ///       world cache have nothing for (from the last path trace, a frame out of place)
    bool seesFire(const GPUCameraData& cam) const {
        if (firelit.isEmpty()) return false;
        const Vec3 to = firelit.center() - Eigen::Map<const Vec3>(&cam.origin[0]);
        const float radius = 0.5f * firelit.diagonal().norm(), ahead = to.dot(Eigen::Map<const Vec3>(&cam.dir[0]));
        const float side = std::abs(to.dot(Eigen::Map<const Vec3>(&cam.right[0]))), above = std::abs(to.dot(Eigen::Map<const Vec3>(&cam.up[0])));
        return ahead > -radius && side < std::max(ahead, 0.0f) * cam.tanfovx + radius * std::hypot(1.0f, cam.tanfovx)
            && above < std::max(ahead, 0.0f) * cam.tanfovy + radius * std::hypot(1.0f, cam.tanfovy);
    }

    struct ExposurePush {
        int width;
        int height;
        int stride;
        int fresh;
        int stage;
        float least;
        float most;
        float seconds;
        int guided;
    };

    void recordExposure(VkCommandBuffer cmd, VkBuffer image, int stride, int width, int height, VkBuffer guide = VK_NULL_HANDLE) {
        if (!adaptsExposure()) return;
        ExposurePush push{width, height, stride, std::exchange(exposureFresh, false), 0, exposure, mostExposure, frameSeconds, guide != VK_NULL_HANDLE};
        const int timer = gpuTimerBegin(cmd);
        writeSet(exposureLayout, frameSet(exposureLayout), {{0, image}, {1, exposureBuffer}, {2, guide}});
        passBarrier(cmd);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, exposurePipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, exposureLayout.layout, 0, 1, &frameSet(exposureLayout), 0, nullptr);
        vkCmdPushConstants(cmd, exposureLayout.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
        vkCmdDispatch(cmd, EXPOSURE_SPOTS / 64, 1, 1);
        passBarrier(cmd);
        push.stage = 1;
        vkCmdPushConstants(cmd, exposureLayout.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
        vkCmdDispatch(cmd, 1, 1, 1);
        gpuTimerEnd(cmd, timer, "exposure");
    }

    struct BloomPush {
        int stage;
        int width;
        int height;
        int fromWidth;
        int fromHeight;
        int from;
        int to;
        int stride;
        float amount;
    };

    struct BloomLevel {
        int width;
        int height;
        int at;
    };

    static std::vector<BloomLevel> bloomLevels(int width, int height) {
        constexpr int SMALLEST = 8;
        std::vector<BloomLevel> levels;
        int at = 0;
        for (int smaller = 4; std::min(width, height) > SMALLEST; smaller = 2) {
            width = (width + smaller - 1) / smaller;
            height = (height + smaller - 1) / smaller;
            levels.push_back({width, height, at});
            at += width * height;
        }
        return levels;
    }

    bool blooms() const { return exposure > 0.0f && bloom > 0.0f; }

    ///@brief Makes room for recordBloom. Call before recording commands
    void ensureBloom(int width, int height) {
        const std::vector<BloomLevel> levels = bloomLevels(width, height);
        if (!blooms() || levels.empty()) return;
        const VkDeviceSize pixels = VkDeviceSize(levels.back().at) + levels.back().width * levels.back().height;
        ensureBuffer(bloomBuffer, pixels * 4 * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    }

    void recordBloomPass(VkCommandBuffer cmd, const BloomPush& push) {
        passBarrier(cmd);
        vkCmdPushConstants(cmd, bloomLayout.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
        vkCmdDispatch(cmd, (push.width + 7) / 8, (push.height + 7) / 8, 1);
    }

    ///@brief Spreads a little of the finished picture's light around where it is
    ///@param stride Floats per pixel, color first
    void recordBloom(VkCommandBuffer cmd, VkBuffer image, int stride, int width, int height) {
        enum Stage { FIRST, SMALLER, LARGER, ADD };
        const std::vector<BloomLevel> levels = bloomLevels(width, height);
        if (!blooms() || levels.empty()) return;
        const int timer = gpuTimerBegin(cmd);
        writeSet(bloomLayout, frameSet(bloomLayout), {{0, image}, {1, bloomBuffer}});
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bloomPipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bloomLayout.layout, 0, 1, &frameSet(bloomLayout), 0, nullptr);
        recordBloomPass(cmd, {FIRST, levels[0].width, levels[0].height, width, height, 0, 0, stride, bloom});
        for (size_t i = 1; i < levels.size(); ++i)
            recordBloomPass(cmd, {SMALLER, levels[i].width, levels[i].height, levels[i - 1].width, levels[i - 1].height, levels[i - 1].at, levels[i].at, stride, bloom});
        for (size_t i = levels.size() - 1; i > 0; --i)
            recordBloomPass(cmd, {LARGER, levels[i - 1].width, levels[i - 1].height, levels[i].width, levels[i].height, levels[i].at, levels[i - 1].at, stride, bloom});
        recordBloomPass(cmd, {ADD, width, height, levels[0].width, levels[0].height, 0, int(levels.size()), stride, bloom});
        passBarrier(cmd);
        gpuTimerEnd(cmd, timer, "bloom");
    }

    void recordLightning(VkCommandBuffer cmd, int width, int height) {
        const int timer = gpuTimerBegin(cmd);
        for (int stage = 0; stage < 2; ++stage) {
            passBarrier(cmd);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, lightningPipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, fastLayout.layout, 0, 1, &frameSet(fastLayout), 0, nullptr);
            vkCmdPushConstants(cmd, fastLayout.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(stage), &stage);
            vkCmdDispatch(cmd, (width + 7) / 8, (height + 7) / 8, 1);
        }
        passBarrier(cmd);
        gpuTimerEnd(cmd, timer, "lightning");
    }

    void dispatchBlend(int width, int height, int lowW, int lowH, float pbrScale, int samples,
                       const GPUCameraData& camData, bool deferWait = false, bool reuseLighting = false) {
        uint32_t finalSize = width * height * 3 * sizeof(float);
        const uint32_t postSlot = frameSlot;
        ensureFinalOutSlot(postSlot, finalSize);
        if (displayDirect) ensureDisplayImage(uint32_t(width), uint32_t(height));
        else ensurePackTargets(postSlot, uint32_t(width), uint32_t(height));
        ensureBloom(width, height);

        ensureBuffer(guidedCoeffBuffer, VkDeviceSize(lowW) * lowH * 12 * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        const VkDeviceSize pixels = VkDeviceSize(width) * height;
        ensureBuffer(blendFoundBuffer, pixels * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        for (GpuBuffer& h : outputHistBuffer) {
            if (ensureBuffer(h, pixels * 6 * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)) outputHistValid = false;
        }
        if (uint32_t(width) != outputHistWidth || uint32_t(height) != outputHistHeight) {
            outputHistValid = false;   // the history describes another resolution
            outputHistWidth = uint32_t(width);
            outputHistHeight = uint32_t(height);
        }
        const uint32_t histIn = outputHistSlot, histOut = 1u - outputHistSlot;
        writeWorldCacheParams(camData);
        VkBuffer wcCache = worldCacheBuffer ? worldCacheBuffer.buffer : outputHistBuffer[histOut].buffer;
        writeSet(outputTemporalLayout, frameSet(outputTemporalLayout), {
            {0, guideBuffer}, {1, finalOutBuffer[postSlot]}, {2, blendFoundBuffer},
            {3, outputHistBuffer[histIn]}, {4, outputHistBuffer[histOut]},
            {5, wcCache}, {6, wcTouchedBuffer}, {7, wcParamsBuffer[postSlot]}, {8, farViewBuffer}});
        writeSet(wcResolveLayout, frameSet(wcResolveLayout), {{0, wcCache}, {1, wcTouchedBuffer}, {2, wcParamsBuffer[postSlot]}});

        // the path tracer's albedo per low-resolution pixel: the guide's color at the pixel its paths aimed at
        VkBuffer pathAlbedo = gbufferBuffer ? gbufferBuffer.buffer : adaptiveBuffer.buffer;
        writeSet(guidedCoeffLayout, frameSet(guidedCoeffLayout), {{0, guideBuffer}, {1, lowResOutBuffer}, {2, guidedCoeffBuffer}, {3, pathAlbedo}});
        writeSet(blendLayout, frameSet(blendLayout), {
            {0, guideBuffer}, {1, lowResOutBuffer}, {2, finalOutBuffer[postSlot]}, {3, guidedCoeffBuffer},
            {4, detailActive ? detailHistBuffer[detailHistSlot].buffer : VK_NULL_HANDLE}, {5, blendFoundBuffer}, {6, pathAlbedo}});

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
        
        struct { int w, h, lw, lh; float ps; int s; int detail; int fog; float brightest; } pc = {width, height, lowW, lowH, pbrScale, samples, detailActive ? 1 : 0, camData.fogVolumeCount > 0 ? 1 : 0, brightest()};
        vkCmdPushConstants(cmd, blendLayout.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, (width + 15) / 16, (height + 15) / 16, 1);

        // Pass 3: full-resolution history (keeps thin voxels the low-resolution samples missed),
        // started from the world cache where there is none; the frame's cells listed afresh
        VkMemoryBarrier toFill{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        toFill.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        toFill.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &toFill, 0, nullptr, 0, nullptr);
        vkCmdFillBuffer(cmd, wcTouchedBuffer, 0, sizeof(uint32_t), 0u);
        // carried-over lighting: no pixel has samples of its own this frame, so the history is kept
        // as it is (and nothing is added to the world cache)
        if (reuseLighting) vkCmdFillBuffer(cmd, blendFoundBuffer, 0, VK_WHOLE_SIZE, 0u);
        VkMemoryBarrier fromFill{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        fromFill.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        fromFill.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &fromFill, 0, nullptr, 0, nullptr);
        float tpc[32] = {
            outputPrevCam.origin[0], outputPrevCam.origin[1], outputPrevCam.origin[2],
            outputPrevCam.invDir[0], outputPrevCam.invDir[1], outputPrevCam.invDir[2],
            outputPrevCam.invRight[0], outputPrevCam.invRight[1], outputPrevCam.invRight[2],
            outputPrevCam.invUp[0], outputPrevCam.invUp[1], outputPrevCam.invUp[2],
            outputPrevCam.tanfovx, outputPrevCam.tanfovy,
            camData.origin[0], camData.origin[1], camData.origin[2],
            camData.dir[0], camData.dir[1], camData.dir[2],
            camData.right[0], camData.right[1], camData.right[2],
            camData.up[0], camData.up[1], camData.up[2],
            camData.tanfovx, camData.tanfovy, 0, 0, 0, 0};
        const int tints[3] = {width, height, outputHistValid ? 1 : 0};
        std::memcpy(&tpc[28], tints, sizeof(tints));
        tpc[31] = OUTPUT_HISTORY_FRAMES;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, outputTemporalPipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, outputTemporalLayout.layout, 0, 1,
                                &frameSet(outputTemporalLayout), 0, nullptr);
        vkCmdPushConstants(cmd, outputTemporalLayout.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(tpc), tpc);
        vkCmdDispatch(cmd, (width + 15) / 16, (height + 15) / 16, 1);
        // fold the frame's sums into the cells' long-term values
        VkMemoryBarrier toResolve{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        toResolve.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        toResolve.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &toResolve, 0, nullptr, 0, nullptr);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, wcResolvePipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, wcResolveLayout.layout, 0, 1,
                                &frameSet(wcResolveLayout), 0, nullptr);
        vkCmdDispatch(cmd, std::min<uint32_t>(uint32_t((pixels + 63) / 64), 4096u), 1, 1);
        if (surfaceEffects || seesFire(camData)) {
            constexpr float FRAMES_PER_SECOND = 60.0f;
            writeSet(surfaceLightLayout, frameSet(surfaceLightLayout), {
                {0, guideBuffer}, {1, finalOutBuffer[postSlot]}, {2, outputHistBuffer[histOut]}, {3, lightClusterBuffer}, {4, lightGridBuffer},
                {5, wcCache}, {6, wcTouchedBuffer}, {7, wcParamsBuffer[postSlot]}, {8, farViewBuffer}});
            const Vec3 lo = firelit.min(), hi = firelit.max();
            struct { float v[26]; int w, h; } spc = {{
                camData.origin[0], camData.origin[1], camData.origin[2], camData.dir[0], camData.dir[1], camData.dir[2],
                camData.right[0], camData.right[1], camData.right[2], camData.up[0], camData.up[1], camData.up[2], camData.tanfovx, camData.tanfovy,
                skyward.x(), skyward.y(), skyward.z(), float(camData.frameCount % 216000u) / FRAMES_PER_SECOND, brightest(), daylight,
                lo.x(), lo.y(), lo.z(), hi.x(), hi.y(), hi.z()}, width, height};
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, surfaceLightPipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, surfaceLightLayout.layout, 0, 1, &frameSet(surfaceLightLayout), 0, nullptr);
            vkCmdPushConstants(cmd, surfaceLightLayout.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc), &spc);
            vkCmdDispatch(cmd, (width + 15) / 16, (height + 15) / 16, 1);
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &toResolve, 0, nullptr, 0, nullptr);
        }
        recordExposure(cmd, finalOutBuffer[postSlot], 3, width, height, guideBuffer);
        if (lightning) recordLightning(cmd, width, height);
        outputHistValid = storeDualBasis(camData, outputPrevCam);
        outputHistSlot = histOut;
        gpuTimerEnd(cmd, blendTimer, "blend");
        recordBloom(cmd, finalOutBuffer[postSlot], 3, width, height);
        const int presentTimer = gpuTimerBegin(cmd);
        if (displayDirect) recordPresentDisplay(cmd, finalOutBuffer[postSlot], 3, uint32_t(width), uint32_t(height));
        else recordPresentPacked(cmd, finalOutBuffer[postSlot], 3, postSlot);
        gpuTimerEnd(cmd, presentTimer, "present");
        if (deferWait) submitFrame();
        else finish();
    }

///@brief Extra extend/shade rounds per sample for refraction and internal reflection
static constexpr int WF_TRANSPARENT_ROUNDS = 12;
static constexpr float OUTPUT_HISTORY_FRAMES = 8.0f;

///@brief Path tracer stages timed by the stage timers (dispatchWavefront)
enum WfStage : uint32_t { WF_ST_INIT, WF_ST_EXTEND_PRIMARY, WF_ST_EXTEND_BOUNCE, WF_ST_SHADE, WF_ST_SHADOW,
                          WF_ST_FINALIZE };
static constexpr const char* WF_STAGE_LABELS[16] = {   // GPU_STAGE_MAX entries
    "pt init", "pt extend primary", "pt extend bounce", "pt shade", "pt shadow", "pt finalize"};

struct WFPushConstants {
    int parity;
    int stage;
    int sampleIndex;
    int pad;
};


void initWavefront() {
    // 0..21 wavefront buffers, 22..26 brick world (bricks, mat words, occupancy, palette, params),
    // 27 detail pixel list, 28 sky importance, 29 shadow light per path, 30 guide, 31 fog light grid,
    // 32 light clusters, 33 light grid, 34 cluster of each light proxy, 35 brick infos
    wfLayout = makeComputeLayout(37, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                 {{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC},
                                  {5, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR},
                                  {26, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER}},
                                 sizeof(WFPushConstants), true, {22, 23, 35});
}

///@brief Creates the pipelines that read bricks, for the number of banks in use
void makeBrickPipelines() {
    for (VkPipeline p : {fastPipeline, guidePipeline, guideLayersPipeline, lightningPipeline, wfInitPipe, wfArgsPipe, wfExtendPipe, wfExtendPrimaryPipe, wfShadePipe, wfShadowPipe,
                         wfFinalizePipe, ddgiUpdatePipe, farViewPipe, farViewFastPipe, groundColorPipe, fogLightPipe, vctBrickVoxPipe}) vkDestroyPipeline(device, p, nullptr);
    makeComputePipelines({
        {&fastPipeline, &fastLayout, "./bin/fast_raytrace_hw.spv"},
        {&guidePipeline, &fastLayout, "./bin/guide_gbuffer.spv"},
        {&guideLayersPipeline, &fastLayout, "./bin/guide_gbuffer.spv", 1},
        {&lightningPipeline, &fastLayout, "./bin/lightning.spv"},
        {&vctBrickVoxPipe, &vctBrickVoxLayout, "./bin/vct_voxelize_brick.spv"},
        {&wfInitPipe, &wfLayout, "./bin/wf_init.spv"},
        {&wfArgsPipe, &wfLayout, "./bin/wf_args.spv"},
        {&wfExtendPipe, &wfLayout, "./bin/wf_extend.spv"},
        {&wfExtendPrimaryPipe, &wfLayout, "./bin/wf_extend.spv", 1},
        {&wfShadePipe, &wfLayout, "./bin/wf_shade.spv"},
        {&wfShadowPipe, &wfLayout, "./bin/wf_shadow.spv"},
        {&wfFinalizePipe, &wfLayout, "./bin/wf_finalize.spv"},
        {&ddgiUpdatePipe, &wfLayout, "./bin/ddgi_update.spv"},
        {&farViewPipe, &wfLayout, "./bin/far_view.spv"},
        {&groundColorPipe, &wfLayout, "./bin/ground_color.spv"},
        {&farViewFastPipe, &fastLayout, "./bin/far_view_fast.spv"},
        {&fogLightPipe, &wfLayout, "./bin/fog_light.spv"}
    });
}

///@brief Makes sure a buffer exists and, when it was just created, fills it with zeros
///@return True when the buffer was created
bool ensureZeroedBuffer(GpuBuffer& b, VkDeviceSize bytes) {
    if (!ensureBuffer(b, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT)) return false;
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

uint32_t lightingFrame = 0;

uint32_t lightMemorySlots() const {
    const uint64_t slots = gpuMemoryBytes() / 64u / (sizeof(GPUWorldCacheEntry) + sizeof(GPUReservoir));
    return std::bit_floor(uint32_t(std::clamp<uint64_t>(slots, 1u << 20, 1u << 23)));
}

void ensureWorldCache(uint32_t capacity) {
    wfDescStale |= ensureZeroedBuffer(worldCacheBuffer, VkDeviceSize(pow2Ceil(capacity)) * sizeof(GPUWorldCacheEntry));
}

void clearWorldCache() {
    if (!worldCacheBuffer) return;
    VkCommandBuffer cmd = rec();
    VkMemoryBarrier before{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    before.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    before.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &before, 0, nullptr, 0, nullptr);
    vkCmdFillBuffer(cmd, worldCacheBuffer, 0, worldCacheBuffer.capacity, 0u);
    VkMemoryBarrier after{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    after.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    after.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &after, 0, nullptr, 0, nullptr);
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

///@brief Updates what lies far off in each direction, the color of the distance fog
///@param pipe The renderer's own: they light the world differently
void recordFarView(VkPipeline pipe, ComputeLayout& layout, uint32_t cameraOffsets) {
    if (std::exchange(farViewFrom, pipe) != pipe) farViewFrames = 0;
    if (!pipe) return;
    VkCommandBuffer cmd = rec();
    const int timer = gpuTimerBegin(cmd);
    passBarrier(cmd);
    const uint32_t cameraOffset = 0;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout.layout, 0, 1, &frameSet(layout), cameraOffsets, &cameraOffset);
    vkCmdPushConstants(cmd, layout.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(int), &farViewFrames);
    vkCmdDispatch(cmd, FAR_VIEW_RES * FAR_VIEW_RES / 64, 1, 1);
    passBarrier(cmd);
    farViewFrames += farViewFrames == 0 ? FAR_VIEW_FIRST : 1;
    gpuTimerEnd(cmd, timer, "far view");
}

void recordGround(const Eigen::Vector2f& anchor) {
    const bool whole = std::exchange(groundFresh, false);
    airFresh |= whole;
    WFPushConstants push{};
    push.parity = whole ? -1 : int(groundNext);
    push.stage = std::bit_cast<int>(anchor.x());
    push.sampleIndex = std::bit_cast<int>(anchor.y());
    groundNext = (groundNext + GROUND_RAYS) % (GROUND_SIZE * GROUND_SIZE);
    VkCommandBuffer cmd = rec();
    const int timer = gpuTimerBegin(cmd);
    const uint32_t cameraOffset = 0;
    passBarrier(cmd);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, groundColorPipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, wfLayout.layout, 0, 1, &frameSet(wfLayout), 1, &cameraOffset);
    vkCmdPushConstants(cmd, wfLayout.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
    vkCmdDispatch(cmd, (whole ? GROUND_SIZE * GROUND_SIZE : GROUND_RAYS) / 64, 1, 1);
    passBarrier(cmd);
    gpuTimerEnd(cmd, timer, "ground color");
}

///@brief Sizes the fog light grid for the volumes' cells (two copies); starts it over when the
///       volumes or their cells changed
///@param cells     Cells over all volumes
///@param signature Hash of the volumes' bounds and cells
void ensureFogGrid(uint32_t cells, uint64_t signature) {
    if (cells == 0) return;
    const VkDeviceSize bytes = VkDeviceSize(cells) * 2 * FOG_GRID_VEC4S * 4 * sizeof(float);
    if (ensureBuffer(fogLightBuffer, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT)) {
        wfDescStale = true;
        fogGridValid = false;
    }
    if (signature != fogGridSignature) fogGridValid = false;
    fogGridSignature = signature;
}

///@brief Refreshes the fog light grid (fog_light.comp): every cell gets one more sample of its
///       transmittance to the sky bodies and of its sky and bounced light, averaged over frames.
///       Runs after the probe update (its rays are lit from the probes)
///@param cells Cells over all volumes
void dispatchFogLight(uint32_t cells) {
    if (!fogLightPipe || cells == 0 || !fogLightBuffer) return;
    if (wfDescStale) {
        finish();
        writeWavefrontDescriptors();
    }
    VkCommandBuffer cmd = rec();
    const int timer = gpuTimerBegin(cmd);
    passBarrier(cmd);
    const uint32_t cameraOffset = 0;   // the frame camera
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, fogLightPipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, wfLayout.layout, 0, 1, &frameSet(wfLayout), 1, &cameraOffset);
    WFPushConstants pc{fogGridValid ? 0 : 1, 0, 0, 0};   // parity 1: start over
    vkCmdPushConstants(cmd, wfLayout.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, (cells + 63u) / 64u, 1, 1);
    fogGridValid = true;
    gpuTimerEnd(cmd, timer, "fog light");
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
    created |= ensureBuffer(wfShadowLightBuf, n * 4 * sizeof(float), store);
    created |= ensureBuffer(wfCounterBuf, WF_COUNTER_SIZE, store | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
    wfDescStale |= created;
}

///@brief Makes transfer writes (fills, copies) visible to the compute shaders that follow
void transferToCompute(VkCommandBuffer cmd) {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);
}

void writeWavefrontDescriptors() {
    auto orMaterials = [&](const GpuBuffer& b) { return b ? b.buffer : brickPalette.buffer; };
    writeSet(wfLayout, frameSet(wfLayout), {
        {0, ptCameraBuffer, sizeof(GPUCameraData)}, {1, fastPointBuffer}, {2, farViewBuffer}, {3, skyboxBuffer}, {4, lightBuffer},
        {5, &brickTlas}, {6, outBuffer}, {7, adaptiveBuffer},
        {8, wfPathBuf}, {9, wfExtendABuf}, {10, wfExtendBBuf}, {11, wfShadeBuf}, {12, wfShadowBuf},
        {13, wfCounterBuf}, {14, wfPathHitBuf},
        {16, orMaterials(fogBuffer)}, {17, orMaterials(worldCacheBuffer)},
        {18, orMaterials(ddgiIrradianceBuffer)}, {19, orMaterials(ddgiDepthBuffer)},
        {20, orMaterials(reservoirBuffer)}, {21, orMaterials(gbufferBuffer)},
        {25, brickPalette}, {26, brickParamBuffer},
        {27, orMaterials(detailListBuffer)}, {28, orMaterials(hasAir ? airImportanceBuffer : skyImportanceBuffer)}, {29, wfShadowLightBuf}, {30, orMaterials(guideBuffer)},
        {31, orMaterials(fogLightBuffer)}, {32, orMaterials(lightClusterBuffer)}, {33, orMaterials(lightGridBuffer)},
        {34, orMaterials(lightClusterOfBuffer)}, {36, brickFrameBuffer}});
    if (detailListBuffer) writeDetailWavefrontSet();
    wfDescStale = false;
}

///@brief The wavefront set for the detail pass: the same scene, with the per-pixel buffers swapped
///       for the detail pass's per-entry ones and the pixel list bound
void writeDetailWavefrontSet() {
    auto orMaterials = [&](const GpuBuffer& b) { return b ? b.buffer : brickPalette.buffer; };
    VkDescriptorSet& set = wfDetailSet[frameSlot];
    if (!set) set = allocateDescriptorSet(wfLayout.setLayout);
    writeSet(wfLayout, set, {
        {0, ptCameraBuffer, sizeof(GPUCameraData)}, {1, fastPointBuffer}, {2, farViewBuffer}, {3, skyboxBuffer}, {4, lightBuffer},
        {5, &brickTlas}, {6, detailPixelBuffer}, {7, detailAdaptiveBuffer},
        {8, wfPathBuf}, {9, wfExtendABuf}, {10, wfExtendBBuf}, {11, wfShadeBuf}, {12, wfShadowBuf},
        {13, wfCounterBuf}, {14, wfPathHitBuf},
        {16, orMaterials(fogBuffer)}, {17, orMaterials(worldCacheBuffer)},
        {18, orMaterials(ddgiIrradianceBuffer)}, {19, orMaterials(ddgiDepthBuffer)},
        {20, orMaterials(reservoirBuffer)}, {21, detailGBuffer},
        {25, brickPalette}, {26, brickParamBuffer},
        {27, detailListBuffer}, {28, orMaterials(hasAir ? airImportanceBuffer : skyImportanceBuffer)}, {29, wfShadowLightBuf}, {30, orMaterials(guideBuffer)},
        {31, orMaterials(fogLightBuffer)}, {32, orMaterials(lightClusterBuffer)}, {33, orMaterials(lightGridBuffer)},
        {34, orMaterials(lightClusterOfBuffer)}, {36, brickFrameBuffer}});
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
    const VkBuffer bufs[10] = {
        wfPathBuf,  wfPathHitBuf,  wfExtendABuf, wfExtendBBuf,
        wfShadeBuf, wfShadowBuf,   gbufferBuffer,
        outBuffer,  adaptiveBuffer, wfShadowLightBuf
    };
    wfBufBarrier(cmd, bufs, 10,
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
///@param detailList Trace the detail pass's pixel list (the tile is a range of list entries)
void dispatchWavefront(int tileW, int tileH, int maxBounces, int samplesPerPixel, int sampleStart = 0,
                       uint32_t cameraIndex = 0, bool wait = true, bool detailList = false) {
    // TIME_FUNCTION;
    uint32_t maxPaths = uint32_t(tileW) * uint32_t(tileH);
    if (maxPaths == 0 || samplesPerPixel <= 0) return;
    ensureWavefrontBuffers(maxPaths);
    ensureWorldCache(lightMemorySlots());
    ensureReservoirs(lightMemorySlots());
    ensureDDGIBuffers(uint32_t(DDGI_PROBE_GRIDS * DDGI_PROBES_X * DDGI_PROBES_Y * DDGI_PROBES_Z));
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
        GpuStageRun* stages = gpuStageBegin(cmd, uint32_t(s1 - s0) * uint32_t(2 + 3 * maxIters));
        passBarrier(cmd);
        VkDescriptorSet set = detailList ? wfDetailSet[frameSlot] : frameSet(wfLayout);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                wfLayout.layout, 0, 1, &set, 1, &cameraOffset);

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
            gpuStageMark(cmd, stages, WF_ST_INIT);

            int parity = 0;
            for (int it = 0; it < maxIters; ++it) {
                wfBind(cmd, it == 0 ? wfExtendPrimaryPipe : wfExtendPipe);
                wfPush(cmd, parity, 0, s);
                vkCmdDispatchIndirect(cmd, wfCounterBuf, WF_OFF_EXTEND_ARGS);
                wfBarrierData(cmd);
                gpuStageMark(cmd, stages, it == 0 ? WF_ST_EXTEND_PRIMARY : WF_ST_EXTEND_BOUNCE);
                wfBind(cmd, wfArgsPipe);
                wfPush(cmd, parity, 1, s);
                vkCmdDispatch(cmd, 1, 1, 1);
                wfBarrierArgs(cmd);
                wfBind(cmd, wfShadePipe);
                wfPush(cmd, parity, 0, s);
                vkCmdDispatchIndirect(cmd, wfCounterBuf, WF_OFF_SHADE_ARGS);
                wfBarrierData(cmd);
                gpuStageMark(cmd, stages, WF_ST_SHADE);
                wfBind(cmd, wfArgsPipe);
                wfPush(cmd, parity, 5, s);
                vkCmdDispatch(cmd, 1, 1, 1);
                wfBarrierArgs(cmd);
                wfBind(cmd, wfShadowPipe);
                wfPush(cmd, parity, 0, s);
                vkCmdDispatchIndirect(cmd, wfCounterBuf, WF_OFF_SHADOW_ARGS);
                wfBarrierData(cmd);
                gpuStageMark(cmd, stages, WF_ST_SHADOW);
                parity ^= 1;
            }

            wfBind(cmd, wfFinalizePipe);
            wfPush(cmd, parity, 0, s);
            vkCmdDispatch(cmd, pathGroups, 1, 1);
            wfBarrierData(cmd);
            gpuStageMark(cmd, stages, WF_ST_FINALIZE);
        }

        gpuStageEnd(stages, WF_STAGE_LABELS);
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