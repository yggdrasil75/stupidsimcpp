#ifndef BRICK_CODEC_INL
#define BRICK_CODEC_INL

#include "structs.inl"

namespace Grid {

struct BitPacker {
    std::string& out;
    uint64_t low = 0;
    uint64_t held = 1;
    uint32_t range = 0xFFFFFFFFu;
    uint8_t cache = 0;

    void shift() {
        if (uint32_t(low) < 0xFF000000u || (low >> 32) != 0u) {
            const uint8_t carry = uint8_t(low >> 32);
            for (uint8_t byte = cache; held > 0; --held, byte = 0xFF) out.push_back(char(byte + carry));
            cache = uint8_t(low >> 24);
        }
        ++held;
        low = (low & 0x00FFFFFFu) << 8;
    }

    bool code(uint16_t& odds, bool bit) {
        const uint32_t bound = (range >> 12) * odds;
        if (!bit) {
            range = bound;
            odds += (4096 - odds) >> 4;
        } else {
            low += bound;
            range -= bound;
            odds -= odds >> 4;
        }
        while (range < (1u << 24)) {
            range <<= 8;
            shift();
        }
        return bit;
    }

    bool codeAt(uint32_t zero, bool bit) {
        const uint32_t bound = (range >> 16) * zero;
        if (!bit) range = bound;
        else {
            low += bound;
            range -= bound;
        }
        while (range < (1u << 24)) {
            range <<= 8;
            shift();
        }
        return bit;
    }

    void finish() {
        for (int i = 0; i < 5; ++i) shift();
    }
};

struct BitUnpacker {
    const uint8_t* at;
    const uint8_t* end;
    uint32_t value = 0;
    uint32_t range = 0xFFFFFFFFu;

    BitUnpacker(const char* from, size_t bytes) : at(reinterpret_cast<const uint8_t*>(from)), end(at + bytes) {
        for (int i = 0; i < 5; ++i) value = value << 8 | next();
    }

    uint8_t next() { return at < end ? *at++ : 0; }

    bool code(uint16_t& odds, bool) {
        const uint32_t bound = (range >> 12) * odds;
        const bool bit = value >= bound;
        if (!bit) {
            range = bound;
            odds += (4096 - odds) >> 4;
        } else {
            value -= bound;
            range -= bound;
            odds -= odds >> 4;
        }
        while (range < (1u << 24)) {
            range <<= 8;
            value = value << 8 | next();
        }
        return bit;
    }

    bool codeAt(uint32_t zero, bool) {
        const uint32_t bound = (range >> 16) * zero;
        const bool bit = value >= bound;
        if (!bit) range = bound;
        else {
            value -= bound;
            range -= bound;
        }
        while (range < (1u << 24)) {
            range <<= 8;
            value = value << 8 | next();
        }
        return bit;
    }
};

struct MixTables {
    std::array<int16_t, 4096> stretched{};
    std::array<uint16_t, 4096> squashed{};
    std::array<uint16_t, 256> share{};

    constexpr MixTables() {
        constexpr std::array<int, 33> CURVE{1, 2, 3, 6, 10, 16, 27, 45, 73, 120, 194, 310, 488, 747, 1101, 1546, 2047, 2549, 2994, 3348, 3607, 3785, 3901, 3975, 4022, 4050, 4068, 4079, 4085, 4089, 4092, 4093, 4094};
        for (int i = 0; i < 4096; ++i) squashed[i] = uint16_t((CURVE[i >> 7] * (128 - (i & 127)) + CURVE[(i >> 7) + 1] * (i & 127) + 64) >> 3);
        int next = 0;
        for (int i = 0; i < 4096; ++i)
            for (; next <= squashed[i] >> 4; ++next) stretched[next] = int16_t(i - 2048);
        for (; next < 4096; ++next) stretched[next] = 2047;
        for (int i = 0; i < 256; ++i) share[i] = uint16_t(655360 / (10 * i + 16));
    }
};
inline constexpr MixTables MIX_TABLES;

struct Guess {
    uint16_t chance = 32768;
    uint8_t seen = 0;
};

template<size_t N>
struct Mixer {
    static constexpr int RATE = 10, LEAST = 24, MOST_SEEN = 250;
    std::array<int32_t, N> weight;

    Mixer() { weight.fill(65536 / int32_t(N) + 6000); }

    template<typename Coder>
    bool code(Coder& coder, const std::array<Guess*, N>& guesses, bool bit) {
        std::array<int32_t, N> says;
        int64_t sum = 0;
        for (size_t i = 0; i < N; ++i) {
            says[i] = MIX_TABLES.stretched[guesses[i]->chance >> 4];
            sum += int64_t(says[i]) * weight[i];
        }
        const int32_t one = std::clamp<int32_t>(MIX_TABLES.squashed[std::clamp<int64_t>(sum >> 16, -2047, 2047) + 2048], LEAST, 65536 - LEAST);
        bit = coder.codeAt(uint32_t(65536 - one), bit);
        const int32_t off = (int32_t(bit) << 16) - one;
        for (size_t i = 0; i < N; ++i) {
            weight[i] += (says[i] * (off >> 4) + (1 << (RATE - 1))) >> RATE;
            Guess& g = *guesses[i];
            g.chance = uint16_t(g.chance + ((int64_t(int32_t(bit) * 65535 - g.chance) * MIX_TABLES.share[g.seen]) >> 16));
            g.seen += g.seen < MOST_SEEN;
        }
        return bit;
    }
};

struct BrickShape {
    BrickKey key;
    std::array<uint64_t, BRICK_OCC_WORDS> occ{};

    bool operator<(const BrickShape& o) const { return std::tie(key.z, key.y, key.x) < std::tie(o.key.z, o.key.y, o.key.x); }
};

class SplineFinder {
public:
    static constexpr int PARTS = 16;
    struct Knot {
        int32_t along = 0;
        std::array<int32_t, 7> at{};
    };
    struct Spline {
        int32_t axis = 0;
        std::vector<Knot> knots;
    };
    using Slices = std::unordered_map<BrickKey, std::array<uint64_t, BRICK_OCC_WORDS>, BrickKeyHash>;

    struct Cut {
        int64_t unit;
        int64_t u, v, wall, slopeU, slopeV, steep;
        std::array<int64_t, 4> radius;

        Cut(const Knot& a, const Knot& b, int32_t along) {
            const int64_t length = std::max(b.along - a.along, 1), t = along - a.along;
            std::array<int64_t, 7> at;
            for (int i = 0; i < 7; ++i) at[i] = a.at[i] * length + int64_t(b.at[i] - a.at[i]) * t;
            unit = PARTS * length;
            u = at[0];
            v = at[1];
            radius = {at[2], at[3], at[4], at[5]};
            wall = at[6];
            slopeU = b.at[0] - a.at[0];
            slopeV = b.at[1] - a.at[1];
            steep = unit * unit + slopeU * slopeU + slopeV * slopeV;
        }

        bool has(int cu, int cv) const {
            const int64_t x = cu * unit + unit / 2 - u, y = cv * unit + unit / 2 - v, along = x * slopeU + y * slopeV, square = x * x + y * y;
            const int64_t ru = radius[x < 0], rv = radius[2 + (y < 0)], iu = ru - wall, iv = rv - wall;
            const __int128 across = (__int128(square) * steep - __int128(along) * along) * square;
            if (across > (__int128(x * x) * (ru * ru) + __int128(y * y) * (rv * rv)) * steep) return false;
            if (wall <= 0 || iu <= unit || iv <= unit) return true;
            return across >= (__int128(x * x) * (iu * iu) + __int128(y * y) * (iv * iv)) * steep;
        }

        Eigen::Vector4i box() const {
            const int64_t most = std::max({radius[0], radius[1], radius[2], radius[3]});
            const int64_t wideU = most + most * std::abs(slopeU) / unit + 1, wideV = most + most * std::abs(slopeV) / unit + 1;
            return Eigen::Vector4i(floorDiv(u - wideU, unit), floorDiv(u + wideU, unit), floorDiv(v - wideV, unit), floorDiv(v + wideV, unit));
        }

        static int floorDiv(int64_t a, int64_t b) { return int(a >= 0 ? a / b : -((-a + b - 1) / b)); }
    };

    static BrickKey turned(int axis, int32_t along, int32_t u, int32_t v) { return axis == 2 ? BrickKey{u, v, along} : axis == 1 ? BrickKey{v, along, u} : BrickKey{along, u, v}; }

    static void draw(const Spline& spline, Slices& to) {
        for (size_t k = 0; k + 1 < spline.knots.size(); ++k) {
            const int32_t end = spline.knots[k + 1].along + (k + 2 == spline.knots.size());
            for (int32_t along = spline.knots[k].along; along < end; ++along) {
                const Cut cut(spline.knots[k], spline.knots[k + 1], along);
                const Eigen::Vector4i box = cut.box();
                std::array<uint64_t, BRICK_OCC_WORDS>* words = nullptr;
                BrickKey last{};
                for (int v = box[2]; v <= box[3]; ++v)
                    for (int u = box[0]; u <= box[1]; ++u) {
                        if (!cut.has(u, v)) continue;
                        const BrickKey c = turned(spline.axis, along, u, v), key{c.x >> 3, c.y >> 3, c.z >> 3};
                        if (!words || !(key == last)) words = &to[last = key];
                        (*words)[c.z & 7] |= uint64_t(1) << ((c.y & 7) * BRICK_DIM + (c.x & 7));
                    }
            }
        }
    }

    static std::vector<Spline> find(const std::vector<const Brick*>& bricks) {
        std::vector<Spline> found;
        SplineFinder finder;
        for (const Brick* b : bricks) finder.left.emplace(b->key, wordsOf(*b));
        for (int axis : {2, 0, 1}) finder.follow(axis, found);
        return found;
    }

    static BrickKey lowest(const BrickKey& a, const BrickKey& b) { return BrickKey{std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)}; }
    static BrickKey highest(const BrickKey& a, const BrickKey& b) { return BrickKey{std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)}; }

    static bool isIn(const BrickKey& k, const std::array<BrickKey, 2>& box) {
        return k.x >= box[0].x && k.y >= box[0].y && k.z >= box[0].z && k.x <= box[1].x && k.y <= box[1].y && k.z <= box[1].z;
    }

    static std::array<BrickKey, 2> boxOf(const std::vector<const Brick*>& bricks) {
        std::array<BrickKey, 2> box{BrickKey{INT32_MAX, INT32_MAX, INT32_MAX}, BrickKey{INT32_MIN, INT32_MIN, INT32_MIN}};
        for (const Brick* b : bricks) {
            box[0] = lowest(box[0], b->key);
            box[1] = highest(box[1], b->key);
        }
        return box;
    }

    static bool isRound(const std::vector<const Brick*>& bricks) {
        constexpr size_t SAMPLES = 256;
        const size_t step = bricks.size() / SAMPLES + 1;
        size_t covered = 0, columns = 0, voxels = 0, touching = 0;
        for (size_t i = 0; i < bricks.size(); i += step) {
            uint64_t above = 0, last = 0;
            for (int w = 0; w < BRICK_OCC_WORDS; ++w) {
                const uint64_t layer = bricks[i]->compacted(w);
                touching += std::popcount(layer & layer >> 1 & 0x7F7F7F7F7F7F7F7Full) + std::popcount(layer & layer >> 8) + std::popcount(layer & last);
                voxels += std::popcount(layer);
                above |= last = layer;
            }
            covered += std::popcount(above);
            columns += 64;
        }
        return covered * 9 < columns * 5 && touching * 10 > voxels * 7;
    }

    static std::vector<Spline> reaching(const std::vector<Spline>& all, const std::vector<const Brick*>& bricks) {
        const std::array<BrickKey, 2> box = boxOf(bricks);
        Slices own;
        for (const Brick* b : bricks) own.emplace(b->key, wordsOf(*b));
        std::vector<Spline> found;
        for (const Spline& spline : all) {
            bool joins = false;
            for (size_t k = 0; k + 1 < spline.knots.size(); ++k) {
                if (!meets(spline, k, box)) {
                    joins = false;
                    continue;
                }
                Slices drawn;
                draw(Spline{spline.axis, {spline.knots[k], spline.knots[k + 1]}}, drawn);
                int right = 0, wrong = 0;
                for (const std::pair<const BrickKey, std::array<uint64_t, BRICK_OCC_WORDS>>& d : drawn) {
                    if (!isIn(d.first, box)) continue;
                    const Slices::const_iterator at = own.find(d.first);
                    for (int w = 0; w < BRICK_OCC_WORDS; ++w) {
                        const int hits = at == own.end() ? 0 : std::popcount(d.second[w] & at->second[w]);
                        right += hits;
                        wrong += std::popcount(d.second[w]) - hits;
                    }
                }
                if (right <= WRONG_WORTH * wrong + (joins ? 1 : 2) * KNOT_WORTH) {
                    joins = false;
                    continue;
                }
                if (joins) found.back().knots.push_back(spline.knots[k + 1]);
                else found.push_back({spline.axis, {spline.knots[k], spline.knots[k + 1]}});
                joins = true;
            }
        }
        return found;
    }

private:
    static constexpr int SHORTEST = 10;
    static constexpr int WIDEST = 100;
    static constexpr int KNOT_WORTH = 45;
    static constexpr int WRONG_WORTH = 4;
    static constexpr int NEAR = 8;
    static constexpr size_t FEWEST_CELLS = 12;

    static std::array<uint64_t, BRICK_OCC_WORDS> wordsOf(const Brick& b) {
        std::array<uint64_t, BRICK_OCC_WORDS> words;
        for (int w = 0; w < BRICK_OCC_WORDS; ++w) words[w] = b.compacted(w);
        return words;
    }

    static bool meets(const Spline& spline, size_t k, const std::array<BrickKey, 2>& box) {
        const Knot &a = spline.knots[k], &b = spline.knots[k + 1];
        const Eigen::Vector4i from = Cut(a, b, a.along).box(), to = Cut(a, b, b.along).box();
        const BrickKey low = turned(spline.axis, a.along, std::min(from[0], to[0]) - 1, std::min(from[2], to[2]) - 1), high = turned(spline.axis, b.along, std::max(from[1], to[1]) + 1, std::max(from[3], to[3]) + 1);
        return low.x >> 3 <= box[1].x && low.y >> 3 <= box[1].y && low.z >> 3 <= box[1].z && high.x >> 3 >= box[0].x && high.y >> 3 >= box[0].y && high.z >> 3 >= box[0].z;
    }

    static std::array<int32_t, 2> placeOf(float u, float v) { return {int32_t(std::floor(u / NEAR)), int32_t(std::floor(v / NEAR))}; }

    struct Slice {
        int32_t along;
        std::array<float, 7> at;
        std::vector<std::array<int32_t, 2>> cells;
        std::array<float, 4> box{};
    };
    using Chain = std::vector<Slice>;

    Slices left;

    static bool peel(Slice& s, const Chain& chain, Slice& part) {
        constexpr size_t KNOWN = 4, LOOKS = 16;
        constexpr float ROOM = 0.5f;
        const Slice& last = chain.back();
        if (chain.size() < KNOWN || last.cells.size() < FEWEST_CELLS || s.cells.size() < last.cells.size()) return false;
        if (last.at[0] < s.box[0] || last.at[1] < s.box[1] || last.at[0] > s.box[2] || last.at[1] > s.box[3]) return false;
        std::array<float, 4> radius{};
        const size_t looks = std::min(chain.size(), LOOKS);
        for (size_t i = chain.size() - looks; i < chain.size(); ++i)
            for (int side = 0; side < 4; ++side) radius[side] += chain[i].at[2 + side] / float(looks);
        std::vector<std::array<int32_t, 2>> rest;
        part.along = s.along;
        part.cells.clear();
        for (const std::array<int32_t, 2>& c : s.cells) {
            const float x = float(c[0]) + 0.5f - last.at[0], y = float(c[1]) + 0.5f - last.at[1];
            const float u = x / (radius[x < 0.0f] + ROOM), v = y / (radius[2 + (y < 0.0f)] + ROOM);
            (u * u + v * v <= 1.0f ? part.cells : rest).push_back(c);
        }
        if (part.cells.size() * 4 < last.cells.size() * 3 || !measure(part) || !continues(last, part)) return false;
        s.cells = std::move(rest);
        return true;
    }

    static bool measure(Slice& s) {
        Eigen::Array2f sum = Eigen::Array2f::Zero(), low = Eigen::Array2f::Constant(1e9f), high = -low;
        for (const std::array<int32_t, 2>& c : s.cells) {
            const Eigen::Array2f p(float(c[0]) + 0.5f, float(c[1]) + 0.5f);
            sum += p;
            low = low.min(p);
            high = high.max(p);
        }
        s.box = {low.x(), low.y(), high.x(), high.y()};
        if (((high - low) > float(WIDEST)).any()) return false;
        const Eigen::Array2f middle = sum / float(s.cells.size());
        s.at = {middle.x(), middle.y(), high.x() - middle.x() + 0.5f, middle.x() - low.x() + 0.5f, high.y() - middle.y() + 0.5f, middle.y() - low.y() + 0.5f, 0.0f};
        const float ru = 0.5f * (s.at[2] + s.at[3]), rv = 0.5f * (s.at[4] + s.at[5]), full = float(M_PI) * ru * rv, share = float(s.cells.size()) / full;
        if (share < 0.8f) s.at[6] = std::min(ru, rv) * (1.0f - std::sqrt(1.0f - share));
        return true;
    }

    std::vector<Slice> slicesOf(int axis, int32_t slab, const std::vector<BrickKey>& keys, int in) const {
        std::unordered_map<BrickKey, uint64_t, BrickKeyHash> open;
        std::vector<BrickKey> order;
        for (const BrickKey& k : keys) {
            const std::array<uint64_t, BRICK_OCC_WORDS>& words = left.at(k);
            uint64_t cut = 0;
            if (axis == 2) cut = words[in];
            else
                for (int z = 0; z < BRICK_DIM; ++z)
                    for (int i = 0; i < BRICK_DIM; ++i) {
                        const bool filled = words[z] >> (axis == 1 ? in * BRICK_DIM + i : i * BRICK_DIM + in) & 1u;
                        if (filled) cut |= uint64_t(1) << (axis == 1 ? i * BRICK_DIM + z : z * BRICK_DIM + i);
                    }
            if (cut == 0u) continue;
            const BrickKey flat = axis == 2 ? BrickKey{k.x, k.y, 0} : axis == 1 ? BrickKey{k.z, k.x, 0} : BrickKey{k.y, k.z, 0};
            open[flat] = cut;
            order.push_back(flat);
        }
        std::vector<Slice> slices;
        std::vector<std::array<int32_t, 2>> stack;
        for (const BrickKey& k : order) {
            uint64_t& cells = open.at(k);
            BrickKey known = k;
            uint64_t* here = &cells;
            while (cells != 0u) {
                const int first = std::countr_zero(cells);
                cells &= cells - 1u;
                Slice s;
                s.along = slab * BRICK_DIM + in;
                stack.assign(1, {k.x * BRICK_DIM + first % BRICK_DIM, k.y * BRICK_DIM + first / BRICK_DIM});
                while (!stack.empty()) {
                    const std::array<int32_t, 2> c = stack.back();
                    stack.pop_back();
                    s.cells.push_back(c);
                    for (int n = 0; n < 9; ++n) {
                        const int32_t u = c[0] + n % 3 - 1, v = c[1] + n / 3 - 1;
                        const BrickKey of{u >> 3, v >> 3, 0};
                        if (!(of == known)) {
                            const std::unordered_map<BrickKey, uint64_t, BrickKeyHash>::iterator at = open.find(of);
                            known = of;
                            here = at == open.end() ? nullptr : &at->second;
                        }
                        const uint64_t bit = uint64_t(1) << ((v & 7) * BRICK_DIM + (u & 7));
                        if (!here || !(*here & bit)) continue;
                        *here &= ~bit;
                        stack.push_back({u, v});
                    }
                }
                slices.push_back(std::move(s));
            }
        }
        return slices;
    }

    static constexpr float SHIFT = 1.8f;

    static bool continues(const Slice& a, const Slice& b) {
        constexpr float GROW = 1.6f;
        if (b.along != a.along + 1 || std::hypot(a.at[0] - b.at[0], a.at[1] - b.at[1]) > SHIFT) return false;
        for (int i = 2; i < 6; ++i)
            if (std::abs(a.at[i] - b.at[i]) > GROW) return false;
        return true;
    }

    static std::array<float, 2> lineOf(const Chain& chain, size_t from, size_t to, int value) {
        const float n = float(to - from + 1), middle = 0.5f * float(to - from);
        float sum = 0.0f, cross = 0.0f, square = 0.0f;
        for (size_t i = from; i <= to; ++i) {
            const float x = float(i - from) - middle;
            sum += chain[i].at[value];
            cross += x * chain[i].at[value];
            square += x * x;
        }
        const float slope = square > 0.0f ? cross / square : 0.0f;
        return {sum / n - slope * middle, sum / n + slope * middle};
    }

    static void split(const Chain& chain, size_t from, size_t to, std::vector<size_t>& ends) {
        constexpr float OFF = 0.7f;
        float worst = 0.0f;
        size_t at = from;
        if (to - from >= 2 * SHORTEST)
            for (int value = 0; value < 6; ++value) {
                const std::array<float, 2> line = lineOf(chain, from, to, value);
                for (size_t i = from + SHORTEST / 2; i + SHORTEST / 2 <= to; ++i) {
                    const float off = std::abs(chain[i].at[value] - line[0] - (line[1] - line[0]) * float(i - from) / float(to - from)) * (value < 2 ? 1.0f : 0.6f);
                    if (off <= worst) continue;
                    worst = off;
                    at = i;
                }
            }
        if (worst > OFF) {
            split(chain, from, at, ends);
            split(chain, at, to, ends);
            return;
        }
        ends.push_back(to);
    }

    static int wrongIn(const Slice& s, const Knot& a, const Knot& b, int* right = nullptr) {
        const Cut cut(a, b, s.along);
        const Eigen::Vector4i box = cut.box();
        int hits = 0, drawn = 0;
        for (const std::array<int32_t, 2>& c : s.cells) hits += cut.has(c[0], c[1]);
        for (int v = box[2]; v <= box[3]; ++v)
            for (int u = box[0]; u <= box[1]; ++u) drawn += cut.has(u, v);
        if (right) *right += hits;
        return int(s.cells.size()) - hits + drawn - hits;
    }

    static int wrongAround(const Chain& chain, const std::vector<size_t>& ends, const std::vector<Knot>& knots, size_t k) {
        constexpr size_t LOOKS = 4;
        int wrong = 0;
        for (size_t part = k > 0 ? k - 1 : 0; part < std::min(k + 1, knots.size() - 1); ++part)
            for (size_t i = 0; i < LOOKS; ++i)
                wrong += wrongIn(chain[ends[part] + (ends[part + 1] - ends[part]) * (2 * i + 1) / (2 * LOOKS)], knots[part], knots[part + 1]);
        return wrong;
    }

    static void trim(const Chain& chain, std::array<size_t, 2>& range, std::array<Knot, 2>& knots) {
        const std::array<size_t, 2> all = range;
        const std::array<Knot, 2> line = knots;
        for (int side = 0; side < 2; ++side) {
            size_t& i = range[side];
            while (i != all[1 - side] && 2 * wrongIn(chain[i], line[0], line[1]) > int(chain[i].cells.size())) i = side ? i - 1 : i + 1;
        }
        if (range[0] >= range[1]) range = {all[0], all[0]};
        for (int side = 0; side < 2; ++side) {
            const float t = float(range[side] - all[0]) / float(std::max<size_t>(all[1] - all[0], 1));
            knots[side].along = chain[range[side]].along;
            for (int value = 0; value < 7; ++value) knots[side].at[value] = line[0].at[value] + int32_t(std::lround(float(line[1].at[value] - line[0].at[value]) * t));
        }
    }

    void fit(int axis, const Chain& chain, std::vector<Spline>& found) {
        constexpr int SLICE_WORTH = 4;
        if (chain.size() < SHORTEST) return;
        std::vector<size_t> ends{0};
        split(chain, 0, chain.size() - 1, ends);
        Spline spline;
        spline.axis = axis;
        spline.knots.resize(ends.size());
        for (size_t k = 0; k < ends.size(); ++k) spline.knots[k].along = chain[ends[k]].along;
        for (int value = 0; value < 6; ++value) {
            std::vector<float> sums(ends.size(), 0.0f);
            for (size_t k = 0; k + 1 < ends.size(); ++k) {
                const std::array<float, 2> line = lineOf(chain, ends[k], ends[k + 1], value);
                sums[k] += line[0];
                sums[k + 1] += line[1];
            }
            for (size_t k = 0; k < ends.size(); ++k) spline.knots[k].at[value] = int32_t(std::lround(sums[k] * PARTS / (k == 0 || k + 1 == ends.size() ? 1.0f : 2.0f)));
        }
        std::vector<float> walls;
        for (const Slice& s : chain)
            if (s.at[6] > 0.0f) walls.push_back(s.at[6]);
        std::nth_element(walls.begin(), walls.begin() + walls.size() / 2, walls.end());
        const int32_t wall = walls.size() * 4 > chain.size() ? int32_t(std::lround(walls[walls.size() / 2] * PARTS)) : 0;
        for (size_t k = 0; k < spline.knots.size(); ++k) {
            Knot& knot = spline.knots[k];
            const Knot& from = spline.knots[k > 0 ? k - 1 : 0];
            const Knot& to = spline.knots[k > 0 ? k : 1];
            const float slopeU = float(to.at[0] - from.at[0]) / float(PARTS * (to.along - from.along)), slopeV = float(to.at[1] - from.at[1]) / float(PARTS * (to.along - from.along));
            const float across = 0.5f * (float(knot.at[2] + knot.at[3]) / std::sqrt(1.0f + slopeU * slopeU) + float(knot.at[4] + knot.at[5]) / std::sqrt(1.0f + slopeV * slopeV));
            const float even = std::abs(float(knot.at[2] + knot.at[3]) / std::max(float(knot.at[4] + knot.at[5]), 1.0f) / std::sqrt((1.0f + slopeU * slopeU) / (1.0f + slopeV * slopeV)) - 1.0f);
            for (int side = 0; side < 4; ++side) {
                const float slope = side < 2 ? slopeU : slopeV;
                knot.at[2 + side] = std::max(1, int32_t(std::lround(even < 0.3f ? 0.5f * across : float(knot.at[2 + side]) / std::sqrt(1.0f + slope * slope))));
            }
            knot.at[6] = wall;
        }
        for (int step : {8, 3, 1})
            for (size_t k = 0; k < spline.knots.size(); ++k) {
                Knot& knot = spline.knots[k];
                int best = wrongAround(chain, ends, spline.knots, k);
                for (int value : {7, 0, 1, 6, 2, 3, 4, 5})
                    for (int side : {-step, step}) {
                        if (best == 0 || (value == 6 && knot.at[6] == 0)) continue;
                        const std::array<int32_t, 7> before = knot.at;
                        if (value < 7) knot.at[value] = std::max(knot.at[value] + side, value < 2 ? INT32_MIN : 1);
                        else
                            for (int i = 2; i < 6; ++i) knot.at[i] = std::max(knot.at[i] + side, 1);
                        const int now = wrongAround(chain, ends, spline.knots, k);
                        if (now < best) best = now;
                        else knot.at = before;
                    }
            }
        size_t last = SIZE_MAX;
        for (size_t k = 0; k + 1 < ends.size(); ++k) {
            std::array<size_t, 2> range{ends[k], ends[k + 1]};
            std::array<Knot, 2> knots{spline.knots[k], spline.knots[k + 1]};
            trim(chain, range, knots);
            int right = 0, wrong = 0;
            for (size_t i = range[0]; i <= range[1]; ++i) wrong += wrongIn(chain[i], knots[0], knots[1], &right);
            const bool joins = last == range[0];
            if (right + SLICE_WORTH * int(range[1] - range[0]) < WRONG_WORTH * wrong + (joins ? 1 : 2) * KNOT_WORTH) continue;
            if (joins) found.back().knots.push_back(knots[1]);
            else found.push_back({axis, {knots[0], knots[1]}});
            last = range[1] == ends[k + 1] ? range[1] : SIZE_MAX;
            for (size_t i = range[0]; i <= range[1]; ++i)
                for (const std::array<int32_t, 2>& c : chain[i].cells) {
                    const BrickKey cell = turned(axis, chain[i].along, c[0], c[1]);
                    left.at(BrickKey{cell.x >> 3, cell.y >> 3, cell.z >> 3})[cell.z & 7] &= ~(uint64_t(1) << ((cell.y & 7) * BRICK_DIM + (cell.x & 7)));
                }
        }
    }

    ///@brief Chains whose last slice is in a box, lowest number first. Some are a little outside
    static std::vector<size_t> chainsIn(const std::map<std::array<int32_t, 2>, std::vector<size_t>>& near, const std::array<float, 4>& box) {
        std::vector<size_t> found;
        const std::array<int32_t, 2> low = placeOf(box[0], box[1]), high = placeOf(box[2], box[3]);
        for (int32_t u = low[0]; u <= high[0]; ++u)
            for (std::map<std::array<int32_t, 2>, std::vector<size_t>>::const_iterator at = near.lower_bound({u, low[1]}); at != near.end() && at->first[0] == u && at->first[1] <= high[1]; ++at)
                found.insert(found.end(), at->second.begin(), at->second.end());
        std::sort(found.begin(), found.end());
        return found;
    }

    void follow(int axis, std::vector<Spline>& found) {
        std::map<int32_t, std::vector<BrickKey>> slabs;
        for (const std::pair<const BrickKey, std::array<uint64_t, BRICK_OCC_WORDS>>& b : left)
            slabs[axis == 2 ? b.first.z : axis == 1 ? b.first.y : b.first.x].push_back(b.first);
        std::vector<Chain> open, done;
        for (const std::pair<const int32_t, std::vector<BrickKey>>& slab : slabs)
            for (int in = 0; in < BRICK_DIM; ++in) {
                std::vector<Chain> next;
                std::vector<uint8_t> taken(open.size(), 0);
                std::vector<Slice> others;
                std::map<std::array<int32_t, 2>, std::vector<size_t>> near;
                for (size_t i = 0; i < open.size(); ++i) near[placeOf(open[i].back().at[0], open[i].back().at[1])].push_back(i);
                for (Slice& s : slicesOf(axis, slab.first, slab.second, in)) {
                    size_t best = open.size();
                    const bool fits = measure(s);
                    float nearest = 1e9f;
                    for (size_t i : fits ? chainsIn(near, {s.at[0] - SHIFT, s.at[1] - SHIFT, s.at[0] + SHIFT, s.at[1] + SHIFT}) : std::vector<size_t>()) {
                        if (taken[i] || !continues(open[i].back(), s)) continue;
                        const float away = std::hypot(open[i].back().at[0] - s.at[0], open[i].back().at[1] - s.at[1]);
                        if (away >= nearest) continue;
                        nearest = away;
                        best = i;
                    }
                    if (best == open.size()) {
                        others.push_back(std::move(s));
                        continue;
                    }
                    taken[best] = 1;
                    open[best].push_back(std::move(s));
                    next.push_back(std::move(open[best]));
                }
                for (Slice& s : others) {
                    Slice part;
                    std::vector<size_t> widest;
                    if (s.cells.size() >= FEWEST_CELLS)
                        for (size_t i : chainsIn(near, s.box))
                            if (!taken[i]) widest.push_back(i);
                    std::sort(widest.begin(), widest.end(), [&open](size_t a, size_t b) { return std::make_pair(open[b].back().cells.size(), a) < std::make_pair(open[a].back().cells.size(), b); });
                    for (size_t i : widest) {
                        if (!peel(s, open[i], part)) continue;
                        taken[i] = 1;
                        open[i].push_back(std::move(part));
                        next.push_back(std::move(open[i]));
                    }
                    if (!s.cells.empty() && measure(s)) next.push_back(Chain{std::move(s)});
                }
                for (size_t i = 0; i < open.size(); ++i)
                    if (!taken[i] && open[i].size() >= SHORTEST) done.push_back(std::move(open[i]));
                open = std::move(next);
            }
        for (Chain& chain : open) done.push_back(std::move(chain));
        for (const Chain& chain : done) fit(axis, chain, found);
    }
};

template<typename Coder>
class BrickCodec {
    static constexpr int DEPTHS = 5;

    Coder& coder;
    uint16_t nextOdds = 2048, singleOdds = 2048;
    std::array<uint16_t, 257> grainOdds;
    uint8_t grainBefore = 0;
    std::array<uint16_t, 2> sameOdds, plainOdds;
    std::array<std::array<uint16_t, 128>, 3> stepOdds;
    std::array<uint16_t, 256> colorOdds;
    std::array<std::array<uint16_t, 4>, 2> layerOdds;
    std::array<uint16_t, 256> cellOdds;
    std::array<std::array<uint16_t, DEPTHS>, 3> matOdds;
    std::array<uint8_t, DEPTHS> usual{};
    std::vector<BrickShape> done;
    SplineFinder::Slices drawn;
    std::vector<BrickKey> drawnOrder;
    size_t drawnAt = 0;
    uint16_t nextDrawnOdds = 2048;
    std::array<uint16_t, 2> asDrawnOdds;
    std::array<uint16_t, 80> drawnOdds;
    std::array<std::array<uint16_t, 128>, 11> splineOdds;
    struct Mixed {
        static constexpr int SHAPES = 6, COLORS = 3;
        std::array<std::array<Guess, 4096>, SHAPES> shape;
        std::array<Mixer<SHAPES>, 16> shapeMixers;
        std::array<std::array<Guess, 512>, COLORS> color;
        std::array<Mixer<COLORS>, DEPTHS> colorMixers;
        std::vector<uint8_t> usual;
    };
    std::unique_ptr<Mixed> mixed;
    size_t backAt = 0, underAt = 0;
    int sameBefore = 0, plainBefore = 1;
    uint8_t singleBefore = 0;

    static bool before(const BrickKey& a, const BrickKey& b) { return std::tie(a.z, a.y, a.x) < std::tie(b.z, b.y, b.x); }

    const BrickShape* neighbor(size_t& at, const BrickKey& key) const {
        const BrickShape wanted{key, {}};
        while (at < done.size() && done[at] < wanted) ++at;
        return at < done.size() && done[at].key == key ? &done[at] : nullptr;
    }

    void codeNumber(std::array<uint16_t, 128>& odds, int32_t& step) {
        uint32_t folded = uint32_t(step) << 1 ^ uint32_t(step >> 31);
        const int wide = std::bit_width(folded);
        int bits = 0;
        while (bits < 32 && coder.code(odds[bits], bits < wide)) ++bits;
        uint32_t read = bits > 0 ? 1u : 0u;
        for (int i = bits - 2; i >= 0; --i) read = read << 1 | uint32_t(coder.code(odds[40 + i], folded >> i & 1u));
        step = int32_t(read >> 1) ^ -int32_t(read & 1u);
    }

    void codeColor(uint8_t& color) {
        uint32_t at = 1;
        for (int i = 7; i >= 0; --i) at = at << 1 | uint32_t(coder.code(colorOdds[at], color >> i & 1));
        color = uint8_t(at);
    }

    void codeSplines(std::vector<SplineFinder::Spline>& splines) {
        int32_t count = int32_t(splines.size());
        codeNumber(splineOdds[0], count);
        splines.resize(count);
        SplineFinder::Knot last;
        for (SplineFinder::Spline& spline : splines) {
            int32_t knots = int32_t(spline.knots.size());
            codeNumber(splineOdds[1], spline.axis);
            codeNumber(splineOdds[2], knots);
            spline.knots.resize(knots);
            for (SplineFinder::Knot& knot : spline.knots) {
                int32_t step = knot.along - last.along;
                codeNumber(splineOdds[3], step);
                knot.along = last.along + step;
                for (int i = 0; i < 7; ++i) {
                    const int32_t from = i > 2 && i < 6 ? knot.at[i - 1] : last.at[i];
                    step = knot.at[i] - from;
                    codeNumber(splineOdds[4 + i], step);
                    knot.at[i] = from + step;
                }
                last = knot;
            }
        }
    }

    void codeDrawn(BrickShape& b, const std::array<uint64_t, BRICK_OCC_WORDS>& guess, const BrickShape* left, const BrickShape* back, const BrickShape* under) {
        int as = 1;
        for (int z = 0; z < BRICK_DIM; ++z) {
            as = coder.code(asDrawnOdds[as], b.occ[z] == guess[z]);
            if (as) {
                b.occ[z] = guess[z];
                continue;
            }
            uint64_t layer = 0;
            const uint64_t low = z > 0 ? b.occ[z - 1] : under ? under->occ[7] : 0u;
            for (int i = 0; i < 64; ++i) {
                const int x = i & 7, y = i >> 3;
                const uint32_t mine = guess[z] >> i & 1u;
                const uint32_t sides = uint32_t(guess[z] >> (x > 0 ? i - 1 : i) & 1u) + uint32_t(guess[z] >> (x < 7 ? i + 1 : i) & 1u) +
                                       uint32_t(guess[z] >> (y > 0 ? i - 8 : i) & 1u) + uint32_t(guess[z] >> (y < 7 ? i + 8 : i) & 1u);
                const uint32_t beside = x > 0 ? layer >> (i - 1) & 1u : left ? left->occ[z] >> (i + 7) & 1u : 0u;
                const uint32_t behind = y > 0 ? layer >> (i - 8) & 1u : back ? back->occ[z] >> (i + 56) & 1u : 0u;
                layer |= uint64_t(coder.code(drawnOdds[(mine * 5 + sides) * 8 + (beside | behind << 1 | uint32_t(low >> i & 1u) << 2)], b.occ[z] >> i & 1u)) << i;
            }
            b.occ[z] = layer;
        }
    }

    void codeLayers(BrickShape& b, const BrickShape* left, const BrickShape* back, const BrickShape* under) {
        int sameLayer = 0;
        for (int z = 0; z < BRICK_DIM; ++z) {
            const uint64_t low = z > 0 ? b.occ[z - 1] : under ? under->occ[7] : 0u;
            const uint64_t lower = z > 1 ? b.occ[z - 2] : under ? under->occ[6 + z] : 0u;
            sameLayer = coder.code(layerOdds[z == 0][sameLayer | (low == lower) << 1], b.occ[z] == low);
            if (sameLayer) {
                b.occ[z] = low;
                continue;
            }
            uint64_t layer = 0;
            const uint64_t beside = left ? left->occ[z] : 0u, behind = back ? back->occ[z] : 0u;
            for (int y = 0; y < BRICK_DIM; ++y) {
                const int row = y * BRICK_DIM;
                const uint32_t backRow = uint32_t((y > 0 ? layer >> (row - BRICK_DIM) : behind >> 56) & 0xFFu);
                const uint32_t lowRow = uint32_t(low >> row & 0xFFu), lowerRow = uint32_t(lower >> row & 0xFFu), frontRow = y < 7 ? uint32_t(low >> (row + 8) & 0xFFu) : lowRow;
                uint32_t mine = uint32_t(beside >> (row + 7) & 1u);
                for (int x = 0; x < BRICK_DIM; ++x) {
                    const uint32_t around = (mine & 1u) | (backRow >> x & 1u) << 1 | (lowRow >> x & 1u) << 2 | (lowerRow >> x & 1u) << 3 |
                                            ((lowRow | (lowRow & 0x80u) << 1) >> (x + 1) & 1u) << 4 | (frontRow >> x & 1u) << 5 |
                                            ((backRow | (backRow & 0x80u) << 1) >> (x + 1) & 1u) << 6 | uint32_t(x == 0 || y == 0) << 7;
                    mine = mine << 1 | uint32_t(coder.code(cellOdds[around], b.occ[z] >> (row + x) & 1u));
                    layer |= uint64_t(mine & 1u) << (row + x);
                }
            }
            b.occ[z] = layer;
        }
    }

    void codeMixedShape(BrickShape& b, const std::array<uint64_t, BRICK_OCC_WORDS>* guess, const BrickShape* previous, const BrickShape* left, const BrickShape* back, const BrickShape* under) {
        int same = guess ? 1 : 0;
        for (int z = 0; z < BRICK_DIM; ++z) {
            const uint64_t low = z > 0 ? b.occ[z - 1] : under ? under->occ[7] : 0u;
            const uint64_t lower = z > 1 ? b.occ[z - 2] : under ? under->occ[6 + z] : 0u;
            const uint64_t lowest = z > 2 ? b.occ[z - 3] : under ? under->occ[5 + z] : 0u;
            const uint64_t expected = guess ? (*guess)[z] : low;
            same = coder.code(guess ? asDrawnOdds[same] : layerOdds[z == 0][same | (low == lower) << 1], b.occ[z] == expected);
            if (same) {
                b.occ[z] = expected;
                continue;
            }
            uint64_t layer = 0;
            const uint64_t beside = left ? left->occ[z] : 0u, behind = back ? back->occ[z] : 0u;
            for (int y = 0; y < BRICK_DIM; ++y) {
                const int row = y * BRICK_DIM;
                const auto rowOf = [row](uint64_t from, int by) { return uint32_t(from >> (row + by) & 0xFFu); };
                const uint32_t backRow = y > 0 ? uint32_t(layer >> (row - 8) & 0xFFu) : uint32_t(behind >> 56);
                const uint32_t backRow2 = y > 1 ? uint32_t(layer >> (row - 16) & 0xFFu) : uint32_t(behind >> (48 + row) & 0xFFu);
                const uint32_t lowRow = rowOf(low, 0), lowerRow = rowOf(lower, 0), lowestRow = rowOf(lowest, 0);
                const uint32_t lowFront = y < 7 ? rowOf(low, 8) : lowRow, lowBack = y > 0 ? rowOf(low, -8) : 0u;
                const uint32_t past = previous ? rowOf(previous->occ[z], 0) : 0u;
                uint32_t mine = uint32_t(beside >> (row + 7) & 1u) | uint32_t(beside >> (row + 6) & 1u) << 1;
                for (int x = 0; x < BRICK_DIM; ++x) {
                    const auto at = [x](uint32_t bits, int by) { return x + by < 0 ? 0u : (bits | (bits & 0x80u) << 1) >> (x + by) & 1u; };
                    const uint32_t near = (mine & 1u) | at(backRow, 0) << 1 | at(lowRow, 0) << 2 | at(lowerRow, 0) << 3 | at(lowRow, 1) << 4 | at(lowFront, 0) << 5 | at(backRow, 1) << 6;
                    const uint32_t wide = near | (mine >> 1 & 1u) << 7 | at(backRow2, 0) << 8 | at(backRow, -1) << 9 | at(lowRow, -1) << 10 | at(lowBack, 0) << 11;
                    const uint32_t deep = at(lowRow, 0) | at(lowerRow, 0) << 1 | at(lowestRow, 0) << 2 | at(lowRow, 1) << 3 | at(lowRow, -1) << 4 | at(lowBack, 0) << 5 | at(lowFront, 0) << 6
                                        | at(lowBack, 1) << 7 | at(lowBack, -1) << 8 | at(lowFront, 1) << 9 | at(lowFront, -1) << 10 | (mine & 1u) << 11;
                    const uint32_t flat = (mine & 7u) | at(backRow, 0) << 3 | at(backRow, 1) << 4 | at(backRow, -1) << 5 | at(backRow2, 0) << 6 | at(backRow2, 1) << 7 | at(backRow2, -1) << 8 | at(past, 0) << 9 | at(lowRow, 0) << 10;
                    const uint32_t place = uint32_t(row + x) | at(past, 0) << 6 | at(lowRow, 0) << 7 | (mine & 1u) << 8 | at(backRow, 0) << 9;
                    uint32_t curve = 0;
                    if (guess) {
                        const uint64_t g = expected;
                        const int i = row + x;
                        const uint32_t sides = uint32_t(g >> (x > 0 ? i - 1 : i) & 1u) + uint32_t(g >> (x < 7 ? i + 1 : i) & 1u) + uint32_t(g >> (y > 0 ? i - 8 : i) & 1u) + uint32_t(g >> (y < 7 ? i + 8 : i) & 1u);
                        curve = 256u + (uint32_t(g >> i & 1u) * 5u + sides) * 8u + (near & 7u);
                    }
                    const std::array<Guess*, Mixed::SHAPES> guesses{&mixed->shape[0][near | uint32_t(x == 0 || y == 0) << 7], &mixed->shape[1][wide], &mixed->shape[2][deep], &mixed->shape[3][flat], &mixed->shape[4][place], &mixed->shape[5][guess ? curve : near]};
                    mine = mine << 1 | uint32_t(mixed->shapeMixers[std::popcount(near) + (guess ? 8 : 0)].code(coder, guesses, b.occ[z] >> (row + x) & 1u));
                    layer |= uint64_t(mine & 1u) << (row + x);
                }
            }
            b.occ[z] = layer;
        }
    }

    struct Vote {
        std::array<uint8_t, 2> color{};
        std::array<int, 2> count{};
    };

    static Vote voteAt(const BrickShape& b, const uint8_t* mats, int x, int y, int z) {
        constexpr std::array<std::array<int, 4>, 15> AROUND{{{-1, 0, 0, 2}, {0, -1, 0, 2}, {0, 0, 1, 2}, {-2, 0, 0, 1}, {-1, -1, 0, 1}, {1, -1, 0, 1}, {0, -2, 0, 1},
            {-1, 0, 1, 1}, {1, 0, 1, 1}, {0, -1, 1, 1}, {0, 1, 1, 1}, {-1, -1, 1, 1}, {1, -1, 1, 1}, {-1, 1, 1, 1}, {1, 1, 1, 1}}};
        std::array<uint8_t, 15> colors;
        std::array<int, 15> counts;
        int known = 0;
        for (const std::array<int, 4>& a : AROUND) {
            const int ax = x + a[0], ay = y + a[1], az = z + a[2], i = ay * BRICK_DIM + ax;
            if (((ax | ay | az) & ~7) != 0 || !(b.occ[az] >> i & 1u)) continue;
            const uint8_t color = mats[az * 64 + i];
            int k = 0;
            while (k < known && colors[k] != color) ++k;
            if (k == known) {
                colors[known] = color;
                counts[known++] = 0;
            }
            counts[k] += a[3];
        }
        Vote vote;
        for (int k = 0; k < known; ++k) {
            const int to = counts[k] > vote.count[0] ? 0 : 1;
            if (counts[k] <= vote.count[to]) continue;
            if (to == 0) {
                vote.color[1] = vote.color[0];
                vote.count[1] = vote.count[0];
            }
            vote.color[to] = colors[k];
            vote.count[to] = counts[k];
        }
        return vote;
    }

    void codeMixedMats(const BrickShape& b, uint8_t* mats, uint8_t beside) {
        std::array<uint8_t, 64> depth{}, over{};
        for (int z = BRICK_DIM - 1; z >= 0; --z)
            for (int i = 0; i < 64; ++i) {
                if (!(b.occ[z] >> i & 1u)) {
                    depth[i] = 0;
                    continue;
                }
                uint8_t& mat = mats[z * 64 + i];
                const int d = depth[i];
                const Vote vote = voteAt(b, mats, i % BRICK_DIM, i / BRICK_DIM, z);
                const uint8_t first = vote.count[0] > 0 ? vote.color[0] : beside, second = usual[d], third = vote.count[1] > 0 ? vote.color[1] : over[i];
                const int strong = std::min(vote.count[0], 7), rival = std::min(vote.count[1], 3), agrees = first == second;
                const std::array<Guess*, Mixed::COLORS> guesses{&mixed->color[0][(strong * 4 + rival) * DEPTHS + d], &mixed->color[1][first | agrees << 8], &mixed->color[2][d * 8 | agrees | int(first == beside) << 1 | int(first == over[i]) << 2]};
                if (mixed->colorMixers[d].code(coder, guesses, mat == first)) mat = first;
                else if (!agrees && coder.code(matOdds[1][d], mat == second)) mat = second;
                else if (third != first && third != second && coder.code(matOdds[2][d], mat == third)) mat = third;
                else codeColor(mat);
                usual[d] = over[i] = mat;
                depth[i] = uint8_t(std::min(d + 1, DEPTHS - 1));
            }
    }

    static uint8_t mostUsed(const BrickShape& b, const uint8_t* mats) {
        std::array<uint16_t, 256> count{};
        uint8_t most = 0;
        for (int z = 0; z < BRICK_DIM; ++z)
            for (uint64_t bits = b.occ[z]; bits != 0u; bits &= bits - 1u) {
                const uint8_t mat = mats[z * 64 + std::countr_zero(bits)];
                if (++count[mat] > count[most]) most = mat;
            }
        return most;
    }

    void codeMats(const BrickShape& b, uint8_t* mats) {
        std::array<uint8_t, 64> depth{};
        std::array<uint8_t, 64> over{};
        for (int z = BRICK_DIM - 1; z >= 0; --z) {
            for (int i = 0; i < 64; ++i) {
                if (!(b.occ[z] >> i & 1u)) {
                    depth[i] = 0;
                    continue;
                }
                uint8_t& mat = mats[z * 64 + i];
                const int d = depth[i];
                const bool hasLeft = i % 8 > 0 && (b.occ[z] >> (i - 1) & 1u);
                const uint8_t near = hasLeft ? mats[z * 64 + i - 1] : i >= 8 && (b.occ[z] >> (i - 8) & 1u) ? mats[z * 64 + i - 8] : usual[d];
                if (coder.code(matOdds[0][d], mat == near)) mat = near;
                else if (near != usual[d] && coder.code(matOdds[1][d], mat == usual[d])) mat = usual[d];
                else if (d > 0 && coder.code(matOdds[2][d], mat == over[i])) mat = over[i];
                else codeColor(mat);
                usual[d] = over[i] = mat;
                depth[i] = uint8_t(std::min(d + 1, DEPTHS - 1));
            }
        }
    }

public:
    BrickCodec(Coder& c, bool mix) : coder(c), mixed(mix ? std::make_unique<Mixed>() : nullptr) {
        sameOdds.fill(2048);
        plainOdds.fill(2048);
        colorOdds.fill(2048);
        grainOdds.fill(2048);
        cellOdds.fill(2048);
        asDrawnOdds.fill(2048);
        drawnOdds.fill(2048);
        for (std::array<uint16_t, 128>& odds : splineOdds) odds.fill(2048);
        for (std::array<uint16_t, 128>& odds : stepOdds) odds.fill(2048);
        for (std::array<uint16_t, 4>& odds : layerOdds) odds.fill(2048);
        for (std::array<uint16_t, DEPTHS>& odds : matOdds) odds.fill(2048);
    }

    void start(const std::vector<const Brick*>& bricks, std::vector<SplineFinder::Spline> splines) {
        codeSplines(splines);
        for (const SplineFinder::Spline& spline : splines) SplineFinder::draw(spline, drawn);
        if (mixed && !splines.empty()) {
            std::array<BrickKey, 2> box = SplineFinder::boxOf(bricks);
            for (BrickKey& k : box) {
                codeNumber(stepOdds[0], k.x);
                codeNumber(stepOdds[1], k.y);
                codeNumber(stepOdds[2], k.z);
            }
            std::erase_if(drawn, [&box](const std::pair<const BrickKey, std::array<uint64_t, BRICK_OCC_WORDS>>& d) { return !SplineFinder::isIn(d.first, box); });
        }
        for (const std::pair<const BrickKey, std::array<uint64_t, BRICK_OCC_WORDS>>& d : drawn) drawnOrder.push_back(d.first);
        std::sort(drawnOrder.begin(), drawnOrder.end(), before);
    }

    void code(BrickShape b, uint8_t* mats, bool& plain) {
        const BrickKey last = done.empty() ? BrickKey{0, 0, 0} : done.back().key;
        BrickKey step{b.key.x - last.x, b.key.y - last.y, b.key.z - last.z};
        while (!done.empty() && drawnAt < drawnOrder.size() && !before(last, drawnOrder[drawnAt])) ++drawnAt;
        const bool known = drawnAt < drawnOrder.size();
        if (known && coder.code(nextDrawnOdds, b.key == drawnOrder[drawnAt])) {
            const BrickKey& k = drawnOrder[drawnAt];
            step = BrickKey{k.x - last.x, k.y - last.y, k.z - last.z};
        } else if (coder.code(nextOdds, step == BrickKey{1, 0, 0})) step = BrickKey{1, 0, 0};
        else {
            codeNumber(stepOdds[0], step.x);
            codeNumber(stepOdds[1], step.y);
            codeNumber(stepOdds[2], step.z);
        }
        b.key = BrickKey{last.x + step.x, last.y + step.y, last.z + step.z};
        const BrickShape* const previous = done.empty() ? nullptr : &done.back();
        const BrickShape* const left = step == BrickKey{1, 0, 0} ? previous : nullptr;
        const BrickShape* const back = neighbor(backAt, BrickKey{b.key.x, b.key.y - 1, b.key.z});
        const BrickShape* const under = neighbor(underAt, BrickKey{b.key.x, b.key.y, b.key.z - 1});
        const SplineFinder::Slices::const_iterator guess = drawn.find(b.key);
        const BrickShape* const near = left ? left : back ? back : under ? under : previous;
        const uint8_t beside = mixed && near ? mixed->usual[size_t(near - done.data())] : uint8_t(0);
        if (guess != drawn.end()) {
            if (mixed) codeMixedShape(b, &guess->second, previous, left, back, under);
            else codeDrawn(b, guess->second, left, back, under);
        } else if (previous && coder.code(sameOdds[sameBefore], b.occ == previous->occ)) {
            b.occ = previous->occ;
            sameBefore = 1;
        } else {
            sameBefore = 0;
            if (mixed) codeMixedShape(b, nullptr, previous, left, back, under);
            else codeLayers(b, left, back, under);
        }
        done.push_back(b);
        plain = coder.code(plainOdds[plainBefore], plain);
        plainBefore = plain;
        if (!plain && mixed) {
            codeMixedMats(b, mats, beside);
            mixed->usual.push_back(mostUsed(b, mats));
            return;
        }
        if (!plain) return codeMats(b, mats);
        if (coder.code(singleOdds, mats[0] == singleBefore)) mats[0] = singleBefore;
        else codeColor(mats[0]);
        singleBefore = mats[0];
        if (mixed) mixed->usual.push_back(mats[0]);
    }

    void codeGrain(uint8_t& grain) {
        if (coder.code(grainOdds[256], grain == grainBefore)) grain = grainBefore;
        else {
            uint32_t at = 1;
            for (int i = 7; i >= 0; --i) at = at << 1 | uint32_t(coder.code(grainOdds[at], grain >> i & 1));
            grain = uint8_t(at);
        }
        grainBefore = grain;
    }

    const BrickShape& shape() const { return done.back(); }
};

}
#endif
