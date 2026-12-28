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
        if (bricks.empty() || !isRound(bricks)) return found;
        SplineFinder finder;
        for (const Brick* b : bricks) {
            std::array<uint64_t, BRICK_OCC_WORDS>& words = finder.left[b->key];
            for (int w = 0; w < BRICK_OCC_WORDS; ++w) words[w] = b->compacted(w);
        }
        for (int axis : {2, 0, 1}) finder.follow(axis, found);
        return found;
    }

private:
    static constexpr int SHORTEST = 10, WIDEST = 100;

    struct Slice {
        int32_t along;
        std::array<float, 7> at;
        std::vector<std::array<int32_t, 2>> cells;
    };
    using Chain = std::vector<Slice>;

    Slices left;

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

    static bool measure(Slice& s) {
        Eigen::Array2f sum = Eigen::Array2f::Zero(), low = Eigen::Array2f::Constant(1e9f), high = -low;
        for (const std::array<int32_t, 2>& c : s.cells) {
            const Eigen::Array2f p(float(c[0]) + 0.5f, float(c[1]) + 0.5f);
            sum += p;
            low = low.min(p);
            high = high.max(p);
        }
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
                if (measure(s)) slices.push_back(std::move(s));
            }
        }
        return slices;
    }

    static bool continues(const Slice& a, const Slice& b) {
        constexpr float SHIFT = 1.8f, GROW = 1.6f;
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
        constexpr int KNOT_WORTH = 45, SLICE_WORTH = 4, WRONG_WORTH = 4;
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

    void follow(int axis, std::vector<Spline>& found) {
        std::map<int32_t, std::vector<BrickKey>> slabs;
        for (const std::pair<const BrickKey, std::array<uint64_t, BRICK_OCC_WORDS>>& b : left)
            slabs[axis == 2 ? b.first.z : axis == 1 ? b.first.y : b.first.x].push_back(b.first);
        std::vector<Chain> open, done;
        for (const std::pair<const int32_t, std::vector<BrickKey>>& slab : slabs)
            for (int in = 0; in < BRICK_DIM; ++in) {
                std::vector<Chain> next;
                std::vector<uint8_t> taken(open.size(), 0);
                for (Slice& s : slicesOf(axis, slab.first, slab.second, in)) {
                    size_t best = open.size();
                    float nearest = 1e9f;
                    for (size_t i = 0; i < open.size(); ++i) {
                        if (taken[i] || !continues(open[i].back(), s)) continue;
                        const float away = std::hypot(open[i].back().at[0] - s.at[0], open[i].back().at[1] - s.at[1]);
                        if (away >= nearest) continue;
                        nearest = away;
                        best = i;
                    }
                    Chain chain;
                    if (best < open.size()) {
                        taken[best] = 1;
                        chain = std::move(open[best]);
                    }
                    chain.push_back(std::move(s));
                    next.push_back(std::move(chain));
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
    explicit BrickCodec(Coder& c) : coder(c) {
        sameOdds.fill(2048);
        plainOdds.fill(2048);
        colorOdds.fill(2048);
        cellOdds.fill(2048);
        asDrawnOdds.fill(2048);
        drawnOdds.fill(2048);
        for (std::array<uint16_t, 128>& odds : splineOdds) odds.fill(2048);
        for (std::array<uint16_t, 128>& odds : stepOdds) odds.fill(2048);
        for (std::array<uint16_t, 4>& odds : layerOdds) odds.fill(2048);
        for (std::array<uint16_t, DEPTHS>& odds : matOdds) odds.fill(2048);
    }

    void start(const std::vector<const Brick*>& bricks) {
        std::vector<SplineFinder::Spline> splines = SplineFinder::find(bricks);
        codeSplines(splines);
        for (const SplineFinder::Spline& spline : splines) SplineFinder::draw(spline, drawn);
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
        if (guess != drawn.end()) {
            codeDrawn(b, guess->second, left, back, under);
        } else if (previous && coder.code(sameOdds[sameBefore], b.occ == previous->occ)) {
            b.occ = previous->occ;
            sameBefore = 1;
        } else {
            sameBefore = 0;
            codeLayers(b, left, back, under);
        }
        done.push_back(b);
        plain = coder.code(plainOdds[plainBefore], plain);
        plainBefore = plain;
        if (!plain) return codeMats(b, mats);
        if (coder.code(singleOdds, mats[0] == singleBefore)) mats[0] = singleBefore;
        else codeColor(mats[0]);
        singleBefore = mats[0];
    }

    const BrickShape& shape() const { return done.back(); }
};

}
#endif
