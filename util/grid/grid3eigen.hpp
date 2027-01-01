#ifndef g3eigen
#define g3eigen

#include "../../eigen/Eigen/Dense"
#include "../timing_decorator.hpp"
#include "../output/frame.hpp"
#include "../jsonhelper.hpp"
#include "camera.hpp"
#include <vector>
#include <array>
#include <memory>
#include <algorithm>
#include <limits>
#include <cmath>
#include <functional>
#include <iostream>
#include <iomanip>
#include <fstream>
#include <sstream>
#include <mutex>
#include <shared_mutex>
#include <map>
#include <set>
#include <tuple>
#include <bit>
#include <numeric>
#include <unordered_set>
#include <unordered_map>
#include <cstring>
#include <random>
#include <chrono>
#include <cstdint>
#include <deque>
#include <span>
#include <queue>
#include <thread>
#include <condition_variable>
#include <atomic>
#include <filesystem>
#include <type_traits>
#include <future>
#include <unistd.h>
#include <malloc.h>
#include "impl/structs.inl"
#include "impl/brick_codec.inl"
#include "impl/skybox.inl"
#include "impl/rendering.inl"

#ifdef SSE
#include <immintrin.h>
#endif

namespace Grid {
    // note for myself: use weak pointers to track objects due to them changing from grid physics.
    // I could also use callbacks
    // for physics I could make a object class and store in that an index for subobject physic types (ie: skin vs bone vs cartilege all stored in an animal object)
    // I need to make sure that objects are either fully loaded or fully unloaded. I cant have a partially loaded object. so that has to be included in the lazy unload at some point.
    // also need to store relative positions to the object center, both "resting" and "current". 
    // some rendering options: ddgi, restir, svgf
    // the tiles are fixed size, which on 1920x1080 images has the bottom right corner be a very small dispatch. 
    // probably going to go with restir



template<typename T>
class Octree {
public:
    using NodeData = NodeData_<T>;
    using PhysicsFrameContext = PhysicsFrameContext_<T>;
    using OctreeNode = OctreeNode_<T>;
    using RayHit = RayHit_<T>;
    using GridObject = GridObject_<T>;

private:
    int countBits(uint8_t mask) const {
        int count = 0;
        while (mask) {
            mask &= (mask - 1);
            count++;
        }
        return count;
    }

    OctreeNodeStore<T> store_;

    uint32_t root_ = INVALID_IDX;

    ///@property The box given for the world. The root node is the next larger one that halves down to single world steps
    WorldBox limits_;

    void plantRoot(const ExactPosition& minBound, const ExactPosition& maxBound) {
        limits_ = WorldBox(worldPoint(minBound.exact()), worldPoint(maxBound.exact()));
        root_ = store_.add(OctreeNode(minBound, maxBound));
    }

    ///@brief Convenience accessors into the flat store.
    OctreeNode* nodeAt(uint32_t idx) { return store_.ptr(idx); }
    const OctreeNode* nodeAt(uint32_t idx) const { return store_.ptr(idx); }
    bool validNode(uint32_t idx) const { return idx != INVALID_IDX; }

    ///@brief Points of a node, copied out of the point store.
    std::vector<std::shared_ptr<NodeData>> pointsOf(uint32_t idx) const {
        const OctreeNode* n = store_.ptr(idx);
        if (!n) return {};
        return store_.points.get(n->pointBlock);
    }

    ///@brief Zero-copy view of a node's points, for read-only hot paths.
    typename PointStore<T>::View pointsView(uint32_t idx) const {
        const OctreeNode* n = store_.ptr(idx);
        if (!n) return {};
        return store_.points.view(n->pointBlock);
    }

    void setPoints(uint32_t idx, const std::vector<std::shared_ptr<NodeData>>& pts) {
        OctreeNode* n = store_.ptr(idx);
        if (!n) return;
        n->pointBlock = store_.points.assign(n->pointBlock, pts);
    }

    size_t pointCountOf(uint32_t idx) const {
        const OctreeNode* n = store_.ptr(idx);
        if (!n) return 0;
        return store_.points.count(n->pointBlock);
    }

    std::shared_ptr<NodeData> lodOf(uint32_t idx) const {
        const OctreeNode* n = store_.ptr(idx);
        if (!n || n->lodIdx == INVALID_IDX) return nullptr;
        return store_.points.at(n->lodIdx, 0);
    }

    void dropLod(uint32_t idx) {
        const uint32_t lod = std::atomic_ref<uint32_t>(store_[idx].lodIdx).exchange(INVALID_IDX);
        if (lod != INVALID_IDX) store_.points.release(lod);
    }

    void setLod(uint32_t idx, const std::shared_ptr<NodeData>& lod) {
        if (!store_.ptr(idx)) return;
        dropLod(idx);
        if (lod) store_[idx].lodIdx = store_.points.addSingle(lod);
    }

    ///@brief Recursive voxel count over a subtree, bricks included.
    size_t subtreePointCount(uint32_t idx) const {
        const OctreeNode* n = store_.ptr(idx);
        if (!n || !n->isLoaded()) return 0;
        size_t count = store_.points.count(n->pointBlock);
        for (uint32_t p = n->firstBrick; p != INVALID_IDX; p = brickPlaces_[p].next)
            if (brickPlaces_[p].get()) count += brickPlaces_[p].get()->compactedCount();
        if (!n->isLeaf()) {
            for (int i = 0; i < 8; ++i) {
                if (n->hasChild(i)) count += subtreePointCount(n->firstChild + i);
            }
        }
        return count;
    }

    static void writeVoxels(std::ostream& out, const std::vector<std::shared_ptr<NodeData>>& all) {
        writeVal(out, all.size());
        for (const auto& pt : all) {
            OctreeNode::serializeData(out, pt->data);
            writeVec3(out, pt->local);
            writeVal(out, pt->objectId());
            writeVal(out, pt->flags.load(std::memory_order_relaxed));
            writeVal(out, pt->size);
            writeVec4(out, pt->color());
            writeVal(out, pt->renderMaterial());
            writeVal(out, pt->physMatIdx);
            writeVec3(out, pt->physics.read().velocity);
            writeVec3(out, pt->physics.read().force);
            writeVal(out, pt->physics.read().density);
            writeVal(out, pt->physics.read().pressure);
        }
    }

    std::vector<std::shared_ptr<NodeData>> readVoxels(std::istream& in) {
        size_t pointCount = 0;
        readVal(in, pointCount);
        std::vector<std::shared_ptr<NodeData>> pts;
        for (size_t i = 0; i < pointCount && in; ++i) {
            auto pt = std::make_shared<NodeData>();
            OctreeNode::deserializeData(in, pt->data);
            readVec3(in, pt->local);
            int objectId;
            readVal(in, objectId);
            const std::shared_ptr<GridObject> obj = getOrCreateObject(objectId);
            pt->object = obj.get();
            uint16_t f;
            readVal(in, f);
            pt->flags.store(f, std::memory_order_relaxed);
            readVal(in, pt->size);
            Eigen::Vector4f color;
            readVec4(in, color);
            pt->setColor(color);
            RenderMaterial material;
            readVal(in, material);
            pt->renderMatIdx = obj->getOrAddRenderMaterial(material);
            readVal(in, pt->physMatIdx);
            PhysicsState_<T> motion;
            readVec3(in, motion.velocity);
            readVec3(in, motion.force);
            readVal(in, motion.density);
            readVal(in, motion.pressure);
            if (!motion.velocity.isZero(0.0f) || !motion.force.isZero(0.0f) || motion.pressure != 0.0f) *pt->physics = motion;
            obj->noteVoxel(*pt);
            pts.push_back(pt);
        }
        return pts;
    }

    void markDirty(const WorldPoint& at, float edge) {
        uint32_t idx = root_;
        for (OctreeNode* node = nodeAt(idx); node; node = nodeAt(idx)) {
            node->setDirty(true);
            const int octant = node->octantOf(at);
            if (node->isLeaf() || !node->passesDown(edge) || !node->hasChild(octant)) return;
            idx = node->firstChild + octant;
        }
    }

    void markDirty(const BrickPlace_<T>& place) { markDirty(placeOf(place), place.edge()); }
    void markDirty(const OctreeNode& node) { markDirty(node.center, 0.0f); }

    std::map<std::array<int, 4>, std::vector<std::pair<int, BrickKey>>> storedRegions_;
    std::map<std::array<int, 4>, std::string> packedRegions_;
    std::atomic<size_t> packedBytes_{0};
    std::pair<size_t, size_t> savedBytes_{0, 0};
    mutable std::mutex packedMutex_;
    bool diskFailed_ = false;
    std::map<std::array<int, 4>, std::vector<GPURenderData>> storedLights_;

    static std::array<int, 4> storedPlace(const OctreeNode& node) { return {node.center.x(), node.center.y(), node.center.z(), node.level}; }

    static OctreeNode nodeOfPlace(const std::array<int, 4>& place) {
        OctreeNode node;
        node.center = WorldPoint(place[0], place[1], place[2]);
        node.level = uint8_t(place[3]);
        return node;
    }

    std::set<uint32_t> regionsOf(const std::vector<std::pair<int, BrickKey>>& parts) {
        std::set<uint32_t> regions;
        for (const std::pair<int, BrickKey>& part : parts) regions.insert(brickRegionFor(brickGpu_, brickWorld_.objects.at(part.first), part.second));
        return regions;
    }

    static WorldBox boxAround(const BrickRegion& reg) {
        constexpr float REACH = 12.0f;
        const Eigen::Matrix3d turn = reg.turn.template cast<double>();
        const Eigen::Vector3d half = Eigen::Vector3d::Constant(0.5 * reg.size), middle = reg.corner + turn * half;
        const Eigen::Vector3d reach = turn.cwiseAbs() * (half + Eigen::Vector3d::Constant(reg.brickSize * REACH));
        return WorldBox(worldPoint(middle - reach), worldPoint(middle + reach));
    }

    void loadWithin(uint32_t idx, const WorldBox& box, std::vector<uint32_t>* loaded = nullptr) {
        if (offloadedNodes_ == 0 || !nodeAt(idx)->bounds().intersects(box)) return;
        if (!nodeAt(idx)->isLoaded()) {
            ensureLoaded(idx);
            if (loaded) loaded->push_back(idx);
            return;
        }
        if (nodeAt(idx)->isLeaf()) return;
        for (int i = 0; i < 8; ++i)
            if (nodeAt(idx)->hasChild(i)) loadWithin(nodeAt(idx)->firstChild + i, box, loaded);
    }

    void loadObject(int objectId) {
        if (offloadedNodes_ == 0) return;
        std::vector<NodePlace> places;
        for (const auto& [place, parts] : storedRegions_)
            for (const std::pair<int, BrickKey>& part : parts)
                if (part.first == objectId) {
                    places.push_back({WorldPoint(place[0], place[1], place[2]), uint8_t(place[3]), false});
                    break;
                }
        for (const NodePlace& place : places) ensureLoaded(nodeAtPlace(place));
    }

    void contentsOf(uint32_t idx, std::vector<std::shared_ptr<NodeData>>& points, std::vector<uint32_t>& places) const {
        if (nodeAt(idx)->pointBlock != INVALID_IDX)
            for (const std::shared_ptr<NodeData>& pt : pointsOf(idx))
                if (pt) points.push_back(pt);
        for (uint32_t p = nodeAt(idx)->firstBrick; p != INVALID_IDX; p = brickPlaces_[p].next)
            if (brickPlaces_[p].get()) places.push_back(p);
        if (nodeAt(idx)->isLeaf()) return;
        for (int i = 0; i < 8; ++i)
            if (nodeAt(idx)->hasChild(i)) contentsOf(nodeAt(idx)->firstChild + i, points, places);
    }

    static bool earlierBrick(const Brick* a, const Brick* b) { return std::tie(a->key.z, a->key.y, a->key.x) < std::tie(b->key.z, b->key.y, b->key.x); }

    struct ObjectPart {
        int objectId;
        std::vector<std::tuple<uint8_t, PaletteEntry, RenderMaterial>> colors;
        std::vector<const Brick*> bricks;
        std::vector<SplineFinder::Spline> curves;
        bool round = false;
    };

    static std::string packParts(std::vector<ObjectPart>& parts, bool small = false) {
        std::string out;
        appendVal(out, uint32_t(parts.size()));
        for (ObjectPart& part : parts) {
            appendVal(out, part.objectId);
            appendVal(out, uint32_t(part.colors.size()));
            for (const auto& [index, look, material] : part.colors) {
                appendVal(out, index);
                appendVal(out, look);
                appendVal(out, material);
            }
            const bool grained = std::any_of(part.bricks.begin(), part.bricks.end(), std::mem_fn(&Brick::grain));
            appendVal(out, uint32_t(part.bricks.size()) | (small ? SMALL_PART : 0u) | (grained ? GRAIN_PART : 0u));
            std::sort(part.bricks.begin(), part.bricks.end(), earlierBrick);
            std::string packed;
            BitPacker packer{packed};
            BrickCodec<BitPacker> codec(packer, small);
            codec.start(part.bricks, part.curves);
            uint8_t mats[BRICK_VOXELS];
            for (const Brick* b : part.bricks) {
                BrickShape shape{b->key};
                for (int w = 0; w < BRICK_OCC_WORDS; ++w) shape.occ[w] = b->compacted(w);
                b->unpackMats(mats);
                bool plain = b->isPlain();
                codec.code(shape, mats, plain);
                uint8_t grain = b->grain;
                if (grained) codec.codeGrain(grain);
            }
            packer.finish();
            appendVal(out, uint32_t(packed.size()));
            out += packed;
        }
        return out;
    }

    std::string writeBricks(const std::vector<uint32_t>& places) const {
        std::map<int, ObjectPart> byObject;
        for (uint32_t p : places) byObject[brickPlaces_[p].object->id].bricks.push_back(brickPlaces_[p].get());
        std::vector<ObjectPart> parts;
        for (std::pair<const int, ObjectPart>& o : byObject) {
            const std::vector<PaletteEntry>& palette = brickWorld_.objects.at(o.first).palette;
            const std::shared_ptr<GridObject> object = getObject(o.first);
            uint8_t used[BRICK_PALETTE_MAX + 1] = {};
            for (const Brick* b : o.second.bricks) b->markColors(used);
            o.second.objectId = o.first;
            for (size_t i = 0; i < palette.size(); ++i)
                if (used[i]) o.second.colors.push_back({uint8_t(i), palette[i], object->getRenderMaterial(palette[i].renderMatIdx)});
            parts.push_back(std::move(o.second));
        }
        return packParts(parts);
    }

    struct PackedPart {
        int objectId = 0;
        std::vector<std::tuple<uint8_t, PaletteEntry, RenderMaterial>> colors;
        uint32_t count = 0;
        bool small = false, grained = false;
        std::string packed;

        std::vector<Brick> bricks(const std::array<uint8_t, 256>& pal) const {
            std::vector<Brick> out(count);
            BitUnpacker unpacker(packed.data(), packed.size());
            BrickCodec<BitUnpacker> codec(unpacker, small);
            codec.start({}, {});
            uint8_t mats[BRICK_VOXELS] = {}, now[BRICK_VOXELS];
            for (Brick& b : out) {
                bool plain = false;
                codec.code(BrickShape{}, mats, plain);
                for (int k = 0; k < (plain ? 1 : BRICK_VOXELS); ++k) now[k] = pal[mats[k]];
                b.key = codec.shape().key;
                b.fill(codec.shape().occ, now, plain);
                if (grained) codec.codeGrain(b.grain);
            }
            return out;
        }
    };

    static std::vector<PackedPart> unpackParts(std::istream& in) {
        uint32_t objects = 0;
        readVal(in, objects);
        std::vector<PackedPart> parts;
        for (uint32_t o = 0; o < objects && in; ++o) {
            PackedPart& part = parts.emplace_back();
            uint32_t colors = 0, bytes = 0;
            readVal(in, part.objectId);
            readVal(in, colors);
            for (uint32_t i = 0; i < colors && in; ++i) {
                auto& [index, look, material] = part.colors.emplace_back();
                readVal(in, index);
                readVal(in, look);
                readVal(in, material);
            }
            readVal(in, part.count);
            part.small = part.count & SMALL_PART;
            part.grained = part.count & GRAIN_PART;
            part.count &= ~(SMALL_PART | GRAIN_PART);
            readVal(in, bytes);
            part.packed.resize(bytes);
            in.read(part.packed.data(), bytes);
        }
        return parts;
    }

    bool readBricks(std::istream& in, bool shown, bool offloaded) {
        bool same = true;
        std::vector<uint32_t> places;
        for (PackedPart& part : unpackParts(in)) {
            const std::shared_ptr<GridObject> object = getOrCreateObject(part.objectId);
            BrickObject& obj = brickWorld_.object(part.objectId);
            std::array<uint8_t, 256> pal{};
            for (auto& [was, look, material] : part.colors) {
                if (offloaded && obj.isStored(was) && obj.palette[was].colorRGBA8 == look.colorRGBA8 && obj.palette[was].flags == look.flags) {
                    pal[was] = was;
                    --obj.storedColors[was];
                    continue;
                }
                look.renderMatIdx = object->getOrAddRenderMaterial(material);
                pal[was] = obj.paletteIndex(look);
                same = same && pal[was] == was;
            }
            for (Brick& b : part.bricks(pal)) {
                const uint32_t at = obj.addBrick(b.key);
                if (!obj.bricks[at].empty()) obj.voxelCount -= b.showAlso(obj.bricks[at]);
                obj.bricks[at] = std::move(b);
                places.push_back(placeBrick(*object, obj, at));
                if (shown && !obj.bricks[at].listed) brickAddToRegion(brickGpu_.regions[brickRegionFor(brickGpu_, obj, obj.bricks[at].key)], obj, at);
            }
        }
        insertPlaces(places);
        return same;
    }

    bool saveRegion(uint32_t idx) {
        OctreeNode* n = nodeAt(idx);
        if (!n) return false;
        if (!n->isDirty()) return true;
        std::vector<std::shared_ptr<NodeData>> points;
        std::vector<uint32_t> places;
        contentsOf(idx, points, places);
        const std::string bricks = writeBricks(places);
        std::ostringstream out;
        writeVal(out, bricks.size());
        out.write(bricks.data(), bricks.size());
        writeVoxels(out, points);
        storePacked(storedPlace(*n), std::move(out).str());
        n->setDirty(false);
        return true;
    }

    void storePacked(const std::array<int, 4>& place, std::string data) {
        {
            std::lock_guard<std::mutex> lock(packedMutex_);
            if (const auto before = packedRegions_.extract(place)) packedBytes_ -= before.mapped().size();
            if (packedBytes_ + data.size() <= memoryLimit_ / PACKED_SHARE) {
                packedBytes_ += data.size();
                packedRegions_.emplace(place, std::move(data));
                return;
            }
        }
        const std::string path = nodeOfPlace(place).getRegionPath(storagepath);
        std::ofstream out(path, std::ios::binary);
        if (out.write(data.data(), data.size()).flush()) return;
        std::lock_guard<std::mutex> lock(packedMutex_);
        if (!std::exchange(diskFailed_, true)) std::cerr << "Cannot write " << path << ": " << std::strerror(errno) << ". Packed regions stay in RAM" << std::endl;
        packedBytes_ += data.size();
        packedRegions_.emplace(place, std::move(data));
    }

    std::vector<std::array<int, 4>> storedAround(const std::array<int, 4>& place) const {
        constexpr int LARGER = 2;
        const int64_t half = int64_t(1) << place[3];
        const int64_t far = (2 + (int64_t(1) << LARGER)) * half;
        std::vector<std::array<int, 4>> found;
        const std::array<int, 4> first{int(std::max<int64_t>(place[0] - far, INT32_MIN)), INT32_MIN, INT32_MIN, INT32_MIN};
        for (auto at = storedRegions_.lower_bound(first); at != storedRegions_.end() && at->first[0] <= place[0] + far; ++at) {
            const std::array<int, 4>& other = at->first;
            const int64_t reach = 2 * half + (int64_t(1) << other[3]);
            bool near = other != place && other[3] <= place[3] + LARGER;
            for (int a = 0; a < 3; ++a) near = near && std::abs(int64_t(other[a]) - place[a]) < reach;
            if (near) found.push_back(other);
        }
        return found;
    }

    static std::string withBricks(const std::string& data, const std::string& bricks) {
        size_t bytes = 0;
        std::memcpy(&bytes, data.data(), sizeof(bytes));
        std::string now;
        appendVal(now, bricks.size());
        now += bricks;
        return now.append(data, sizeof(bytes) + bytes);
    }

    std::vector<std::string> packSmall(const std::vector<std::array<int, 4>>& block, size_t& before) const {
        struct RoundObject {
            std::vector<const Brick*> bricks;
            std::array<BrickKey, 2> box = SplineFinder::boxOf({});
            std::vector<SplineFinder::Spline> curves;
        };
        std::array<uint8_t, 256> same;
        std::iota(same.begin(), same.end(), uint8_t(0));
        std::vector<std::string> out(block.size());
        std::vector<std::vector<ObjectPart>> parts(block.size());
        std::deque<std::vector<Brick>> bricks;
        std::map<int, RoundObject> round;
        std::set<std::array<int, 4>> mine, around;
        for (size_t i = 0; i < block.size(); ++i) {
            out[i] = packedRegion(block[i]);
            before += out[i].size();
            std::istringstream in(out[i]);
            size_t bytes = 0;
            readVal(in, bytes);
            const std::vector<PackedPart> packed = unpackParts(in);
            if (!in || std::all_of(packed.begin(), packed.end(), std::mem_fn(&PackedPart::small))) continue;
            mine.insert(block[i]);
            for (const PackedPart& part : packed) {
                bricks.push_back(part.bricks(same));
                ObjectPart& p = parts[i].emplace_back(ObjectPart{part.objectId, part.colors, {}, {}});
                for (const Brick& b : bricks.back()) p.bricks.push_back(&b);
                p.round = SplineFinder::isRound(p.bricks);
                if (!p.round) continue;
                const std::array<BrickKey, 2> box = SplineFinder::boxOf(p.bricks);
                const int32_t reach = std::max({box[1].x - box[0].x, box[1].y - box[0].y, box[1].z - box[0].z}) / 2 + 1;
                std::array<BrickKey, 2>& all = round[p.objectId].box;
                all[0] = SplineFinder::lowest(all[0], BrickKey{box[0].x - reach, box[0].y - reach, box[0].z - reach});
                all[1] = SplineFinder::highest(all[1], BrickKey{box[1].x + reach, box[1].y + reach, box[1].z + reach});
            }
        }
        if (!round.empty()) {
            for (const std::array<int, 4>& place : mine)
                for (const std::array<int, 4>& other : storedAround(place))
                    if (!mine.contains(other)) around.insert(other);
            for (const std::vector<ObjectPart>& region : parts)
                for (const ObjectPart& p : region)
                    if (const auto of = round.find(p.objectId); of != round.end()) of->second.bricks.insert(of->second.bricks.end(), p.bricks.begin(), p.bricks.end());
            for (const std::array<int, 4>& place : around) {
                std::istringstream in(packedRegion(place));
                size_t bytes = 0;
                readVal(in, bytes);
                for (const PackedPart& part : unpackParts(in)) {
                    const auto of = round.find(part.objectId);
                    if (of == round.end()) continue;
                    bricks.push_back(part.bricks(same));
                    for (const Brick& b : bricks.back())
                        if (SplineFinder::isIn(b.key, of->second.box)) of->second.bricks.push_back(&b);
                }
            }
            for (std::pair<const int, RoundObject>& o : round) o.second.curves = SplineFinder::find(o.second.bricks);
        }
        for (size_t i = 0; i < block.size(); ++i) {
            if (parts[i].empty()) continue;
            for (ObjectPart& p : parts[i])
                if (p.round) p.curves = SplineFinder::reaching(round.at(p.objectId).curves, p.bricks);
            std::string now = withBricks(out[i], packParts(parts[i], true));
            if (now.size() < out[i].size()) out[i] = std::move(now);
        }
        return out;
    }

    void keepFast(const std::array<int, 4>& place, const std::string& data, const std::vector<PackedPart>& packed, const std::vector<std::vector<Brick>>& bricks) {
        std::vector<ObjectPart> parts;
        for (size_t i = 0; i < packed.size(); ++i) {
            ObjectPart& p = parts.emplace_back(ObjectPart{packed[i].objectId, packed[i].colors, {}, {}});
            for (const Brick& b : bricks[i]) p.bricks.push_back(&b);
        }
        std::string now = withBricks(data, packParts(parts));
        std::lock_guard<std::mutex> lock(packedMutex_);
        const std::map<std::array<int, 4>, std::string>::iterator at = packedRegions_.find(place);
        if (at == packedRegions_.end() || at->second != data || packedBytes_ + now.size() > memoryLimit_ / PACKED_SHARE + data.size()) return;
        packedBytes_ += now.size() - data.size();
        at->second = std::move(now);
    }

    std::string packedRegion(const std::array<int, 4>& place) const {
        {
            std::lock_guard<std::mutex> lock(packedMutex_);
            const std::map<std::array<int, 4>, std::string>::const_iterator at = packedRegions_.find(place);
            if (at != packedRegions_.end()) return at->second;
        }
        const OctreeNode node = nodeOfPlace(place);
        std::ifstream in(node.getRegionPath(storagepath), std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }

    bool loadRegion(uint32_t idx) {
        OctreeNode* n = nodeAt(idx);
        if (!n) return false;
        std::istringstream in(packedRegion(storedPlace(*n)));
        if (in.view().empty()) return false;
        size_t bytes = 0;
        readVal(in, bytes);
        std::string data(bytes, 0);
        in.read(data.data(), bytes);
        const std::vector<std::shared_ptr<NodeData>> points = readVoxels(in);
        if (!in) return false;
        writer_ = BrickWriter();
        n->setLoaded(true);
        const bool shown = bricksUploaded_ && !bricksDirty_;
        std::istringstream bricks(std::move(data));
        const bool same = readBricks(bricks, shown, storedRegions_.contains(storedPlace(*n)));
        for (const std::shared_ptr<NodeData>& pt : points) insertRecursive(root_, pt);
        n = nodeAt(idx);
        if (const auto stored = storedRegions_.extract(storedPlace(*n))) {
            --offloadedNodes_;
            storedLights_.erase(stored.key());
            if (shown)
                for (uint32_t r : regionsOf(stored.mapped())) {
                    std::erase(brickGpu_.regions[r].away, stored.key());
                    if (brickGpu_.regions[r].away.empty()) brickRegionWhole(brickWorld_, brickGpu_.regions[r]);
                }
        }
        n->setDirty(!same);
        return true;
    }

    bool isBuried(const NodeData& voxel) const {
        if (!voxel.isStatic() || !voxel.physics.empty()) return false;
        const std::unordered_map<int, BrickObject>::const_iterator of = brickWorld_.objects.find(voxel.objectId());
        if (of == brickWorld_.objects.end()) return false;
        const Eigen::Vector3i cell = of->second.toLattice(voxel.local);
        const uint32_t brick = of->second.indexOf(BrickObject::keyOf(cell));
        if (brick == INVALID_IDX) return false;
        const Eigen::Vector3i in = cell - BrickObject::firstCell(BrickObject::keyOf(cell));
        return of->second.bricks[brick].isCompacted(Brick::idx(in.x(), in.y(), in.z()));
    }

    static constexpr std::chrono::seconds TURNS_ON{2};

    bool isAtRest(uint32_t idx) const {
        const OctreeNode* n = nodeAt(idx);
        if (!n->isLoaded()) return false;
        if (pointCountOf(idx) > 0)
            for (const std::shared_ptr<NodeData>& pt : pointsOf(idx))
                if (pt && !isBuried(*pt)) return false;
        for (uint32_t p = n->firstBrick; p != INVALID_IDX; p = brickPlaces_[p].next) {
            const BrickPlace_<T>& place = brickPlaces_[p];
            const Brick* b = place.get();
            if (!b) continue;
            if (b->dirty || b->showsTree() || place.object->inUse.load(std::memory_order_relaxed)) return false;
            if (place.bricks->turned && std::chrono::steady_clock::now() - place.object->turnedAt < TURNS_ON) return false;
            if (!b->listed || bricksDirty_) continue;
            const BrickRegion& reg = brickGpu_.regions[brickGpu_.regionOf.at(brickRegionKeyOf(brickGpu_, *place.bricks, b->key))];
            if (reg.waiting || reg.farStale) return false;
        }
        if (n->isLeaf()) return true;
        for (int i = 0; i < 8; ++i)
            if (n->hasChild(i) && !isAtRest(n->firstChild + i)) return false;
        return true;
    }

    bool hasLights(const std::vector<uint32_t>& places) const {
        std::unordered_set<const BrickObject*> seen;
        for (uint32_t p : places) {
            if (!seen.insert(brickPlaces_[p].bricks).second) continue;
            for (const PaletteEntry& look : brickPlaces_[p].bricks->palette)
                if (!(look == PaletteEntry{}) && brickPlaces_[p].object->getRenderMaterial(look.renderMatIdx).chromaticity != 0u) return true;
        }
        return false;
    }

    bool offloadRegion(uint32_t idx) {
        if (!isAtRest(idx)) return false;
        std::vector<std::shared_ptr<NodeData>> points;
        std::vector<uint32_t> places;
        contentsOf(idx, points, places);
        if (places.empty() || !saveRegion(idx)) return false;
        writer_ = BrickWriter();
        if (hasLights(places)) storedLights_[storedPlace(*nodeAt(idx))] = lightsOf(places);
        std::vector<std::pair<int, BrickKey>>& stored = storedRegions_[storedPlace(*nodeAt(idx))];
        const std::map<float, float> sizes = bricksUploaded_ && !bricksDirty_ ? brickGpu_.regionSizes : brickRegionSizes(brickWorld_);
        std::set<std::pair<int, std::array<int, 3>>> parts;
        std::pair<int, std::array<int, 3>> last{INT32_MIN, {}};
        std::unordered_map<BrickObject*, std::array<uint8_t, BRICK_PALETTE_MAX + 1>> colors;
        const bool shown = bricksUploaded_ && !bricksDirty_;
        for (uint32_t p : places) {
            BrickObject& obj = *brickPlaces_[p].bricks;
            const uint32_t brick = brickPlaces_[p].brick;
            const Eigen::Vector3i cell = (obj.brickMiddle(obj.bricks[brick].key) / double(sizes.at(obj.voxelSize))).array().floor().matrix().template cast<int>();
            const std::pair<int, std::array<int, 3>> part{obj.objectId, {cell.x(), cell.y(), cell.z()}};
            if (part != std::exchange(last, part) && parts.insert(part).second) stored.push_back({obj.objectId, obj.bricks[brick].key});
            obj.bricks[brick].markColors(colors[&obj].data());
            obj.bricks[brick].count = 0;
        }
        for (const auto& [obj, used] : colors) obj->noteStored(used.data());
        ++offloadedNodes_;
        if (shown)
            for (uint32_t r : regionsOf(stored)) {
                BrickRegion& reg = brickGpu_.regions[r];
                reg.away.push_back(storedPlace(*nodeAt(idx)));
                reg.inOrder = false;
                size_t kept = 0;
                for (const std::pair<int, uint32_t>& m : reg.members)
                    if (!brickWorld_.objects.at(m.first).bricks[m.second].empty()) reg.members[kept++] = m;
                reg.members.resize(kept);
            }
        std::set<BrickObject*> objects;
        for (uint32_t p : places) {
            objects.insert(brickPlaces_[p].bricks);
            brickPlaces_[p].bricks->dropBrick(brickPlaces_[p].brick);
            brickPlaces_[p].brick = INVALID_IDX;
        }
        dropSubtree(idx);
        nodeAt(idx)->setLoaded(false);
        for (BrickObject* obj : objects)
            if (obj->spare.size() > std::max<size_t>(obj->bricks.size() / 4, 4096)) closeGaps(*obj);
        return true;
    }

    static std::pair<float, float> distancesTo(const WorldPoint& center, uint8_t level, const Eigen::AlignedBox3f& from) {
        const Vec3 half = Vec3::Constant(std::ldexp(1.0f, level) / WORLD_UNITS);
        const Vec3 lo = worldMeters(center).template cast<float>() - half, hi = lo + 2.0f * half;
        return {(lo - from.max()).cwiseMax(from.min() - hi).cwiseMax(0.0f).norm(), (from.min() - lo).cwiseMax(hi - from.max()).cwiseMax(0.0f).norm()};
    }

    size_t voxelsIn(uint32_t idx, size_t limit) const {
        const OctreeNode* n = nodeAt(idx);
        if (!n->isLoaded()) return limit + 1;
        size_t count = pointCountOf(idx);
        for (uint32_t p = n->firstBrick; p != INVALID_IDX && count <= limit; p = brickPlaces_[p].next)
            if (const Brick* b = brickPlaces_[p].get()) count += b->count;
        if (n->isLeaf()) return count;
        for (int i = 0; i < 8 && count <= limit; ++i)
            if (n->hasChild(i)) count += voxelsIn(n->firstChild + i, limit - count);
        return count;
    }

    void offloadFar(uint32_t idx, const Eigen::AlignedBox3f& from, float keep, int* left = nullptr, std::vector<uint32_t>* found = nullptr) {
        const OctreeNode* node = nodeAt(idx);
        if ((left && *left == 0) || !node->isLoaded()) return;
        const std::pair<float, float> distance = distancesTo(node->center, node->level, from);
        if (distance.second <= keep) return;
        if (node->isLeaf() || voxelsIn(idx, regionTargetPoints_) <= regionTargetPoints_) {
            if (distance.first <= keep || voxelsIn(idx, 0) == 0) return;
            if (found) found->push_back(idx);
            else if (!left) offloadRegion(idx);
            else if (lazilyOffload(idx)) --*left;
            return;
        }
        for (int i = 0; i < 8; ++i)
            if (node->hasChild(i)) offloadFar(node->firstChild + i, from, keep, left, found);
    }

    void makeRoom() {
        constexpr float STEP = 0.7f, NEAREST = 1.0f, BUILD_AROUND = 110.0f;
        constexpr size_t PACK_ABOVE = size_t(1) << 30;
        if (++addedSinceRoom_ < COMPACT_INTERVAL || !gate_.tryClose()) return;
        addedSinceRoom_ = 0;
        const Eigen::AlignedBox3f from = std::exchange(addedIn_, Eigen::AlignedBox3f());
        const bool full = memoryInUse() > memoryLimit_, building = !bricksUploaded_ && memoryInUse() - packedBytes_ > PACK_ABOVE;
        if (!from.isEmpty() && (full || building)) {
            const OctreeNode* root = nodeAt(root_);
            const size_t goal = memoryLimit_ / 4 * 3;
            float keep = building ? BUILD_AROUND : distancesTo(root->center, root->level, from).second * STEP;
            size_t packed = packBeyond(from, keep);
            while (full && memoryInUse() > goal && keep > NEAREST) packed += packBeyond(from, keep *= STEP);
            if (memoryInUse() > memoryLimit_) packed += packBeyond(from, -1.0f);
            keepDistance_ = std::min(keepDistance_, keep);
            keepDistSq = keepDistance_ * keepDistance_;
            if (packed > 0) malloc_trim(0);
        }
        gate_.open();
    }

    static size_t memoryLimitOf(size_t megabytes) {
        constexpr double SHARE = 0.6;
        return std::min(megabytes * 1048576, size_t(double(sysconf(_SC_PHYS_PAGES)) * double(sysconf(_SC_PAGESIZE)) * SHARE));
    }

    size_t packBeyond(const Eigen::AlignedBox3f& from, float keep) {
        std::vector<uint32_t> far;
        offloadFar(root_, from, keep, nullptr, &far);
        #pragma omp parallel for schedule(dynamic, 1)
        for (size_t i = 0; i < far.size(); ++i)
            if (isAtRest(far[i])) saveRegion(far[i]);
        writer_ = BrickWriter();
        size_t packed = 0;
        for (uint32_t idx : far) packed += offloadRegion(idx);
        return packed;
    }

    void loadNear(const Vec3& camPos) {
        constexpr float AROUND = 100.0f;
        if (offloadedNodes_ == 0) return;
        std::multimap<float, NodePlace> near;
        for (const auto& [place, parts] : storedRegions_) {
            const NodePlace node{WorldPoint(place[0], place[1], place[2]), uint8_t(place[3]), false};
            const float distance = distancesTo(node.center, node.level, Eigen::AlignedBox3f(camPos)).first;
            if (distance <= std::min(AROUND, keepDistance_ / KEEP_MARGIN)) near.emplace(distance, node);
        }
        for (const std::pair<const float, NodePlace>& n : near) ensureLoaded(nodeAtPlace(n.second), true);
    }

    void fitMemory(const Vec3& camPos) {
        const size_t used = memoryInUse();
        const float share = std::sqrt(float(memoryLimit_) / float(std::max<size_t>(used, 1)));
        if (used > memoryLimit_) {
            const OctreeNode* root = nodeAt(root_);
            keepDistance_ = std::min(keepDistance_, distancesTo(root->center, root->level, Eigen::AlignedBox3f(camPos)).second);
            keepDistance_ = std::max(keepDistance_ * std::clamp(share, 0.5f, 0.85f), 1.0f);
        } else if (used < memoryLimit_ / 5 * 4) {
            keepDistance_ = std::min(keepDistance_ * std::clamp(share, 1.05f, 2.0f), maxDistance_ * KEEP_MARGIN);
        }
        keepDistSq = keepDistance_ * keepDistance_;
    }

    size_t memoryInUse() const {
        return store_.nodesInUse() * sizeof(OctreeNode) + store_.points.memoryUsage(size - compactedCount_) + brickMemory() + packedBytes_ + vkCtx.brickKeptBytes;
    }

    void closeGaps(BrickObject& obj) {
        const std::vector<uint32_t> now = obj.closeGaps();
        for (uint32_t i = 0; i < obj.bricks.size(); ++i)
            if (obj.bricks[i].place != INVALID_IDX) brickPlaces_[obj.bricks[i].place].brick = i;
        if (!bricksUploaded_ || bricksDirty_) return;
        for (BrickRegion& reg : brickGpu_.regions)
            for (std::pair<int, uint32_t>& m : reg.members)
                if (m.first == obj.objectId) m.second = now[m.second];
    }

    ///@brief Deep-copies a subtree from another octree's store into a node of this one. Bonds and bricks are left out
    void cloneSubtree(const Octree& other, uint32_t srcIdx, uint32_t dst) {
        const OctreeNode* src = other.store_.ptr(srcIdx);
        store_[dst] = *src;
        store_[dst].firstChild = INVALID_IDX;
        store_[dst].pointBlock = INVALID_IDX;
        store_[dst].lodIdx = INVALID_IDX;
        store_[dst].firstBrick = INVALID_IDX;
        store_[dst].setDirty(true);

        std::vector<std::shared_ptr<NodeData>> pts = other.pointsOf(srcIdx);
        std::erase(pts, nullptr);
        for (std::shared_ptr<NodeData>& pt : pts) {
            pt = std::make_shared<NodeData>(*pt);
            pt->object = getOrCreateObject(pt->objectId()).get();
            if (!pt->physics.empty()) {
                pt->physics->bondHead = INVALID_IDX;
                pt->physics->bondsBuilt = false;
            }
            if (!pt->isStatic()) activePhysicsNodes_.push_back(pt);
        }
        if (!pts.empty()) setPoints(dst, pts);

        if (src->isLeaf() || src->firstChild == INVALID_IDX) return;
        const uint32_t first = store_.allocChildren();
        store_[dst].firstChild = first;
        for (int i = 0; i < 8; ++i)
            if (src->hasChild(i)) cloneSubtree(other, src->firstChild + i, first + i);
    }

    ///@brief Copies everything in the other tree. This one has to be empty
    void copyContents(const Octree& other) {
        TreeUse use(other.gate_);
        if (other.offloadedNodes_ > 0) const_cast<Octree&>(other).loadWithin(other.root_, other.limits_);
        limits_ = other.limits_;
        nextObjId = other.nextObjId;
        {
            s_lock lockOther(other.objectsMutex_);
            u_lock lockThis(objectsMutex_);
            objects_.clear();
            for (const auto& pair : other.objects_) objects_[pair.first] = std::make_shared<GridObject>(*pair.second);
        }
        store_.clear();
        root_ = INVALID_IDX;
        if (other.root_ != INVALID_IDX) {
            root_ = store_.add(OctreeNode());
            cloneSubtree(other, other.root_, root_);
        }
        brickWorld_ = other.brickWorld_;
        compactedCount_ = other.compactedCount_;
        insertAllBricks();
        bricksDirty_ = true;
    }

    ///@brief Takes everything out of the other tree
    void takeContents(Octree& other) {
        root_ = std::exchange(other.root_, INVALID_IDX);
        store_.clear();
        store_.swap(other.store_);
        limits_ = other.limits_;
        nextObjId = other.nextObjId;
        {
            u_lock lockOther(other.objectsMutex_);
            u_lock lockThis(objectsMutex_);
            objects_ = std::move(other.objects_);
            removedObjects_ = std::move(other.removedObjects_);
        }
        lodObject_ = std::exchange(other.lodObject_, std::make_shared<GridObject>(-1));
        activePhysicsNodes_ = std::move(other.activePhysicsNodes_);
        writer_ = other.writer_ = BrickWriter();
        brickWorld_ = std::exchange(other.brickWorld_, BrickWorld());
        brickPlaces_ = std::exchange(other.brickPlaces_, {});
        freeBrickPlaces_ = std::exchange(other.freeBrickPlaces_, {});
        compactedCount_ = std::exchange(other.compactedCount_, 0);
        storedRegions_ = std::exchange(other.storedRegions_, {});
        packedRegions_ = std::exchange(other.packedRegions_, {});
        packedBytes_ = other.packedBytes_.exchange(0);
        storedLights_ = std::exchange(other.storedLights_, {});
        offloadedNodes_ = other.offloadedNodes_.exchange(0);
        other.size = 0;
        bricksDirty_ = true;
    }

    bool subtreeFullyLoaded(uint32_t idx) const {
        const OctreeNode* n = store_.ptr(idx);
        if (!n || !n->isLoaded()) return false;
        if (!n->isLeaf()) {
            for (int i = 0; i < 8; ++i) {
                if (n->hasChild(i) && !subtreeFullyLoaded(n->firstChild + i)) return false;
            }
        }
        return true;
    }
    
    ///@brief Total number of elements/points in the octree
    std::atomic<size_t> size;
    
    ///@brief Maximum allowed points inside a single leaf node before splitting
    size_t maxPointsPerNode;
    
    ///@brief Counter used to assign unique IDs to new GridObjects
    int nextObjId = 0;
    
    ///@brief Hash map storing managed GridObjects by their ID
    std::unordered_map<int, std::shared_ptr<GridObject>> objects_;
    std::vector<std::shared_ptr<GridObject>> removedObjects_;
    
    ///@brief Mutex securing read/write operations to the objects map
    mutable std::shared_mutex objectsMutex_;

    ///@property One size scan at a time
    mutable std::mutex voxelSizeScanMutex_;

    ///@brief One object of a size scan
    struct VoxelSizeScan {
        std::shared_ptr<GridObject> object;
        float smallest = 0.0f;
    };

    ///@brief Finds the smallest voxel of each object in scans, over the loaded part of a subtree
    void scanVoxelSizes(uint32_t idx, std::unordered_map<int, VoxelSizeScan>& scans) const {
        const OctreeNode* n = store_.ptr(idx);
        if (!n) return;
        if (n->isLoaded()) {
            for (const std::shared_ptr<NodeData>& pt : pointsOf(idx)) {
                if (!pt || pt->size <= 0.0f) continue;
                typename std::unordered_map<int, VoxelSizeScan>::iterator it = scans.find(pt->objectId());
                if (it == scans.end()) continue;
                float& smallest = it->second.smallest;
                if (smallest <= 0.0f || pt->size < smallest) smallest = pt->size;
            }
        }
        if (n->isLeaf() || n->firstChild == INVALID_IDX) return;
        for (int i = 0; i < 8; ++i) {
            if (n->hasChild(i)) scanVoxelSizes(n->firstChild + i, scans);
        }
    }

    ///@brief Measures the smallest voxel of the objects whose record is stale, in one walk of the
    ///       tree (none if nothing is stale). Only updates the records: a coarser pitch reaches the
    ///       bricks at their next rebuild, it does not cause one
    ///@param unknownOnly Only objects with no size on record at all (a fracture's new object)
    void measureVoxelSizes(bool unknownOnly) const {
        if (root_ == INVALID_IDX) return;
        std::lock_guard<std::mutex> scanLock(voxelSizeScanMutex_);
        std::unordered_map<int, VoxelSizeScan> scans;
        {
            s_lock lock(objectsMutex_);
            for (const auto& kv : objects_) {
                if (!kv.second->voxelSizeStale.load()) continue;
                if (unknownOnly && kv.second->smallestVoxel.load() > 0.0f) continue;
                scans[kv.first].object = kv.second;
            }
        }
        if (scans.empty()) return;
        for (auto& kv : scans) {
            kv.second.object->beginVoxelSizeScan();
            const std::unordered_map<int, BrickObject>::const_iterator bricks = brickWorld_.objects.find(kv.first);
            if (bricks != brickWorld_.objects.end() && bricks->second.compacted > 0) kv.second.smallest = bricks->second.voxelSize;
        }
        scanVoxelSizes(root_, scans);
        for (auto& kv : scans) kv.second.object->endVoxelSizeScan(kv.second.smallest);
    }
    ///@property Has the materials of averaged voxels
    std::shared_ptr<GridObject> lodObject_ = std::make_shared<GridObject>(-1);

    Skybox skybox_;
    Vec3 skylight_ = {0.1f, 0.1f, 0.1f};
    Vec3 backgroundColor_ = {0.53f, 0.81f, 0.92f};

    ///@brief World-space participating-media boxes (dust/haze/mist), consumed
    ///       by the GPU wavefront path tracer. See addFogVolume().
    struct FogVolume {
        ExactPosition minB, maxB;
        float density;
        Vec3 scatterColor; // scattering albedo tint (what the dust reflects)
        Vec3 absorption; // absorption tint (what the dust eats)
        float anisotropy; // Henyey-Greenstein g: 0 scatters evenly, toward 1 scatters forward
        float noiseScale = 0.0f; // size of the wisps in world units; 0 = uniform density
        float noiseAmount = 0.0f; // 0 = uniform, 1 = clear gaps between wisps
        float heightScale = 0.0f; // density falls by 1/e every this much above the bottom; 0 = no falloff
        Vec3 driftPerFrame = Vec3::Zero(); // how far the wisps move each rendered frame
    };
    std::vector<FogVolume> fogVolumes_;

    struct Bolt {
        ExactPosition from, to;
        uint32_t seed = 0;
        float brightness = 0.0f;
        size_t mainParts = 0;
        std::vector<std::array<Eigen::Vector4f, 2>> parts;
    };
    Bolt bolt_;

    void makeBolt();
    void uploadBolt(const Camera& cam);

    mutable std::vector<Eigen::Vector4f> skyDataCache_;
    mutable size_t skyDataCacheW_ = 0;
    mutable size_t skyDataCacheH_ = 0;
    mutable uint64_t skyDataCacheVersion_ = ~0ull;
    mutable uint64_t skyDataId_ = 0;
    static inline std::atomic<uint64_t> skyDataIds_{0};
    std::vector<AtmosphereLight> airLights_;
    ///@property A sky turning further than this at once (2 degrees) drops the temporal history
    static constexpr float SKY_JUMP_ANGLE = 0.035f;
    std::vector<float> skyImportance_;
    uint64_t skyImportanceVersion_ = ~0ull;
    std::atomic<uint64_t> skyboxVersion_{0};

    // Temporal history cuts: the superblended renderer drops its history by itself when the
    // camera jumps or the lighting changes abruptly, so callers never have to
    std::atomic<uint64_t> lightingCutVersion_{0};
    uint64_t historyLightingVersion_ = ~0ull;
    Camera historyCamera_;
    bool historyCameraValid_ = false;
    float cutDistance_ = 1.0f;
    float detailSamples_ = 0.0f;
    int lightingInterval_ = 1;
    int framesSinceLighting_ = 0;
    int lightingLowW_ = 0;
    int lightingLowH_ = 0;
    float cutCosAngle_ = 0.9659258f;

    ///@brief Queue storing background tasks
    mutable std::queue<std::function<void()>> taskQueue_;
    
    ///@brief Mutex protecting the background task queue
    mutable std::mutex taskMutex_;
    
    ///@brief Condition variable to wake the background worker thread
    mutable std::condition_variable taskCV_;
    
    ///@brief Background thread handling async tasks (streaming, physics, offloading)
    std::thread workerThread_;
    
    ///@brief Atomic flag signaling the worker thread to stop
    std::atomic<bool> stopWorker_{false};
    
    ///@brief Toggles automatic background optimization of the octree
    std::atomic<bool> autoOptimize_{true};
    
    ///@property How often the worker looks for voxels that came to rest
    static constexpr std::chrono::seconds AUTO_OPTIMIZE_EVERY{60};

    ///@property Keeps the worker out of the tree while other threads use it
    mutable TreeGate gate_;

    ///@brief Prevents multiple overlapping streaming requests
    std::atomic<bool> streamingQueued_{false};
    
    ///@brief Incremental counter for keeping track of rendering frames
    std::atomic<uint32_t> frameCounter_{0};

    ///@property Nodes whose voxels are only on disk
    std::atomic<size_t> offloadedNodes_{0};

    ///@property Where the camera was when streaming last went over the tree. It goes again a meter further on
    Vec3 streamedFrom_ = Vec3::Constant(std::numeric_limits<float>::infinity());

    std::atomic<bool> cameraJumped_{false};

    ///@property Streaming and optimize() build LOD voxels
    bool lodVoxels_ = false;

    ///@property One region is read from disk at a time
    std::recursive_mutex regionMutex_;

    ///@brief Minimum volume threshold for generating LOD blocks
    float minLodVolume_ = 0.0f;
    
    ///@brief Minimum size threshold for generating LOD blocks
    float minLodSize_ = 0.0f;
    
    ///@brief Threshold point count for a region to trigger offloading or splitting
    size_t regionTargetPoints_ = 1 << 20;

    ///@brief Tracks loaded nodes that require active physics simulation
    std::vector<std::weak_ptr<NodeData>> activePhysicsNodes_;
    
    ///@brief Mutex safeguarding the active physics nodes list
    std::mutex physicsMutex_;
    
    ///@brief Directory path where the octree live data offload regions are stored
    std::string storagepath = ".";

    ///@brief Distance scalar for particle interactions
    float phys_smoothingRadius = 0.2f;
    
    ///@brief Base fluid density constant
    float phys_restDensity = 1000.0f;
    
    ///@brief Gas pressure constant for physics calculations
    float phys_gasConstant = 2000.0f;
    
    ///@brief Coefficient of viscosity
    float phys_viscosity = 200.0f;
    
    ///@brief Drag multiplier to progressively slow particles
    float phys_velocityDamping = 0.5f;

    ///@brief XSPH velocity-smoothing coefficient (0 disables).
    float phys_xsphEpsilon = 0.2f;
    
    ///@brief Ambient air density value for drag calculations
    float phys_airDensity = 1.225f;
    
    ///@brief Base global directional gravity vector
    Vec3 phys_gravity{0.0f, -9.81f, 0.0f};

    ///@brief SPH math kernel state based on smoothing radius
    SPHKernels kernels_{phys_smoothingRadius};
    
    ///@brief Toggle for radial point gravity vs directional gravity
    bool phys_useGravityPoint = true;
    
    ///@brief The origin point for point-based gravity
    Vec3 phys_gravityCenter{0.0f, 0.0f, 0.0f};
    
    ///@brief Intensity of the gravity vector
    float phys_gravityStrength = 9.81f;
    bool phys_solidBoundary = true;
    
    ///@brief Flag indicating the physics colliders need spatial reorganization
    std::atomic<bool> physicsCollidersDirty_{true};

    ///@brief Submits a node to be background saved and released from RAM
    ///@param node The node to offload
    bool lazilyOffload(uint32_t idx) {
        OctreeNode* node = nodeAt(idx);
        if (node->isSaveQueued() || node->isKeepLoaded() || !isAtRest(idx)) return false;
        node->setSaveQueued(true);
        enqueueTask([this, place = NodePlace{node->center, node->level, false}]() {
            const uint32_t at = nodeAtPlace(place);
            if (at == INVALID_IDX || !nodeAt(at)->isSaveQueued()) return;
            nodeAt(at)->setSaveQueued(false);
            offloadRegion(at);
        });
        return true;
    }

    ///@brief Validates that a node is loaded, pulling it from disk if needed
    ///@param node The node to evaluate
    ///@param asyncLoad If true, loads the node in the background thread
    void ensureLoaded(uint32_t idx, bool asyncLoad = false) {
        OctreeNode* node = nodeAt(idx);
        if (!node) return;
        if (node->isLoaded() || (asyncLoad && node->isQueued())) return;

        {
            u_lock nlock(store_.stripe(idx));
            node->setLoadQueued(true);
            node->setSaveQueued(false);
        }

        if (asyncLoad) {
            enqueueTask([this, idx]() {
                bool justLoaded = false;
                {
                    std::lock_guard<std::recursive_mutex> lock(regionMutex_);
                    OctreeNode* n = nodeAt(idx);
                    if (n && !n->isLoaded()) {
                        loadRegion(idx);
                        justLoaded = n->isLoaded();
                    }
                    if (n) n->setLoadQueued(false);
                }
                if (justLoaded && lodVoxels_) ensureLOD(idx);
            });
        } else {
            {
                std::lock_guard<std::recursive_mutex> lock(regionMutex_);
                OctreeNode* n = nodeAt(idx);
                if (n && !n->isLoaded()) loadRegion(idx);
                if (n) n->setLoadQueued(false);
            }
            if (lodVoxels_ && nodeAt(idx)->isLoaded()) ensureLOD(idx);
        }
    }

    bool runTask() {
        std::function<void()> task;
        {
            std::lock_guard<std::mutex> lock(taskMutex_);
            if (taskQueue_.empty()) return false;
            task = std::move(taskQueue_.front());
            taskQueue_.pop();
        }
        TreeChange change(gate_);
        task();
        return true;
    }

    ///@brief Initializes and launches the asynchronous worker thread
    void startWorkerThread() {
        stopWorker_.store(false);
        workerThread_ = std::thread([this]() {
            auto nextOptimize = std::chrono::steady_clock::now() + AUTO_OPTIMIZE_EVERY;
            while (true) {
                {
                    std::unique_lock<std::mutex> lock(taskMutex_);
                    taskCV_.wait_until(lock, nextOptimize, [this] { 
                        return stopWorker_ || cameraJumped_ || !taskQueue_.empty();
                    });
                    
                    if (stopWorker_ && taskQueue_.empty()) return;
                }
                runTask();
                if (cameraJumped_.exchange(false) || std::chrono::steady_clock::now() >= nextOptimize) {
                    if (autoOptimize_) optimizeInBackground();
                    nextOptimize = std::chrono::steady_clock::now() + AUTO_OPTIMIZE_EVERY;
                }
            }
        });
    }

    ///@brief Halts the asynchronous worker thread and waits for it to join
    void stopWorkerThread() {
        awayLoads_.clear();
        stopWorker_.store(true);
        taskCV_.notify_all();
        if (workerThread_.joinable()) {
            workerThread_.join();
        }
    }

    WorldBox getNodesBounds(const std::vector<std::shared_ptr<NodeData>>& nodes) const {
        WorldBox bounds;
        for (const std::shared_ptr<NodeData>& n : nodes) bounds.extend(n->box());
        return bounds;
    }

    ///@brief The deepest node that covers a box
    uint32_t getHighestCommonNode(const WorldBox& bounds) const {
        uint32_t current = root_;
        for (const OctreeNode* n = nodeAt(current); n && !bounds.isEmpty(); n = nodeAt(current)) {
            const int octant = n->octantOf(bounds.min());
            if (octant != n->octantOf(bounds.max()) || !n->hasChild(octant)) break;
            current = n->firstChild + octant;
        }
        return current;
    }

    ///@brief The deepest node that covers a box, to change what is in it
    uint32_t markCommonNode(const WorldBox& bounds) {
        const uint32_t idx = getHighestCommonNode(bounds);
        if (const OctreeNode* n = nodeAt(idx)) markDirty(*n);
        return idx;
    }

    ///@brief Records in a node how far its voxels stick out
    void growOverhang(uint32_t idx, float reach) {
        OctreeNode* node = nodeAt(idx);
        if (reach <= node->overhang) return;
        u_lock lock(store_.stripe(idx));
        node->overhang = std::max(node->overhang, reach);
    }

    ///@brief Recursively drops every point matching the given objectId starting from a node
    ///@param node The starting search node
    ///@param objectId The internal ID to erase
    ///@return The number of erased points
    inline size_t removeObjectBatchRecursive(uint32_t idx, int objectId) {
        if (idx == INVALID_IDX) return 0;
        ensureLoaded(idx, false);
        OctreeNode* node = nodeAt(idx);
        if (!node) return 0;
        size_t removed = 0;
        {
            u_lock lock(store_.stripe(idx));
            auto pts = pointsOf(idx);
            size_t oldSize = pts.size();
            std::erase_if(pts, [objectId](const auto& pt) {
                return pt && pt->objectId() == objectId;
            });
            removed += oldSize - pts.size();
            if (oldSize != pts.size()) setPoints(idx, pts);
        }
        if (!node->isLeaf()) {
            for (int i = 0; i < 8; ++i) {
                if (node->hasChild(i)) {
                    removed += removeObjectBatchRecursive(node->firstChild + i, objectId);
                }
            }
        }
        
        if (removed > 0) {
            u_lock lock(store_.stripe(idx));
            dropLod(idx);
            node->setDirty(true);
        }
        return removed;
    }

    ///@brief Erases specific nodes dynamically without needing bounds search for each
    ///@param node The common ancestor node to parse from
    ///@param nodesToRemove The mapped instances to delete
    ///@return The number of elements deleted
    size_t removeSpecificNodesBatchRecursive(uint32_t idx, const std::unordered_set<std::shared_ptr<NodeData>>& nodesToRemove) {
        if (idx == INVALID_IDX || nodesToRemove.empty()) return 0;
        ensureLoaded(idx, false);
        OctreeNode* node = nodeAt(idx);
        if (!node) return 0;
        size_t removed = 0;
        {
            u_lock lock(store_.stripe(idx));
            auto pts = pointsOf(idx);
            size_t oldSize = pts.size();
            std::erase_if(pts, [&nodesToRemove](const auto& pt) {
                return nodesToRemove.find(pt) != nodesToRemove.end();
            });
            removed += oldSize - pts.size();
            if (oldSize != pts.size()) setPoints(idx, pts);
        }
        if (!node->isLeaf()) {
            for (int i = 0; i < 8; ++i) {
                if (node->hasChild(i)) {
                    removed += removeSpecificNodesBatchRecursive(node->firstChild + i, nodesToRemove);
                }
            }
        }

        if (removed > 0) {
            u_lock lock(store_.stripe(idx));
            dropLod(idx);
            node->setDirty(true);
        }
        return removed;
    }

public:
    ///@brief Resolves a stable point id to its live NodeData shared_ptr
    std::shared_ptr<NodeData> pointById(uint32_t id) const {
        return store_.points.byId(id);
    }

    ///@brief Look up an existing GridObject or allocate a new one if missing
    ///@param id The target object ID, -1 generates an auto incremented new ID
    ///@return Shared pointer to the designated GridObject
    std::shared_ptr<GridObject> getOrCreateObject(int id) {
        u_lock lock(objectsMutex_);
        if (id < 0) {
            while (objects_.count(nextObjId)) ++nextObjId;
            id = nextObjId++;
        }
        auto it = objects_.find(id);
        if (it != objects_.end()) return it->second;
        auto obj = std::make_shared<GridObject>(id);
        objects_[id] = obj;
        return obj;
    }

    ///@brief Extracts a loaded object record if available
    ///@param id The object internal ID
    ///@return Shared pointer to GridObject or nullptr if missing
    std::shared_ptr<GridObject> getObject(int id) const {
        s_lock lock(objectsMutex_);
        auto it = objects_.find(id);
        if (it != objects_.end()) return it->second;
        return nullptr;
    }
    
    ///@brief Fully purges an object by ID from the tree and registry
    ///@param objectId The target object ID
    ///@return True if successfully removed at least some related components
    bool removeObject(int objectId) {
        TreeUse use(gate_);
        const std::shared_ptr<GridObject> obj = getObject(objectId);
        if (!obj) return false;
        loadObject(objectId);
        const size_t removed = removeBricks(objectId) + removeObjectBatchRecursive(markCommonNode(obj->extent), objectId);
        if (removed == 0) return false;
        size -= removed;

        {
            u_lock lock(objectsMutex_);
            auto it = objects_.find(objectId);
            if (it != objects_.end()) {
                removedObjects_.push_back(std::move(it->second));
                objects_.erase(it);
            }
        }
        return true;
    }

    ///@brief Looks up a render material of an object by its index there, a default one if it has none
    RenderMaterial getRenderMaterial(int objectId, uint8_t idx) const {
        const std::shared_ptr<GridObject> obj = getObject(objectId);
        return obj ? obj->getRenderMaterial(idx) : RenderMaterial();
    }

    ///@brief The index of a render material in an object's list
    uint8_t getOrAddRenderMaterial(int objectId, const RenderMaterial& mat) { return getOrCreateObject(objectId)->getOrAddRenderMaterial(mat); }

    ///@brief Computes and returns the environmental cached skybox flattened array
    ///@param outW Updates variable to the width of the rendered skybox
    ///@param outH Updates variable to the height of the rendered skybox
    ///@return Flattened RGBA list representing the mapped sky texture
    const std::vector<Eigen::Vector4f>& getCachedSkyData(size_t& outW, size_t& outH) {
        size_t skyW = skybox_.skybox.getWidth();
        size_t skyH = skybox_.skybox.getHeight();
        if (skyW == 0 || skyH == 0) { skyW = 1; skyH = 1; }

        uint64_t ver = skyboxVersion_.load(std::memory_order_relaxed);
        if (ver != skyDataCacheVersion_ || skyW != skyDataCacheW_ || skyH != skyDataCacheH_) {
            skyDataCache_.assign(skyW * skyH, Eigen::Vector4f::Zero());
            if (skybox_.skybox.getWidth() > 0) {
                for (size_t y = 0; y < skyH; ++y) {
                    float v = (static_cast<float>(y) + 0.5f) / skyH;
                    for (size_t x = 0; x < skyW; ++x) {
                        float u = (static_cast<float>(x) + 0.5f) / skyW;
                        Vec3 skyDir = skybox_.uvToDir(u, v);
                        Vec3 color = skybox_.sampleVector(skyDir);
                        Vec3 linear = srgbToLinear(color);   // the sky is authored in display colors
                        skyDataCache_[y * skyW + x] = Eigen::Vector4f(linear.x(), linear.y(), linear.z(), skybox_.stars.empty() ? 0.0f : skybox_.stars[y * skyW + x]);
                    }
                }
            }
            skyDataCacheW_ = skyW;
            skyDataCacheH_ = skyH;
            skyDataCacheVersion_ = ver;
            skyDataId_ = ++skyDataIds_;
        }
        outW = skyDataCacheW_;
        outH = skyDataCacheH_;
        return skyDataCache_;
    }
    
    ///@brief The sky's sampling distribution for the path tracer, rebuilt when the sky changes
    const std::vector<float>& getSkyImportance();

    Eigen::Vector2f groundAnchor(const Camera& cam) const;

    void updateSky(const Camera& cam, size_t& skyW, size_t& skyH);

    ///@brief Registers a celestial body (like a sun) into the skybox map
    ///@param id A unique internal tracker ID
    ///@param dir A normalized vector pointing toward the body
    ///@param angularRadius Apparent size of the object in sky rendering
    ///@param r Red emission factor
    ///@param g Green emission factor
    ///@param b Blue emission factor
    ///@param emittance Multiplier scalar for body radiance as seen in the sky
    ///@param irradiance Light the body casts on the scene: linear irradiance on a surface facing it,
    ///       tinted by r, g, b (a clear-day sun is a few times the sky's light, so 2-4 next to a sky
    ///       of about 0.5-1). 0 makes it only visible, as a painted disc, and lights nothing.
    ///       Lit bodies are sampled directly by surfaces, fog and probes, with soft shadows
    void addSkyBody(int id, const Vec3& dir, float angularRadius, uint8_t r, uint8_t g, uint8_t b, uint8_t emittance = 255,
                    float irradiance = 0.0f) {
        skybox_.addBody(id, dir, angularRadius, r, g, b, emittance, irradiance);
        skyboxVersion_++;
        lightingCutVersion_++;
    }

    ///@brief Re-aims an existing sky body direction vector
    ///@param id The internal tracker ID
    ///@param newDir The updated unit vector direction
    void moveSkyBody(int id, const Vec3& newDir) {
        skybox_.moveBody(id, newDir);
        skyboxVersion_++;
    }

    ///@brief Erases a celestial object from the skybox
    ///@param id The specific tracker ID
    void removeSkyBody(int id) {
        skybox_.removeBody(id);
        skyboxVersion_++;
        lightingCutVersion_++;
    }

    ///@brief Draws a lit body with dark plains and craters, like the moon
    ///@param contrast 0 for a plain disc, up to 1
    void setSkyBodyFace(int id, float contrast) {
        std::map<int, CelestialBody>::iterator it = skybox_.bodies.find(id);
        if (it != skybox_.bodies.end()) it->second.face = contrast;
    }

    ///@brief Bakes stars into the sky texture
    ///@param brightness Of the brightest stars, 0 for none. They fade out where the sky is bright
    void setStars(float brightness) {
        if (brightness == skybox_.starlight) return;
        skybox_.bakeStars(brightness);
        skyboxVersion_++;
    }

    ///@brief Precalculates the luminance influence onto the static background map
    ///@param id The target celestial element
    void bakeSkyBody(int id) {
        skybox_.bakeBody(id);
        skyboxVersion_++;
        lightingCutVersion_++;
    }

    ///@brief Turns the whole sky, with its bodies and their light. The baked texture stays as it is
    ///@param rotation A body added at direction d is seen at rotation * d
    void setSkyRotation(const Eigen::Quaternionf& rotation) {
        const Eigen::Quaternionf turned = rotation.normalized().conjugate();
        if (turned.angularDistance(skybox_.skyRotation) > SKY_JUMP_ANGLE) lightingCutVersion_++;
        skybox_.skyRotation = turned;
    }
    Eigen::Quaternionf getSkyRotation() const { return skybox_.skyRotation.conjugate(); }

    ///@brief Puts air between the world and the sky: it colors the sky and the lit bodies' light by where they stand.
    ///       The sky texture is then what lies beyond the air, and a body's irradiance its light before the air
    void setAtmosphere(const AtmosphereSettings& settings) {
        skybox_.air.setup(settings);
        airLights_.clear();
        lightingCutVersion_++;
    }
    void clearAtmosphere() {
        skybox_.air.enabled = false;
        skyImportanceVersion_ = ~0ull;
        lightingCutVersion_++;
    }

    ///@brief Stops bodies that have set from lighting a flat world. Leave it off for planets
    ///@param up Up over the whole world, or zero to turn it off
    ///@param degreesBelow How far below level a body's top edge still gives light
    void setSkyHorizon(const Vec3& up, float degreesBelow = 1.0f) {
        skybox_.horizonUp = up.squaredNorm() > 0.0f ? Vec3(up.normalized()) : Vec3(Vec3::Zero());
        skybox_.horizonAngle = degreesBelow * float(M_PI) / 180.0f;
    }

    ///@brief Blocks thread until all background task queues run empty
    void waitForIdle() {
        if (std::this_thread::get_id() == workerThread_.get_id()) return;
        std::promise<void> p;
        auto f = p.get_future();
        enqueueTask([&p]{ p.set_value(); });
        f.wait();
    }

    ///@brief Tunes the interaction threshold radius for voxel SPH fluid simulations
    ///@param radius Distance threshold
    void setPhysicsSmoothingRadius(float radius) {
        phys_smoothingRadius = radius;
        kernels_.update(radius);
    }
    
    ///@brief Modifies the static background gravity vector
    ///@param g The global downward drift vector
    void setPhysicsGravity(const Vec3& g) {
        phys_gravity = g;
        phys_gravityStrength = g.norm();
    }

    ///@brief Updates fluid physics drag reduction parameter
    ///@param damping The physics damping value
    void setPhysicsVelocityDamping(float damping) { phys_velocityDamping = damping; }

    void setPhysicsXsphEpsilon(float e) { phys_xsphEpsilon = e; }
    ///@brief Sets physics constant that modifies SPH gas dynamics
    ///@param c New physics gas constant
    void setPhysicsGasConstant(float c) { phys_gasConstant = c; }
    ///@brief Sets physics resistance to fluid shearing flows
    ///@param v The viscosity scale
    void setPhysicsViscosity(float v) { phys_viscosity = v; }
    ///@brief Sets ideal fluid volumetric mass constant
    ///@param d Target particle rest density
    void setPhysicsRestDensity(float d) { phys_restDensity = d; }
    ///@brief Changes global atmosphere weight affecting aerodynamic bounds
    ///@param d Ambient air density value
    void setPhysicsAirDensity(float d) { phys_airDensity = d; }
    ///@brief Adjusts the coordinate point acting as a radial gravity focus
    ///@param n Target XYZ world location
    void setphys_gravityCenter(Vec3 n) { phys_gravityCenter = n; }
    ///@brief Flips physics between directional global gravity and point-source mass gravity
    ///@param use True to activate radial mass gravity
    void setPhysicsUseGravityPoint(bool use) { phys_useGravityPoint = use; }
    ///@brief Defines overall power coefficient of the gravity calculations
    ///@param s Value scaler of physical gravity pull
    void setPhysicsGravityStrength(float s) { phys_gravityStrength = s; }
    void setPhysicsSolidBoundary(bool v) { phys_solidBoundary = v; }
    bool getPhysicsSolidBoundary() const { return phys_solidBoundary; }
private:

    ///@brief Multiplier scaling how aggressively Levels of Detail decay. Increasing drops quicker
    float lodFalloffRate_ = 0.1f;
    ///@brief Reciprocal of lodFalloffRate_ for optimized computation
    float invLodf = 1 / lodFalloffRate_;
    ///@brief Absolute distance before generating coarser details
    float lodMinDistance_ = 100.0f;
    ///@property Bytes of full-detail brick data allowed (setBrickMemoryBudget), 0 for none
    uint64_t brickMemoryBudget_ = 0;
    uint64_t brickLoadLimit_ = 0;
    ///@brief Precalculated square of lodMinDistance_
    float lodMinDistanceSq = 100 * 100;
    ///@brief Strict clipping boundary for rendering calculations
    float maxDistance_ = lodMinDistance_ * lodMinDistance_;
    ///@brief Precalculated square of maxDistance_
    float maxDistSq_max = maxDistance_ * maxDistance_;
    float fogStart_ = 0.0f;
    float fogEnd_ = 0.0f;
    static constexpr float KEEP_MARGIN = 1.2f;
    float keepDistance_ = maxDistance_ * KEEP_MARGIN;
    static constexpr size_t DEFAULT_MEMORY_MB = 32768;
    size_t memoryLimit_ = memoryLimitOf(DEFAULT_MEMORY_MB);
    static constexpr std::chrono::milliseconds FIT_MEMORY_EVERY{1500};
    std::chrono::steady_clock::time_point nextFit_{};
    static constexpr int OFFLOADS_PER_TURN = 16;
    std::atomic<bool> offloadsLeft_{false};
    std::atomic<size_t> addedSinceRoom_{0};
    Eigen::AlignedBox3f addedIn_;
    ///@brief Precalculated square of keepDistance_
    float keepDistSq = keepDistance_ * keepDistance_;

    ///@property The bricks listed in the nodes, and the free entries
    std::deque<BrickPlace_<T>> brickPlaces_;
    std::vector<uint32_t> freeBrickPlaces_;
    std::mutex freeBrickPlacesMutex_;

    ///@property Voxels that are only in bricks
    size_t compactedCount_ = 0;
    ///@property Voxels are moved into bricks every time this many were inserted
    static constexpr size_t COMPACT_INTERVAL = 100000;
    std::atomic<size_t> insertedSinceCompacting_{0};

    ///@property A node with more hands them down
    static constexpr size_t BRICKS_PER_NODE = 8;

    size_t brickCountOf(uint32_t idx) const {
        size_t n = 0;
        for (uint32_t p = nodeAt(idx)->firstBrick; p != INVALID_IDX; p = brickPlaces_[p].next) ++n;
        return n;
    }

    bool splitNodeRecursive(uint32_t idx, bool mayGrow = true) {
        if (!nodeAt(idx) || nodeAt(idx)->level == 0) return false;

        uint32_t first = store_.allocChildren(mayGrow);
        if (first == INVALID_IDX) return false;
        const OctreeNode* node = nodeAt(idx);
        for (int i = 0; i < 8; ++i) store_[first + i] = OctreeNode(*node, i);

        std::vector<std::shared_ptr<NodeData>> keep;
        std::array<std::vector<std::shared_ptr<NodeData>>, 8> buckets;
        for (std::shared_ptr<NodeData>& pointData : pointsOf(idx)) {
            if (!pointData) continue;
            std::vector<std::shared_ptr<NodeData>>& to = node->passesDown(pointData->size) ? buckets[node->octantOf(pointData->place())] : keep;
            to.emplace_back(std::move(pointData));
        }

        nodeAt(idx)->firstChild = first;
        nodeAt(idx)->childMask = 0xFF;
        nodeAt(idx)->setLeaf(false);
        setPoints(idx, keep);
        for (uint32_t p = std::exchange(nodeAt(idx)->firstBrick, INVALID_IDX), next; p != INVALID_IDX; p = next) {
            next = brickPlaces_[p].next;
            if (!brickPlaces_[p].get()) freeBrickPlace(p);
            else listBrick(nodeAt(idx)->passesDown(brickPlaces_[p].edge()) ? first + nodeAt(idx)->octantOf(placeOf(brickPlaces_[p])) : idx, p);
        }

        for (int i = 0; i < 8; ++i) {
            store_[first + i].setChanged(nodeAt(idx)->isChanged());
            for (const std::shared_ptr<NodeData>& p : buckets[i]) store_[first + i].overhang = std::max(store_[first + i].overhang, p->halfWidth());
            if (!buckets[i].empty()) setPoints(first + i, buckets[i]);
            if (isFull(first + i)) splitNodeRecursive(first + i, mayGrow);
        }
        return true;
    }

    void freeBrickPlace(uint32_t place) {
        std::lock_guard<std::mutex> lock(freeBrickPlacesMutex_);
        freeBrickPlaces_.push_back(place);
    }

    bool isFull(uint32_t idx) const { return pointCountOf(idx) > maxPointsPerNode || brickCountOf(idx) > BRICKS_PER_NODE; }

    ///@brief The middle of a brick, or the nearest place in the world: a brick can hang over its edge
    WorldPoint placeOf(const BrickPlace_<T>& place) const { return place.middle().cwiseMax(limits_.min()).cwiseMin(limits_.max()); }

    ///@brief How far a brick sticks out from its place, along any axis
    float overhangOf(const BrickPlace_<T>& place) const {
        return place.halfWidth() + float((place.middle().template cast<double>() - placeOf(place).template cast<double>()).cwiseAbs().maxCoeff() / WORLD_UNITS);
    }

    void listBrick(uint32_t idx, uint32_t place) {
        BrickPlace_<T>& of = brickPlaces_[place];
        growOverhang(idx, overhangOf(of));
        of.next = std::exchange(nodeAt(idx)->firstBrick, place);
    }

    uint32_t placeBrick(GridObject& object, BrickObject& bricks, uint32_t brick) {
        uint32_t place = uint32_t(brickPlaces_.size());
        if (freeBrickPlaces_.empty()) brickPlaces_.emplace_back();
        else {
            place = freeBrickPlaces_.back();
            freeBrickPlaces_.pop_back();
        }
        brickPlaces_[place] = BrickPlace_<T>{&object, &bricks, brick, INVALID_IDX};
        bricks.bricks[brick].place = place;
        return place;
    }

    void insertBrick(GridObject& object, BrickObject& bricks, uint32_t brick) {
        const uint32_t place = placeBrick(object, bricks, brick);
        const WorldPoint at = placeOf(brickPlaces_[place]);
        const float edge = brickPlaces_[place].edge(), overhang = overhangOf(brickPlaces_[place]);
        uint32_t idx = root_;
        for (const OctreeNode* node = nodeAt(idx); !node->isLeaf() && node->passesDown(edge); node = nodeAt(idx)) {
            const int octant = node->octantOf(at);
            if (!node->hasChild(octant)) break;
            growOverhang(idx, overhang);
            idx = node->firstChild + octant;
        }
        markDirty(brickPlaces_[place]);
        listBrick(idx, place);
        if (nodeAt(idx)->isLeaf() && isFull(idx)) splitNodeRecursive(idx);
    }

    struct NewPlace {
        WorldPoint at;
        float edge;
        float overhang;
        uint32_t place;
    };

    void insertPlaces(const std::vector<uint32_t>& places) {
        constexpr size_t BRICKS_PER_SPLIT = 4, ALONE = 1024;
        std::vector<NewPlace> added(places.size());
        #pragma omp parallel for schedule(static) if (places.size() > ALONE)
        for (size_t i = 0; i < places.size(); ++i) {
            const BrickPlace_<T>& place = brickPlaces_[places[i]];
            added[i] = NewPlace{placeOf(place), place.edge(), overhangOf(place), places[i]};
        }
        for (size_t blocks = places.size() / BRICKS_PER_SPLIT + 64; !added.empty(); blocks *= 2) {
            store_.reserveChildren(blocks);
            std::vector<NewPlace> left;
            #pragma omp parallel if (added.size() > ALONE)
            #pragma omp single
            insertPlacesInto(root_, added.data(), added.data() + added.size(), left);
            added.swap(left);
        }
    }

    void insertPlacesInto(uint32_t idx, NewPlace* first, NewPlace* last, std::vector<NewPlace>& left) {
        constexpr std::ptrdiff_t ALONE = 512;
        OctreeNode* node = nodeAt(idx);
        node->setDirty(true);
        for (const NewPlace* p = first; p != last; ++p) growOverhang(idx, p->overhang);
        if (node->isLeaf()) {
            if (brickCountOf(idx) + (last - first) <= BRICKS_PER_NODE || node->level == 0) {
                for (const NewPlace* p = first; p != last; ++p) listBrick(idx, p->place);
                return;
            }
            if (!splitNodeRecursive(idx, false)) {
                #pragma omp critical(leftPlaces)
                left.insert(left.end(), first, last);
                return;
            }
        }
        std::array<std::ptrdiff_t, 9> end{}, next{};
        for (const NewPlace* p = first; p != last; ++p) ++end[bucketOf(*node, *p)];
        for (int b = 1; b < 9; ++b) {
            end[b] += end[b - 1];
            next[b] = end[b - 1];
        }
        for (int b = 0; b < 9; ++b)
            while (next[b] < end[b]) {
                const int to = bucketOf(*node, first[next[b]]);
                if (to == b) ++next[b];
                else std::swap(first[next[b]], first[next[to]++]);
            }
        for (std::ptrdiff_t i = end[7]; i < end[8]; ++i) listBrick(idx, first[i].place);
        for (int b = 0; b < 8; ++b) {
            NewPlace* const from = first + (b > 0 ? end[b - 1] : 0);
            NewPlace* const to = first + end[b];
            if (from == to) continue;
            const uint32_t child = node->firstChild + b;
            #pragma omp task default(shared) firstprivate(child, from, to) if (to - from > ALONE)
            insertPlacesInto(child, from, to, left);
        }
        #pragma omp taskwait
    }

    static int bucketOf(const OctreeNode& node, const NewPlace& p) {
        const int octant = node.octantOf(p.at);
        return node.passesDown(p.edge) && node.hasChild(octant) ? octant : 8;
    }

    void unlistBrick(uint32_t place) {
        const WorldPoint at = placeOf(brickPlaces_[place]);
        for (uint32_t idx = root_;;) {
            OctreeNode* node = nodeAt(idx);
            node->setDirty(true);
            for (uint32_t* p = &node->firstBrick; *p != INVALID_IDX; p = &brickPlaces_[*p].next)
                if (*p == place) {
                    *p = brickPlaces_[place].next;
                    return;
                }
            const int octant = node->octantOf(at);
            if (node->isLeaf() || !node->hasChild(octant)) return;
            idx = node->firstChild + octant;
        }
    }

    void moveFrame(GridObject& object, const Eigen::Quaternionf& by, const Eigen::Vector3d& pivot, const WorldPoint& shift) {
        u_lock lock(object.objMutex);
        if (!by.vec().isZero(0.0f)) object.rotate(by, pivot);
        object.origin += shift;
    }

    void turnBricks(GridObject& object, BrickObject& bricks, const Eigen::Quaternionf& by, const Eigen::Vector3d& pivot, const WorldPoint& shift) {
        const bool shown = bricksUploaded_ && !bricksDirty_, before = bricks.turned;
        writer_ = BrickWriter();
        std::vector<uint32_t> places;
        for (const Brick& b : bricks.bricks) {
            if (b.place == INVALID_IDX) continue;
            unlistBrick(b.place);
            places.push_back(b.place);
        }
        if (shown) brickMoves_.push_back(object.extent);
        const bool leaves = !before || (!object.moves && (by * object.turn).normalized().vec().isZero(0.0f));
        if (shown && leaves) brickForget(brickGpu_, bricks);
        if (!before) bricks.start -= worldMeters(object.origin);
        moveFrame(object, by, pivot, shift);
        copyObject(object, bricks);
        if (!bricks.turned) bricks.start += worldMeters(object.origin);
        WorldBox extent;
        for (uint32_t p : places) {
            const WorldPoint middle = brickPlaces_[p].middle(), half = WorldPoint::Constant(int(std::ceil(brickPlaces_[p].halfWidth() * WORLD_UNITS)));
            extent.extend(WorldBox(middle - half, middle + half));
        }
        insertPlaces(places);
        {
            u_lock lock(object.objMutex);
            object.extent = extent;
        }
        if (!shown) return;
        brickMoves_.push_back(extent);
        viewMoved_ = true;
        for (BrickRegion& reg : brickGpu_.regions)
            if (reg.owner == bricks.objectId && !leaves) brickTurnRegion(reg, bricks);
        for (uint32_t i = 0; i < bricks.bricks.size() && leaves; ++i) {
            bricks.bricks[i].listed = false;
            if (!bricks.bricks[i].empty()) bricks.noteChange(i);
        }
    }

    void forgetBricks() {
        awayLoads_.clear();
        writer_ = BrickWriter();
        brickWorld_ = BrickWorld();
        brickPlaces_.clear();
        freeBrickPlaces_.clear();
        compactedCount_ = 0;
        storedRegions_.clear();
        packedRegions_.clear();
        packedBytes_ = 0;
        storedLights_.clear();
        offloadedNodes_ = 0;
    }

    void insertAllBricks() {
        brickPlaces_.clear();
        freeBrickPlaces_.clear();
        std::vector<uint32_t> places;
        for (std::pair<const int, BrickObject>& o : brickWorld_.objects) {
            const std::shared_ptr<GridObject> object = getObject(o.first);
            for (uint32_t i = 0; i < o.second.bricks.size(); ++i) {
                Brick& b = o.second.bricks[i];
                b.place = INVALID_IDX;
                if (object && b.compactedCount() > 0) places.push_back(placeBrick(*object, o.second, i));
            }
        }
        insertPlaces(places);
    }

    ///@brief Puts a voxel in the smallest node that holds its center and is not smaller than it
    bool insertRecursive(uint32_t idx, const std::shared_ptr<NodeData>& pointData) {
        OctreeNode* node = nodeAt(idx);
        const WorldPoint at = pointData->place();
        if (!node || !limits_.contains(at) || !node->contains(at)) return false;

        const float reach = pointData->halfWidth(), size = pointData->size;
        while (true) {
            if (!node->isLoaded()) ensureLoaded(idx);
            dropLod(idx);
            node->setChanged(true);
            node->setDirty(true);
            if (reach > node->overhang) growOverhang(idx, reach);
            if (node->isLeaf() && pointCountOf(idx) >= maxPointsPerNode) splitNodeRecursive(idx);
            const int octant = node->octantOf(at);
            if (node->isLeaf() || !node->hasChild(octant) || !node->passesDown(size)) break;
            idx = node->firstChild + octant;
            node = nodeAt(idx);
        }
        u_lock lock(store_.stripe(idx));
        node->pointBlock = store_.points.push(node->pointBlock, pointData);
        return true;
    }

    ///@brief Wipes out generated cache details downward for a mutated physical space
    ///@param node Scope root node
    ///@param bounds Targeted refresh footprint
    ///@return True if any bounding intersection verified cleanup
    bool invalidateNodeLODRecursive(uint32_t idx, const WorldBox& bounds) {
        OctreeNode* node = nodeAt(idx);
        if (!node) return false;
        if (!node->bounds().intersects(bounds)) return false;
        ensureLoaded(idx);
        node = nodeAt(idx);

        std::array<uint32_t, 8> safeChildren;
        safeChildren.fill(INVALID_IDX);
        {
            u_lock lock(store_.stripe(idx));
            dropLod(idx);
            node->setDirty(true);
            if (!node->isLeaf()) {
                for (int i = 0; i < 8; ++i) {
                    if (node->hasChild(i)) safeChildren[i] = node->firstChild + i;
                }
            }
        }
        
        for (int i = 0; i < 8; ++i) {
            if (safeChildren[i] != INVALID_IDX) {
                invalidateNodeLODRecursive(safeChildren[i], bounds);
            }
        }
        return true;
    }

    ///@brief Proxy trigger for invalidating all LOD scales tracking a modified element
    ///@param pointData The modified memory node mapping out invalidation zone
    void invalidateLODForPoint(const std::shared_ptr<NodeData>& pointData) {
        if (root_ != INVALID_IDX && pointData) {
            invalidateNodeLODRecursive(root_, pointData->box());
        }
    }

    ///@brief After a voxel's look changed in place (color, material, visibility): drops the LOD
    ///       proxies over it and re-rasterizes it into the brick world, so the next frame shows it
    void brickRefreshVoxel(const std::shared_ptr<NodeData>& pointData) {
        invalidateLODForPoint(pointData);
        if (pointData) brickMoveVoxel(*pointData, pointData->local);
    }

    ///@brief Repopulates LOD proxies utilizing volumetric rendering logic
    ///@param node Operation target
    void ensureLOD(uint32_t idx) {
        ensureLoaded(idx);
        OctreeNode* node = nodeAt(idx);
        if (!node) return;
        if (node->lodIdx != INVALID_IDX) return;

        const auto nodePoints = pointsOf(idx);

        if (node->isLeaf() && node->firstBrick == INVALID_IDX) {
            if (nodePoints.empty()) {
                auto lod = std::make_shared<NodeData>();
                lod->setPosition(worldMeters(node->center));
                setLod(idx, lod);
                return;
            } else if (nodePoints.size() == 1) {
                const auto& pt = nodePoints[0];
                if (pt && pt->isActive() && pt->isVisible()) {
                    double v = static_cast<double>(pt->size) * pt->size * pt->size;
                    if (v > static_cast<double>(minLodVolume_)) {
                        setLod(idx, pt);
                        return;
                    }
                }
                auto lod = std::make_shared<NodeData>();
                lod->setPosition(worldMeters(node->center));
                setLod(idx, lod);
                return;
            }
        }

        Vec3 avgPos = Vec3::Zero();
        Eigen::Vector4f avgColor = Eigen::Vector4f::Zero();
        Vec3 avgChromaticity = Vec3::Zero();
        float avgRoughness = 0.0;
        float avgMetallic = 0.0;
        float avgTransmission = 0.0;
        Vec3 avgSellB = Vec3::Zero();
        Vec3 avgSellC = Vec3::Zero();
        float totalVolume = 0.0;
        int count = 0;

        auto accumulate = [&](const std::shared_ptr<NodeData>& item, float times = 1.0f) {
            if (!item || !item->isActive() || !item->isVisible()) return;
            float v = item->size * item->size * item->size * times;
            if (v <= 0.0) return;

            totalVolume += v;
            avgPos += item->position() * v;
            avgColor += item->color() * v;
            
            const RenderMaterial mat = item->renderMaterial();
            
            avgChromaticity += mat.emittanceRGB() * v;
            avgRoughness += mat.roughness * v;
            avgMetallic += mat.metallic * v;
            for (int j = 0; j < 3; ++j) {
                avgSellB[j] += static_cast<float>(mat.sellB[j]) * v;
                avgSellC[j] += static_cast<float>(mat.sellC[j]) * v;
            }
            count++;
        };

        for (const auto& pt : nodePoints) accumulate(pt);
        for (uint32_t p = node->firstBrick; p != INVALID_IDX; p = brickPlaces_[p].next) {
            if (!brickPlaces_[p].get()) continue;
            std::array<uint32_t, BRICK_PALETTE_MAX + 1> times{};
            std::array<int, BRICK_PALETTE_MAX + 1> one{};
            const Brick& b = *brickPlaces_[p].get();
            for (int i = 0; i < BRICK_VOXELS; ++i) {
                if (!b.isCompacted(i)) continue;
                ++times[b.matAt(i)];
                one[b.matAt(i)] = i;
            }
            for (size_t i = 1; i < times.size(); ++i)
                if (times[i] > 0) accumulate(voxelOf(brickPlaces_[p], one[i]), float(times[i]));
        }

        {
            const OctreeNode* n = nodeAt(idx);
            if (n && !n->isLeaf()) {
                uint32_t first = n->firstChild;
                uint8_t mask = n->childMask;
                for (int i = 0; i < 8; ++i) {
                    if ((mask >> i) & 1) {
                        ensureLOD(first + i);
                        auto childLod = lodOf(first + i);
                        if (childLod) accumulate(childLod);
                    }
                }
            }
        }
        node = nodeAt(idx);

        if (count > 0 && totalVolume > minLodVolume_) {
            double invVol = 1.0 / totalVolume;
            
            auto lod = std::make_shared<NodeData>();
            lod->setPosition(avgPos * invVol);
            lod->size = std::cbrt(totalVolume);

            lod->setColor(avgColor * float(invVol));
            Vec3 e = avgChromaticity * float(invVol);
            Grid::v3half B = (avgSellB * invVol).cast<Eigen::half>();
            Grid::v3half C = (avgSellC * invVol).cast<Eigen::half>();
            RenderMaterial avgMat(packRGB9E5(e), float(avgRoughness * invVol),
                            float(avgMetallic * invVol), B, C);
            
            lod->object = lodObject_.get();
            lod->setMaterial(avgMat);
            
            lod->setActive(true);
            lod->setVisible(true);
            setLod(idx, lod);
        } else {
            auto lod = std::make_shared<NodeData>();
            lod->setPosition(worldMeters(node->center));
            setLod(idx, lod);
        }
    }

    ///@brief Drills through every sub-branch verifying block data resides in memory
    ///@param node Evaluated origin block
    void loadSubtreeRecursive(uint32_t idx) {
        if (idx == INVALID_IDX) return;
        ensureLoaded(idx, true);
        const OctreeNode* node = nodeAt(idx);
        if (!node || node->isLeaf()) return;
        for (int i = 0; i < 8; ++i) {
            if (node->hasChild(i)) loadSubtreeRecursive(node->firstChild + i);
        }
    }

    static Vec3 inverted(const Vec3& dir) { return (dir.array().abs() < 1e-12f).select(1e12f, dir.array().inverse()); }

    ///@brief Where a ray crosses a cube
    ///@param center From the ray's start
    static bool crossesCube(const Vec3& center, float half, const Vec3& invDir, float& enter, float& leave) {
        const Vec3 a = (center.array() - half) * invDir.array(), b = (center.array() + half) * invDir.array();
        enter = a.cwiseMin(b).maxCoeff();
        leave = a.cwiseMax(b).minCoeff();
        return leave >= std::max(enter, 0.0f);
    }

    static bool crossesNode(const OctreeNode& node, const Eigen::Vector3d& from, const Vec3& invDir, float& enter, float& leave) {
        const Vec3 center = (worldMeters(node.center) - from).template cast<float>();
        const bool crosses = crossesCube(center, float(std::exp2(node.level) / WORLD_UNITS) * 1.0001f + node.overhang, invDir, enter, leave);
        enter = std::max(enter, 0.0f);
        return crosses;
    }

    bool isFluid(const NodeData& voxel, const std::vector<std::vector<PhysicsMaterial_>>* mats) const {
        if (!mats) {
            return voxel.object->getPhysicsMaterial(voxel.physMatIdx).type == BodyType::FLUID;
        }
        const size_t of = size_t(voxel.objectId() + 1);
        return of < mats->size() && voxel.physMatIdx < (*mats)[of].size() && (*mats)[of][voxel.physMatIdx].type == BodyType::FLUID;
    }

    ///@brief Similar to loadSubtreeRecursive but explicitly invokes LOD generation concurrently
    ///@param node Evaluated origin block
    void loadAndLodSubtreeRecursive(uint32_t idx) {
        if (idx == INVALID_IDX) return;
        ensureLOD(idx);
        const OctreeNode* node = nodeAt(idx);
        if (!node || node->isLeaf()) return;
        for (int i = 0; i < 8; ++i) {
            if (node->hasChild(i)) loadAndLodSubtreeRecursive(node->firstChild + i);
        }
    }

    ///@brief Primary spatial distance manager pushing chunks of trees off to disk outside rendering
    ///@param node Scope analysis node
    ///@param camPos Rendering camera anchor
    ///@param camDir Rendering camera facing vector for frustum logic
    void updateStreamingRecursive(uint32_t idx, const Vec3& camPos, const Vec3& camDir) {
        OctreeNode* node = nodeAt(idx);
        if (!node) return;
        
        float minDistSq = 0.0f;
        float maxDistSq = 0.0f;
        const WorldBox box = node->bounds();
        const std::pair<Vec3, Vec3> nb(worldMeters(box.min()).template cast<float>(), worldMeters(box.max()).template cast<float>());

        for(int i = 0; i < Dim; ++i) {
            float v = camPos[i];
            float minBound = nb.first[i];
            float maxBound = nb.second[i];
            
            float d1 = v - minBound;
            float d2 = v - maxBound;
            
            if(v < minBound) {
                minDistSq += d1 * d1;
            } else if(v > maxBound) {
                minDistSq += d2 * d2;
            }
            
            float maxD = std::max(std::abs(d1), std::abs(d2));
            maxDistSq += maxD * maxD;
        }

        bool isBehind = false;
        Vec3 maxPoint;
        maxPoint.x() = (camDir.x() >= 0) ? nb.second.x() : nb.first.x();
        maxPoint.y() = (camDir.y() >= 0) ? nb.second.y() : nb.first.y();
        maxPoint.z() = (camDir.z() >= 0) ? nb.second.z() : nb.first.z();
        
        if ((maxPoint - camPos).dot(camDir) < -0.05f) {
            isBehind = true;
        }
        
        if (maxDistSq <= lodMinDistanceSq) {
            loadSubtreeRecursive(idx);
            return;
        }

        if (maxDistSq <= maxDistSq_max && minDistSq > lodMinDistanceSq) {
            if (lodVoxels_) loadAndLodSubtreeRecursive(idx);
            else loadSubtreeRecursive(idx);
            return;
        }
        
        if (minDistSq > keepDistSq) {
            if (!node->isLoaded()) return;
            size_t subPoints = subtreePointCount(idx);
            bool fullyLoaded = subtreeFullyLoaded(idx);

            if ((subPoints <= regionTargetPoints_ || node->isLeaf()) && fullyLoaded) {
                if (subPoints > 0) lazilyOffload(idx);
                return;
            }
            if (!node->isLeaf()) {
                for (int i = 0; i < 8; ++i) {
                    if (node->hasChild(i)) {
                        updateStreamingRecursive(node->firstChild + i, camPos, camDir);
                    }
                }
            }
            return;
        }

        if (lodVoxels_ && minDistSq > lodMinDistanceSq) {
            ensureLOD(idx);
        } else {
            ensureLoaded(idx, true);
        }

        node = nodeAt(idx);
        if (node && !node->isLeaf()) {
            for (int i = 0; i < 8; ++i) {
                if (node->hasChild(i)) {
                    updateStreamingRecursive(node->firstChild + i, camPos, camDir);
                }
            }
        }
    }

    ///@property A voxel always counts as found this share of its size away from its center
    static constexpr float SAME_PLACE = 0.01f;

    ///@brief The voxel whose center is within tolerance of a position
    ///@param box Around the position, tolerance to each side
    ///@param objectId Negative for any object
    std::shared_ptr<NodeData> findRecursive(uint32_t idx, const WorldBox& box, const ExactPosition& pos, int objectId, float tolerance) {
        const OctreeNode* node = nodeAt(idx);
        if (!node) return nullptr;
        const WorldPoint slack = WorldPoint::Constant(int(node->overhang * (2.0 * SAME_PLACE * WORLD_UNITS)) + 1);
        if (!node->bounds().intersects(WorldBox(box.min() - slack, box.max() + slack))) return nullptr;
        if (!node->isLoaded()) ensureLoaded(idx, false);

        for (const auto& pointData : pointsView(idx)) {
            if (!pointData || (objectId >= 0 && pointData->objectId() != objectId)) continue;
            const float within = std::max(tolerance, pointData->size * SAME_PLACE);
            if ((pointData->position() - pos).squaredNorm() <= within * within) return pointData;
        }

        if (node->isLeaf()) return nullptr;
        for (int i = 0; i < 8; ++i) {
            if (!node->hasChild(i)) continue;
            std::shared_ptr<NodeData> found = findRecursive(node->firstChild + i, box, pos, objectId, tolerance);
            if (found) return found;
        }
        return nullptr;
    }

    ///@brief Lists the bricks that may touch a box
    void bricksIn(uint32_t idx, const WorldBox& box, std::vector<uint32_t>& found) const {
        const OctreeNode* node = nodeAt(idx);
        const WorldPoint slack = WorldPoint::Constant(int(node->overhang * WORLD_UNITS) + 1);
        if (!node->bounds().intersects(WorldBox(box.min() - slack, box.max() + slack))) return;
        for (uint32_t p = node->firstBrick; p != INVALID_IDX; p = brickPlaces_[p].next)
            if (brickPlaces_[p].get()) found.push_back(p);
        if (node->isLeaf()) return;
        for (int i = 0; i < 8; ++i)
            if (node->hasChild(i)) bricksIn(node->firstChild + i, box, found);
    }

    ///@brief The voxels of a brick that are not in the tree and may have their middles within a radius of a point
    ///@param local From the object's origin
    static void voxelsNear(const BrickPlace_<T>& place, const Vec3& local, float radius, std::vector<int>& found) {
        const Brick& b = *place.get();
        const Eigen::Vector3i first = BrickObject::firstCell(place.key());
        const Eigen::Vector3i lo = (place.bricks->toLattice(local - Vec3::Constant(radius)) - first).cwiseMax(0);
        const Eigen::Vector3i hi = (place.bricks->toLattice(local + Vec3::Constant(radius)) - first).cwiseMin(BRICK_DIM - 1);
        for (int z = lo.z(); z <= hi.z(); ++z)
            for (int y = lo.y(); y <= hi.y(); ++y)
                for (int x = lo.x(); x <= hi.x(); ++x)
                    if (b.isCompacted(Brick::idx(x, y, z))) found.push_back(Brick::idx(x, y, z));
    }

    ///@brief A voxel of a brick by itself, as it would be in the tree
    static std::shared_ptr<NodeData> voxelOf(const BrickPlace_<T>& place, int i) {
        const Brick& b = *place.get();
        const PaletteEntry& look = place.bricks->palette[b.matAt(i)];
        std::shared_ptr<NodeData> voxel = std::make_shared<NodeData>();
        voxel->data = T{};
        voxel->object = place.object;
        voxel->local = place.bricks->voxelMiddle(b, i);
        voxel->size = place.bricks->voxelSize;
        voxel->rgba = look.colorRGBA8;
        voxel->renderMatIdx = look.renderMatIdx;
        voxel->physMatIdx = look.physMatIdx;
        voxel->flags.store(uint16_t(ACTIVE_BIT | VISIBLE_BIT | STATIC_BIT | (look.flags & (COLOR_BITS | MATERIAL_BITS))), std::memory_order_relaxed);
        voxel->setSettled(true);
        return voxel;
    }

    ///@brief Moves a voxel from its brick into the tree, where it can be changed. The brick still shows it
    std::shared_ptr<NodeData> takeOut(uint32_t place, int i) {
        const BrickPlace_<T> from = brickPlaces_[place];
        markDirty(from);
        std::shared_ptr<NodeData> voxel = voxelOf(from, i);
        from.bricks->bricks[from.brick].setInTree(i, true);
        --from.bricks->compacted;
        --compactedCount_;
        insertRecursive(root_, voxel);
        return voxel;
    }

    ///@brief Moves all of an object's voxels into the tree
    void takeOutObject(int objectId) {
        const std::unordered_map<int, BrickObject>::iterator of = brickWorld_.objects.find(objectId);
        if (of == brickWorld_.objects.end() || of->second.compacted == 0) return;
        loadObject(objectId);
        for (const Brick& b : of->second.bricks)
            for (int w = 0; w < BRICK_OCC_WORDS; ++w)
                for (uint64_t bits = b.compacted(w); bits != 0u; bits &= bits - 1u) takeOut(b.place, w * 64 + std::countr_zero(bits));
    }

    ///@brief Deletes an object's bricks
    ///@return How many voxels went with them
    size_t removeBricks(int objectId) {
        const std::unordered_map<int, BrickObject>::iterator of = brickWorld_.objects.find(objectId);
        if (of == brickWorld_.objects.end()) return 0;
        for (const Brick& b : of->second.bricks) {
            if (b.place == INVALID_IDX) continue;
            markDirty(brickPlaces_[b.place]);
            brickPlaces_[b.place].brick = INVALID_IDX;
        }
        const size_t removed = of->second.compacted;
        compactedCount_ -= removed;
        writer_ = BrickWriter();
        if (bricksUploaded_ && !bricksDirty_) brickForget(brickGpu_, of->second);
        brickWorld_.objects.erase(of);
        return removed;
    }

    ///@brief Finds the voxel around a position, or with its middle within tolerance of it, in the bricks and moves it into the tree
    std::shared_ptr<NodeData> findInBricks(const ExactPosition& pos, int objectId, float tolerance) {
        if (compactedCount_ == 0) return nullptr;
        std::vector<uint32_t> places;
        bricksIn(root_, worldBox(pos, tolerance), places);
        std::vector<int> voxels;
        uint32_t from = INVALID_IDX;
        int best = 0;
        float nearest = std::numeric_limits<float>::max();
        for (uint32_t p : places) {
            const BrickPlace_<T>& place = brickPlaces_[p];
            if (objectId >= 0 && place.object->id != objectId) continue;
            const Vec3 local = place.object->toLocal(pos.exact());
            const float size = place.bricks->voxelSize;
            voxels.clear();
            voxelsNear(place, local, std::max(tolerance, size * SAME_PLACE), voxels);
            for (int i : voxels) {
                const Vec3 to = place.bricks->voxelMiddle(*place.get(), i) - local;
                const float distance = to.norm();
                if (distance >= nearest || (distance > tolerance && to.cwiseAbs().maxCoeff() > size * (0.5f + SAME_PLACE))) continue;
                nearest = distance;
                from = p;
                best = i;
            }
        }
        return from == INVALID_IDX ? nullptr : takeOut(from, best);
    }

    ///@brief Finds the first voxel along a ray in a brick
    ///@param start From the object's origin
    ///@param ignored A cell of the object to pass through
    ///@param nearest Only voxels nearer than this count. Gets the distance
    ///@return The voxel, or -1
    static int crossBrick(const BrickPlace_<T>& place, const Vec3& start, const Vec3& dir, const Vec3& invDir, const Eigen::Vector3i* ignored,
                          bool resolvePenetration, float& nearest) {
        const float size = place.bricks->voxelSize;
        const Eigen::Vector3i first = BrickObject::firstCell(place.key());
        const Vec3 from = (start - place.bricks->origin) / size - (first - place.bricks->base).template cast<float>();
        const Vec3 inv = invDir * size;
        float enter, leave;
        if (!crossesCube(Vec3::Constant(0.5f * BRICK_DIM) - from, 0.5f * BRICK_DIM, inv, enter, leave) || enter > nearest) return -1;

        const Brick& b = *place.get();
        const Vec3 at = from + dir * (std::max(enter, 0.0f) / size);
        Eigen::Vector3i cell(int(std::floor(at.x())), int(std::floor(at.y())), int(std::floor(at.z())));
        cell = cell.cwiseMax(0).cwiseMin(BRICK_DIM - 1);
        while (true) {
            const Vec3 middle = cell.cast<float>() + Vec3::Constant(0.5f) - from;
            const int i = Brick::idx(cell.x(), cell.y(), cell.z());
            crossesCube(middle, 0.5f, inv, enter, leave);
            if (b.isCompacted(i) && !(ignored && *ignored == first + cell)) {
                const float t = enter < 0.0f ? (resolvePenetration ? 0.0f : leave) : enter;
                if (t > nearest) return -1;
                nearest = t;
                return i;
            }
            int axis;
            ((middle.array() + (inv.array() > 0.0f).select(Eigen::Array3f::Constant(0.5f), -0.5f)) * inv.array()).minCoeff(&axis);
            cell[axis] += inv[axis] > 0.0f ? 1 : -1;
            if (cell[axis] < 0 || cell[axis] >= BRICK_DIM) return -1;
        }
    }

    ///@brief What a pass that moves voxels into bricks does with the others
    enum class Pass : uint8_t {
        ///@property Nothing
        STORE,
        ///@property Has the bricks show them, for rendering
        SHOW,
        ///@property Nothing, and leaves voxels alone that the bricks on the GPU do not show yet
        BACKGROUND
    };

    ///@brief Whether a brick can hold a voxel without losing anything about it
    static bool fitsBrick(const NodeData& voxel) {
        if (!voxel.isActive() || !voxel.isVisible() || !voxel.isStatic() || voxel.subObjectId >= 0) return false;
        const PhysicsState_<T>& motion = voxel.physics.read();
        if (motion.bondHead != INVALID_IDX || !motion.velocity.isZero(0.0f) || !motion.force.isZero(0.0f)) return false;
        if (voxel.object->keepsInTree() || voxel.object->inUse.load(std::memory_order_relaxed)) return false;
        const std::vector<PhysicsMaterial_>& bodies = voxel.object->physicsMaterials;
        if (voxel.physMatIdx >= bodies.size() || bodies[voxel.physMatIdx].type != BodyType::STATIC) return false;
        return isBlank(voxel.data);
    }

    static bool isBlank(const T& data) {
        if constexpr (std::equality_comparable<T>) return data == T{};
        else return false;
    }

    ///@property What writeToBrick looked up for the last voxel, for the next one like it
    struct BrickWriter {
        int objectId = -1;
        GridObject* object = nullptr;
        BrickObject* bricks = nullptr;
        RenderMaterial material;
        uint8_t materialIdx = 0;
        PhysicsMaterial_ body;
        uint16_t bodyIdx = 0;
        uint32_t brick = INVALID_IDX;
    };
    BrickWriter writer_;
    std::mutex writerMutex_;

    ///@brief Points the writer at an object, if its bricks can take voxels of a size
    bool writeTo(int objectId, const ExactPosition& pos, float size, const RenderMaterial& material, const PhysicsMaterial_& body) {
        writer_ = BrickWriter();
        const std::shared_ptr<GridObject> object = getOrCreateObject(objectId);
        if (object->keepsInTree() || object->inUse.load(std::memory_order_relaxed)) return false;
        object->placeNear(pos);
        const bool isNew = !brickWorld_.objects.contains(objectId);
        if (isNew && object->smallestVoxel.load() > 0.0f) return false;
        brickWorld_.objectPitch.try_emplace(objectId, size);
        BrickObject& bricks = brickWorld_.object(objectId);
        if (!bricks.originSet) {
            bricks.voxelSize = size;
            copyObject(*object, bricks);
            object->smallestVoxel.store(size);
            object->smallestSinceScan.store(size);
        }
        if (!object->hasRoomFor(material)) {
            fullObject_.store(objectId, std::memory_order_relaxed);
            return false;
        }
        writer_.objectId = objectId;
        writer_.object = object.get();
        writer_.bricks = &bricks;
        writer_.material = material;
        writer_.materialIdx = object->getOrAddRenderMaterial(material);
        writer_.body = body;
        writer_.bodyIdx = object->getOrAddPhysicsMaterial(body);
        return true;
    }

    ///@brief Points the writer at an object and looks up the palette entry of a voxel
    ///@return BRICK_EMPTY if the object's bricks can not take it
    uint8_t writerPalette(const ExactPosition& pos, int objectId, float size, uint32_t rgba, const RenderMaterial& material, const PhysicsMaterial_& body, uint16_t colorBits) {
        if (writer_.objectId != objectId && !writeTo(objectId, pos, size, material, body)) return BRICK_EMPTY;
        if (writer_.object->inUse.load(std::memory_order_relaxed) || writer_.object->keepsInTree()) return BRICK_EMPTY;
        BrickObject& obj = *writer_.bricks;
        if (std::abs(size - obj.voxelSize) > obj.voxelSize * 0.001f) return BRICK_EMPTY;
        if (!(writer_.material == material)) {
            if (!writer_.object->hasRoomFor(material)) {
                fullObject_.store(objectId, std::memory_order_relaxed);
                return BRICK_EMPTY;
            }
            writer_.materialIdx = writer_.object->getOrAddRenderMaterial(material);
            writer_.material = material;
        }
        if (!(writer_.body == body)) {
            writer_.bodyIdx = writer_.object->getOrAddPhysicsMaterial(body);
            writer_.body = body;
        }
        if (!obj.originSet) obj.setOriginFrom(writer_.object->toLocal(pos.exact()), size);
        const uint8_t pal = obj.exactPaletteIndex(PaletteEntry{rgba, writer_.materialIdx, writer_.bodyIdx, uint16_t(PALETTE_FLAG_STATIC | colorBits)});
        if (pal == BRICK_EMPTY) fullObject_.store(objectId, std::memory_order_relaxed);
        return pal;
    }

    static constexpr int NO_OBJECT = INT32_MIN;
    std::atomic<int> fullObject_{NO_OBJECT};

    void findMaterials(uint32_t idx, const GridObject& object, const WorldBox& bounds, std::array<bool, 256>& used) const {
        const OctreeNode* node = nodeAt(idx);
        if (!node->bounds().intersects(bounds)) return;
        for (const std::shared_ptr<NodeData>& pt : pointsView(idx))
            if (pt && pt->object == &object) used[pt->renderMatIdx] = true;
        if (node->isLeaf()) return;
        for (int i = 0; i < 8; ++i)
            if (node->hasChild(i)) findMaterials(node->firstChild + i, object, bounds, used);
    }

    bool freeUnused(GridObject& object) {
        const uint32_t wait = object.freeWait.load(std::memory_order_relaxed);
        if (wait > 0) {
            object.freeWait.store(wait - 1, std::memory_order_relaxed);
            return false;
        }
        TreeChange change(gate_);
        std::array<bool, 256> used{};
        bool freed = false;
        size_t bricks = 0;
        const std::unordered_map<int, BrickObject>::iterator of = brickWorld_.objects.find(object.id);
        if (of != brickWorld_.objects.end()) {
            const size_t spare = of->second.spareColors.size();
            if (!bricksUploaded_ || bricksDirty_) of->second.dropTreeVoxels();
            of->second.freeColors();
            freed = of->second.spareColors.size() > spare;
            bricks = of->second.bricks.size();
            for (const PaletteEntry& look : of->second.palette) used[look.renderMatIdx] = true;
        }
        if (root_ != INVALID_IDX) findMaterials(root_, object, object.extent, used);
        if (object.freeMaterials(used)) freed = true;
        writer_ = BrickWriter();
        if (!freed) object.freeWait.store(uint32_t(bricks) + 1024u, std::memory_order_relaxed);
        return freed;
    }

    bool freeFullObject(TreeUse& use, int objectId) {
        if (fullObject_.load(std::memory_order_relaxed) != objectId) return false;
        fullObject_.store(NO_OBJECT, std::memory_order_relaxed);
        use.end();
        const bool freed = freeUnused(*getOrCreateObject(objectId));
        use.begin();
        return freed;
    }

    void freeFullObjects() {
        for (std::pair<const int, BrickObject>& o : brickWorld_.objects)
            if (o.second.isFull()) freeUnused(*getOrCreateObject(o.first));
    }

    void makeRoomFor(TreeUse& use, GridObject& object, const RenderMaterial& material) {
        if (object.hasRoomFor(material)) return;
        use.end();
        freeUnused(object);
        use.begin();
    }

    bool writeToBrick(const ExactPosition& pos, int objectId, float size, uint32_t rgba, const RenderMaterial& material, const PhysicsMaterial_& body, uint16_t colorBits) {
        if (objectId < 0 || size <= 0.0f) return false;
        std::lock_guard<std::mutex> lock(writerMutex_);
        const uint8_t pal = writerPalette(pos, objectId, size, rgba, material, body, colorBits);
        if (pal == BRICK_EMPTY) return false;
        BrickObject& obj = *writer_.bricks;
        const Eigen::Vector3i cell = obj.toLattice(writer_.object->toLocal(pos.exact()));
        if (!limits_.contains(writer_.object->toGrid(obj.latticeCenter(cell)))) return false;
        const BrickKey key = BrickObject::keyOf(cell);
        if (writer_.brick == INVALID_IDX || !(obj.bricks[writer_.brick].key == key)) {
            if (offloadedNodes_ > 0 && obj.indexOf(key) == INVALID_IDX) {
                loadWithin(root_, boxOf(*writer_.object, obj, key));
                if (writer_.objectId != objectId && !writeTo(objectId, pos, size, material, body)) return false;
            }
            writer_.brick = obj.addBrick(key);
            if (const uint32_t place = obj.bricks[writer_.brick].place; place != INVALID_IDX) markDirty(brickPlaces_[place]);
            if (memoryLimit_ > 0) addedIn_.extend(Vec3(pos));
        }
        Brick& b = obj.bricks[writer_.brick];
        const Eigen::Vector3i in = cell - BrickObject::firstCell(key);
        if (b.get(in.x(), in.y(), in.z())) {
            const int i = Brick::idx(in.x(), in.y(), in.z());
            if (!b.isCompacted(i) || (writer_.object->toLocal(pos.exact()) - obj.latticeCenter(cell)).cwiseAbs().maxCoeff() > obj.voxelSize * SAME_PLACE) return false;
            const bool hides = colorRoleOf(colorBits) == ColorRole::BLENDED && colorRoleOf(obj.palette[b.matAt(i)].flags) != ColorRole::BLENDED;
            if (!hides && b.set(in.x(), in.y(), in.z(), pal)) obj.noteChange(writer_.brick);
            return true;
        }
        b.set(in.x(), in.y(), in.z(), pal);
        obj.noteChange(writer_.brick);
        ++obj.voxelCount;
        ++obj.compacted;
        ++compactedCount_;
        ++this->size;
        if (b.place == INVALID_IDX) {
            insertBrick(*writer_.object, obj, writer_.brick);
            const BrickPlace_<T>& place = brickPlaces_[b.place];
            const WorldPoint middle = place.middle(), half = WorldPoint::Constant(int(std::ceil(place.halfWidth() * WORLD_UNITS)));
            u_lock extentLock(writer_.object->objMutex);
            writer_.object->extent.extend(WorldBox(middle - half, middle + half));
        }
        return true;
    }

    static constexpr int BATCH_SHARDS = 128;

    struct BatchTarget {
        uint32_t object = INVALID_IDX;
        uint8_t pal = BRICK_EMPTY;
    };

    struct BatchVoxel {
        BrickKey key;
        uint32_t object;
        uint32_t index;
        uint32_t cell : 9;
        uint32_t pal : 8;
        uint32_t grain : 8;
        uint32_t centered : 1;
    };

    struct BatchShard {
        std::unordered_map<uint32_t, BrickObject> fresh;
        std::vector<std::pair<uint32_t, uint32_t>> changed;
        std::unordered_map<uint32_t, size_t> added;
        std::vector<std::pair<uint32_t, uint32_t>> left;
    };

    BatchTarget batchTarget(const VoxelBatch& batch, const VoxelBatch::Look& look, std::vector<BrickPlace_<T>>& objects) {
        const VoxelMat& m = look.mat;
        const ExactPosition& first = batch.voxels[look.first].at;
        if (look.objectId < 0 || look.size <= 0.0f || m.bType != BodyType::STATIC || !isBlank(T{}) || !inGrid(first)) return {};
        const uint32_t rgba = packRGBA8(Eigen::Vector4f(m.albedo.x(), m.albedo.y(), m.albedo.z(), std::clamp(1.0f - m.transmission, 0.0f, 1.0f)));
        const uint8_t pal = writerPalette(first, look.objectId, look.size, rgba, m.renderMaterial(), PhysicsMaterial_{m.bType, m.mass}, m.colorBits());
        if (pal == BRICK_EMPTY) return {};
        uint32_t at = 0;
        while (at < objects.size() && objects[at].bricks != writer_.bricks) ++at;
        if (at == objects.size()) objects.push_back(BrickPlace_<T>{writer_.object, writer_.bricks, INVALID_IDX, INVALID_IDX});
        return {at, pal};
    }

    void sortBatch(const VoxelBatch& batch, const std::vector<BatchTarget>& targets, const std::vector<BrickPlace_<T>>& objects, size_t from, size_t to,
                   std::array<std::vector<BatchVoxel>, BATCH_SHARDS>& sorted, std::vector<uint32_t>& left) const {
        constexpr int TOGETHER = 3;
        for (size_t i = from; i < to; ++i) {
            const VoxelBatch::Voxel& v = batch.voxels[i];
            const BatchTarget& target = targets[v.look];
            if (target.object == INVALID_IDX) {
                left.push_back(uint32_t(i - from));
                continue;
            }
            const BrickObject& obj = *objects[target.object].bricks;
            const Vec3 local = objects[target.object].object->toLocal(v.at.exact());
            const Eigen::Vector3i cell = obj.toLattice(local);
            const Vec3 middle = obj.latticeCenter(cell);
            if (!inGrid(v.at) || !limits_.contains(objects[target.object].object->toGrid(middle))) {
                left.push_back(uint32_t(i - from));
                continue;
            }
            const BrickKey key = BrickObject::keyOf(cell);
            const Eigen::Vector3i in = cell - BrickObject::firstCell(key);
            const size_t hash = BrickKeyHash()(BrickKey{key.x >> TOGETHER, key.y >> TOGETHER, key.z >> TOGETHER}) + target.object;
            sorted[(hash * 0x9E3779B97F4A7C15ull >> 32) % BATCH_SHARDS].push_back({key, target.object, uint32_t(i - from), uint32_t(Brick::idx(in.x(), in.y(), in.z())),
                target.pal, v.grain, (local - middle).cwiseAbs().maxCoeff() <= obj.voxelSize * SAME_PLACE});
        }
    }

    bool isAway(uint32_t idx, const WorldBox& box) const {
        const OctreeNode* node = nodeAt(idx);
        if (!node->bounds().intersects(box)) return false;
        if (!node->isLoaded()) return true;
        if (node->isLeaf()) return false;
        for (int i = 0; i < 8; ++i)
            if (node->hasChild(i) && isAway(node->firstChild + i, box)) return true;
        return false;
    }

    void loadForBatch(const std::vector<std::array<std::vector<BatchVoxel>, BATCH_SHARDS>>& sorted, const std::vector<BrickPlace_<T>>& objects) {
        std::vector<std::vector<WorldBox>> away(BATCH_SHARDS);
        #pragma omp parallel for schedule(dynamic, 1)
        for (int s = 0; s < BATCH_SHARDS; ++s) {
            std::vector<std::unordered_set<BrickKey, BrickKeyHash>> seen(objects.size());
            const BatchVoxel* last = nullptr;
            for (const std::array<std::vector<BatchVoxel>, BATCH_SHARDS>& part : sorted)
                for (const BatchVoxel& v : part[s]) {
                    if (last && last->object == v.object && last->key == v.key) continue;
                    last = &v;
                    const BrickObject& obj = *objects[v.object].bricks;
                    if (!seen[v.object].insert(v.key).second || obj.indexOf(v.key) != INVALID_IDX) continue;
                    const WorldBox box = boxOf(*objects[v.object].object, obj, v.key);
                    if (isAway(root_, box)) away[s].push_back(box);
                }
        }
        for (const std::vector<WorldBox>& boxes : away)
            for (const WorldBox& box : boxes) loadWithin(root_, box);
    }

    static void fillShard(const std::vector<std::array<std::vector<BatchVoxel>, BATCH_SHARDS>>& sorted, const std::vector<BrickPlace_<T>>& objects, int shard, BatchShard& out) {
        Brick* brick = nullptr;
        const BatchVoxel* last = nullptr;
        size_t* added = nullptr;
        for (uint32_t p = 0; p < sorted.size(); ++p)
            for (const BatchVoxel& v : sorted[p][shard]) {
                BrickObject& obj = *objects[v.object].bricks;
                if (!last || last->object != v.object || !(last->key == v.key)) {
                    const uint32_t known = obj.indexOf(v.key);
                    brick = known == INVALID_IDX ? &out.fresh[v.object].brickAt(v.key) : &obj.bricks[known];
                    if (known != INVALID_IDX) out.changed.push_back({v.object, known});
                    added = &out.added[v.object];
                }
                last = &v;
                const int x = v.cell % BRICK_DIM, y = v.cell / BRICK_DIM % BRICK_DIM, z = v.cell / (BRICK_DIM * BRICK_DIM);
                if (!brick->grain) brick->grain = uint8_t(v.grain);
                if (!brick->get(x, y, z)) {
                    brick->set(x, y, z, v.pal);
                    ++*added;
                    continue;
                }
                const bool hides = colorRoleOf(obj.palette[v.pal].flags) == ColorRole::BLENDED && colorRoleOf(obj.palette[brick->matAt(v.cell)].flags) != ColorRole::BLENDED;
                if (!brick->isCompacted(v.cell)) out.left.push_back({p, v.index});
                else if (v.centered && !hides) brick->set(x, y, z, v.pal);
            }
    }

    size_t listShard(BatchShard& shard, const std::vector<BrickPlace_<T>>& objects, std::vector<std::vector<uint32_t>>& left, std::vector<uint32_t>& places) {
        size_t all = 0;
        for (const std::pair<uint32_t, uint32_t>& c : shard.changed) {
            BrickObject& obj = *objects[c.first].bricks;
            obj.noteChange(c.second);
            if (const uint32_t place = obj.bricks[c.second].place; place != INVALID_IDX) markDirty(brickPlaces_[place]);
            else places.push_back(placeBrick(*objects[c.first].object, obj, c.second));
        }
        for (std::pair<const uint32_t, BrickObject>& f : shard.fresh) {
            BrickObject& obj = *objects[f.first].bricks;
            GridObject& object = *objects[f.first].object;
            WorldBox box;
            for (Brick& b : f.second.bricks) {
                const uint32_t at = obj.addBrick(b.key);
                obj.bricks[at] = std::move(b);
                obj.noteChange(at);
                places.push_back(placeBrick(object, obj, at));
                const BrickPlace_<T>& place = brickPlaces_[places.back()];
                const WorldPoint middle = place.middle(), half = WorldPoint::Constant(int(std::ceil(place.halfWidth() * WORLD_UNITS)));
                box.extend(WorldBox(middle - half, middle + half));
                if (memoryLimit_ > 0) addedIn_.extend(Vec3(obj.brickMiddle(obj.bricks[at].key).template cast<float>()));
            }
            u_lock lock(object.objMutex);
            object.extent.extend(box);
        }
        for (const std::pair<const uint32_t, size_t>& a : shard.added) {
            BrickObject& obj = *objects[a.first].bricks;
            obj.voxelCount += a.second;
            obj.compacted += a.second;
            all += a.second;
        }
        compactedCount_ += all;
        size += all;
        for (const std::pair<uint32_t, uint32_t>& l : shard.left) left[l.first].push_back(l.second);
        return all;
    }

    ///@brief A brick and a little around it
    static WorldBox boxOf(const GridObject& object, const BrickObject& obj, const BrickKey& key) {
        const Eigen::Vector3d at = obj.brickMiddle(key);
        const WorldPoint middle = obj.turned ? object.toGrid(at.cast<float>()) : worldPoint(at), half = WorldPoint::Constant(int(obj.voxelSize * BRICK_DIM * WORLD_UNITS));
        return WorldBox(middle - half, middle + half);
    }

    static PaletteEntry lookOf(const NodeData& voxel) {
        return PaletteEntry{voxel.rgba, voxel.renderMatIdx, voxel.physMatIdx, uint16_t((voxel.isStatic() ? PALETTE_FLAG_STATIC : 0) | voxel.colorBits())};
    }

    ///@brief Whether a cell shows a voxel of the tree, and in a color the GPU has
    bool isShown(const NodeData& voxel, const BrickObject& obj, const Eigen::Vector3i& cell) const {
        const BrickKey key = BrickObject::keyOf(cell);
        const Brick* b = obj.findBrick(key);
        const Eigen::Vector3i in = cell - BrickObject::firstCell(key);
        const int i = Brick::idx(in.x(), in.y(), in.z());
        return b && ((b->inTree(i >> 6) >> (i & 63)) & 1u) && obj.paletteLookup.contains(lookOf(voxel));
    }

    ///@brief Moves a voxel into a brick if it fits and its cell has no other. It moves less than half its size
    ///@param added Bricks that the tree does not list yet
    ///@return The brick, or INVALID_IDX
    uint32_t moveIntoBrick(const std::shared_ptr<NodeData>& voxel, BrickObject& obj, Pass pass, std::vector<BrickPlace_<T>>& added) {
        if (voxel.use_count() > (voxel->id == INVALID_IDX ? 1 : 2) || !fitsBrick(*voxel) || std::abs(voxel->size - obj.voxelSize) > obj.voxelSize * 0.001f) return INVALID_IDX;
        if (!obj.originSet) obj.setOriginFrom(voxel->local, voxel->size);
        const Eigen::Vector3i cell = obj.toLattice(voxel->local);
        if (pass == Pass::BACKGROUND && !bricksDirty_ && !isShown(*voxel, obj, cell)) return INVALID_IDX;
        const Vec3 middle = obj.latticeCenter(cell);
        if (!limits_.contains(voxel->object->toGrid(middle))) return INVALID_IDX;
        const uint8_t pal = obj.exactPaletteIndex(lookOf(*voxel));
        if (pal == BRICK_EMPTY) return INVALID_IDX;
        const BrickKey key = BrickObject::keyOf(cell);
        if (offloadedNodes_ > 0 && obj.indexOf(key) == INVALID_IDX) loadWithin(root_, boxOf(*voxel->object, obj, key));
        const uint32_t at = obj.addBrick(key);
        Brick& b = obj.bricks[at];
        const Eigen::Vector3i in = cell - BrickObject::firstCell(b.key);
        const int i = Brick::idx(in.x(), in.y(), in.z());
        const uint64_t bit = 1ull << (i & 63);
        const bool blended = colorRoleOf(voxel->colorBits()) == ColorRole::BLENDED;
        if ((b.occ[i >> 6] & bit) && blended && colorRoleOf(obj.palette[b.matAt(i)].flags) != ColorRole::BLENDED) return INVALID_IDX;
        if (b.isCompacted(i)) {
            if ((voxel->local - middle).cwiseAbs().maxCoeff() > obj.voxelSize * SAME_PLACE) return INVALID_IDX;
            --size;
        } else {
            ++obj.compacted;
            ++compactedCount_;
            if (b.place == INVALID_IDX) {
                b.place = uint32_t(added.size());
                added.push_back(BrickPlace_<T>{voxel->object, &obj, at, INVALID_IDX});
            }
        }
        obj.voxelCount += (b.occ[i >> 6] & bit) ? 0 : 1;
        if (b.set(in.x(), in.y(), in.z(), pal)) obj.noteChange(at);
        b.setInTree(i, false);
        if (voxel->id != INVALID_IDX) {
            u_lock lock(store_.points.mutex);
            store_.points.releaseIdLocked(voxel->id);
        }
        return at;
    }

    ///@brief Moves the voxels of a node that stay put into bricks
    void optimizeNode(uint32_t idx, Pass pass, std::vector<BrickPlace_<T>>& added) {
        if (!pointsView(idx).empty()) dropLod(idx);
        nodeAt(idx)->setChanged(false);
        const typename PointStore<T>::View points = pointsView(idx);
        bool moved = false;
        const Brick* last = nullptr;
        for (uint32_t i = 0; i < points.size(); ++i) {
            const std::shared_ptr<NodeData>& pt = points[i];
            if (!pt || !pt->isActive() || !pt->isVisible()) continue;
            BrickObject& obj = brickWorld_.object(pt->object->id);
            if (!obj.originSet) copyObject(*pt->object, obj);
            const uint32_t brick = moveIntoBrick(pt, obj, pass, added);
            if (brick != INVALID_IDX) {
                const Brick* to = &obj.bricks[brick];
                if (to != std::exchange(last, to)) markDirty(BrickPlace_<T>{pt->object, &obj, brick, INVALID_IDX});
                store_.points.drop(nodeAt(idx)->pointBlock, i);
                moved = true;
            } else if (pass == Pass::SHOW) {
                brickInsertVoxel(obj, VoxelSource{pt->local, pt->size, pt->rgba, pt->renderMatIdx, pt->physMatIdx, lookOf(*pt).flags});
            }
        }
        if (!moved) return;
        nodeAt(idx)->pointBlock = store_.points.closeGaps(nodeAt(idx)->pointBlock);
        markDirty(*nodeAt(idx));
    }

    ///@brief Moves the voxels of a subtree that stay put into bricks, and merges sparse nodes into their parents
    ///@param all Otherwise only looks where voxels were put in since the last time
    ///@param added Bricks that the tree does not list yet
    void optimizeRecursive(uint32_t idx, bool all, Pass pass, std::vector<BrickPlace_<T>>& added) {
        if (!all && !nodeAt(idx)->isChanged()) return;
        if (!nodeAt(idx)->isLoaded()) return;
        optimizeNode(idx, pass, added);
        if (nodeAt(idx)->isLeaf()) return;
        for (int i = 7; i >= 0; --i)
            if (nodeAt(idx)->hasChild(i)) optimizeRecursive(nodeAt(idx)->firstChild + i, all, pass, added);
        mergeChildren(idx);
    }

    ///@brief Gets an object's bricks ready for optimizeNode: at the size of its smallest voxel, and showing no voxel of the tree
    void prepareBricks(const GridObject& object) {
        writer_ = BrickWriter();
        const float size = object.smallestVoxel.load();
        if (size > 0.0f) brickWorld_.objectPitch[object.id] = size;
        const std::unordered_map<int, BrickObject>::iterator of = brickWorld_.objects.find(object.id);
        if (of == brickWorld_.objects.end()) return;
        if (size < of->second.voxelSize * 0.999f) takeOutObject(object.id);
        if (of->second.compacted == 0) {
            removeBricks(object.id);
            return;
        }
        if (of->second.voxelCount != of->second.compacted) of->second.dropTreeVoxels();
        copyObject(object, of->second);
    }

    std::vector<std::shared_ptr<GridObject>> allObjects() const {
        std::vector<std::shared_ptr<GridObject>> objects;
        s_lock lock(objectsMutex_);
        for (const auto& kv : objects_) objects.push_back(kv.second);
        return objects;
    }

    void insertAdded(std::vector<BrickPlace_<T>>& added) {
        std::vector<uint32_t> places;
        for (const BrickPlace_<T>& a : added) places.push_back(placeBrick(*a.object, *a.bricks, a.brick));
        insertPlaces(places);
        added.clear();
    }

    ///@brief Moves the voxels that stay put out of the tree into bricks, in one go
    ///@param all Otherwise only looks where voxels were put in since the last time
    void compactVoxels(bool all, Pass pass) {
        measureVoxelSizes(true);
        const std::vector<std::shared_ptr<GridObject>> objects = allObjects();
        freeFullObjects();
        if (bricksUploaded_ && !bricksDirty_) pass = Pass::BACKGROUND;
        else for (const std::shared_ptr<GridObject>& object : objects) prepareBricks(*object);
        insertedSinceCompacting_ = 0;
        std::vector<BrickPlace_<T>> added;
        optimizeRecursive(root_, all, pass, added);
        insertAdded(added);
        for (const std::shared_ptr<GridObject>& object : objects) object->inUse.store(false, std::memory_order_relaxed);
    }

    ///@brief A node by its place, which stays good while other threads change the tree
    struct NodePlace {
        WorldPoint center;
        uint8_t level;
        ///@property Its children are done
        bool done;
    };

    uint32_t nodeAtPlace(const NodePlace& place) const {
        uint32_t idx = root_;
        for (const OctreeNode* node = nodeAt(idx); node; node = nodeAt(idx)) {
            if (node->level == place.level) return node->center == place.center ? idx : INVALID_IDX;
            const int octant = node->octantOf(place.center);
            if (node->isLeaf() || !node->hasChild(octant)) return INVALID_IDX;
            idx = node->firstChild + octant;
        }
        return INVALID_IDX;
    }

    ///@brief Moves voxels that came to rest into bricks, about a millisecond at a time with pauses for the other threads.
    ///       What is on screen does not change
    void optimizeInBackground() {
        constexpr std::chrono::microseconds TURN{1000}, PAUSE{4000};
        std::vector<NodePlace> places;
        std::vector<BrickPlace_<T>> added;
        std::unordered_set<int> ready;
        {
            TreeChange change(gate_);
            if (root_ == INVALID_IDX) return;
            freeFullObjects();
            places.push_back({nodeAt(root_)->center, nodeAt(root_)->level, false});
        }
        while (!places.empty() && !stopWorker_) {
            {
                TreeChange change(gate_);
                ready.clear();
                const std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now() + TURN;
                while (!places.empty() && std::chrono::steady_clock::now() < end) {
                    const NodePlace place = places.back();
                    places.pop_back();
                    uint32_t idx = nodeAtPlace(place);
                    if (idx == INVALID_IDX || !nodeAt(idx)->isLoaded()) continue;
                    if (place.done) {
                        if (!nodeAt(idx)->isLeaf()) mergeChildren(idx);
                        continue;
                    }
                    if (bricksDirty_) {
                        for (const std::shared_ptr<NodeData>& pt : pointsOf(idx))
                            if (pt && ready.insert(pt->objectId()).second) prepareBricks(*pt->object);
                        idx = nodeAtPlace(place);
                    }
                    optimizeNode(idx, Pass::BACKGROUND, added);
                    insertAdded(added);
                    idx = nodeAtPlace(place);
                    if (nodeAt(idx)->isLeaf()) continue;
                    places.push_back({place.center, place.level, true});
                    for (int i = 0; i < 8; ++i)
                        if (nodeAt(idx)->hasChild(i)) places.push_back({nodeAt(nodeAt(idx)->firstChild + i)->center, uint8_t(place.level - 1), false});
                }
            }
            std::this_thread::sleep_for(PAUSE);
            while (runTask()) {}
        }
        TreeChange change(gate_);
        for (const std::shared_ptr<GridObject>& object : allObjects()) object->inUse.store(false, std::memory_order_relaxed);
        tidyStores();
    }

    ///@brief Gives back memory that moved and deleted voxels left behind
    void tidyStores() {
        if (pointPoolFragmentation() > 1.5f) compactPointPool();
        if (bondArenaFragmentation() > 1.5f) compactBonds();
    }

    ///@brief Drops an object's empty bricks
    void pruneBricks(BrickObject& obj) {
        writer_ = BrickWriter();
        bool any = false;
        for (const Brick& b : obj.bricks) {
            if (!b.empty()) continue;
            any = true;
            if (b.place != INVALID_IDX) brickPlaces_[b.place].brick = INVALID_IDX;
        }
        if (!any) return;
        obj.pruneEmpty();
        for (uint32_t i = 0; i < obj.bricks.size(); ++i)
            if (obj.bricks[i].place != INVALID_IDX) brickPlaces_[obj.bricks[i].place].brick = i;
    }

    ///@brief Takes a voxel out of the subtree
    ///@param at Its place when it was put in
    bool removeRecursive(uint32_t idx, const WorldPoint& at, const std::shared_ptr<NodeData>& targetPt) {
        if (!nodeAt(idx) || !nodeAt(idx)->contains(at)) return false;
        ensureLoaded(idx, false);
        bool found = false;
        {
            u_lock lock(store_.stripe(idx));
            const typename PointStore<T>::View here = pointsView(idx);
            if (std::find(here.begin(), here.end(), targetPt) != here.end()) {
                std::vector<std::shared_ptr<NodeData>> pts = pointsOf(idx);
                std::erase(pts, targetPt);
                setPoints(idx, pts);
                found = true;
            }
        }
        const OctreeNode* node = nodeAt(idx);
        const int octant = node->octantOf(at);
        if (!found && !node->isLeaf() && node->hasChild(octant)) found = removeRecursive(node->firstChild + octant, at, targetPt);
        if (!found) return false;
        u_lock lock(store_.stripe(idx));
        dropLod(idx);
        nodeAt(idx)->setDirty(true);
        return true;
    }

    ///@brief Collects the voxels whose centers are within a radius
    ///@param box Holds all such centers
    ///@param objectid Negative for any object
    void searchNodeRecursive(uint32_t idx, const WorldBox& box, const ExactPosition& center, float radiusSq, int objectid,
                               std::vector<std::shared_ptr<NodeData>>& results) {
        const OctreeNode* node = nodeAt(idx);
        if (!node || !node->bounds().intersects(box)) return;
        if (!node->isLoaded()) ensureLoaded(idx, false);

        for (const auto& pointData : pointsView(idx)) {
            if (!pointData || !pointData->isActive() || (objectid >= 0 && pointData->objectId() != objectid)) continue;
            if ((pointData->position() - center).squaredNorm() <= radiusSq) results.emplace_back(pointData);
        }

        if (node->isLeaf()) return;
        for (int i = 0; i < 8; ++i)
            if (node->hasChild(i)) searchNodeRecursive(node->firstChild + i, box, center, radiusSq, objectid, results);
    }

    ///@brief Brute force destructive wipe of all components cascading down from a block
    ///@param node Element marked for termination
    void clearNode(uint32_t idx) {
        bricksDirty_ = true;
        if (nodeAt(idx)) dropSubtree(idx);
    }

    ///@brief Empties a node and frees what is below it
    void dropSubtree(uint32_t idx) {
        OctreeNode* node = nodeAt(idx);
        store_.points.release(node->pointBlock);
        node->pointBlock = INVALID_IDX;
        for (uint32_t p = std::exchange(node->firstBrick, INVALID_IDX); p != INVALID_IDX; p = brickPlaces_[p].next)
            if (!brickPlaces_[p].get()) freeBrickPlaces_.push_back(p);
        dropLod(idx);

        if (!node->isLeaf() && node->firstChild != INVALID_IDX) {
            uint32_t first = node->firstChild;
            for (int i = 0; i < 8; ++i) {
                if (node->hasChild(i)) dropSubtree(first + i);
            }
            store_.freeChildren(first);
        }

        node = nodeAt(idx);
        node->firstChild = INVALID_IDX;
        node->childMask = 0;
        node->setLeaf(true);
        node->setLoaded(true);
    }

    ///@brief Analytical data compiler walking branches mapping density metrics
    ///@param node Recursive level operator
    ///@param depth Internal loop hierarchy index
    ///@param totalNodes Metric output for node instances
    ///@param leafNodes Metric output for terminating blocks
    ///@param actualPoints Metric output of instantiated point elements
    ///@param maxTreeDepth Metric output logging the worst-case recursive drill down
    ///@param maxPointsInLeaf Metric output tracking most congested end leaf
    ///@param minPointsInLeaf Metric output tracking sparsest valid block
    ///@param lodGeneratedNodes Metric mapping proxy generator usages
    ///@param unloaded Metric capturing disk-banked regions currently dropped
    void printStatsRecursive(uint32_t idx, size_t depth, size_t& totalNodes, size_t& leafNodes, size_t& actualPoints,
                            size_t& maxTreeDepth, size_t& maxPointsInLeaf, size_t& minPointsInLeaf, size_t& lodGeneratedNodes, size_t& unloaded,
                            size_t& bricksInLeaves, size_t& emptyLeaves) const {
        const OctreeNode* node = nodeAt(idx);
        if (!node) return;
        
        totalNodes++;
        maxTreeDepth = std::max(maxTreeDepth, depth);

        if (!node->isLoaded()) {
            unloaded++;
            return;
        }

        if (node->lodIdx != INVALID_IDX) lodGeneratedNodes++;

        size_t pts = store_.points.count(node->pointBlock);
        actualPoints += pts;

        if (node->isLeaf()) {
            leafNodes++;
            maxPointsInLeaf = std::max(maxPointsInLeaf, pts);
            minPointsInLeaf = std::min(minPointsInLeaf, pts);
            const size_t bricks = brickCountOf(idx);
            bricksInLeaves += bricks;
            emptyLeaves += pts == 0 && bricks == 0;
        } else {
            for (int i = 0; i < 8; ++i) {
                if (node->hasChild(i)) {
                    printStatsRecursive(node->firstChild + i, depth + 1, totalNodes, leafNodes, actualPoints,
                                        maxTreeDepth, maxPointsInLeaf, minPointsInLeaf, lodGeneratedNodes, 
                                        unloaded, bricksInLeaves, emptyLeaves);
                }
            }
        }
    }

    ///@brief Merges the children of a node into it if it can hold all they have
    void mergeChildren(uint32_t idx) {
        OctreeNode* node = nodeAt(idx);
        bool childrenAreLeaves = true;
        for (int i = 0; i < 8; ++i) {
            if (node->hasChild(i) && (!store_[node->firstChild + i].isLeaf() || !store_[node->firstChild + i].isLoaded())) {
                childrenAreLeaves = false;
                break;
            }
        }
        if (!childrenAreLeaves) return;

        size_t count = pointCountOf(idx);
        for (int i = 0; i < 8; ++i)
            if (node->hasChild(i)) count += pointCountOf(node->firstChild + i);
        if (count > maxPointsPerNode) return;

        std::vector<std::shared_ptr<NodeData>> allPoints = pointsOf(idx);
        for (int i = 0; i < 8; ++i) {
            if (node->hasChild(i)) {
                auto cp = pointsOf(node->firstChild + i);
                allPoints.insert(allPoints.end(), cp.begin(), cp.end());
            }
        }

        size_t bricks = brickCountOf(idx);
        for (int i = 0; i < 8; ++i)
            if (node->hasChild(i)) bricks += brickCountOf(node->firstChild + i);

        if (allPoints.size() <= maxPointsPerNode && bricks <= BRICKS_PER_NODE) {
            setPoints(idx, allPoints);
            uint32_t block = node->firstChild;
            for (int i = 0; i < 8; ++i) {
                if (node->hasChild(i)) {
                    OctreeNode& c = store_[block + i];
                    for (uint32_t p = c.firstBrick, next; p != INVALID_IDX; p = next) {
                        next = brickPlaces_[p].next;
                        brickPlaces_[p].next = std::exchange(node->firstBrick, p);
                    }
                    store_.points.release(c.pointBlock);
                    c.pointBlock = INVALID_IDX;
                    dropLod(block + i);
                }
            }
            store_.freeChildren(block);
            node = nodeAt(idx);
            node->firstChild = INVALID_IDX;
            node->childMask = 0;
            node->setLeaf(true);
            node->setDirty(true);
            dropLod(idx);
        }
    }

    ///@brief Immediately evaluates saving/offloading rules down an entire subtree
    ///@param node Topmost region targeted for cleanup tests
    ///@brief Walks the tree saving dirty regions to disk.
    void offloadRecursive(uint32_t idx) {
        OctreeNode* node = nodeAt(idx);
        if (!node || !node->isLoaded()) return;

        size_t subPoints = subtreePointCount(idx);
        bool fullyLoaded = subtreeFullyLoaded(idx);

        if (subPoints > 0 && (subPoints <= regionTargetPoints_ || node->isLeaf()) && fullyLoaded) {
            if (node->isDirty()) {
                u_lock lock(store_.stripe(idx));
                saveRegion(idx);
                writer_ = BrickWriter();
            }
            return;
        }

        if (!node->isLeaf()) {
            for (int i = 0; i < 8; ++i) {
                if (node->hasChild(i)) offloadRecursive(node->firstChild + i);
            }
        }
    }


public:
    ///@brief Primary instantiation configuring bounding parameters mapping to disk
    ///@param minBound Coordinate floor extent corner
    ///@param maxBound Coordinate ceiling extent corner
    ///@param storagepath Relative or direct string referencing save directory
    ///@param maxPointsPerNode Scaling threshold managing recursive depth optimization
    Octree(const ExactPosition& minBound, const ExactPosition& maxBound, std::string storagepath, size_t maxPointsPerNode=8) :
            maxPointsPerNode(maxPointsPerNode),
            size(0), skybox_(1024, 1024), storagepath(storagepath),
            streamingQueued_(false) {
        plantRoot(minBound, maxBound);
        skybox_.setBackground(backgroundColor_.x(), backgroundColor_.y(), backgroundColor_.z(), 1.0f);
        startWorkerThread();
    }

    ///@brief Defualt parameter-less initializer building 1.0x1.0 core unit block footprint
    Octree() : maxPointsPerNode(8), size(0), skybox_(1024, 1024), streamingQueued_(false) {
        plantRoot(Vec3::Constant(-0.5f), Vec3::Constant(0.5f));
        skybox_.setBackground(backgroundColor_.x(), backgroundColor_.y(), backgroundColor_.z(), 1.0f);
        startWorkerThread();
    }

    ///@brief Standard clean down destructor guaranteeing asynchronous elements fully suspend
    ~Octree() {
        stopWorkerThread();
    }

    ///@brief Sets disk directory managing offloaded node caching and persistent layout saves
    ///@param path Format string conforming OS directory style
    void setGridStoragePath(const std::string& path) {
        TreeUse use(gate_);
        if (path != storagepath && root_ != INVALID_IDX) invalidateNodeLODRecursive(root_, limits_);
        storagepath = path;
    }

    ///@brief Extracts current storage operation directory assigned to the structure
    ///@return Configured persistent file string
    const std::string& getGridStoragePath() const {
        return storagepath;
    }
    
    ///@brief Copy construction duplicating entire data structure accurately mapping references
    ///@param other Instance being cloned
    Octree(const Octree& other) : size(other.size.load()), maxPointsPerNode(other.maxPointsPerNode),
            skylight_(other.skylight_), backgroundColor_(other.backgroundColor_), autoOptimize_(other.autoOptimize_.load()),
            streamingQueued_(false), lodVoxels_(other.lodVoxels_), skybox_(other.skybox_), regionTargetPoints_(other.regionTargetPoints_),
            minLodSize_(other.minLodSize_), minLodVolume_(other.minLodVolume_), storagepath(other.storagepath) {
        copyContents(other);
        startWorkerThread();
    }

    ///@brief Movement constructor handing off dynamic instances natively blocking old access
    ///@param other Target framework yielding data ownership gracefully
    Octree(Octree&& other) noexcept : size(other.size.load()), maxPointsPerNode(other.maxPointsPerNode),
            skylight_(std::move(other.skylight_)), backgroundColor_(std::move(other.backgroundColor_)),
            autoOptimize_(other.autoOptimize_.load()),
            streamingQueued_(false), lodVoxels_(other.lodVoxels_), skybox_(std::move(other.skybox_)), regionTargetPoints_(other.regionTargetPoints_),
            minLodSize_(other.minLodSize_), minLodVolume_(other.minLodVolume_), storagepath(other.storagepath) {
        other.stopWorkerThread();
        takeContents(other);
        startWorkerThread();
    }

    ///@brief Deep overriding assignment wiping internal state with new copy layout
    ///@param other The host structure defining copy overrides
    ///@return Current instance pointer modifying variables
    Octree& operator=(const Octree& other) {
        if (this == &other) return *this;
        
        stopWorkerThread();
        clear();
        
        size = other.size.load();
        maxPointsPerNode = other.maxPointsPerNode;
        skylight_ = other.skylight_;
        backgroundColor_ = other.backgroundColor_;
        autoOptimize_.store(other.autoOptimize_.load());
        streamingQueued_.store(false);
        lodVoxels_ = other.lodVoxels_;
        skybox_ = other.skybox_;
        ++skyboxVersion_;
        regionTargetPoints_ = other.regionTargetPoints_;
        minLodSize_ = other.minLodSize_;
        minLodVolume_ = other.minLodVolume_;
        storagepath = other.storagepath;
        copyContents(other);

        startWorkerThread();
        return *this;
    }

    ///@brief Direct fast memory overriding assignment bypassing standard cloning execution paths
    ///@param other The transferring object yielding footprint control
    ///@return Updated referencing to internal pointer structure
    Octree& operator=(Octree&& other) noexcept {
        if (this == &other) return *this;

        stopWorkerThread();
        other.stopWorkerThread();
        clear();

        size = other.size.load();
        maxPointsPerNode = other.maxPointsPerNode;
        skylight_ = std::move(other.skylight_);
        backgroundColor_ = std::move(other.backgroundColor_);
        autoOptimize_.store(other.autoOptimize_.load());
        streamingQueued_.store(false);
        lodVoxels_ = other.lodVoxels_;
        skybox_ = std::move(other.skybox_);
        ++skyboxVersion_;
        regionTargetPoints_ = other.regionTargetPoints_;
        minLodSize_ = other.minLodSize_;
        minLodVolume_ = other.minLodVolume_;
        storagepath = other.storagepath;
        takeContents(other);

        startWorkerThread();
        return *this;
    }

    ///@brief Exposes raw internal async command queuing to permit custom external routine injection
    ///@param task Closure routine prepared for background worker launch
    void enqueueTask(std::function<void()> task) {
        {
            std::lock_guard<std::mutex> lock(taskMutex_);
            taskQueue_.push(std::move(task));
        }
        taskCV_.notify_one();
    }

    ///@brief Forces massive disk serialization offloading currently cached block data matching rules
    void offloadRegions() {
        TreeChange change(gate_);
        if (root_ != INVALID_IDX) offloadRecursive(root_);
    }

    ///@brief Adjusts atomic background periodic tree sorting optimization behavior
    ///@param v Boolean control enabling or preventing idle processing
    void setAutoOptimize(bool v) { 
        autoOptimize_.store(v); 
    }


    ///@brief Adds a world-space fog volume (an AABB of participating medium) for atmospheric dust/haze/mist. Evaluated ON THE GPU inside the
    ///       wavefront path tracer's existing medium machinery: camera and bounce rays can scatter inside the box (real light shafts, since
    ///       scattered rays are shadow-tested like everything else) and shadow rays are attenuated passing through it. Costs zero voxels.
    ///       Density is constant inside the box; layer several boxes of decreasing density to fake a height gradient, and place small
    ///       dense boxes exactly where you want visible haze.
    ///@param minB          Minimum corner of the box
    ///@param maxB          Maximum corner of the box
    ///@param density       Extinction per world unit (try 0.02-0.15; mean free
    ///                     path is 1/density world units)
    ///@param scatterColor  Scattering albedo tint, 0..1 (dust ~ (0.9,0.85,0.75))
    ///@param absorption    Absorption tint, 0..1 (usually small or zero)
    ///@param anisotropy    Henyey-Greenstein g, -0.9..0.9: 0 scatters evenly; mist and haze are
    ///                     about 0.5-0.8, so they glow around the sun and fade away from it
    ///@return Index of the volume (for removeFogVolume)
    size_t addFogVolume(const ExactPosition& minB, const ExactPosition& maxB, float density,
                        const Vec3& scatterColor = Vec3(0.9f, 0.86f, 0.78f),
                        const Vec3& absorption = Vec3::Zero(), float anisotropy = 0.0f) {
        fogVolumes_.push_back({minB.exact().cwiseMin(maxB.exact()), minB.exact().cwiseMax(maxB.exact()),
                               std::max(0.0f, density), scatterColor, absorption,
                               std::clamp(anisotropy, -0.9f, 0.9f)});
        lightingCutVersion_++;
        return fogVolumes_.size() - 1;
    }

    ///@brief Gives a fog volume shape instead of uniform density: drifting wisps that thin out
    ///       with height. Density stays at most the volume's density, so set that to the thickest
    ///       the fog should get
    ///@param index         Volume index from addFogVolume
    ///@param noiseScale    Size of the wisps in world units (about 0.5-2 for low mist); 0 keeps it uniform
    ///@param noiseAmount   0 = uniform, 1 = clear gaps between wisps
    ///@param heightScale   Density falls by 1/e every this much above the volume's bottom; 0 = none
    ///@param driftPerFrame How far the wisps move each rendered frame (wind / frame rate)
    void setFogShape(size_t index, float noiseScale, float noiseAmount, float heightScale = 0.0f,
                     const Vec3& driftPerFrame = Vec3::Zero()) {
        if (index >= fogVolumes_.size()) return;
        FogVolume& fv = fogVolumes_[index];
        fv.noiseScale = std::max(0.0f, noiseScale);
        fv.noiseAmount = std::clamp(noiseAmount, 0.0f, 1.0f);
        fv.heightScale = std::max(0.0f, heightScale);
        fv.driftPerFrame = driftPerFrame;
        lightingCutVersion_++;
    }

    ///@brief Removes a fog volume by index (indices above shift down)
    void removeFogVolume(size_t index) {
        if (index < fogVolumes_.size()) fogVolumes_.erase(fogVolumes_.begin() + index);
        lightingCutVersion_++;
    }

    ///@brief Removes all fog volumes
    void clearFogVolumes() {
        fogVolumes_.clear();
        lightingCutVersion_++;
    }

    ///@brief Number of active fog volumes
    size_t fogVolumeCount() const { return fogVolumes_.size(); }

    void setLightning(const ExactPosition& from, const ExactPosition& to, float brightness, uint32_t seed = 0) {
        bolt_.brightness = std::max(0.0f, brightness);
        if (!bolt_.parts.empty() && bolt_.seed == seed && bolt_.from.exact() == from.exact() && bolt_.to.exact() == to.exact()) return;
        bolt_.from = from;
        bolt_.to = to;
        bolt_.seed = seed;
        makeBolt();
    }

    void setExposure(float exposure) {
        vkCtx.exposure = std::max(0.0f, exposure);
        vkCtx.mostExposure = 0.0f;
    }

    void setAdaptiveExposure(float least = 1.0f, float most = 16.0f) {
        vkCtx.exposure = std::max(0.01f, least);
        vkCtx.mostExposure = most;
    }

    void setFrameTime(float seconds) { vkCtx.frameSeconds = std::max(0.0f, seconds); }

    void setSaturation(float saturation) { vkCtx.saturation = std::max(0.0f, saturation); }
    float getSaturation() const { return vkCtx.saturation; }

    void setContrast(float contrast) { vkCtx.contrast = std::max(0.1f, contrast); }
    float getContrast() const { return vkCtx.contrast; }

    void setBloom(float amount) { vkCtx.bloom = std::clamp(amount, 0.0f, 1.0f); }
    float getBloom() const { return vkCtx.bloom; }

    ///@brief Applies raw directional lighting data for simplistic fallback illumination mappings
    ///@param skylight Light intensity and hue mapping block
    void setSkylight(const Vec3& skylight) { 
        skylight_ = skylight; 
        lightingCutVersion_++;
    }

    ///@brief Extracts simple directional lighting settings configured internally
    ///@return Configured light block value vector
    Vec3 getSkylight() const { 
        return skylight_; 
    }

    ///@brief Rewrites absolute background space rendering color map logic
    ///@param color 3 channel rgb layout mapped between 0.0-1.0 limits
    void setBackgroundColor(const Vec3& color) { 
        backgroundColor_ = color; 
        skybox_.setBackground(color.x(), color.y(), color.z(), 1.0f);
        skyboxVersion_++;
        lightingCutVersion_++;
    }

    ///@brief Gets current base skybox base coloring output fallback values
    ///@return 3 channel background ambient map mapping vector
    Vec3 getBackgroundColor() const { 
        return backgroundColor_; 
    }

    ///@brief Sets threshold scaling curve how quickly proxy objects transition resolutions
    ///@param rate Scaling curve modifier mapping value usually range bounded 0-1
    void setLODFalloff(float rate) {
        lodFalloffRate_ = rate;
        invLodf = 1 / rate;
    }

    ///@brief Minimum base offset distance before lower detail elements are created
    ///@param dist Mathematical boundary trigger boundary limit
    void setLODMinDistance(float dist) {
        lodMinDistance_ = dist;
        lodMinDistanceSq = dist * dist;
    }

    ///@brief GPU memory for bricks. The nearest regions draw in full while they fit, the rest use far bricks
    ///@param megabytes 0 for automatic: most of the GPU's memory, full detail out to setLODMinDistance
    void setBrickMemoryBudget(uint64_t megabytes) { brickMemoryBudget_ = megabytes * 1048576ull; }
    ///@brief Most brick data to start loading per frame, in the background. 0 to load everything a frame needs before drawing it
    void setBrickLoadLimit(uint64_t megabytes) { brickLoadLimit_ = megabytes * 1048576ull; }
    uint64_t getBrickLoadedBytes() const { return Grid::vkCtx.brickLoadedBytes; }
    uint32_t getBrickRegionsWaiting() const { return Grid::vkCtx.brickRegionsWaiting; }
    uint64_t getBrickMemoryBudget() const { return brickMemoryBudget_ / 1048576ull; }

    ///@brief Distance out to which bricks drew in full detail last frame
    float getBrickFullDetailDistance() const { return Grid::vkCtx.brickFullDetailDistance; }

    void setMaxDistance(float dist) {
        maxDistance_ = dist;
        keepDistance_ = memoryLimit_ == 0 ? dist * KEEP_MARGIN : std::min(keepDistance_, dist * KEEP_MARGIN);
        maxDistSq_max = dist * dist;
        keepDistSq = keepDistance_ * keepDistance_;
    }
    
    void setDistanceFog(float start, float end) {
        fogStart_ = start;
        fogEnd_ = end;
    }
    float fogStart() const { return fogEnd_ > 0.0f ? fogStart_ : lodMinDistance_; }
    float fogEnd() const { return fogEnd_ > 0.0f ? fogEnd_ : maxDistance_; }

    void setMemoryLimit(size_t megabytes) {
        memoryLimit_ = memoryLimitOf(megabytes);
        setMaxDistance(maxDistance_);
    }
    std::pair<size_t, size_t> getMemoryUse() const { return {memoryInUse(), packedBytes_}; }
    ///@brief How far out the world is in memory
    float getKeepDistance() const { return keepDistance_; }

    ///@brief Has streaming and optimize() build LOD voxels: one per node, the average of what is in it
    void setLodVoxels(bool on) { lodVoxels_ = on; }

    ///@brief Limits detail level by defining smallest potential physical space LOD chunk bounds
    ///@param size Radius block span limiter for volumetric groupings
    void setMinLODSize(float size) {
        minLodSize_ = size;
        minLodVolume_ = size * size * size;
    }

    ///@brief Provides current minimum block geometry limits for dynamic proxy generations
    ///@return Minimum spatial diameter configured threshold
    float getMinLODSize() const { return minLodSize_; }
    ///@brief Determines cluster size thresholds that justify background offloading cycles saving to disk
    ///@param points Threshold count of contained components necessary to compress blocks out
    void setRegionTargetPoints(size_t points) { regionTargetPoints_ = points; }
    ///@brief Readout for current node points chunk limit that dictates memory paging rules
    ///@return Size count limiting memory retention boundaries
    size_t getRegionTargetPoints() const { return regionTargetPoints_; }

    ///@brief Forces explicit re-evaluation of all node hierarchies creating structural block representations
    void generateLODs() {
        TreeUse use(gate_);
        if (root_ == INVALID_IDX) return;
        ensureLOD(root_);
    }

    ///@brief Generates and inserts a precise physical mapped voxel piece defining simulation interactions
    ///@param data Underlying template generic content map
    ///@param pos Absolute mapped world center relative tracking coordinate
    ///@param visible Render availability flag exposing element in output queries
    ///@param color Direct fallback visual representation channel layout mapping array (RGB)
    ///@param size Radius limit encapsulating specific single block point scale
    ///@param active Toggle setting node computation behaviors toggled off to optimize
    ///@param objectId Relational grouped item tag locking multiple segments functionally together
    ///@param emittance Multiplier representing physical block glowing intensity limits
    ///@param roughness Rendering surface roughness/scattering property
    ///@param metallic Rendering surface conductive property limit scale
    ///@param transmission Rendering light penetration multiplier transparency
    ///@param ior Optical physical density refraction limits configuring lens simulations
    ///@param absorp Multi-channel internal chromatic shifting filtering logic
    ///@param bType Physical dynamics rigidity limits mapping particle simulation properties
    ///@param mass Fundamental gravitational inertial mass multiplier physics scale
    ///@param stiffness Restorative internal force metric mapping elastic bouncing rules
    ///@param breakForce Critical threshold limits tearing structure physics interactions apart
    ///@param damping Frictional movement dampening slowing kinetic physics motions
    ///@return True on successful octree structure insertion
    bool insert(const T& data, const ExactPosition& pos, bool visible, Vec3 color, float size = 0.01f, bool active = true,
             int objectId = -1, float emittance = 0.0f, float roughness = 1.0f, float metallic = 0.0f, float transmission = 0.0f,
             float ior = 1.45f, Vec3 absorp = Vec3::Zero(), BodyType bType = BodyType::STATIC, float mass = 1.0f,
             float stiffness = 4000.0f, float breakForce = 60.0f, float damping = 0.4f) {
        return insertMaterial(data, pos, visible, color, size, active, objectId,
                              RenderMaterial(emittance, roughness, metallic, ior, absorp), transmission,
                              bType, mass, stiffness, breakForce, damping);
    }

    ///@brief insert with the render material given whole (Sellmeier coefficients included, so a
    ///       voxel needs no lookup after it is inserted to set them)
    bool insertMaterial(const T& data, const ExactPosition& pos, bool visible, Vec3 color, float size, bool active,
                        int objectId, const RenderMaterial& rmat, float transmission, BodyType bType, float mass,
                        float stiffness = 4000.0f, float breakForce = 60.0f, float damping = 0.4f, uint16_t colorBits = 0) {
        if (!inGrid(pos)) {
            return false;
        }
        TreeUse use(gate_);
        const PhysicsMaterial_ pmat{bType, mass, stiffness, breakForce, damping};
        const uint32_t rgba = packRGBA8(Eigen::Vector4f(color.x(), color.y(), color.z(), std::clamp(1.0f - transmission, 0.0f, 1.0f)));
        const bool fits = visible && active && bType == BodyType::STATIC && isBlank(data);
        if (fits && (writeToBrick(pos, objectId, size, rgba, rmat, pmat, colorBits)
                     || (freeFullObject(use, objectId) && writeToBrick(pos, objectId, size, rgba, rmat, pmat, colorBits)))) {
            use.end();
            if (memoryLimit_ > 0) makeRoom();
            return true;
        }
        auto obj = getOrCreateObject(objectId);
        if (objectId >= 0) clearPlace(*obj, pos, size);
        obj->placeNear(pos);
        makeRoomFor(use, *obj, rmat);
        const uint8_t rIdx = obj->getOrAddRenderMaterial(rmat);
        
        uint16_t pIdx = obj->getOrAddPhysicsMaterial(pmat);
        Eigen::Vector4f color4(color.x(), color.y(), color.z(), std::clamp(1.0f - transmission, 0.0f, 1.0f));

        auto pointData = std::make_shared<NodeData>(data, obj.get(), pos, visible, color4, size, active, rIdx, pIdx, bType == BodyType::STATIC);
        pointData->setColorBits(colorBits);
        
        if (insertRecursive(root_, pointData)) {
            this->size++;
            obj->noteVoxel(*pointData);
            brickMoveVoxel(*pointData, pointData->local);
            if (bType != BodyType::STATIC) {
                std::lock_guard<std::mutex> lock(physicsMutex_);
                activePhysicsNodes_.push_back(pointData);
            }
            if (bType == BodyType::RIGID) {
                bondRigidVoxel(pointData);
            }
            pointData.reset();
            use.end();
            if (++insertedSinceCompacting_ >= COMPACT_INTERVAL && gate_.tryClose()) {
                compactVoxels(false, Pass::STORE);
                gate_.open();
            }
            return true;
        }
        return false;
    }
    
    ///@brief Creates a bond in the central arena and links it into both endpoints
    uint32_t createBond(const std::shared_ptr<NodeData>& a, const std::shared_ptr<NodeData>& b,
                        float restLen, float strength, bool toAnchor = false,
                        float stiffnessOverride = 0.0f) {
        if (!a || !b || a.get() == b.get()) return INVALID_IDX;
        const uint32_t idA = store_.points.idOf(a), idB = store_.points.idOf(b);
        u_lock lock(store_.bonds.mutex);
        uint32_t bid = store_.bonds.allocLocked();
        Bond_<T>& bond = store_.bonds.arena[bid];
        bond.idA = idA;
        bond.idB = idB;
        bond.restLength = restLen;
        bond.strength = strength;
        bond.toAnchor = toAnchor;
        bond.stiffnessOverride = stiffnessOverride;
        bond.live = true;
        store_.bonds.linkLocked(bid, *a->physics, *b->physics);
        return bid;
    }

    ///@brief Marks a bond broken and unlinks it from both endpoints, freeing the slot
    void breakBond(uint32_t bid) {
        u_lock lock(store_.bonds.mutex);
        Bond_<T>* bond = store_.bonds.at(bid);
        if (!bond) return;
        uint32_t idA = bond->idA;
        uint32_t idB = bond->idB;
        auto a = store_.points.byIdLocked(idA);
        auto b = store_.points.byIdLocked(idB);
        if (a) store_.bonds.unlinkFromLocked(bid, idA, *a->physics);
        if (b) store_.bonds.unlinkFromLocked(bid, idB, *b->physics);
        bond->live = false;
        bond->broken = true;
        store_.bonds.freeList.push_back(bid);
    }

    ///@brief Visits every live bond incident to a node, passing bond and the other endpoint id
    template<typename Fn>
    void forEachBond(const std::shared_ptr<NodeData>& node, Fn&& fn) {
        if (!node || node->id == INVALID_IDX) return;
        uint32_t self = node->id;
        uint32_t cur = node->physics.read().bondHead;
        while (cur != INVALID_IDX) {
            Bond_<T>& bond = store_.bonds.arena[cur];
            uint32_t nxt = bond.nextFor(self);
            if (bond.live) fn(cur, bond, bond.other(self));
            cur = nxt;
        }
    }

    ///@brief Breaks every live bond incident to a node, unlinking from far endpoints
    void clearBondsOf(const std::shared_ptr<NodeData>& node) {
        if (!node || node->id == INVALID_IDX) return;
        std::vector<uint32_t> ids;
        {
            u_lock lock(store_.bonds.mutex);
            uint32_t self = node->id;
            for (uint32_t bid = node->physics.read().bondHead; bid != INVALID_IDX; ) {
                Bond_<T>& bond = store_.bonds.arena[bid];
                uint32_t nxt = bond.nextFor(self);
                if (bond.live) ids.push_back(bid);
                bid = nxt;
            }
        }
        for (uint32_t bid : ids) breakBond(bid);
    }

    ///@brief Generates explicit connected rigid internal constraints mapping rigid structures
    ///@param node Element scanning nearby segments looking for identical mapping relationships
    void bondRigidVoxel(const std::shared_ptr<NodeData>& node) {
        float reach = node->size * 1.8f;
        auto neighbors = findInRadius(node->position(), reach, -1);

        const float strength = node->object->getPhysicsMaterial(node->physMatIdx).breakForce;

        for (auto& nb : neighbors) {
            if (nb.get() == node.get() || !nb->isActive()) continue;

            const BodyType nbType = nb->object->getPhysicsMaterial(nb->physMatIdx).type;

            float restLen = (node->position() - nb->position()).norm();
            if (restLen < 1e-5f) continue;

            if (nbType == BodyType::STATIC) {
                if (nb->objectId() != node->objectId())
                    createBond(node, nb, restLen, strength, true);
            } else if (nbType == BodyType::RIGID && nb->objectId() == node->objectId()) {
                createBond(node, nb, restLen, strength, false);
            }
        }
        node->physics->bondsBuilt = true;
    }

    ///@brief Creates an explicit constraint bond between two (usually
    ///       different-object) RIGID voxels. Used to stitch separate rigid
    ///       segments together at a joint so the skeleton articulates
    ///       instead of behaving as one solid block.
    ///@param a,b     The two nodes to link.
    ///@param restLen Rest length of the constraint (defaults to current gap).
    ///@param strength Break force of the joint bond.
    ///@return true if the bond was added.
    bool addJointBond(const std::shared_ptr<NodeData>& a,
                      const std::shared_ptr<NodeData>& b,
                      float restLen = -1.0f, float strength = 200.0f,
                      float stiffnessOverride = 0.0f) {
        if (!a || !b || a.get() == b.get()) return false;
        if (restLen < 0.0f) restLen = (a->position() - b->position()).norm();
        if (restLen < 1e-5f) return false;

        if (createBond(a, b, restLen, strength, false, stiffnessOverride) == INVALID_IDX) return false;
        a->physics->bondsBuilt = true;
        b->physics->bondsBuilt = true;

        return true;
    }

    ///@brief Creates a contractile muscle-fibre bond between two voxels and
    ///       registers it with a sub-object actuator so it can be driven by
    ///       commands. Unlike a joint bond, this bond's rest length is modulated
    ///       by the owning sub-object's activation: at activation 1 it shortens
    ///       to (1 - maxContraction) of its relaxed length, and the existing
    ///       spring solver turns that into a pulling force. This only wires the
    ///       geometry -- nothing contracts until applyMuscleCommand is called.
    ///@param obj          The composite object (e.g. a character).
    ///@param subObjectId  The actuator sub-object id (e.g. "achilles tendon").
    ///@param a,b          The two voxels the fibre connects.
    ///@param strength     Break force of the fibre bond.
    ///@param stiffness    Optional stiffness override (0 = use material).
    ///@param maxContract  Shortening fraction at full activation.
    ///@return true if the fibre bond was created.
    bool addMuscleFiber(const std::shared_ptr<GridObject>& obj, int subObjectId,
                        const std::shared_ptr<NodeData>& a,
                        const std::shared_ptr<NodeData>& b,
                        float strength = 120.0f, float stiffness = 0.0f,
                        float maxContract = 0.35f) {
        if (!obj || !a || !b || a.get() == b.get()) return false;
        float restLen = (a->position() - b->position()).norm();
        if (restLen < 1e-5f) return false;

        uint32_t bid = createBond(a, b, restLen, strength, false, stiffness);
        if (bid == INVALID_IDX) return false;
        {
            u_lock lock(store_.bonds.mutex);
            Bond_<T>& bond = store_.bonds.arena[bid];
            bond.isFiber = true;
            bond.restLengthRelaxed = restLen;
            bond.maxContraction = maxContract;
            bond.actuatorId = subObjectId;
        }
        a->physics->bondsBuilt = true;

        auto& so = obj->getOrCreateSubObject(subObjectId, "", SubObjectKind::MUSCLE);
        typename SubObject_<T>::FiberRef ref;
        ref.node = a;
        ref.bondIndex = static_cast<int>(bid);
        {
            u_lock lock(obj->objMutex);
            so.fibers.push_back(ref);
            so.maxContraction = maxContract;
        }
        return true;
    }

    ///@brief Sets a sub-object actuator's activation and updates its fibres'
    ///       live rest lengths accordingly. Safe to call every frame.
    ///@return true if the actuator was found and updated.
    bool setSubObjectActivation(int objectId, int subObjectId, float activation) {
        auto obj = getObject(objectId);
        if (!obj) return false;
        activation = std::clamp(activation, 0.0f, 1.0f);

        u_lock lock(obj->objMutex);
        auto it = obj->subObjects.find(subObjectId);
        if (it == obj->subObjects.end()) return false;
        SubObject_<T>& so = it->second;
        so.activation = activation;

        u_lock block(store_.bonds.mutex);
        for (auto& fref : so.fibers) {
            auto node = fref.node.lock();
            if (!node) continue;
            if (fref.bondIndex < 0) continue;
            Bond_<T>* bond = store_.bonds.at(static_cast<uint32_t>(fref.bondIndex));
            if (!bond || !bond->isFiber) continue;
            float relaxed = bond->restLengthRelaxed > 0.0f ? bond->restLengthRelaxed : bond->restLength;
            bond->restLength = relaxed * (1.0f - activation * bond->maxContraction);
            node->setSettled(false);
            auto other = store_.points.byIdLocked(bond->other(node->id));
            if (other) other->setSettled(false);
        }
        return true;
    }

    ///@brief Applies a MuscleCommand to the addressed (object, sub-object).
    ///       This is the top-level "send a command to a muscle" entry point:
    ///           applyMuscleCommand({ 1, 40, MuscleVerb::CONTRACT, 0.5f });
    ///       means "object 1, sub-object 40, contract by 0.5". Verbs map onto
    ///       the actuator's activation level; the fibres do the rest through the
    ///       normal spring solve. Returns true if the command was applied.
    bool applyMuscleCommand(const MuscleCommand& cmd) {
        auto obj = getObject(cmd.objectId);
        if (!obj) return false;
        float current = 0.0f;
        {
            s_lock lock(obj->objMutex);
            auto it = obj->subObjects.find(cmd.subObjectId);
            if (it == obj->subObjects.end()) return false;
            current = it->second.activation;
        }
        float target = current;
        switch (cmd.verb) {
            case MuscleVerb::SET_ACTIVATION: target = cmd.amount; break;
            case MuscleVerb::CONTRACT:       target = current + cmd.amount; break;
            case MuscleVerb::DECOMPRESS:     target = current - cmd.amount; break;
            case MuscleVerb::RELAX:          target = 0.0f; break;
        }
        return setSubObjectActivation(cmd.objectId, cmd.subObjectId, target);
    }

    ///@brief Convenience: label a sub-object (name/kind) without adding fibres.
    ///       Used for bones and other non-actuator parts so they are addressable
    ///       and queryable by name.
    void registerSubObject(int objectId, int subObjectId, const std::string& name,
                           SubObjectKind kind) {
        auto obj = getOrCreateObject(objectId);
        auto& so = obj->getOrCreateSubObject(subObjectId, name, kind);
        u_lock lock(obj->objMutex);
        so.name = name;
        so.kind = kind;
    }

    ///@brief Tags every voxel matching (objectId, predicate) with a sub-object
    ///       id. Lets a builder stamp "these voxels are sub-object 40".
    ///@return count of voxels tagged.
    template<typename Pred>
    size_t tagSubObject(int objectId, int subObjectId, Pred&& pred) {
        TreeUse use(gate_);
        std::vector<std::shared_ptr<NodeData>> nodes;
        collectNodesByObjectId(objectId, nodes);
        size_t n = 0;
        for (auto& nd : nodes) {
            if (!nd) continue;
            if (pred(nd)) { nd->subObjectId = subObjectId; ++n; }
        }
        return n;
    }

    ///@brief Serializes one object's geometry and inlined materials to a stream.
    ///@param out Open binary output stream.
    bool serializeObject(std::ofstream& out, int id) {
        TreeUse use(gate_);
        std::vector<std::shared_ptr<NodeData>> nodes;
        collectNodesByObjectId(id, nodes, true);
        auto obj = getObject(id);
        if (!obj || nodes.empty()) return false;

        uint32_t omagic = 0x6f626a31;
        writeVal(out, omagic);

        ExactPosition center;
        SplitPolicy sp;
        uint8_t oflags;
        {
            s_lock objLock(obj->objMutex);
            center = obj->toWorld(obj->center);
            sp = obj->splitPolicy;
            oflags = obj->objectFlags;
        }
        writeVec3(out, center);
        writeVal(out, sp);
        writeVal(out, oflags);

        uint32_t numVox = static_cast<uint32_t>(nodes.size());
        writeVal(out, numVox);
        for (const auto& pt : nodes) {
            writeVec3(out, Vec3(pt->local - obj->center));
            writeVal(out, pt->size);
            writeVec4(out, pt->color());
            writeVal(out, pt->flags.load(std::memory_order_relaxed));
            RenderMaterial rmat = pt->renderMaterial();
            writeVal(out, rmat);
            PhysicsMaterial_ pmat = obj->getPhysicsMaterial(pt->physMatIdx);
            writeVal(out, pmat);
        }
        writeVal(out, obj->turn);
        writeVal(out, obj->noise);
        writeVal(out, obj->materialNoise);
        writeVal(out, obj->effects);
        writeVal(out, obj->grain);
        return true;
    }

    ///@brief Rebuilds an object from a stream, re-centered at placeAt.
    ///@param newObjectId Target id, or -1 to auto-assign.
    int deserializeObject(std::ifstream& in, const ExactPosition& placeAt, int newObjectId = -1) {
        TreeUse use(gate_);
        uint32_t omagic = 0;
        readVal(in, omagic);
        if (omagic != 0x6f626a31) {
            std::cerr << "Invalid object blob header" << std::endl;
            return -1;
        }
        Vec3 origCenter;
        SplitPolicy sp;
        uint8_t oflags;
        readVec3(in, origCenter);
        readVal(in, sp);
        readVal(in, oflags);
        (void)origCenter;

        auto obj = getOrCreateObject(newObjectId);
        const bool isNew = !obj->placed.load();
        obj->setCenter(placeAt);
        int assignedId = obj->id;
        {
            u_lock objLock(obj->objMutex);
            obj->splitPolicy = sp;
            obj->objectFlags = oflags;
        }

        struct SavedVoxel {
            Vec3 local;
            float size;
            Eigen::Vector4f color;
            uint16_t flags;
            RenderMaterial look;
            PhysicsMaterial_ body;
        };
        uint32_t numVox = 0;
        readVal(in, numVox);
        std::vector<SavedVoxel> voxels;
        for (uint32_t i = 0; i < numVox && in; ++i) {
            SavedVoxel& v = voxels.emplace_back();
            readVec3(in, v.local);
            readVal(in, v.size);
            readVec4(in, v.color);
            readVal(in, v.flags);
            readVal(in, v.look);
            readVal(in, v.body);
        }
        Eigen::Quaternionf turn = Eigen::Quaternionf::Identity();
        std::array<uint32_t, COLOR_GROUPS> noise{}, materialNoise{}, effects{};
        uint8_t grain = 0;
        readVal(in, turn);
        readVal(in, noise);
        readVal(in, materialNoise);
        if (!in) turn.setIdentity();
        if (in && isNew) {
            u_lock objLock(obj->objMutex);
            obj->turn = turn;
            obj->center = obj->toLocal(placeAt.exact());
            obj->noise = noise;
            obj->materialNoise = materialNoise;
        }
        readVal(in, effects);
        readVal(in, grain);
        if (in && isNew) {
            obj->effects = effects;
            obj->grain = grain;
        }

        for (const SavedVoxel& v : voxels) {
            makeRoomFor(use, *obj, v.look);
            const uint8_t rIdx = obj->getOrAddRenderMaterial(v.look);
            const uint16_t pIdx = obj->getOrAddPhysicsMaterial(v.body);
            const ExactPosition worldPos(placeAt.exact() + Vec3(turn * v.local).template cast<double>());
            const bool rests = v.body.type == BodyType::STATIC;
            auto pointData = std::make_shared<NodeData>(
                T{}, obj.get(), worldPos, (v.flags & VISIBLE_BIT) != 0, v.color, v.size, (v.flags & ACTIVE_BIT) != 0, rIdx, pIdx, rests);
            pointData->setColorBits(v.flags & (COLOR_BITS | MATERIAL_BITS));
            if (!insertRecursive(root_, pointData)) continue;
            this->size++;
            obj->noteVoxel(*pointData);
            brickMoveVoxel(*pointData, pointData->local);
            if (!rests) {
                std::lock_guard<std::mutex> lock(physicsMutex_);
                activePhysicsNodes_.push_back(pointData);
            }
            if (v.body.type == BodyType::RIGID) bondRigidVoxel(pointData);
        }
        return assignedId;
    }

    ///@brief Saves one object to a standalone file.
    bool saveObject(int id, const std::string& filename) {
        std::ofstream out(filename, std::ios::binary);
        if (!out) return false;
        if (!serializeObject(out, id)) {
            std::cerr << "saveObject: object " << id << " not found or empty" << std::endl;
            return false;
        }
        return true;
    }

    ///@brief Loads a standalone object file, placing it at placeAt.
    ///@param newObjectId Desired id, or -1 for auto.
    int loadObject(const std::string& filename, const ExactPosition& placeAt, int newObjectId = -1) {
        std::ifstream in(filename, std::ios::binary);
        if (!in) return -1;
        return deserializeObject(in, placeAt, newObjectId);
    }

    ///@brief Inserts a single voxel with a shared material/body config.
    bool addVoxel(const ExactPosition& pos, int objectId, Vec3 color, float voxel,
                  BodyType bType = BodyType::STATIC, float mass = 1.0f,
                  float emittance = 0.0f, float roughness = 1.0f, float metallic = 0.0f,
                  float transmission = 0.0f, float ior = 1.45f) {
        return insert(T{}, pos, true, color, voxel, true, objectId, emittance,
                      roughness, metallic, transmission, ior, Vec3::Zero(), bType, mass);
    }

    ///@brief Inserts a single voxel with a full material spec.
    bool addVoxel(const ExactPosition& pos, int objectId, float voxel, const VoxelMat& m) {
        return insertMaterial(T{}, pos, true, m.albedo, voxel, true, objectId, m.renderMaterial(), m.transmission, m.bType, m.mass,
                              4000.0f, 60.0f, 0.4f, m.colorBits());
    }

    uint32_t makeNode(const WorldPoint& center, uint8_t level, float overhang) {
        uint32_t idx = root_;
        for (growOverhang(idx, overhang); nodeAt(idx)->level > level; growOverhang(idx, overhang)) {
            nodeAt(idx)->setDirty(true);
            if (nodeAt(idx)->isLeaf()) splitNodeRecursive(idx);
            idx = nodeAt(idx)->firstChild + nodeAt(idx)->octantOf(center);
        }
        return idx;
    }

    bool isEmptyIn(uint32_t idx, const WorldBox& box) const {
        const OctreeNode* node = nodeAt(idx);
        if (!node->bounds().intersects(box)) return true;
        if (!node->isLoaded() || node->firstBrick != INVALID_IDX || pointCountOf(idx) > 0) return false;
        if (node->isLeaf()) return true;
        for (int i = 0; i < 8; ++i)
            if (node->hasChild(i) && !isEmptyIn(node->firstChild + i, box)) return false;
        return true;
    }

    static constexpr uint8_t GROUND_LEVEL = 22;

    template<typename Ground>
    bool packGround(const Ground& ground, const WorldPoint& center, size_t& added) {
        constexpr double MARGIN = 0.5;
        const Eigen::Vector3d middle = worldMeters(center), half = Eigen::Vector3d::Constant(std::exp2(GROUND_LEVEL) / WORLD_UNITS);
        VoxelBatch batch;
        const float brick = ground.voxelSize() * BRICK_DIM;
        ground.fill(batch, (middle - half).template head<2>().array() - MARGIN * brick, (middle + half).template head<2>().array() + MARGIN * brick);
        if (batch.voxels.empty()) return true;
        std::vector<BrickPlace_<T>> objects;
        std::vector<BatchTarget> targets;
        std::vector<ObjectPart> known;
        std::map<float, float> sizes;
        bool free = true;
        #pragma omp critical(groundTree)
        {
            WorldBox column(center - WorldPoint::Constant((1 << GROUND_LEVEL) - 1), center + WorldPoint::Constant((1 << GROUND_LEVEL) - 1));
            column.min().z() = INT32_MIN;
            column.max().z() = INT32_MAX;
            free = isEmptyIn(root_, column);
            for (size_t i = 0; i < batch.looks.size() && free; ++i) {
                targets.push_back(batchTarget(batch, batch.looks[i], objects));
                const BatchTarget& target = targets.back();
                free = target.object != INVALID_IDX;
                if (!free) break;
                known.resize(objects.size());
                const PaletteEntry& look = objects[target.object].bricks->palette[target.pal];
                const RenderMaterial material = objects[target.object].object->getRenderMaterial(look.renderMatIdx);
                known[target.object].objectId = objects[target.object].object->id;
                known[target.object].colors.push_back({target.pal, look, material});
                free = material.chromaticity == 0u;
            }
            sizes = brickRegionSizes(brickWorld_);
        }
        if (!free) return false;
        std::vector<BrickObject> made(objects.size());
        for (const VoxelBatch::Voxel& v : batch.voxels) {
            const BatchTarget& target = targets[v.look];
            const BrickObject& obj = *objects[target.object].bricks;
            Eigen::Vector3i cell = obj.toLattice(objects[target.object].object->toLocal(v.at.exact()));
            Brick* b = nullptr;
            for (uint32_t k = 0; k < v.count; ++k, --cell.z()) {
                const BrickKey key = BrickObject::keyOf(cell);
                if (!b || !(b->key == key)) b = &made[target.object].brickAt(key);
                const Eigen::Vector3i in = cell - BrickObject::firstCell(key);
                b->set(in.x(), in.y(), in.z(), target.pal);
            }
        }
        struct Pack {
            std::vector<ObjectPart> parts;
            std::vector<std::pair<int, BrickKey>> cells;
            float overhang = 0.0f;
            std::string data;
        };
        std::map<int, Pack> packs;
        std::vector<size_t> voxels(objects.size(), 0);
        std::vector<WorldBox> boxes(objects.size());
        const WorldPoint root = nodeAt(root_)->center;
        for (uint32_t o = 0; o < objects.size(); ++o) {
            const BrickObject& obj = *objects[o].bricks;
            const float wide = 0.5f * obj.voxelSize * BRICK_DIM;
            const WorldPoint around = WorldPoint::Constant(int(std::ceil(wide * WORLD_UNITS)));
            std::set<std::pair<int, std::array<int, 3>>> seen;
            for (const Brick& b : made[o].bricks) {
                const Eigen::Vector3d at = obj.brickMiddle(b.key);
                const WorldPoint place = worldPoint(at), inside = place.cwiseMax(limits_.min()).cwiseMin(limits_.max());
                WorldPoint node;
                for (int a = 0; a < 3; ++a) node[a] = int((((int64_t(inside[a]) - root[a]) >> (GROUND_LEVEL + 1)) * 2 + 1) * (int64_t(1) << GROUND_LEVEL) + root[a]);
                if (node.x() != center.x() || node.y() != center.y()) continue;
                Pack& pack = packs[node.z()];
                if (pack.parts.empty() || pack.parts.back().objectId != obj.objectId) pack.parts.push_back({obj.objectId, {}, {}});
                pack.parts.back().bricks.push_back(&b);
                pack.overhang = std::max(pack.overhang, wide + float((place.cast<double>() - inside.cast<double>()).cwiseAbs().maxCoeff() / WORLD_UNITS));
                const Eigen::Vector3i cell = (at / double(sizes.at(obj.voxelSize))).array().floor().matrix().template cast<int>();
                if (seen.insert({node.z(), {cell.x(), cell.y(), cell.z()}}).second) pack.cells.push_back({obj.objectId, b.key});
                voxels[o] += b.count;
                boxes[o].extend(WorldBox(place - around, place + around));
            }
        }
        for (std::pair<const int, Pack>& p : packs) {
            for (ObjectPart& part : p.second.parts) {
                uint8_t used[BRICK_PALETTE_MAX + 1] = {};
                for (const Brick* b : part.bricks) b->markColors(used);
                for (const ObjectPart& all : known) {
                    if (all.objectId != part.objectId) continue;
                    for (const std::tuple<uint8_t, PaletteEntry, RenderMaterial>& color : all.colors)
                        if (std::exchange(used[std::get<0>(color)], 0)) part.colors.push_back(color);
                }
            }
            std::ostringstream out;
            const std::string bricks = packParts(p.second.parts);
            writeVal(out, bricks.size());
            out.write(bricks.data(), bricks.size());
            writeVoxels(out, {});
            p.second.data = std::move(out).str();
        }
        #pragma omp critical(groundTree)
        {
            for (std::pair<const int, Pack>& p : packs) {
                const uint32_t idx = makeNode(WorldPoint(center.x(), center.y(), p.first), GROUND_LEVEL, p.second.overhang);
                nodeAt(idx)->setLoaded(false);
                nodeAt(idx)->setDirty(false);
                const std::array<int, 4> place = storedPlace(*nodeAt(idx));
                storePacked(place, std::move(p.second.data));
                storedRegions_[place] = std::move(p.second.cells);
                ++offloadedNodes_;
                for (const ObjectPart& part : p.second.parts) {
                    uint8_t used[BRICK_PALETTE_MAX + 1] = {};
                    for (const std::tuple<uint8_t, PaletteEntry, RenderMaterial>& color : part.colors) used[std::get<0>(color)] = 1;
                    brickWorld_.object(part.objectId).noteStored(used);
                }
            }
            for (uint32_t o = 0; o < objects.size(); ++o) {
                if (voxels[o] == 0) continue;
                bricksDirty_ = true;
                BrickObject& obj = *objects[o].bricks;
                obj.voxelCount += voxels[o];
                obj.compacted += voxels[o];
                obj.extendBounds(made[o].keyMin);
                obj.extendBounds(made[o].keyMax);
                compactedCount_ += voxels[o];
                size += voxels[o];
                added += voxels[o];
                u_lock lock(objects[o].object->objMutex);
                objects[o].object->extent.extend(boxes[o]);
            }
        }
        return true;
    }

    template<typename Ground>
    size_t addGround(const Ground& ground, const Eigen::AlignedBox2d& area, int part = 0, int parts = 1) {
        constexpr size_t ROUND = 1024;
        const int64_t side = int64_t(1) << (GROUND_LEVEL + 1);
        const WorldPoint root = nodeAt(root_)->center;
        std::vector<WorldPoint> patches;
        const Eigen::Array2d first = ((area.min().array() * WORLD_UNITS - root.head<2>().cast<double>().array()) / double(side)).floor();
        const Eigen::Array2d last = ((area.max().array() * WORLD_UNITS - root.head<2>().cast<double>().array()) / double(side)).floor();
        for (int64_t x = int64_t(first.x()); x <= int64_t(last.x()); ++x)
            for (int64_t y = int64_t(first.y()); y <= int64_t(last.y()); ++y)
                patches.push_back(WorldPoint(int(root.x() + x * side + side / 2), int(root.y() + y * side + side / 2), 0));
        size_t added = 0;
        const size_t end = patches.size() * (part + 1) / parts;
        for (size_t from = patches.size() * part / parts; from < end; from += ROUND) {
            std::vector<WorldPoint> rest;
            {
                TreeUse use(gate_);
                std::lock_guard<std::mutex> lock(writerMutex_);
                #pragma omp parallel for schedule(dynamic, 1)
                for (size_t p = from; p < std::min(from + ROUND, end); ++p) {
                    if (packGround(ground, patches[p], added)) continue;
                    #pragma omp critical(groundTree)
                    rest.push_back(patches[p]);
                }
            }
            for (const WorldPoint& center : rest) {
                const Eigen::Array2d middle = worldMeters(center).head<2>(), half = Eigen::Array2d::Constant(0.5 * double(side) / WORLD_UNITS);
                std::vector<VoxelBatch> batch(1);
                ground.fill(batch[0], middle - half, middle + half);
                batch[0].splitColumns();
                added += addVoxels(batch);
            }
        }
        return added;
    }

    size_t addVoxels(const std::vector<VoxelBatch>& batches) {
        constexpr size_t PART = 1 << 15;
        std::vector<std::pair<uint32_t, size_t>> parts;
        std::vector<std::vector<BatchTarget>> targets(batches.size());
        std::vector<std::vector<uint32_t>> left;
        size_t added = 0;
        {
            TreeUse use(gate_);
            std::lock_guard<std::mutex> lock(writerMutex_);
            std::vector<BrickPlace_<T>> objects;
            for (uint32_t b = 0; b < batches.size(); ++b) {
                for (const VoxelBatch::Look& look : batches[b].looks) targets[b].push_back(batchTarget(batches[b], look, objects));
                for (size_t from = 0; from < batches[b].voxels.size(); from += PART) parts.push_back({b, from});
            }
            left.resize(parts.size());
            std::vector<std::array<std::vector<BatchVoxel>, BATCH_SHARDS>> sorted(parts.size());
            #pragma omp parallel for schedule(dynamic, 1)
            for (size_t p = 0; p < parts.size(); ++p) {
                const VoxelBatch& batch = batches[parts[p].first];
                sortBatch(batch, targets[parts[p].first], objects, parts[p].second, std::min(batch.voxels.size(), parts[p].second + PART), sorted[p], left[p]);
            }
            if (offloadedNodes_ > 0) loadForBatch(sorted, objects);
            std::vector<BatchShard> shards(BATCH_SHARDS);
            #pragma omp parallel for schedule(dynamic, 1)
            for (int s = 0; s < BATCH_SHARDS; ++s) fillShard(sorted, objects, s, shards[s]);
            std::vector<uint32_t> places;
            for (BatchShard& shard : shards) added += listShard(shard, objects, left, places);
            insertPlaces(places);
        }
        if (memoryLimit_ > 0) {
            addedSinceRoom_ += added;
            makeRoom();
        }
        for (size_t p = 0; p < parts.size(); ++p) {
            const VoxelBatch& batch = batches[parts[p].first];
            std::sort(left[p].begin(), left[p].end());
            for (uint32_t i : left[p]) {
                const VoxelBatch::Voxel& v = batch.voxels[parts[p].second + i];
                const VoxelBatch::Look& look = batch.looks[v.look];
                added += addVoxel(v.at, look.objectId, look.size, look.mat);
            }
        }
        return added;
    }

    ///@brief Filled or hollow axis-aligned box from a voxel lattice.
    ///@param dims Full extents in world units.
    int insertCube(const ExactPosition& center, const Vec3& dims, float voxel, Vec3 color,
                   int objectId = -1, bool hollow = false,
                   BodyType bType = BodyType::STATIC, float mass = 1.0f) {
        if (voxel <= 0.0f) return -1;
        auto obj = getOrCreateObject(objectId);
        int id = obj->id;
        obj->setCenter(center);
        Vec3 half = dims * 0.5f;
        int nx = std::max(1, (int)std::round(dims.x() / voxel));
        int ny = std::max(1, (int)std::round(dims.y() / voxel));
        int nz = std::max(1, (int)std::round(dims.z() / voxel));
        for (int i = 0; i < nx; ++i)
        for (int j = 0; j < ny; ++j)
        for (int k = 0; k < nz; ++k) {
            if (hollow && i > 0 && i < nx - 1 && j > 0 && j < ny - 1 && k > 0 && k < nz - 1)
                continue;
            const ExactPosition p = center - half + Vec3((i + 0.5f) * voxel, (j + 0.5f) * voxel, (k + 0.5f) * voxel);
            addVoxel(p, id, color, voxel, bType, mass);
        }
        return id;
    }

    ///@brief Filled or hollow sphere from a voxel lattice.
    ///@param shellThickness Hollow shell thickness, defaults to one voxel.
    int insertSphere(const ExactPosition& center, float radius, float voxel, Vec3 color,
                     int objectId = -1, bool hollow = false, float shellThickness = -1.0f,
                     BodyType bType = BodyType::STATIC, float mass = 1.0f) {
        if (voxel <= 0.0f || radius <= 0.0f) return -1;
        if (shellThickness <= 0.0f) shellThickness = voxel;
        auto obj = getOrCreateObject(objectId);
        int id = obj->id;
        obj->setCenter(center);
        int n = std::max(1, (int)std::round(radius / voxel));
        float r2 = radius * radius;
        float inner = radius - shellThickness;
        float inner2 = inner * inner;
        for (int i = -n; i <= n; ++i)
        for (int j = -n; j <= n; ++j)
        for (int k = -n; k <= n; ++k) {
            Vec3 off(i * voxel, j * voxel, k * voxel);
            float d2 = off.squaredNorm();
            if (d2 > r2) continue;
            if (hollow && inner > 0.0f && d2 < inner2) continue;
            addVoxel(center + off, id, color, voxel, bType, mass);
        }
        return id;
    }

    ///@brief Square-based pyramid from stacked voxel layers.
    ///@param hollow Keeps only the outer shell of each layer.
    int insertPyramid(const ExactPosition& center, float baseSize, float height, float voxel,
                      Vec3 color, int objectId = -1, bool hollow = false,
                      BodyType bType = BodyType::STATIC, float mass = 1.0f) {
        if (voxel <= 0.0f || height <= 0.0f) return -1;
        auto obj = getOrCreateObject(objectId);
        int id = obj->id;
        obj->setCenter(center);
        int layers = std::max(1, (int)std::round(height / voxel));
        for (int ly = 0; ly < layers; ++ly) {
            float t = (float)ly / (float)layers;
            float layerSize = baseSize * (1.0f - t);
            int n = std::max(1, (int)std::round(layerSize / voxel));
            float half = layerSize * 0.5f;
            float y = -height * 0.5f + (ly + 0.5f) * voxel;
            for (int i = 0; i < n; ++i)
            for (int k = 0; k < n; ++k) {
                if (hollow && i > 0 && i < n - 1 && k > 0 && k < n - 1 && ly != 0)
                    continue;
                float x = -half + (i + 0.5f) * voxel;
                float z = -half + (k + 0.5f) * voxel;
                addVoxel(center + Vec3(x, y, z), id, color, voxel, bType, mass);
            }
        }
        return id;
    }

    ///@brief Filled or hollow cylinder along the Y axis.
    ///@param shellThickness Wall thickness for the hollow variant, defaults to one voxel.
    int insertCylinder(const ExactPosition& center, float radius, float height, float voxel,
                       Vec3 color, int objectId = -1, bool hollow = false,
                       float shellThickness = -1.0f,
                       BodyType bType = BodyType::STATIC, float mass = 1.0f) {
        if (voxel <= 0.0f || radius <= 0.0f || height <= 0.0f) return -1;
        if (shellThickness <= 0.0f) shellThickness = voxel;
        auto obj = getOrCreateObject(objectId);
        int id = obj->id;
        obj->setCenter(center);
        int nr = std::max(1, (int)std::round(radius / voxel));
        int nh = std::max(1, (int)std::round(height / voxel));
        float r2 = radius * radius;
        float inner = radius - shellThickness;
        float inner2 = inner * inner;
        for (int j = 0; j < nh; ++j) {
            float y = -height * 0.5f + (j + 0.5f) * voxel;
            for (int i = -nr; i <= nr; ++i)
            for (int k = -nr; k <= nr; ++k) {
                float dx = i * voxel, dz = k * voxel;
                float d2 = dx * dx + dz * dz;
                if (d2 > r2) continue;
                if (hollow && inner > 0.0f && d2 < inner2) continue;
                addVoxel(center + Vec3(dx, y, dz), id, color, voxel, bType, mass);
            }
        }
        return id;
    }

    ///@brief Filled or hollow box using a full material spec.
    int insertCube(const ExactPosition& center, const Vec3& dims, float voxel, const VoxelMat& mat,
                   int objectId = -1, bool hollow = false) {
        if (voxel <= 0.0f) return -1;
        auto obj = getOrCreateObject(objectId);
        int id = obj->id;
        obj->setCenter(center);
        Vec3 half = dims * 0.5f;
        int nx = std::max(1, (int)std::round(dims.x() / voxel));
        int ny = std::max(1, (int)std::round(dims.y() / voxel));
        int nz = std::max(1, (int)std::round(dims.z() / voxel));
        for (int i = 0; i < nx; ++i)
        for (int j = 0; j < ny; ++j)
        for (int k = 0; k < nz; ++k) {
            if (hollow && i > 0 && i < nx - 1 && j > 0 && j < ny - 1 && k > 0 && k < nz - 1) continue;
            const ExactPosition p = center - half + Vec3((i + 0.5f) * voxel, (j + 0.5f) * voxel, (k + 0.5f) * voxel);
            addVoxel(p, id, voxel, mat);
        }
        return id;
    }

    ///@brief Filled or hollow sphere using a full material spec.
    int insertSphere(const ExactPosition& center, float radius, float voxel, const VoxelMat& mat,
                     int objectId = -1, bool hollow = false, float shellThickness = -1.0f) {
        if (voxel <= 0.0f || radius <= 0.0f) return -1;
        if (shellThickness <= 0.0f) shellThickness = voxel;
        auto obj = getOrCreateObject(objectId);
        int id = obj->id;
        obj->setCenter(center);
        int n = std::max(1, (int)std::round(radius / voxel));
        float r2 = radius * radius;
        float inner = radius - shellThickness;
        float inner2 = inner * inner;
        for (int i = -n; i <= n; ++i)
        for (int j = -n; j <= n; ++j)
        for (int k = -n; k <= n; ++k) {
            Vec3 off(i * voxel, j * voxel, k * voxel);
            float d2 = off.squaredNorm();
            if (d2 > r2) continue;
            if (hollow && inner > 0.0f && d2 < inner2) continue;
            addVoxel(center + off, id, voxel, mat);
        }
        return id;
    }

    ///@brief Square-based pyramid using a full material spec.
    int insertPyramid(const ExactPosition& center, float baseSize, float height, float voxel, const VoxelMat& mat,
                      int objectId = -1, bool hollow = false) {
        if (voxel <= 0.0f || height <= 0.0f) return -1;
        auto obj = getOrCreateObject(objectId);
        int id = obj->id;
        obj->setCenter(center);
        int layers = std::max(1, (int)std::round(height / voxel));
        for (int ly = 0; ly < layers; ++ly) {
            float t = (float)ly / (float)layers;
            float layerSize = baseSize * (1.0f - t);
            int n = std::max(1, (int)std::round(layerSize / voxel));
            float half = layerSize * 0.5f;
            float y = -height * 0.5f + (ly + 0.5f) * voxel;
            for (int i = 0; i < n; ++i)
            for (int k = 0; k < n; ++k) {
                if (hollow && i > 0 && i < n - 1 && k > 0 && k < n - 1 && ly != 0) continue;
                float x = -half + (i + 0.5f) * voxel;
                float z = -half + (k + 0.5f) * voxel;
                addVoxel(center + Vec3(x, y, z), id, voxel, mat);
            }
        }
        return id;
    }

    ///@brief Filled or hollow cylinder using a full material spec.
    int insertCylinder(const ExactPosition& center, float radius, float height, float voxel, const VoxelMat& mat,
                       int objectId = -1, bool hollow = false, float shellThickness = -1.0f) {
        if (voxel <= 0.0f || radius <= 0.0f || height <= 0.0f) return -1;
        if (shellThickness <= 0.0f) shellThickness = voxel;
        auto obj = getOrCreateObject(objectId);
        int id = obj->id;
        obj->setCenter(center);
        int nr = std::max(1, (int)std::round(radius / voxel));
        int nh = std::max(1, (int)std::round(height / voxel));
        float r2 = radius * radius;
        float inner = radius - shellThickness;
        float inner2 = inner * inner;
        for (int j = 0; j < nh; ++j) {
            float y = -height * 0.5f + (j + 0.5f) * voxel;
            for (int i = -nr; i <= nr; ++i)
            for (int k = -nr; k <= nr; ++k) {
                float dx = i * voxel, dz = k * voxel;
                float d2 = dx * dx + dz * dz;
                if (d2 > r2) continue;
                if (hollow && inner > 0.0f && d2 < inner2) continue;
                addVoxel(center + Vec3(dx, y, dz), id, voxel, mat);
            }
        }
        return id;
    }

    ///@brief Extracts a registered rendering ID profile mapped from coordinates specific location index
    ///@param pos The 3D location to search for component
    ///@param tolerance Permissive distance allowance bounding precise location
    ///@return Valid material mapping index array offset or -1 on invalid block
    int getRenderMaterialIndex(const ExactPosition& pos, float tolerance = 0.0001f) {
        auto pt = find(pos, -2, tolerance);
        if (!pt) return -1;
        return pt->renderMatIdx;
    }

    int getPhysicsMaterialIndex(const ExactPosition& pos, float tolerance = 0.0001f) {
        auto pt = find(pos, -2, tolerance);
        if (!pt) return -1;
        return pt->physMatIdx;
    }
    
    void collectObjectRecursive(uint32_t idx, const WorldBox& bounds, int id, std::vector<std::shared_ptr<NodeData>>& results, bool inactive = false) {
        const OctreeNode* node = nodeAt(idx);
        if (!node || !node->bounds().intersects(bounds)) return;
        ensureLoaded(idx, false);
        node = nodeAt(idx);
        for (const std::shared_ptr<NodeData>& pt : pointsView(idx))
            if (pt && pt->objectId() == id && (inactive || pt->isActive())) results.push_back(pt);
        if (node->isLeaf()) return;
        for (int i = 0; i < 8; ++i)
            if (node->hasChild(i)) collectObjectRecursive(node->firstChild + i, bounds, id, results, inactive);
    }

    ///@brief Lists an object's voxels, all in the tree so they can be changed
    ///@return A node with all of them below it
    uint32_t collectNodesByObjectId(int id, std::vector<std::shared_ptr<NodeData>>& results, bool inactive = false) {
        TreeUse use(gate_);
        auto obj = getObject(id);
        if (!obj) return INVALID_IDX;

        WorldBox bounds;
        {
            s_lock lock(obj->objMutex);
            bounds = obj->extent;
        }
        if (bounds.isEmpty()) return INVALID_IDX;
        takeOutObject(id);
        obj->inUse.store(true, std::memory_order_relaxed);
        const uint32_t commonNode = markCommonNode(bounds);
        collectObjectRecursive(commonNode, bounds, id, results, inactive);
        return commonNode;
    }

    bool updateRenderMaterial(int objectId, uint32_t index, const RenderMaterial& mat) {
        TreeUse use(gate_);
        const std::shared_ptr<GridObject> obj = getObject(objectId);
        if (!obj) return false;
        const uint32_t glowed = obj->getRenderMaterial(uint8_t(index)).chromaticity;
        if ((mat.chromaticity | glowed) != 0u) loadObject(objectId);
        {
            u_lock lock(obj->objMutex);
            if (index >= obj->renderMaterials.size()) return false;
            if (std::find(obj->spareMaterials.begin(), obj->spareMaterials.end(), index) != obj->spareMaterials.end()) return false;
            obj->renderMatMap.erase(obj->renderMaterials[index]);
            obj->renderMaterials[index] = mat;
            obj->renderMatMap[mat] = uint8_t(index);
        }
        if (root_ != INVALID_IDX && !obj->extent.isEmpty()) invalidateNodeLODRecursive(root_, obj->extent);
        writer_ = BrickWriter();
        const std::unordered_map<int, BrickObject>::const_iterator of = brickWorld_.objects.find(objectId);
        const bool inBricks = of != brickWorld_.objects.end() && (of->second.blends() || (glowed == 0u) != (mat.chromaticity == 0u));
        changeLook(*obj, inBricks);
        return true;
    }
    
    bool updatePhysicsMaterial(int objectId, uint16_t index, const PhysicsMaterial_& pmat) {
        auto obj = getObject(objectId);
        if (!obj) return false;
        {
            u_lock lock(obj->objMutex);
            if (index >= obj->physicsMaterials.size()) return false;
            obj->physicsMatMap.erase(obj->physicsMaterials[index]);
            obj->physicsMaterials[index] = pmat;
            obj->physicsMatMap[pmat] = index;
        }
        writer_ = BrickWriter();
        markPhysicsCollidersDirty();
        return true;
    }

    bool staysInWorld(const GridObject& object, const std::vector<std::shared_ptr<NodeData>>& nodes, const BrickObject* bricks,
                      const Eigen::Quaternionf& by, const Eigen::Vector3d& pivot, const WorldPoint& shift) const {
        const Eigen::AlignedBox3d world(worldMeters(limits_.min()), worldMeters(limits_.max()));
        const Eigen::Quaterniond turn = by.cast<double>().normalized();
        const Eigen::Vector3d move = worldMeters(shift);
        for (const std::shared_ptr<NodeData>& n : nodes)
            if (!world.contains(pivot + turn * (object.toWorld(n->local) - pivot) + move)) return false;
        if (!bricks) return true;
        for (const Brick& b : bricks->bricks) {
            if (b.place == INVALID_IDX) continue;
            const Eigen::Vector3d middle = pivot + turn * (object.toWorld(bricks->latticeCenter(BrickObject::firstCell(b.key) + Eigen::Vector3i::Constant(BRICK_DIM / 2))) - pivot) + move;
            const Eigen::Vector3d reach = Eigen::Vector3d::Constant(double(bricks->voxelSize) * BRICK_DIM);
            if (world.contains(Eigen::AlignedBox3d(middle - reach, middle + reach))) continue;
            for (int w = 0; w < BRICK_OCC_WORDS; ++w)
                for (uint64_t bits = b.compacted(w); bits != 0u; bits &= bits - 1u)
                    if (!world.contains(pivot + turn * (object.toWorld(bricks->voxelMiddle(b, w * 64 + std::countr_zero(bits))) - pivot) + move)) return false;
        }
        return true;
    }

    bool placeObject(int objectId, const Eigen::Quaternionf& by, const Eigen::Vector3d& pivot, const WorldPoint& shift) {
        TreeUse use(gate_);
        const std::shared_ptr<GridObject> obj = getObject(objectId);
        if (root_ == INVALID_IDX || !obj || obj->extent.isEmpty()) return false;
        loadObject(objectId);
        std::vector<std::shared_ptr<NodeData>> nodes;
        const uint32_t start = markCommonNode(obj->extent);
        collectObjectRecursive(start, obj->extent, objectId, nodes, true);
        const std::unordered_map<int, BrickObject>::iterator of = brickWorld_.objects.find(objectId);
        BrickObject* bricks = of == brickWorld_.objects.end() ? nullptr : &of->second;
        if ((nodes.empty() && !bricks) || !staysInWorld(*obj, nodes, bricks, by, pivot, shift)) return false;
        obj->turnedAt = std::chrono::steady_clock::now();
        obj->moves = obj->moves || by.vec().isZero(0.0f);
        if (!nodes.empty()) removeObjectBatchRecursive(start, objectId);
        if (bricks) turnBricks(*obj, *bricks, by, pivot, shift);
        else moveFrame(*obj, by, pivot, shift);
        for (const std::shared_ptr<NodeData>& n : nodes) insertRecursive(root_, n);
        u_lock lock(obj->objMutex);
        if (!bricks) obj->extent.setEmpty();
        if (!nodes.empty()) obj->extent.extend(getNodesBounds(nodes));
        return true;
    }

    bool rotateObject(int objectId, const Eigen::Matrix3f& rotation, const ExactPosition& pivot) {
        const Eigen::Quaternionf by(rotation);
        if (by.vec().isZero(0.0f)) return getObject(objectId) != nullptr;
        return placeObject(objectId, by, pivot.exact(), WorldPoint::Zero());
    }

    bool moveObject(int objectId, const Vec3& by) {
        return placeObject(objectId, Eigen::Quaternionf::Identity(), Eigen::Vector3d::Zero(), worldPoint(by.cast<double>()));
    }

    bool rotateObjectCenter(int objectId, const Eigen::Matrix3f& rotation) {
        auto obj = getObject(objectId);
        if (!obj) return false;
        return rotateObject(objectId, rotation, obj->toWorld(obj->center));
    }

    bool subdivideObject(int objectId) {
        TreeUse use(gate_);
        if (root_ == INVALID_IDX) return false;
        std::vector<std::shared_ptr<NodeData>> nodes;
        const uint32_t oldStart = collectNodesByObjectId(objectId, nodes, true);
        if (nodes.empty()) return false;
        const std::shared_ptr<GridObject> object = getObject(objectId);

        size -= removeObjectBatchRecursive(oldStart, objectId);
        object->forgetVoxelSizes();

        std::vector<std::shared_ptr<NodeData>> children;
        children.reserve(nodes.size() * 8);
        for (const std::shared_ptr<NodeData>& n : nodes) {
            const float offset = n->size * 0.25f;
            clearBondsOf(n);
            for (int i = 0; i < 8; ++i) {
                const std::shared_ptr<NodeData> child = std::make_shared<NodeData>(*n);
                child->local += Vec3((i & 1) ? offset : -offset, (i & 2) ? offset : -offset, (i & 4) ? offset : -offset);
                child->size = n->size * 0.5f;
                if (!child->physics.empty()) {
                    child->physics->bondHead = INVALID_IDX;
                    child->physics->bondsBuilt = false;
                }
                if (!insertRecursive(root_, child)) continue;
                object->noteVoxel(*child);
                children.push_back(child);
            }
        }
        size += children.size();
        for (const std::shared_ptr<NodeData>& child : children) {
            const BodyType type = object->getPhysicsMaterial(child->physMatIdx).type;
            if (type == BodyType::STATIC) continue;
            {
                std::lock_guard<std::mutex> lock(physicsMutex_);
                activePhysicsNodes_.push_back(child);
            }
            if (type == BodyType::RIGID) bondRigidVoxel(child);
        }
        remakeBricks(*object, children);
        return true;
    }

    bool smoothObject(int objectId) {
        TreeUse use(gate_);
        if (!subdivideObject(objectId)) return false;

        std::vector<std::shared_ptr<NodeData>> nodes;
        collectNodesByObjectId(objectId, nodes);

        std::vector<std::shared_ptr<NodeData>> toRemove;
        
        for (auto& n : nodes) {
            int exposedFaces = 0;
            float step = n->size;
            const std::array<Vec3, 6> dirs = {
                Vec3(1, 0, 0), Vec3(-1, 0, 0),
                Vec3(0, 1, 0), Vec3(0, -1, 0),
                Vec3(0, 0, 1), Vec3(0, 0, -1)
            };
            
            for (const auto& dir : dirs) {
                auto neighbor = find(n->position() + n->object->fromOrigin(dir * step), objectId, step * 0.25f);
                if (!neighbor || !neighbor->isActive() || neighbor->objectId() != objectId) {
                    exposedFaces++;
                }
            }
            
            if (exposedFaces >= 3) toRemove.push_back(n);
        }

        removeVoxels(toRemove);
        return true;
    }

    void queuedset(const T& data, const ExactPosition& pos, bool visible, Vec3 color, float size = 0.01f, bool active = true,
             int objectId = -1, float emittance = 0.0f, float roughness = 1.0f, float metallic = 0.0f, float transmission = 0.0f,
             float ior = 1.45f, Vec3 absorp = Vec3::Zero(),
             BodyType bType = BodyType::STATIC, float mass = 1.0f) {
        enqueueTask([this, data, pos, visible, color, size, active, objectId, emittance, roughness, metallic, transmission, ior, absorp, bType, mass]() {
            if (!inGrid(pos)) {
                return;
            }
            auto obj = getOrCreateObject(objectId);
            obj->placeNear(pos);
            RenderMaterial mat(emittance, roughness, metallic, ior, absorp);
            if (!obj->hasRoomFor(mat)) freeUnused(*obj);
            const uint8_t rIdx = obj->getOrAddRenderMaterial(mat);
            
            PhysicsMaterial_ pmat{bType, mass};
            uint16_t pIdx = obj->getOrAddPhysicsMaterial(pmat);

            Eigen::Vector4f color4(color.x(), color.y(), color.z(), std::clamp(1.0f - transmission, 0.0f, 1.0f));
            auto pointData = std::make_shared<NodeData>(data, obj.get(), pos, visible, color4, size, active, rIdx, pIdx, bType == BodyType::STATIC);
            
            if (insertRecursive(root_, pointData)) {
                this->size++;
                obj->noteVoxel(*pointData);
                if (bType != BodyType::STATIC) {
                    std::lock_guard<std::mutex> lock(physicsMutex_);
                    activePhysicsNodes_.push_back(pointData);
                }
                if (bType == BodyType::RIGID) {
                    bondRigidVoxel(pointData);
                }
            }
        });
    }

    void updateStreaming(const Camera& cam) {
        constexpr float JUMP = 50.0f;
        const std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now();
        const bool fit = memoryLimit_ > 0 && now >= nextFit_;
        if (streamedFrom_.allFinite() && (cam.origin - streamedFrom_).norm() > JUMP) cameraJumped_ = true;
        if (!fit && !offloadsLeft_ && (cam.origin - streamedFrom_).norm() < 1.0f) return;
        if (streamingQueued_.exchange(true, std::memory_order_acquire)) return;
        if (fit) nextFit_ = now + FIT_MEMORY_EVERY;
        streamedFrom_ = cam.origin;
        Vec3 camPos = cam.origin;
        Vec3 camDir = cam.direction.normalized();
        enqueueTask([this, camPos, camDir, fit]() {
            if (root_ != INVALID_IDX && lodVoxels_) {
                updateStreamingRecursive(root_, camPos, camDir);
            } else if (root_ != INVALID_IDX) {
                if (fit && !offloadsLeft_) fitMemory(camPos);
                loadNear(camPos);
                int left = OFFLOADS_PER_TURN;
                offloadFar(root_, Eigen::AlignedBox3f(camPos), keepDistance_, &left);
                offloadsLeft_ = left == 0;
            }
            streamingQueued_.store(false, std::memory_order_release);
        });
    }

    template<typename V>
    static void writeAll(std::ostream& out, const std::vector<V>& all) {
        writeVal(out, all.size());
        for (const V& v : all) writeVal(out, v);
    }

    template<typename V>
    static void readAll(std::istream& in, std::vector<V>& all) {
        size_t count = 0;
        readVal(in, count);
        for (size_t i = 0; i < count && in; ++i) readVal(in, all.emplace_back());
    }

    static constexpr std::array<uint32_t, 5> SAVED_SIZES{sizeof(PaletteEntry), sizeof(RenderMaterial), sizeof(PhysicsMaterial_), sizeof(GPURenderData), sizeof(BrickKey)};

    static void writeBrickObject(std::ostream& out, const BrickObject& obj) {
        writeVal(out, obj.objectId);
        writeVal(out, obj.voxelSize);
        writeVal(out, obj.originSet);
        writeVal(out, obj.base);
        writeVal(out, obj.origin);
        writeVal(out, obj.start);
        writeVal(out, obj.keyMin);
        writeVal(out, obj.keyMax);
        writeVal(out, obj.compacted);
        writeAll(out, obj.palette);
        writeAll(out, obj.storedColors);
    }

    void readBrickObject(std::istream& in) {
        int id = 0;
        float size = 0.0f;
        readVal(in, id);
        readVal(in, size);
        brickWorld_.objectPitch[id] = size;
        BrickObject& obj = brickWorld_.object(id);
        const std::shared_ptr<GridObject> object = getOrCreateObject(id);
        readVal(in, obj.originSet);
        readVal(in, obj.base);
        readVal(in, obj.origin);
        readVal(in, obj.start);
        const Eigen::Vector3d own = obj.origin.template cast<double>() - obj.base.template cast<double>() * double(size), origin = worldMeters(object->origin);
        object->moves = !object->turned() && (obj.start - own).norm() < (obj.start - own - origin).norm();
        copyObject(*object, obj);
        readVal(in, obj.keyMin);
        readVal(in, obj.keyMax);
        readVal(in, obj.compacted);
        obj.voxelCount = obj.compacted;
        obj.palette.clear();
        readAll(in, obj.palette);
        readAll(in, obj.storedColors);
        for (size_t i = 1; i < obj.palette.size(); ++i) {
            if (obj.palette[i] == PaletteEntry{}) obj.spareColors.push_back(uint8_t(i));
            else obj.paletteLookup.emplace(obj.palette[i], uint8_t(i));
        }
    }

    void writeRegion(std::ostream& out, const std::array<int, 4>& place, const std::string& data) const {
        const std::vector<std::pair<int, BrickKey>>& parts = storedRegions_.at(place);
        writeVal(out, place);
        writeVal(out, nodeAt(nodeAtPlace({WorldPoint(place[0], place[1], place[2]), uint8_t(place[3]), false}))->overhang);
        writeVal(out, parts.size());
        for (const auto& [object, key] : parts) {
            writeVal(out, object);
            writeVal(out, key);
        }
        const std::map<std::array<int, 4>, std::vector<GPURenderData>>::const_iterator lights = storedLights_.find(place);
        writeAll(out, lights == storedLights_.end() ? std::vector<GPURenderData>() : lights->second);
        writeVal(out, data.size());
        out.write(data.data(), data.size());
    }

    void writeRegions(std::ostream& out) {
        constexpr int BLOCK_LEVELS = 3;
        writeVal(out, compactedCount_);
        writeVal(out, brickWorld_.voxelSize);
        writeVal(out, brickWorld_.objects.size());
        for (const std::pair<const int, BrickObject>& o : brickWorld_.objects) writeBrickObject(out, o.second);
        writeVal(out, storedRegions_.size());
        std::map<std::array<int, 4>, std::vector<std::array<int, 4>>> byPlace;
        for (const auto& [place, parts] : storedRegions_) {
            const int shift = std::min(place[3] + BLOCK_LEVELS, 31);
            byPlace[{place[0] >> shift, place[1] >> shift, place[2] >> shift, place[3]}].push_back(place);
        }
        std::vector<std::vector<std::array<int, 4>>> blocks;
        for (std::pair<const std::array<int, 4>, std::vector<std::array<int, 4>>>& b : byPlace) blocks.push_back(std::move(b.second));
        size_t before = 0, after = 0;
        #pragma omp parallel for schedule(dynamic, 1) reduction(+ : before)
        for (size_t b = 0; b < blocks.size(); ++b) {
            const std::vector<std::string> packed = packSmall(blocks[b], before);
            #pragma omp critical(savedRegions)
            for (size_t i = 0; i < packed.size(); ++i) {
                writeRegion(out, blocks[b][i], packed[i]);
                after += packed[i].size();
            }
        }
        savedBytes_ = {before, after};
        std::vector<std::shared_ptr<NodeData>> points;
        std::vector<uint32_t> places;
        contentsOf(root_, points, places);
        const std::string bricks = writeBricks(places);
        out.write(bricks.data(), bricks.size());
        writeVoxels(out, points);
    }

    void readRegions(std::istream& in) {
        readVal(in, compactedCount_);
        readVal(in, brickWorld_.voxelSize);
        size_t objects = 0, regions = 0;
        readVal(in, objects);
        for (size_t i = 0; i < objects && in; ++i) readBrickObject(in);
        readVal(in, regions);
        for (size_t i = 0; i < regions && in; ++i) {
            std::array<int, 4> place;
            float overhang = 0.0f;
            size_t parts = 0, bytes = 0;
            readVal(in, place);
            readVal(in, overhang);
            readVal(in, parts);
            std::vector<std::pair<int, BrickKey>>& stored = storedRegions_[place];
            for (size_t p = 0; p < parts && in; ++p) {
                std::pair<int, BrickKey>& part = stored.emplace_back();
                readVal(in, part.first);
                readVal(in, part.second);
            }
            std::vector<GPURenderData> lights;
            readAll(in, lights);
            if (!lights.empty()) storedLights_[place] = std::move(lights);
            readVal(in, bytes);
            std::string data(bytes, 0);
            in.read(data.data(), bytes);
            storePacked(place, std::move(data));
            const uint32_t idx = makeNode(WorldPoint(place[0], place[1], place[2]), uint8_t(place[3]), overhang);
            nodeAt(idx)->setLoaded(false);
            nodeAt(idx)->setDirty(false);
            ++offloadedNodes_;
        }
        readBricks(in, false, false);
        for (const std::shared_ptr<NodeData>& pt : readVoxels(in)) insertRecursive(root_, pt);
    }

    bool save(const std::string& filename) {
        TreeChange change(gate_);
        if (root_ == INVALID_IDX) return false;
        packBeyond(Eigen::AlignedBox3f(Vec3(Vec3::Zero())), -1.0f);

        std::ofstream out(filename, std::ios::binary);
        if (!out) return false;

        uint32_t magic = 0x79676733;
        writeVal(out, magic);
        writeVal(out, SAVED_SIZES);
        writeVal(out, maxPointsPerNode);
        writeVal(out, size.load());
        writeVal(out, regionTargetPoints_);
        
        writeVec3(out, skylight_);
        writeVec3(out, backgroundColor_);
        
        writeVal(out, limits_);

        {
            s_lock lock(objectsMutex_);
            uint32_t numObjects = objects_.size();
            writeVal(out, numObjects);
            for (const auto& pair : objects_) {
                writeVal(out, pair.first);
                auto obj = pair.second;
                
                s_lock objLock(obj->objMutex);
                writeVal(out, obj->objectFlags);
                writeVal(out, obj->splitPolicy);
                writeVec3(out, obj->center);
                writeVal(out, obj->origin);
                writeVal(out, obj->turn.coeffs());
                
                const uint32_t numRMat = uint32_t(obj->renderMaterials.size());
                writeVal(out, numRMat);
                for (const RenderMaterial& mat : obj->renderMaterials) writeVal(out, mat);

                uint32_t numPMat = obj->physicsMaterials.size();
                writeVal(out, numPMat);
                for (const auto& pmat : obj->physicsMaterials) {
                    writeVal(out, pmat);
                }
                writeVal(out, obj->extent);
                writeVal(out, obj->noise);
                writeVal(out, obj->materialNoise);
                writeVal(out, obj->smallestVoxel.load());
            }
        }

        writeRegions(out);
        {
            s_lock lock(objectsMutex_);
            for (const auto& [id, object] : objects_) {
                writeVal(out, id);
                writeVal(out, object->effects);
                writeVal(out, object->grain);
            }
        }
        if (!out.flush()) return false;
        out.close();
        std::cout << "successfully saved grid to " << filename << std::endl;
        return true;
    }

    bool load(const std::string& filename) {
        TreeChange change(gate_);
        std::ifstream in(filename, std::ios::binary);
        if (!in) return false;

        uint32_t magic;
        readVal(in, magic);
        if (magic != 0x79676733) {
            std::cerr << "Invalid Octree file format" << std::endl;
            return false;
        }
        std::array<uint32_t, 5> sizes{};
        readVal(in, sizes);
        if (sizes != SAVED_SIZES) {
            std::cerr << filename << " could not load" << std::endl;
            return false;
        }

        readVal(in, maxPointsPerNode);
        size_t count = 0;
        readVal(in, count);
        size = count;
        readVal(in, regionTargetPoints_);
        
        readVec3(in, skylight_);
        readVec3(in, backgroundColor_);

        readVal(in, limits_);

        {
            u_lock lock(objectsMutex_);
            for (const auto& kv : objects_) removedObjects_.push_back(kv.second);
            objects_.clear();
            uint32_t numObjects = 0;
            readVal(in, numObjects);
            for (uint32_t i = 0; i < numObjects; ++i) {
                int id;
                readVal(in, id);
                auto obj = std::make_shared<GridObject>(id);
                obj->placed.store(true);
                readVal(in, obj->objectFlags);
                readVal(in, obj->splitPolicy);
                readVec3(in, obj->center);
                readVal(in, obj->origin);
                readVal(in, obj->turn.coeffs());
                
                uint32_t numRMat = 0;
                readVal(in, numRMat);
                obj->renderMaterials.resize(numRMat);
                for (uint32_t j = 0; j < numRMat; ++j) {
                    readVal(in, obj->renderMaterials[j]);
                    obj->renderMatMap[obj->renderMaterials[j]] = uint8_t(j);
                }

                uint32_t numPMat;
                readVal(in, numPMat);
                obj->physicsMaterials.resize(numPMat);
                for (uint32_t j = 0; j < numPMat; ++j) {
                    readVal(in, obj->physicsMaterials[j]);
                    obj->physicsMatMap[obj->physicsMaterials[j]] = uint16_t(j);
                }
                readVal(in, obj->extent);
                readVal(in, obj->noise);
                readVal(in, obj->materialNoise);
                float smallest = 0.0f;
                readVal(in, smallest);
                obj->smallestVoxel.store(smallest);
                objects_[id] = obj;
            }
        }

        store_.clear();
        forgetBricks();
        root_ = store_.add(OctreeNode(worldMeters(limits_.min()), worldMeters(limits_.max())));
        readRegions(in);
        for (int id = 0; in.read(reinterpret_cast<char*>(&id), sizeof(id));) {
            const std::shared_ptr<GridObject> object = getOrCreateObject(id);
            readVal(in, object->effects);
            readVal(in, object->grain);
        }
        for (std::pair<const int, BrickObject>& o : brickWorld_.objects) copyObject(*getOrCreateObject(o.first), o.second);
        bricksDirty_ = true;

        in.close();
        std::cout << "successfully loaded grid from " << filename << std::endl;
        return true;
    }

    std::shared_ptr<NodeData> find(const ExactPosition& pos, int objectId = -2, float tolerance = EPSILON, uint32_t node = INVALID_IDX) {
        TreeUse use(gate_);
        const std::shared_ptr<NodeData> found = findRecursive(node == INVALID_IDX ? root_ : node, worldBox(pos, tolerance), pos, objectId, tolerance);
        return found ? found : findInBricks(pos, objectId, tolerance);
    }

    std::shared_ptr<NodeData> findwNode(const ExactPosition& pos, uint32_t node, int objectId = -2, float tolerance = EPSILON) {
        return find(pos, objectId, tolerance, node);
    }

    bool inGrid(const ExactPosition& pos) const {
        return pos.allFinite() && limits_.contains(worldPoint(pos.exact()));
    }

    bool takeAway(const std::shared_ptr<NodeData>& voxel) {
        if (!removeRecursive(root_, voxel->place(), voxel)) return false;
        size--;
        brickHideVoxel(*voxel, voxel->local);
        brickUncover(*voxel, voxel->local);
        voxel->object->noteVoxelRemoved(voxel->size);
        return true;
    }

    bool remove(const ExactPosition& pos, float tolerance = EPSILON, int objectId = -2) {
        TreeUse use(gate_);
        const std::shared_ptr<NodeData> pt = find(pos, objectId, tolerance);
        return pt && takeAway(pt);
    }

    size_t removeVoxels(const std::vector<std::shared_ptr<NodeData>>& voxels) {
        if (voxels.empty()) return 0;
        TreeUse use(gate_);
        const size_t removed = removeSpecificNodesBatchRecursive(markCommonNode(getNodesBounds(voxels)), {voxels.begin(), voxels.end()});
        size -= removed;
        for (const std::shared_ptr<NodeData>& voxel : voxels) {
            brickHideVoxel(*voxel, voxel->local);
            voxel->object->noteVoxelRemoved(voxel->size);
        }
        for (const std::shared_ptr<NodeData>& voxel : voxels) brickUncover(*voxel, voxel->local);
        return removed;
    }

    void clearPlace(const GridObject& object, const ExactPosition& pos, float voxelSize) {
        const float tolerance = voxelSize * SAME_PLACE;
        std::shared_ptr<NodeData> there = findRecursive(root_, worldBox(pos, tolerance), pos, object.id, tolerance);
        if (!there) {
            const std::unordered_map<int, BrickObject>::iterator of = brickWorld_.objects.find(object.id);
            if (of == brickWorld_.objects.end() || !of->second.originSet) return;
            const BrickObject& obj = of->second;
            const Vec3 local = object.toLocal(pos.exact());
            const Eigen::Vector3i cell = obj.toLattice(local);
            const uint32_t brick = obj.indexOf(BrickObject::keyOf(cell));
            if (brick == INVALID_IDX || (local - obj.latticeCenter(cell)).cwiseAbs().maxCoeff() > obj.voxelSize * SAME_PLACE) return;
            const Eigen::Vector3i in = cell - BrickObject::firstCell(obj.bricks[brick].key);
            const int i = Brick::idx(in.x(), in.y(), in.z());
            if (!obj.bricks[brick].isCompacted(i)) return;
            there = takeOut(obj.bricks[brick].place, i);
        }
        takeAway(there);
    }

    std::vector<std::shared_ptr<NodeData>> findInRadius(const ExactPosition& center, float radius, int objectid = -1) {
        TreeUse use(gate_);
        if (compactedCount_ > 0) {
            std::vector<uint32_t> places;
            bricksIn(root_, worldBox(center, radius), places);
            std::vector<int> voxels;
            for (uint32_t p : places) {
                const BrickPlace_<T> place = brickPlaces_[p];
                if (objectid >= 0 && place.object->id != objectid) continue;
                const Vec3 local = place.object->toLocal(center.exact());
                voxels.clear();
                voxelsNear(place, local, radius, voxels);
                for (int i : voxels)
                    if ((place.bricks->voxelMiddle(*place.get(), i) - local).squaredNorm() <= radius * radius) takeOut(p, i);
            }
        }
        std::vector<std::shared_ptr<NodeData>> results;
        searchNodeRecursive(root_, worldBox(center, radius), center, radius * radius, objectid, results);
        return results;
    }
    
    void makeObjectFluid(int objectId, float newMass, BodyType newType = BodyType::FLUID) {
        TreeUse use(gate_);
        std::vector<std::shared_ptr<NodeData>> nodes;
        collectNodesByObjectId(objectId, nodes);
        
        auto obj = getOrCreateObject(objectId);
        PhysicsMaterial_ pmat{newType, newMass};
        uint16_t newIdx = obj->getOrAddPhysicsMaterial(pmat);

        std::lock_guard<std::mutex> lock(physicsMutex_);
        for (auto& n : nodes) {
            PhysicsMaterial_ oldPmat = obj->getPhysicsMaterial(n->physMatIdx);
            if (oldPmat.type == BodyType::STATIC && newType != BodyType::STATIC) {
                activePhysicsNodes_.push_back(n);
            }
            n->physMatIdx = newIdx;
        }
        physicsCollidersDirty_.store(true);
    }

    void markPhysicsCollidersDirty() {
        physicsCollidersDirty_.store(true);
    }

    void setObjectSplitPolicy(int objectId, SplitPolicy policy) {
        auto obj = getOrCreateObject(objectId);
        u_lock lock(obj->objMutex);
        obj->splitPolicy = policy;
    }

    ///@brief Lists an object's voxels and keeps them in the tree from then on, so the list stays good
    std::vector<std::weak_ptr<NodeData>> getWeakNodesByObjectId(int objectId) {
        TreeUse use(gate_);
        std::vector<std::shared_ptr<NodeData>> nodes;
        if (const std::shared_ptr<GridObject> obj = getObject(objectId)) obj->keepInTree();
        if (root_ != INVALID_IDX) collectNodesByObjectId(objectId, nodes);
        std::vector<std::weak_ptr<NodeData>> weakNodes;
        weakNodes.reserve(nodes.size());
        for (auto& n : nodes) weakNodes.push_back(n);
        return weakNodes;
    }

    bool update(const ExactPosition& pos, const T& newData) {
        TreeUse use(gate_);
        auto pointData = find(pos);
        if (!pointData) return false;
        else pointData->data = newData;
        invalidateLODForPoint(pointData);
        return true;
    }

    void queuedupdate(const ExactPosition pos, const T newData) {
        enqueueTask([this, pos, newData]() {
            uint32_t node = root_;
            auto pointData = findwNode(pos, node, -2);
            if (!pointData) return;
            else {
                u_lock lock(store_.stripe(node));
                pointData->data = newData;
            }
            invalidateLODForPoint(pointData);
            return;
        });
    }

    bool update(const ExactPosition& oldPos, const ExactPosition& newPos, const T& newData, bool newVisible = true, 
                Vec3 newColor = Vec3(1.0f, 1.0f, 1.0f), float newSize = 0.01f, bool newActive = true,
                int newObjectId = -2, float newEmittance = -1.0f, float newRoughness = -1.0f, 
                float newMetallic = -1.0f, float newTransmission = -1.0f, float newIor = -1.0f, float tolerance = EPSILON) {
        TreeUse use(gate_);

        auto pointData = find(oldPos, -2, tolerance);
        if (!pointData) return false;

        const std::shared_ptr<GridObject> sizeRecord = getOrCreateObject(newObjectId != -2 ? newObjectId : pointData->objectId());
        const float oldSize = pointData->size;
        GridObject* const oldSizeRecord = pointData->object;
        
        removeRecursive(root_, pointData->place(), pointData);
        brickMoveVoxel(*pointData, pointData->local, false);
        
        pointData->data = newData;
        RenderMaterial mat = pointData->renderMaterial();
        sizeRecord->placeNear(newPos);
        pointData->object = sizeRecord.get();
        pointData->setPosition(newPos);
        pointData->setVisible(newVisible);
        
        if (newColor != Vec3(1.0f, 1.0f, 1.0f)) {
            pointData->setRgb(newColor);
        }
        if (newSize > 0) pointData->size = newSize;
        pointData->setActive(newActive);
        
        if (newEmittance >= 0) mat.chromaticity = packRGB9E5(Vec3::Constant(newEmittance));
        if (newRoughness >= 0) mat.roughness = newRoughness;
        if (newMetallic >= 0) mat.metallic = newMetallic;
        if (newTransmission >= 0) pointData->setOpacity(1.0f - newTransmission);
        if (newIor >= 0) sellmeierFromConstant(newIor, mat.sellB, mat.sellC);
        
        makeRoomFor(use, *sizeRecord, mat);
        pointData->renderMatIdx = sizeRecord->getOrAddRenderMaterial(mat);
        
        bool res = insertRecursive(root_, pointData);
        
        if(!res) {
            size--;
        }
        if (res) {
            sizeRecord->noteVoxel(*pointData);
            brickMoveVoxel(*pointData, pointData->local);
        }
        if (!res || sizeRecord.get() != oldSizeRecord || pointData->size != oldSize) {
            oldSizeRecord->noteVoxelRemoved(oldSize);
        }

        return res;
    }

    size_t moveVoxels(const std::vector<std::pair<std::shared_ptr<NodeData>, ExactPosition>>& moves) {
        TreeUse use(gate_);
        std::vector<Vec3> before;
        before.reserve(moves.size());
        for (const std::pair<std::shared_ptr<NodeData>, ExactPosition>& m : moves) {
            before.push_back(m.first->local);
            removeRecursive(root_, m.first->place(), m.first);
            brickHideVoxel(*m.first, m.first->local);
        }
        size_t kept = 0;
        for (const std::pair<std::shared_ptr<NodeData>, ExactPosition>& m : moves) {
            m.first->setPosition(m.second);
            if (!insertRecursive(root_, m.first)) {
                size--;
                continue;
            }
            m.first->object->growExtent(*m.first);
            brickShowVoxel(*m.first);
            ++kept;
        }
        for (size_t i = 0; i < moves.size(); ++i) brickUncover(*moves[i].first, before[i]);
        return kept;
    }

    bool move(const std::shared_ptr<NodeData>& voxel, const ExactPosition& newPos) {
        return voxel && moveVoxels({{voxel, newPos}}) == 1;
    }

    bool move(const ExactPosition& pos, const ExactPosition& newPos, int objectId = -2) {
        TreeUse use(gate_);
        return move(find(pos, objectId), newPos);
    }

    void queuedmove(const ExactPosition pos, const ExactPosition newPos) {
        enqueueTask([this, pos, newPos]() { move(pos, newPos); });
    }

    void queuedupdate(const ExactPosition pos, const ExactPosition newPos, const T newData) {
        enqueueTask([this, pos, newPos, newData]() {
            auto pointData = find(pos);
            if (!pointData) return;
            
            removeRecursive(root_, pointData->place(), pointData);
            
            auto newPointData = std::make_shared<NodeData>(*pointData);
            newPointData->setPosition(newPos);
            newPointData->data = newData;
            
            const bool res = insertRecursive(root_, newPointData);
            brickMoveVoxel(*newPointData, pointData->local, res);
            if (!res) {
                size--;
            }
        });
    }

    bool setObjectId(const ExactPosition& pos, int objectId, float tolerance = EPSILON) {
        TreeUse use(gate_);
        auto pointData = find(pos, -2, tolerance);
        if (!pointData) return false;
        GridObject* const oldSizeRecord = pointData->object;
        const std::shared_ptr<GridObject> sizeRecord = getOrCreateObject(objectId);
        sizeRecord->placeNear(pointData->position());
        brickMoveVoxel(*pointData, pointData->local, false);
        pointData->setObject(sizeRecord.get());
        sizeRecord->noteVoxel(*pointData);
        if (oldSizeRecord != sizeRecord.get()) oldSizeRecord->noteVoxelRemoved(pointData->size);
        invalidateLODForPoint(pointData);
        brickMoveVoxel(*pointData, pointData->local);
        return true;
    }

    bool updateData(const ExactPosition& pos, const T& newData, float tolerance = EPSILON) {
        TreeUse use(gate_);
        auto pointData = find(pos, -2, tolerance);
        if (!pointData) return false;
        pointData->data = newData;
        invalidateLODForPoint(pointData);
        return true;
    }

    bool setActive(const ExactPosition& pos, bool active, float tolerance = EPSILON) {
        TreeUse use(gate_);
        auto pointData = find(pos, -2, tolerance);
        if (!pointData) return false;
        pointData->setActive(active);
        brickRefreshVoxel(pointData);
        return true;
    }

    bool setVisible(const ExactPosition& pos, bool visible, float tolerance = EPSILON) {
        TreeUse use(gate_);
        auto pointData = find(pos, -2, tolerance);
        if (!pointData) return false;
        pointData->setVisible(visible);
        brickRefreshVoxel(pointData);
        return true;
    }

    bool setColor(const ExactPosition& pos, Vec3 color, float tolerance = EPSILON) {
        TreeUse use(gate_);
        auto pointData = find(pos, -2, tolerance);
        if (!pointData) return false;
        pointData->setRgb(color);
        brickRefreshVoxel(pointData);
        return true;
    }

    void queuedsetColor(const ExactPosition& pos, Vec3 color, float tolerance = EPSILON) {
        enqueueTask([this, pos, color, tolerance]() {
            uint32_t node = root_;
            auto pointData = findwNode(pos, node, -2, tolerance);
            if (!pointData) return;
            {
                u_lock lock(store_.stripe(node));
                pointData->setRgb(color);
            }
            brickRefreshVoxel(pointData);
            return;
        });
    }

    bool setEmittance(const ExactPosition& pos, float emittance, float tolerance = EPSILON) {
        return setEmittance(pos, Vec3::Constant(emittance), tolerance);
    }

    bool setEmittance(const ExactPosition& pos, const Vec3& chromaticity, float tolerance = EPSILON) {
        TreeUse use(gate_);
        auto pointData = find(pos, -2, tolerance);
        if (!pointData) return false;
        RenderMaterial mat = pointData->renderMaterial();
        mat.chromaticity = packRGB9E5(chromaticity);
        makeRoomFor(use, *pointData->object, mat);
        pointData->setMaterial(mat);
        brickRefreshVoxel(pointData);
        return true;
    }

    bool setIor(const ExactPosition& pos, float ior, float tolerance = EPSILON) {
        TreeUse use(gate_);
        auto pointData = find(pos, -2, tolerance);
        if (!pointData) return false;
        RenderMaterial mat = pointData->renderMaterial();
        sellmeierFromConstant(ior, mat.sellB, mat.sellC);
        makeRoomFor(use, *pointData->object, mat);
        pointData->setMaterial(mat);
        brickRefreshVoxel(pointData);
        return true;
    }

    bool setSellmeier(const ExactPosition& pos, const v3half& B, const v3half& C, float tolerance = EPSILON) {
        TreeUse use(gate_);
        auto pointData = find(pos, -2, tolerance);
        if (!pointData) return false;
        RenderMaterial mat = pointData->renderMaterial();
        mat.sellB = B;
        mat.sellC = C;
        makeRoomFor(use, *pointData->object, mat);
        pointData->setMaterial(mat);
        brickRefreshVoxel(pointData);
        return true;
    }

    bool setRoughness(const ExactPosition& pos, float roughness, float tolerance = EPSILON) {
        TreeUse use(gate_);
        auto pointData = find(pos, -2, tolerance);
        if (!pointData) return false;
        RenderMaterial mat = pointData->renderMaterial();
        mat.roughness = roughness;
        makeRoomFor(use, *pointData->object, mat);
        pointData->setMaterial(mat);
        brickRefreshVoxel(pointData);
        return true;
    }

    bool setMetallic(const ExactPosition& pos, float metallic, float tolerance = EPSILON) {
        TreeUse use(gate_);
        auto pointData = find(pos, -2, tolerance);
        if (!pointData) return false;
        RenderMaterial mat = pointData->renderMaterial();
        mat.metallic = metallic;
        makeRoomFor(use, *pointData->object, mat);
        pointData->setMaterial(mat);
        brickRefreshVoxel(pointData);
        return true;
    }

    bool setTransmission(const ExactPosition& pos, float transmission, float tolerance = EPSILON) {
        TreeUse use(gate_);
        auto pointData = find(pos, -2, tolerance);
        if (!pointData) return false;
        pointData->setOpacity(1.0f - transmission);
        brickRefreshVoxel(pointData);
        return true;
    }

    ///@param amount How round an object is shaded: 0 shows every voxel's faces, 1 only its overall shape
    void setObjectSmoothness(int objectId, float amount) {
        TreeUse use(gate_);
        const std::shared_ptr<GridObject> object = getOrCreateObject(objectId);
        object->setSmoothness(amount);
        changeLook(*object, true);
    }

    float objectSmoothness(int objectId) const {
        const std::shared_ptr<GridObject> obj = getObject(objectId);
        return obj ? obj->smoothness() : 0.0f;
    }

    ///@brief Varies an object's colors a little, all three channels together
    ///@param range How far each channel goes up and down, 0 to 1 of itself
    ///@param size Width of the variations, 0 for one voxel
    ///@param group Color group it applies to, -1 for all
    void setObjectNoise(int objectId, const Vec3& range, float size = 0.0f, int group = -1) {
        TreeUse use(gate_);
        const std::shared_ptr<GridObject> object = getOrCreateObject(objectId);
        std::array<uint32_t, COLOR_GROUPS>& noise = object->noise;
        if (group < 0) noise.fill(packNoise(range, size));
        else noise[size_t(group) % COLOR_GROUPS] = packNoise(range, size);
        changeLook(*object, false);
    }

    ///@brief Varies how rough, metallic and velvety an object is, as setObjectNoise does for its colors
    ///@param range How far roughness, metallic and sheen go up and down, -1 to 1
    ///@param size Width of the variations, 0 to follow the noise of the color
    ///@param group Material group it applies to, -1 for all
    void setObjectMaterialNoise(int objectId, const Vec3& range, float size = 0.0f, int group = -1) {
        TreeUse use(gate_);
        const std::shared_ptr<GridObject> object = getOrCreateObject(objectId);
        std::array<uint32_t, COLOR_GROUPS>& noise = object->materialNoise;
        if (group < 0) noise.fill(packMaterialNoise(range, size));
        else noise[size_t(group) % COLOR_GROUPS] = packMaterialNoise(range, size);
        changeLook(*object, false);
    }

    void setObjectGrain(int objectId, float stretch, float highlight, const Vec3& direction = Vec3::Zero(), int group = -1) {
        constexpr float STEPS = 32.0f;
        TreeUse use(gate_);
        const std::shared_ptr<GridObject> object = getOrCreateObject(objectId);
        object->setEffect(EFFECT_STRETCH, uint32_t(std::lround(STEPS * std::log2(std::max(stretch, 1.0f)))), group);
        object->setEffect(EFFECT_HIGHLIGHT, uint32_t(std::lround(255.0f * std::clamp(highlight, 0.0f, 1.0f))), group);
        const bool turns = std::exchange(object->grain, packGrain(direction)) != object->grain;
        changeLook(*object, turns);
    }

    void setObjectSubsurface(int objectId, float distance, int group = -1) {
        constexpr float LEAST = 0.0001f;
        constexpr float STEPS = 16.0f;
        TreeUse use(gate_);
        const std::shared_ptr<GridObject> object = getOrCreateObject(objectId);
        object->setEffect(EFFECT_SUBSURFACE, distance > 0.0f ? uint32_t(1 + std::lround(STEPS * std::log2(std::max(distance / LEAST, 1.0f)))) : 0u, group);
        changeLook(*object, false);
    }

    void setObjectFlicker(int objectId, float amount) {
        TreeUse use(gate_);
        const std::shared_ptr<GridObject> object = getOrCreateObject(objectId);
        object->setEffect(EFFECT_FLICKER, uint32_t(std::lround(255.0f * std::clamp(amount, 0.0f, 1.0f))), -1);
        changeLook(*object, false);
        ++lightsVersion_;
    }

    void setMaterialByObjectId(int objectId, float emittance, float roughness, float metallic) {
        TreeUse use(gate_);
        getOrCreateObject(objectId);
        std::vector<std::shared_ptr<NodeData>> nodes;
        collectNodesByObjectId(objectId, nodes);
        for (auto& n : nodes) {
            RenderMaterial mat = n->renderMaterial();
            mat.chromaticity = packRGB9E5(Vec3::Constant(emittance));
            mat.roughness = roughness;
            mat.metallic = metallic;
            makeRoomFor(use, *n->object, mat);
            n->renderMatIdx = n->object->getOrAddRenderMaterial(mat);
            brickRefreshVoxel(n);
        }
    }

    ///@brief Finds the first voxel along a ray. Everything is measured from the ray's start, so far places are as exact as near ones
    ///@param hit Its node is a copy if the voxel is in a brick: change the voxel by its position
    bool raycast(const ExactPosition& origin, const Vec3& direction, float maxDist, RayHit& hit,
                 const std::shared_ptr<NodeData>& ignoreNode = nullptr, bool hitOnlySolid = false, bool resolvePenetration = false,
                 const std::vector<std::vector<PhysicsMaterial_>>* solidClassMats = nullptr) {
        TreeUse use(gate_);
        if (root_ == INVALID_IDX) return false;

        const Vec3 dir = direction.normalized(), invDir = inverted(dir);
        const Eigen::Vector3d from = origin.exact();
        float nearest = maxDist;
        std::shared_ptr<NodeData> bestNode = nullptr;

        BrickPlace_<T> bestPlace;
        int bestVoxel = -1;

        const GridObject* object = nullptr;
        Vec3 start, localDir, localInv;

        struct StackItem {
            uint32_t node;
            float tMin;
        };
        std::array<StackItem, 256> stack;
        int stackPtr = 0;
        float enter, leave;
        if (!crossesNode(*nodeAt(root_), from, invDir, enter, leave)) return false;
        stack[stackPtr++] = {root_, enter};

        while (stackPtr > 0) {
            const StackItem current = stack[--stackPtr];
            if (current.tMin > nearest) continue;
            const OctreeNode* node = nodeAt(current.node);
            if (!node->isLoaded()) {
                ensureLoaded(current.node, true);
                continue;
            }

            for (const auto& pt : pointsView(current.node)) {
                if (!pt || !pt->isActive() || pt == ignoreNode) continue;
                if (pt->object != object) {
                    object = pt->object;
                    start = object->toLocal(from);
                    localDir = object->turned() ? Vec3(object->turn.conjugate() * dir) : dir;
                    localInv = object->turned() ? inverted(localDir) : invDir;
                }
                if (!crossesCube(pt->local - start, 0.5f * pt->size, localInv, enter, leave)) continue;
                const float t = enter < 0.0f ? (resolvePenetration ? 0.0f : leave) : enter;
                if (t > nearest || (hitOnlySolid && isFluid(*pt, solidClassMats))) continue;
                nearest = t;
                bestNode = pt;
                bestVoxel = -1;
            }
            for (uint32_t p = node->firstBrick; p != INVALID_IDX; p = brickPlaces_[p].next) {
                const BrickPlace_<T>& place = brickPlaces_[p];
                if (place.brick == INVALID_IDX) continue;
                if (place.object != object) {
                    object = place.object;
                    start = object->toLocal(from);
                    localDir = object->turned() ? Vec3(object->turn.conjugate() * dir) : dir;
                    localInv = object->turned() ? inverted(localDir) : invDir;
                }
                Eigen::Vector3i ignored;
                const bool ignores = ignoreNode && ignoreNode->object == object;
                if (ignores) ignored = place.bricks->toLattice(ignoreNode->local);
                const int voxel = crossBrick(place, start, localDir, localInv, ignores ? &ignored : nullptr, resolvePenetration, nearest);
                if (voxel < 0) continue;
                bestVoxel = voxel;
                bestPlace = place;
            }


            if (node->isLeaf()) continue;
            std::array<StackItem, 8> children;
            int count = 0;
            for (int i = 0; i < 8; ++i) {
                if (!node->hasChild(i)) continue;
                const uint32_t child = node->firstChild + i;
                const OctreeNode& c = store_[child];
                if ((c.isLeaf() && c.isLoaded() && c.pointBlock == INVALID_IDX && c.firstBrick == INVALID_IDX) || !crossesNode(c, from, invDir, enter, leave) || enter > nearest) continue;
                int at = count++;
                for (; at > 0 && children[at - 1].tMin < enter; --at) children[at] = children[at - 1];
                children[at] = {child, enter};
            }
            if (stackPtr + count > int(stack.size())) continue;
            for (int i = 0; i < count; ++i) stack[stackPtr++] = children[i];
        }
        if (bestVoxel >= 0) bestNode = voxelOf(bestPlace, bestVoxel);
        if (!bestNode) return false;

        hit.node = bestNode;
        hit.distance = nearest;
        hit.hitPoint = origin + dir * nearest;
        const GridObject& of = *bestNode->object;
        const Vec3 inCube = of.toLocal(hit.hitPoint.exact()) - bestNode->local;
        int axis;
        inCube.cwiseAbs().maxCoeff(&axis);
        hit.normal = of.fromOrigin(Vec3::Unit(axis) * (inCube[axis] < 0.0f ? -1.0f : 1.0f));
        return true;
    }

    ///@brief Builds a world-space ray for pixel (px,py) matching the render convention.
    ///@param outOrigin,outDir Receives the ray origin and normalized direction.
    void pixelToRay(const Camera& cam, int px, int py, int width, int height, ExactPosition& outOrigin, Vec3& outDir) const;
    ///@brief Casts a ray through a screen pixel and reports the hit voxel.
    bool raycastFromCamera(const Camera& cam, int px, int py, int width, int height, RayHit& hit, float maxDist = 10000.0f);
    ///@brief Inserts a voxel on the exposed face of the voxel under a pixel.
    ///@param objectId Target object, or -2 to inherit the hit voxel's object.
    bool addVoxelAtPixel(const Camera& cam, int px, int py, int width, int height, Vec3 color, int objectId = -2);
    ///@brief Removes the voxel under a pixel.
    bool removeVoxelAtPixel(const Camera& cam, int px, int py, int width, int height);
    ///@brief Subdivides then smooths an object to round its edges.
    ///@param passes Number of subdivide+smooth iterations.
    bool roundObject(int objectId, int passes = 1);
    ///@brief Cuts convex edges of an object over several layers for a rounded bevel.
    bool bevelObject(int objectId, int layers = 1);
    ///@brief Flat-cuts the convex edges of an object in a single layer.
    bool chamferObject(int objectId);
    ///@brief Fills concave corners of an object to round its inside edges.
    bool filletObject(int objectId, int layers = 1);
    ///@brief Extrudes the face under a pixel outward by a number of voxel layers.
    bool extrudeFace(const Camera& cam, int px, int py, int width, int height, int layers = 1);
    ///@brief Flattens voxels near a picked point onto the plane of the hit face.
    ///@param radius World-space radius around the hit point to affect.
    bool flattenSurface(const Camera& cam, int px, int py, int width, int height, float radius);

    ///@brief Sets how much of the world the cone-traced radiance volume covers
    ///@param side Edge length in world units; a scene smaller than this is covered whole,
    ///            a larger one gets a volume of this size that follows the camera
    void setGIVolumeSize(float side) { giVolumeSize_ = std::max(side, 1e-2f); }
    ///@brief Sets the irradiance probe spacing used when the scene outgrows the probe grid
    ///@param spacing Distance between neighbouring probes in world units
    void setGIProbeSpacing(float spacing) { giProbeSpacing_ = std::max(spacing, 1e-2f); }

    ///@brief Quality render: path traced at ptScale resolution, then denoised and upsampled against a fast guide frame
    ///@param cam Camera to render from
    ///@param height Output height in pixels
    ///@param width Output width in pixels
    ///@param ptScale Path tracing resolution as a fraction of the output (1.0 = full resolution)
    ///@param colorformat Pixel format of the returned frame
    ///@param samplesPerPixel Maximum samples per path traced pixel
    ///@param maxBounces Maximum bounces per path
    ///@param globalIllumination Enables the world-space caches (world cache, DDGI)
    ///@param useLod Allows level-of-detail lookups
    ///@param minSamplesPerPixel Minimum samples per pixel; equal to samplesPerPixel gives uniform sampling
    ///@return The finished frame
    frame superBlendedRenderFrameVulkan(const Camera& cam, int height, int width, float ptScale = 0.25f,
                frame::colormap colorformat = frame::colormap::RGB, int samplesPerPixel = 100,
                int maxBounces = 4, bool globalIllumination = true, bool useLod = false,
                int minSamplesPerPixel = 1);

    ///@brief Records and submits a superblended frame, returning without waiting
    InFlightFrame beginSuperBlendedRenderFrameVulkan(const Camera& cam, int height, int width, float ptScale = 0.25f,
                frame::colormap colorformat = frame::colormap::RGB, int samplesPerPixel = 100,
                int maxBounces = 4, bool globalIllumination = true, bool useLod = false,
                int minSamplesPerPixel = 1);
    ///@brief Waits on a submitted superblended frame and reads its pixels back
    frame endSuperBlendedRenderFrameVulkan(InFlightFrame& pending);

    ///@brief Drops the renderer's temporal history, so the next frame does not blend with older ones.
    ///       Superblended frames already do this on their own at a camera cut (see setCameraCut) and
    ///       after an abrupt lighting edit (background, sky bodies added, removed or baked,
    ///       skylight, fog); this is for anything else the renderer cannot see.
    void resetTemporalHistory();

    ///@brief How often superblended frames path trace their lighting: every frame (1), or every
    ///       interval-th frame, the frames between drawing fresh geometry (the guide) with the last
    ///       lighting carried over (the full-resolution history, reprojected, and the world cache
    ///       where the history has nothing). Frames that cut (camera jump, lighting edit, new
    ///       resolution) always path trace
    ///@param interval Frames per lighting update, 1 or more
    void setLightingInterval(int interval) {
        lightingInterval_ = std::max(1, interval);
    }

    ///@brief Supersamples the guide's color where voxels are small on screen: pixels whose voxel
    ///       covers fewer than voxelPixels pixels take 4 more color samples. Steadies far thin
    ///       geometry (on a far-heavy view: 21% less color shimmer beyond 40 m, about 3x the guide's
    ///       cost). 0 turns it off
    void setGuideSupersample(float voxelPixels) { vkCtx.guideSupersample = std::max(0.0f, voxelPixels); }

    ///@brief Frames per path traced lighting update (setLightingInterval)
    int getLightingInterval() const { return lightingInterval_; }

    ///@brief Budget of the detail pass: full-resolution path traced samples per output pixel per
    ///       frame, spent where the low-resolution base cannot resolve the lighting (around object,
    ///       depth and normal changes). 0 turns the pass off
    void setDetailSamples(float samplesPerPixel) {
        detailSamples_ = std::max(0.0f, samplesPerPixel);
    }

    ///@brief How far the camera must move between two superblended frames to count as a cut,
    ///       which drops the temporal history instead of reprojecting it
    ///@param distance Movement in world units per frame
    ///@param angleDegrees Turn of the view direction per frame
    void setCameraCut(float distance, float angleDegrees) {
        cutDistance_ = distance;
        cutCosAngle_ = std::cos(angleDegrees * float(M_PI) / 180.0f);
    }

    ///@brief Preview render: one primary ray per pixel with headlight shading, for checking what is in the scene
    ///@param cam Camera to render from
    ///@param height Output height in pixels
    ///@param width Output width in pixels
    ///@param colorformat Pixel format of the returned frame
    ///@return The finished frame
    frame fastRenderFrameVulkan(const Camera& cam, int height, int width, frame::colormap colorformat = frame::colormap::RGB);

    ///@brief Rebuild the brick world from the octree and upload it in full. Runs
    void rebuildBricks();

    struct AwayRegion {
        uint32_t region;
        Eigen::AlignedBox3f box;
        float brickSize = 0.0f;
        uint64_t fullBytes = 0;
        uint32_t fullBricks = 0;
        uint32_t wanted = 0;
        std::array<BrickLevel, BRICK_LEVELS> levels;
    };

    struct AwayLoad {
        std::vector<AwayRegion> made;
        AwayBricks from;
        uint64_t version = 0;
        std::future<void> done;
    };
    std::vector<std::unique_ptr<AwayLoad>> awayLoads_;

    AwayBricks gatherAway(std::span<const AwayRegion> group) const;
    void makeAway(AwayBricks& from, std::span<AwayRegion> group);
    void runAwayLoad(AwayLoad* load);
    void startAwayLoads(const std::vector<uint32_t>& regions);
    void showAwayLoads();
    bool loadAway(const std::vector<uint32_t>& regions, bool streamed);
    void markBricksDirty() { bricksDirty_ = true; }
    void brickSetVoxel(int objectId, const ExactPosition& worldPos, uint8_t paletteIdx);
    const BrickWorld& brickWorld() const { return brickWorld_; }
    ///@brief Bytes of brick data last laid out for the GPU (headers, object records, palette data,
    ///       occupancy, palettes, boxes), without buffer slack or acceleration structures
    size_t brickGpuBytes() const {
        size_t n = brickGpu_.palette.size() * sizeof(uint32_t);
        for (const BrickRegion& r : brickGpu_.regions) n += r.fullBytes;
        return n;
    }

private:
    BrickWorld brickWorld_;
    BrickGPUData brickGpu_;
    ///@brief Emissive voxels of the brick world as light proxies, in the point-array format
    std::vector<GPURenderData> brickLightPoints_;
    uint64_t lightsVersion_ = 1;
    ///@property The frame since which the lights are where they are. Older light samples point at others
    uint32_t lightsFrame_ = 0;
    uint64_t litSkyVersion_ = 0;
    uint64_t uploadedLightsVersion_ = 0;
    std::vector<uint32_t> brickLightIndices_;
    std::vector<GPULightCluster> brickLightClusters_;
    std::vector<uint32_t> brickLightClusterOf_;
    uint64_t uploadedLightGridKey_ = 0;
    float lightGridThreshold_ = 0.0f;
    ///@brief Rebuilds the light grid when the lights or the reach threshold changed: every
    ///       cluster's reach, and per world cell the clusters that reach it (see LIGHT_REACH_FRACTION)
    ///@param skyIrradiance Luminance of the sky bodies' irradiance (sets the reach threshold)
    ///@param sceneMin Scene bounds (the grid covers the reach spheres inside them)
    ///@param sceneMax Scene bounds
    void updateLightGrid(float skyIrradiance, const Vec3& sceneMin, const Vec3& sceneMax);
    std::atomic<bool> bricksDirty_{true};
    bool bricksUploaded_ = false;
    ///@brief What the last ensureBricksUploaded changed, for the radiance volume update
    bool brickUploadWasFull_ = false;
    ///@property Relative to the view cell
    std::vector<Eigen::AlignedBox3f> brickChanges_;
    ///@property What everything on the GPU is relative to, in cells of VIEW_CELL; follows the camera
    Eigen::Vector3i viewCell_ = Eigen::Vector3i::Zero();
    ///@property Where the camera was, and how far it moves in a frame, for loading ahead
    Eigen::Vector3d selectedFrom_ = Eigen::Vector3d::Zero();
    Vec3 cameraMotion_ = Vec3::Zero();
    bool viewMoved_ = false;
    std::vector<WorldBox> brickMoves_;
    std::set<int> remadeAway_;
    void remakeAway(std::set<uint32_t> regions);
    ///@property The view cell the world's light voxels were listed in
    Eigen::Vector3i lightCell_ = Eigen::Vector3i::Zero();
    ///@brief The camera relative to the view cell, which moves along with it
    Camera enterView(const Camera& camera);
    ///@brief Places every region relative to the view cell after either changed
    void refreshFrames();
    void placeRegions();
    std::vector<GPURenderData> lightsOf(const std::vector<uint32_t>& places) const;
    void selectRegions(const Camera& cam);
    ///@brief Sends the regions with changed bricks to the GPU again
    void uploadBrickChanges();
    ///@brief Sorts and groups the light voxels where they are now
    void arrangeBrickLights();
    ///@brief Full rebuild or partial upload as needed; returns the bounds of all bricks, relative to the view cell
    void ensureBricksUploaded(Vec3& boundsMin, Vec3& boundsMax);
    Eigen::AlignedBox3f brickBounds_;
    ///@brief Scene setup shared by the wavefront paths: bricks, materials, light proxies on
    ///       every GPU. Returns whether the geometry changed since the previous frame.
    bool prepareWavefrontScene(Vec3& boundsMin, Vec3& boundsMax, int& emissiveCount);
    ///@brief Queue the radiance volume update matching the last ensureBricksUploaded
    void updateBrickRadianceVolume(const Camera& cam, const Vec3& boundsMin, const Vec3& boundsMax);
    ///@brief Gives palette entries their group's noise and marks those whose surfaces can use cached lighting
    ///@param g Flattened brick world, before upload
    bool finishPalette(BrickGPUData& g);
    ///@brief Drops the temporal history if this frame is a camera cut or follows a lighting edit
    bool detectHistoryCut(const Camera& cam);
    ///@brief Places the irradiance probe grid: spread over the scene on axes where it fits,
    ///       following the camera in whole-probe steps on axes where it does not
    ///@param cam Camera the grid follows
    ///@param sceneMin Minimum corner of the scene
    ///@param sceneMax Maximum corner of the scene
    ///@param origin Output position of probe (0, 0, 0)
    ///@param spacing Output distance between probes per axis
    ///@param scroll Output grid offset in whole probe cells, for the wrapped probe storage
    void placeProbeGrid(const Camera& cam, const Vec3& sceneMin, const Vec3& sceneMax, float most,
                        Vec3& origin, Vec3& spacing, Eigen::Vector3i& scroll) const;
    void placeFineProbes(const Camera& cam, GPUCameraData& data);

    ///@brief Edge length of the radiance volume once the scene is larger; it then follows the camera
    float giVolumeSize_ = 64.0f;
    ///@brief Probe spacing once the scene is larger than the probe grid; it then follows the camera
    float giProbeSpacing_ = 2.0f;
    ///@property Where the closer probes are. A new place starts them over
    Eigen::Vector3d fineProbesAt_ = Eigen::Vector3d::Zero();
    Vec3 fineProbeStep_ = Vec3::Zero();
    int fineProbePlaces_ = 0;
    Eigen::AlignedBox3f prepareBrickFrame(const Camera& cam, int& emissiveCount);
    float farthest(const Camera& cam, const Eigen::AlignedBox3f& scene) const;
    float rayLength(const Camera& cam, const Eigen::AlignedBox3f& scene) const;
    void rebuildBrickLights();

    ///@brief Lowers smallest to pitch if that is smaller (0 in smallest: none yet)
    static void lowerPitch(float& smallest, float pitch) {
        if (pitch > 0.0f && (smallest <= 0.0f || pitch < smallest)) smallest = pitch;
    }

    static void copyObject(const GridObject& from, BrickObject& obj) {
        obj.objectOrigin = from.origin;
        obj.turn = from.turn.toRotationMatrix();
        obj.turned = from.turned() || from.moves;
        obj.smoothness = from.smoothness();
        obj.noise = from.noise;
        obj.materialNoise = from.materialNoise;
        obj.effects = from.effects;
        obj.grain = from.grain;
    }

    ///@brief Has the bricks show every visible voxel, and moves those that stay put out of the tree
    void buildBrickWorld() {
        compactVoxels(true, Pass::SHOW);
        brickWorld_.voxelSize = 0.0f;
        for (std::pair<const int, BrickObject>& o : brickWorld_.objects) {
            pruneBricks(o.second);
            lowerPitch(brickWorld_.voxelSize, o.second.voxelSize);
        }
    }

    void remakeBricks(GridObject& object, const std::vector<std::shared_ptr<NodeData>>& nodes) {
        removeBricks(object.id);
        brickWorld_.objectPitch[object.id] = object.smallestVoxel.load();
        for (const std::shared_ptr<NodeData>& n : nodes) brickShowVoxel(*n);
    }

    void changeLook(const GridObject& object, bool inBricks) {
        const std::unordered_map<int, BrickObject>::iterator of = brickWorld_.objects.find(object.id);
        if (!bricksUploaded_ || bricksDirty_ || of == brickWorld_.objects.end()) return;
        copyObject(object, of->second);
        of->second.colorsUploaded = 0;
        if (!object.extent.isEmpty()) brickMoves_.push_back(object.extent);
        if (!inBricks) return;
        for (uint32_t i = 0; i < of->second.bricks.size(); ++i)
            if (!of->second.bricks[i].empty()) of->second.noteChange(i);
        for (BrickRegion& reg : brickGpu_.regions)
            for (size_t i = 0; i < reg.members.size() && reg.inOrder; ++i) reg.inOrder = reg.members[i].first != object.id;
        if (offloadedNodes_ > 0) remadeAway_.insert(object.id);
    }

    void loadAround(const NodeData& node, const BrickObject& obj) {
        if (offloadedNodes_ == 0) return;
        const WorldBox box = node.box();
        const WorldPoint slack = WorldPoint::Constant(int(obj.voxelSize * BRICK_DIM * WORLD_UNITS));
        loadWithin(root_, WorldBox(box.min() - slack, box.max() + slack));
    }

    void brickHideVoxel(const NodeData& node, const Vec3& local) {
        if (!bricksUploaded_ || bricksDirty_) return;
        const std::unordered_map<int, BrickObject>::iterator of = brickWorld_.objects.find(node.objectId());
        if (of == brickWorld_.objects.end() || !of->second.originSet) return;
        loadAround(node, of->second);
        brickRasterizeVoxel(of->second, VoxelSource{local, node.size, node.rgba, node.renderMatIdx, node.physMatIdx}, BRICK_EMPTY);
    }

    void brickShowVoxel(const NodeData& node) {
        if (!bricksUploaded_ || bricksDirty_ || !node.isActive() || !node.isVisible()) return;
        BrickObject& obj = brickWorld_.object(node.objectId());
        if (!obj.originSet) {
            const float smallest = node.object->smallestVoxel.load();
            obj.voxelSize = smallest > 0.0f ? std::min(smallest, node.size) : node.size;
            copyObject(*node.object, obj);
        }
        if (node.size < obj.voxelSize * 0.999f) {
            lowerVoxelSize(node.object->smallestVoxel, node.size);
            std::vector<std::shared_ptr<NodeData>> nodes;
            collectNodesByObjectId(node.objectId(), nodes, true);
            remakeBricks(*node.object, nodes);
            return;
        }
        loadAround(node, obj);
        brickRasterizeVoxel(obj, VoxelSource{node.local, node.size, node.rgba, node.renderMatIdx, node.physMatIdx}, obj.paletteIndex(lookOf(node)));
    }

    void brickUncover(const NodeData& gone, const Vec3& local) {
        if (!bricksUploaded_ || bricksDirty_) return;
        const ExactPosition at(gone.object->toWorld(local));
        std::vector<std::shared_ptr<NodeData>> left;
        searchNodeRecursive(root_, worldBox(at, gone.size), at, gone.size * gone.size, gone.objectId(), left);
        for (const std::shared_ptr<NodeData>& voxel : left) brickShowVoxel(*voxel);
    }

    void brickMoveVoxel(const NodeData& node, const Vec3& oldLocal, bool isThere = true) {
        brickHideVoxel(node, oldLocal);
        if (isThere) brickShowVoxel(node);
    }

public:

    ///@brief Records and submits a fast frame, returning without waiting
    ///@return Handle to pass to endFastRenderFrameVulkan
    InFlightFrame beginFastRenderFrameVulkan(const Camera& cam, int height, int width,
                frame::colormap colorformat = frame::colormap::RGB);
    ///@brief Waits on a submitted fast frame and reads its pixels back
    frame endFastRenderFrameVulkan(InFlightFrame& pending);

    void stepPhysics(float dt);

    ///@brief Gathers per-frame physics invariants (materials, active nodes, solids)
    void beginPhysicsFrame(PhysicsFrameContext& ctx);
    ///@brief Runs one SPH + rigid substep against SVO-resident particles (no tree writeback)
    void substepPhysics(float dt, PhysicsFrameContext& ctx);
    ///@brief Re-keys moved particles in the SVO once, in parallel grouped batches
    void endPhysicsFrame(PhysicsFrameContext& ctx);
    ///@brief Walks the SVO once for static voxels bordering the fluid region
    void gatherSolidNeighborhood(PhysicsFrameContext& ctx);

    void stepRigidLattice(float dt, std::vector<std::shared_ptr<NodeData>>& rigidNodes,
                          const std::vector<std::vector<PhysicsMaterial_>>& fastMats, size_t fastMatsSize);

    ///@brief Resolves the physics material for a node against the flattened per-object table
    ///@return Pointer into fastMats, or nullptr when the object or index is out of range
    const PhysicsMaterial_* physMatOf(const std::shared_ptr<NodeData>& n,
                          const std::vector<std::vector<PhysicsMaterial_>>& fastMats, size_t fastMatsSize) const;

    ///@brief Splits an object whose bond graph came apart into connected components
    ///@param objectId The object that lost at least one bond this step
    void resolveFracture(int objectId,
                          const std::vector<std::vector<PhysicsMaterial_>>& fastMats, size_t fastMatsSize);

    ///@brief Converts a fragment to STATIC debris in place
    void freezeFragment(const std::vector<std::shared_ptr<NodeData>>& frag);

    ///@brief Moves a fragment onto a fresh object id, inheriting materials and policy
    void reassignFragment(const std::vector<std::shared_ptr<NodeData>>& frag, int sourceObjectId);

    ///@brief Moves the voxels that stay put into bricks and frees what they leave behind, all at once. For building a scene:
    ///       adding many voxels does it along the way, and the worker does it bit by bit (setAutoOptimize)
    void optimize() {
        TreeChange change(gate_);
        if (root_ != INVALID_IDX) {
            bricksDirty_ = true;
            measureVoxelSizes(false);
            compactVoxels(true, Pass::STORE);
            if (lodVoxels_) generateLODs();
        }
        tidyStores();
    }

    void printStats(std::ostream& os = std::cout) const {
        TreeUse use(gate_);
        if (root_ == INVALID_IDX) {
            os << "[Octree Stats] Tree is null/empty." << std::endl;
            return;
        }

        size_t totalNodes = 0;
        size_t leafNodes = 0;
        size_t actualPoints = 0;
        size_t maxTreeDepth = 0;
        size_t maxPointsInLeaf = 0;
        size_t minPointsInLeaf = std::numeric_limits<size_t>::max();
        size_t lodGeneratedNodes = 0;
        size_t unloaded = 0;
        size_t bricksInLeaves = 0;
        size_t emptyLeaves = 0;

        printStatsRecursive(root_, 0, totalNodes, leafNodes, actualPoints, 
                            maxTreeDepth, maxPointsInLeaf, minPointsInLeaf, lodGeneratedNodes, 
                            unloaded, bricksInLeaves, emptyLeaves);

        if (leafNodes == 0) minPointsInLeaf = 0;
        const size_t filledLeaves = std::max<size_t>(leafNodes - emptyLeaves, 1);
        double avgPointsPerLeaf = (double)actualPoints / filledLeaves;
        
        size_t nodeMem = totalNodes * sizeof(OctreeNode);
        size_t dataMem = store_.points.memoryUsage(actualPoints);

        os << "========================================\n";
        os << "             OCTREE STATS               \n";
        os << "========================================\n";
        os << "Config:\n";
        os << "  Max Pts Per Node  : " << maxPointsPerNode << "\n";
        os << "  LOD Falloff Rate  : " << lodFalloffRate_ << "\n";
        os << "  LOD Min Distance  : " << lodMinDistance_ << "\n";
        os << "Structure:\n";
        os << "  Total Nodes       : " << totalNodes << "\n";
        os << "  Leaf Nodes        : " << leafNodes << "\n";
        os << "  Empty Leaves      : " << emptyLeaves << "\n";
        os << "  Non-Leaf Nodes    : " << (totalNodes - leafNodes - unloaded) << "\n";
        os << "  LODs Generated    : " << lodGeneratedNodes << "\n";
        os << "  Tree Height       : " << maxTreeDepth << "\n";
        os << "  Unloaded Nodes    : " << unloaded << "\n";
        os << "Data:\n";
        os << "  Total Points      : " << size << " (Tracked) / " << actualPoints << " in the tree, " << compactedCount_ << " in bricks\n";
        os << "  Bricks/Leaf (Avg) : " << std::fixed << std::setprecision(2) << double(bricksInLeaves) / double(filledLeaves) << "\n";
        os << "  Points/Leaf (Avg) : " << std::fixed << std::setprecision(2) << avgPointsPerLeaf << "\n";
        os << "  Points/Leaf (Min) : " << minPointsInLeaf << "\n";
        os << "  Points/Leaf (Max) : " << maxPointsInLeaf << "\n";
        os << "Bounds:\n";
        os << "  Min               : [" << worldMeters(limits_.min()).transpose() << "]\n";
        os << "  Max               : [" << worldMeters(limits_.max()).transpose() << "]\n";
        os << "Memory (Approx):\n";
        os << "  Node Structure    : " << (nodeMem / 1024.0) << " KB\n";
        os << "  Point Data        : " << (dataMem / 1024.0) << " KB\n";
        os << "  Bricks            : " << (brickMemory() / 1024.0) << " KB\n";
        os << "  Packed Regions    : " << (packedBytes_ / 1024.0) << " KB\n";
        os << "========================================\n" << std::defaultfloat;
    }

    bool empty() const { return size == 0; }

    void clear(const ExactPosition& minBound = Vec3::Constant(-1.0), const ExactPosition& maxBound = Vec3::Constant(1.0)) {
        TreeUse use(gate_);
        if (root_ != INVALID_IDX) {
            clearNode(root_);
            clearNode(root_);
        }
        store_.clear();
        forgetBricks();
        plantRoot(minBound, maxBound);
        size = 0;
        bricksDirty_ = true;
        s_lock lock(objectsMutex_);
        for (const auto& kv : objects_) kv.second->forgetVoxels();
    }
    
    void getLoadedStatsSafe(uint32_t idx, size_t& loadedNodes, size_t& loadedPoints) const {
        const OctreeNode* node = nodeAt(idx);
        if (!node) return;
        loadedNodes++;

        if (!node->isLoaded()) return;

        loadedPoints += store_.points.count(node->pointBlock);
        if (!node->isLeaf()) {
            for (int i = 0; i < 8; ++i) {
                if (node->hasChild(i))
                    getLoadedStatsSafe(node->firstChild + i, loadedNodes, loadedPoints);
            }
        }
    }

    size_t brickMemory() const {
        return brickWorld_.memory() + (brickPlaces_.size() - freeBrickPlaces_.size()) * sizeof(BrickPlace_<T>);
    }

    size_t getEstimatedMemoryUsageMB() const {
        TreeUse use(gate_);
        return memoryInUse() / 1048576;
    }

    size_t getLoadedPointCount() const {
        TreeUse use(gate_);
        size_t loadedNodes = 0;
        size_t loadedPoints = 0;
        getLoadedStatsSafe(root_, loadedNodes, loadedPoints);
        return loadedPoints + compactedCount_;
    }

    ///@brief Compacts the point-storage pool, reclaiming dead slots left by
    ///       repeated physics relocations. Safe to call between physics
    ///       steps; preserves point-block indices. Returns slots reclaimed.
    size_t compactPointPool() {
        return store_.points.compact();
    }

    ///@brief Ratio of physically held pool slots to live points. 1.0 means no
    ///       fragmentation; higher means dead slots are accumulating.
    float pointPoolFragmentation() const {
        size_t live = store_.points.totalPoints();
        size_t slots = store_.points.poolSlots();
        if (live == 0) return slots == 0 ? 1.0f : 2.0f;
        return static_cast<float>(slots) / static_cast<float>(live);
    }

    ///@brief Compacts the bond arena, dropping dead slots left by breaks and
    ///       fractures. Relocates live bonds, rewrites intrusive links and node
    ///       bondHeads, then remaps every fiber bondIndex so muscle actuators
    ///       keep addressing the right bond. Returns bond slots reclaimed.
    size_t compactBonds() {
        std::vector<uint32_t> remap;
        size_t freed = 0;
        {
            u_lock bondLock(store_.bonds.mutex);
            s_lock ptLock(store_.points.mutex);
            freed = store_.bonds.compactLocked(store_.points.slots, remap);
        }
        if (remap.empty()) return freed;
        s_lock objLock(objectsMutex_);
        for (auto& kv : objects_) {
            if (!kv.second) continue;
            u_lock oLock(kv.second->objMutex);
            for (auto& soKv : kv.second->subObjects) {
                for (auto& fref : soKv.second.fibers) {
                    if (fref.bondIndex < 0) continue;
                    uint32_t old = static_cast<uint32_t>(fref.bondIndex);
                    fref.bondIndex = (old < remap.size() && remap[old] != INVALID_IDX)
                                     ? static_cast<int>(remap[old]) : -1;
                }
            }
        }
        return freed;
    }

    ///@brief Ratio of held bond arena slots to live bonds. 1.0 means no waste;
    ///       higher means dead bond slots are accumulating after fractures.
    float bondArenaFragmentation() const {
        size_t live = store_.bonds.liveCount();
        size_t slots = store_.bonds.arenaSlots();
        if (live == 0) return slots == 0 ? 1.0f : 2.0f;
        return static_cast<float>(slots) / static_cast<float>(live);
    }

    ///@brief Steps physics with one per-frame setup and N substeps
    ///@param dt total time (divided among steps)
    ///@param steps number of substeps
    void multiStepPhysics(float dt, int steps);
};
}
#endif