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
#include <tuple>
#include <bit>
#include <numeric>
#include <unordered_set>
#include <unordered_map>
#include <cstring>
#include <random>
#include <chrono>
#include <cstdint>
#include <queue>
#include <thread>
#include <condition_variable>
#include <atomic>
#include <filesystem>
#include <type_traits>
#include <future>
#include "impl/structs.inl"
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



///@brief A highly optimized sparse voxel Octree tailored for physics, rendering, LOD, and streaming.
///@tparam T The custom data type attached to each node/voxel.
template<typename T>
class Octree {
public:
    ///@brief Alias for node data structures used in the octree
    using NodeData = NodeData_<T>;
    ///@brief Per-frame physics context alias
    using PhysicsFrameContext = PhysicsFrameContext_<T>;
    ///@brief Alias for octree nodes
    using OctreeNode = OctreeNode_<T>;
    ///@brief Alias for raycasting hit information
    using RayHit = RayHit_<T>;
    ///@brief Alias for render nodes
    ///@brief Alias for the rendering buffer
    ///@brief Alias for a group of linked octree components
    using GridObject = GridObject_<T>;

private:
    ///@brief Counts the number of active bits in an 8-bit mask
    ///@param mask The 8-bit mask to analyze
    ///@return The number of bits set to 1
    int countBits(uint8_t mask) const {
        int count = 0;
        while (mask) {
            mask &= (mask - 1);
            count++;
        }
        return count;
    }

    ///@brief Flat storage backing every node in the tree.
    ///       Nodes are addressed by stable uint32_t index rather than pointer.
    OctreeNodeStore<T> store_;

    ///@brief Index of the root node inside store_.
    uint32_t root_ = INVALID_IDX;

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

    void setLod(uint32_t idx, const std::shared_ptr<NodeData>& lod) {
        OctreeNode* n = store_.ptr(idx);
        if (!n) return;
        if (!lod) { n->lodIdx = INVALID_IDX; return; }
        n->lodIdx = store_.points.addSingle(lod);
    }

    ///@brief Recursive point count over a subtree.
    size_t subtreePointCount(uint32_t idx) const {
        const OctreeNode* n = store_.ptr(idx);
        if (!n || !n->isLoaded()) return 0;
        size_t count = store_.points.count(n->pointBlock);
        if (!n->isLeaf()) {
            for (int i = 0; i < 8; ++i) {
                if (n->hasChild(i)) count += subtreePointCount(n->firstChild + i);
            }
        }
        return count;
    }

    ///@brief Writes one node's points to a stream.
    void writePoints(std::ofstream& out, uint32_t idx) const {
        auto pts = pointsView(idx);
        writeVal(out, static_cast<size_t>(pts.size()));
        for (const auto& pt : pts) {
            OctreeNode::serializeData(out, pt->data);
            writeVec3(out, pt->position);
            writeVal(out, pt->objectId);
            writeVal(out, pt->flags.load(std::memory_order_relaxed));
            writeVal(out, pt->size);
            writeVec4(out, pt->color());
            writeVal(out, pt->renderMatIdx);
            writeVal(out, pt->physMatIdx);
            writeVec3(out, pt->physics.read().velocity);
            writeVec3(out, pt->physics.read().force);
            writeVal(out, pt->physics.read().density);
            writeVal(out, pt->physics.read().pressure);
        }
    }

    ///@brief Reads a node's points back from a stream.
    void readPoints(std::ifstream& in, uint32_t idx) {
        size_t pointCount = 0;
        readVal(in, pointCount);
        std::vector<std::shared_ptr<NodeData>> pts;
        pts.reserve(pointCount);
        for (size_t i = 0; i < pointCount; ++i) {
            auto pt = std::make_shared<NodeData>();
            OctreeNode::deserializeData(in, pt->data);
            readVec3(in, pt->position);
            readVal(in, pt->objectId);
            uint8_t f;
            readVal(in, f);
            pt->flags.store(f, std::memory_order_relaxed);
            readVal(in, pt->size);
            Eigen::Vector4f color;
            readVec4(in, color);
            pt->setColor(color);
            readVal(in, pt->renderMatIdx);
            readVal(in, pt->physMatIdx);
            PhysicsState_<T> motion;
            readVec3(in, motion.velocity);
            readVec3(in, motion.force);
            readVal(in, motion.density);
            readVal(in, motion.pressure);
            if (!motion.velocity.isZero(0.0f) || !motion.force.isZero(0.0f) || motion.pressure != 0.0f) *pt->physics = motion;
            pts.push_back(pt);
        }
        setPoints(idx, pts);
        std::shared_ptr<GridObject> sizeRecord;
        int recordId = std::numeric_limits<int>::min();
        for (const std::shared_ptr<NodeData>& pt : pts) {
            if (pt->objectId != recordId) {
                recordId = pt->objectId;
                sizeRecord = recordId < 0 ? getOrCreateObject(recordId) : getObject(recordId);
            }
            if (recordId < 0) pt->objectId = sizeRecord->id;
            if (sizeRecord) sizeRecord->noteVoxel(pt->position, pt->size);
        }
    }

    ///@brief Recursively serializes a subtree (structure + points).
    void serializeSubtree(std::ofstream& out, uint32_t idx) const {
        const OctreeNode* n = nodeAt(idx);
        writeVal(out, n->isLeaf());
        writePoints(out, idx);
        if (!n->isLeaf()) {
            writeVal(out, n->childMask);
            for (int i = 0; i < 8; ++i) {
                if (n->hasChild(i)) serializeSubtree(out, n->firstChild + i);
            }
        }
    }

    ///@brief Recursively rebuilds a subtree, allocating child blocks as needed.
    void deserializeSubtree(std::ifstream& in, uint32_t idx) {
        bool leaf;
        readVal(in, leaf);
        nodeAt(idx)->setLeaf(leaf);
        readPoints(in, idx);

        if (!leaf) {
            uint8_t childMask;
            readVal(in, childMask);
            uint32_t first = store_.allocChildren();
            OctreeNode* n = nodeAt(idx);
            n->firstChild = first;
            n->childMask = childMask;
            Vec3 c = n->center;
            BoundingBox b = n->bounds();

            for (int i = 0; i < 8; ++i) {
                if ((childMask >> i) & 1) {
                    Vec3 childMin, childMax;
                    for (int d = 0; d < Dim; ++d) {
                        bool high = (i >> d) & 1;
                        childMin[d] = high ? c[d] : b.first[d];
                        childMax[d] = high ? b.second[d] : c[d];
                    }
                    store_[first + i] = OctreeNode(childMin, childMax);
                    deserializeSubtree(in, first + i);
                }
            }
        }
        OctreeNode* n = nodeAt(idx);
        n->setLoaded(true);
        n->setDirty(false);
    }

    void clearDirtySubtree(uint32_t idx) {
        OctreeNode* n = nodeAt(idx);
        if (!n) return;
        n->setDirty(false);
        if (!n->isLeaf()) {
            for (int i = 0; i < 8; ++i) {
                if (n->hasChild(i)) clearDirtySubtree(n->firstChild + i);
            }
        }
    }

    ///@brief Saves a node's subtree to its own region file.
    bool saveRegion(uint32_t idx) {
        const OctreeNode* n = nodeAt(idx);
        if (!n) return false;
        std::ofstream out(n->getRegionPath(storagepath), std::ios::binary);
        if (!out) return false;
        serializeSubtree(out, idx);
        clearDirtySubtree(idx);
        return true;
    }

    ///@brief Loads a node's subtree back from its region file.
    bool loadRegion(uint32_t idx) {
        OctreeNode* n = nodeAt(idx);
        if (!n) return false;
        std::ifstream in(n->getRegionPath(storagepath), std::ios::binary);
        if (!in) return false;
        deserializeSubtree(in, idx);
        nodeAt(idx)->setLoaded(true);
        return true;
    }

    ///@brief Deep-copies a subtree from another octree's store into this one.
    uint32_t cloneSubtree(const Octree& other, uint32_t srcIdx) {
        const OctreeNode* src = other.store_.ptr(srcIdx);
        if (!src) return INVALID_IDX;

        uint32_t dst = store_.add(*src);
        OctreeNode* d = nodeAt(dst);
        d->firstChild = INVALID_IDX;
        d->pointBlock = INVALID_IDX;
        d->lodIdx = INVALID_IDX;

        auto pts = other.store_.points.get(src->pointBlock);
        if (!pts.empty()) setPoints(dst, pts);

        if (!src->isLeaf() && src->firstChild != INVALID_IDX) {
            uint32_t first = store_.allocChildren();
            nodeAt(dst)->firstChild = first;
            nodeAt(dst)->childMask = src->childMask;
            for (int i = 0; i < 8; ++i) {
                if (!((src->childMask >> i) & 1)) continue;
                uint32_t sub = cloneSubtree(other, src->firstChild + i);
                if (sub != INVALID_IDX) {
                    store_[first + i] = store_[sub];
                }
            }
        }
        return dst;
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
    size_t size;
    
    ///@brief Maximum allowed points inside a single leaf node before splitting
    size_t maxPointsPerNode;
    
    ///@brief Counter used to assign unique IDs to new GridObjects
    int nextObjId = 0;
    
    ///@brief Hash map storing managed GridObjects by their ID
    std::unordered_map<int, std::shared_ptr<GridObject>> objects_;
    
    ///@brief Mutex securing read/write operations to the objects map
    mutable std::shared_mutex objectsMutex_;

    ///@property One size scan at a time: optimize() runs them on the worker thread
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
                typename std::unordered_map<int, VoxelSizeScan>::iterator it = scans.find(pt->objectId);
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
        for (auto& kv : scans) kv.second.object->beginVoxelSizeScan();
        scanVoxelSizes(root_, scans);
        for (auto& kv : scans) kv.second.object->endVoxelSizeScan(kv.second.smallest);
    }
    RenderMaterialStore renderMaterials_;

    Skybox skybox_;
    Vec3 skylight_ = {0.1f, 0.1f, 0.1f};
    Vec3 backgroundColor_ = {0.53f, 0.81f, 0.92f};

    ///@brief World-space participating-media boxes (dust/haze/mist), consumed
    ///       by the GPU wavefront path tracer. See addFogVolume().
    struct FogVolume {
        Vec3 minB, maxB;      // axis-aligned bounds
        float density;        // extinction scale sigma_t (per world unit)
        Vec3 scatterColor;    // scattering albedo tint (what the dust reflects)
        Vec3 absorption;      // absorption tint (what the dust eats)
        float anisotropy;     // Henyey-Greenstein g: 0 scatters evenly, toward 1 scatters forward
        float noiseScale = 0.0f;     // size of the wisps in world units; 0 = uniform density
        float noiseAmount = 0.0f;    // 0 = uniform, 1 = clear gaps between wisps
        float heightScale = 0.0f;    // density falls by 1/e every this much above the bottom; 0 = no falloff
        Vec3 driftPerFrame = Vec3::Zero();   // how far the wisps move each rendered frame
    };
    std::vector<FogVolume> fogVolumes_;

    mutable std::vector<Eigen::Vector4f> skyDataCache_;
    mutable size_t skyDataCacheW_ = 0;
    mutable size_t skyDataCacheH_ = 0;
    mutable uint64_t skyDataCacheVersion_ = ~0ull;
    mutable uint64_t skyDataId_ = 0;
    static inline std::atomic<uint64_t> skyDataIds_{0};
    std::vector<AtmosphereLight> airLights_;
    bool airBuilt_ = false;
    uint64_t airId_ = 0;
    uint64_t airSkyVersion_ = 0;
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
    
    ///@brief Prevents multiple overlapping streaming requests
    std::atomic<bool> streamingQueued_{false};
    
    ///@brief Incremental counter for keeping track of rendering frames
    std::atomic<uint32_t> frameCounter_{0};

    ///@brief Minimum volume threshold for generating LOD blocks
    float minLodVolume_ = 0.0f;
    
    ///@brief Minimum size threshold for generating LOD blocks
    float minLodSize_ = 0.0f;
    
    ///@brief Threshold point count for a region to trigger offloading or splitting
    size_t regionTargetPoints_ = 4096;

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
    void lazilyOffload(uint32_t idx) {
        (void)idx;
    }

    ///@brief Validates that a node is loaded, pulling it from disk if needed
    ///@param node The node to evaluate
    ///@param asyncLoad If true, loads the node in the background thread
    void ensureLoaded(uint32_t idx, bool asyncLoad = false) {
        OctreeNode* node = nodeAt(idx);
        if (!node) return;
        if (node->isLoaded() || node->isQueued()) return;

        {
            u_lock nlock(store_.stripe(idx));
            node->setLoadQueued(true);
            node->setSaveQueued(false);
        }

        if (asyncLoad) {
            enqueueTask([this, idx]() {
                bool justLoaded = false;
                {
                    u_lock nlock(store_.stripe(idx));
                    OctreeNode* n = nodeAt(idx);
                    if (n && !n->isLoaded()) {
                        loadRegion(idx);
                        justLoaded = n->isLoaded();
                    }
                    if (n) n->setLoadQueued(false);
                }
                if (justLoaded) {
                    ensureLOD(idx);
                    bricksDirty_ = true;
                }
            });
        } else {
            {
                u_lock nlock(store_.stripe(idx));
                OctreeNode* n = nodeAt(idx);
                if (n && !n->isLoaded()) {
                    loadRegion(idx);
                    bricksDirty_ = true;
                }
                if (n) n->setLoadQueued(false);
            }
            if (nodeAt(idx)->isLoaded()) ensureLOD(idx);
        }
    }

    ///@brief Initializes and launches the asynchronous worker thread
    void startWorkerThread() {
        stopWorker_.store(false);
        workerThread_ = std::thread([this]() {
            auto lastOptimize = std::chrono::steady_clock::now();
            while (true) {
                std::function<void()> task;
                {
                    std::unique_lock<std::mutex> lock(taskMutex_);
                    auto nextOptimize = lastOptimize + std::chrono::seconds(60);
                    
                    bool timedOut = !taskCV_.wait_until(lock, nextOptimize, [this] { 
                        return stopWorker_ || !taskQueue_.empty(); 
                    });
                    
                    if (stopWorker_ && taskQueue_.empty()) return;
                    
                    if (!taskQueue_.empty()) {
                        task = std::move(taskQueue_.front());
                        taskQueue_.pop();
                    } else if (timedOut && autoOptimize_) {
                        task = [this]() { this->optimize(); };
                        lastOptimize = std::chrono::steady_clock::now();
                    }
                }
                if (task) {
                    task();
                    lastOptimize = std::chrono::steady_clock::now();
                }
            }
        });
    }

    ///@brief Halts the asynchronous worker thread and waits for it to join
    void stopWorkerThread() {
        stopWorker_.store(true);
        taskCV_.notify_all();
        if (workerThread_.joinable()) {
            workerThread_.join();
        }
    }

    ///@brief Computes the combined bounding box of multiple points
    ///@param nodes List of node data pointers
    ///@return The overall bounding box enclosing all points
    inline BoundingBox getNodesBounds(const std::vector<std::shared_ptr<NodeData>>& nodes) const {
        if (nodes.empty()) return {Vec3::Zero(), Vec3::Zero()};
        BoundingBox bounds = nodes[0]->getCubeBounds();
        for (size_t i = 1; i < nodes.size(); ++i) {
            BoundingBox cb = nodes[i]->getCubeBounds();
            bounds.first = bounds.first.cwiseMin(cb.first);
            bounds.second = bounds.second.cwiseMax(cb.second);
        }
        return bounds;
    }
    
    ///@brief Recursively searches for the deepest shared parent octree node containing the defined Min and Max positions
    ///@param Min the lower-bound corner of the search region
    ///@param Max the upper-bound corner of the search region
    ///@param current The current evaluation node
    ///@param depth Tracks the recursive depth offset output
    ///@return A pointer to the highest shared node
    inline uint32_t getHighestCommonNodeRecursive(const Vec3& Min, const Vec3& Max, uint32_t current, int& depth) const {
        const OctreeNode* n = nodeAt(current);
        if (!n) return current;
        depth++;
        uint8_t mcell = getOctant(Min, n->center);
        if (mcell == getOctant(Max, n->center) && n->hasChild(mcell)) {
            return getHighestCommonNodeRecursive(Min, Max, n->firstChild + mcell, depth);
        }
        depth--;
        return current;
    }

    ///@brief Searches for the deepest shared parent octree node encapsulating the given bounding box
    ///@param bounds The bounding box to encompass
    ///@param current The current evaluation node
    ///@param currentDepth Current depth layer
    ///@param outDepth Tracks the final derived recursive depth
    ///@return A pointer to the highest shared node
    uint32_t getHighestCommonNode(const BoundingBox& bounds, uint32_t current, int currentDepth, int& outDepth) const {
        const OctreeNode* n = nodeAt(current);
        if (!n || n->isLeaf()) {
            outDepth = currentDepth;
            return current;
        }
        for (int i = 0; i < 8; ++i) {
            if (n->hasChild(i)) {
                BoundingBox cb = createChildBounds(n, i);
                if (boxContainsBox(cb, bounds)) {
                    return getHighestCommonNode(bounds, n->firstChild + i, currentDepth + 1, outDepth);
                }
            }
        }
        outDepth = currentDepth;
        return current;
    }

    ///@brief Derives the bounds from a list of positions and finds the deepest common node
    ///@param positions Set of 3D spatial positions
    ///@param current The current search node
    ///@param depth Reference to write final relative tree depth
    ///@return A pointer to the deepest shared node
    uint32_t getHighestCommonNode(const std::vector<Vec3>& positions, uint32_t current, int& depth) const {
        if (current == INVALID_IDX) current = root_;
        Vec3 min = positions[0];
        Vec3 max = positions[0];
        for (const auto& pos : positions) {
            min = min.cwiseMin(pos);
            max = max.cwiseMax(pos);
        }

        return getHighestCommonNodeRecursive(min, max, current, depth);
    }

    ///@brief Derives the bounds from a list of nodes and finds the deepest common node
    ///@param nodes Set of NodeData instances
    ///@param current The current search node
    ///@param depth Reference to write final relative tree depth
    ///@return A pointer to the deepest shared node
    uint32_t getHighestCommonNode(const std::vector<std::shared_ptr<NodeData>>& nodes, uint32_t current, int& depth) const {
        if (current == INVALID_IDX) current = root_;
        Vec3 min = nodes[0]->position;
        Vec3 max = nodes[0]->position;
        for (const auto& node : nodes) {
            min = min.cwiseMin(node->position);
            max = max.cwiseMax(node->position);
        }
        return getHighestCommonNodeRecursive(min, max, current, depth);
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
                return pt && pt->objectId == objectId;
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
            node->lodIdx = INVALID_IDX;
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
            // Was a no-op before: the lambda never returned its predicate.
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
            node->lodIdx = INVALID_IDX;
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
        bricksDirty_ = true;
        std::vector<std::shared_ptr<NodeData>> nodes;
        uint32_t startNode = collectNodesByObjectId(objectId, nodes);
        if (nodes.empty()) return false;

        size_t removed = removeObjectBatchRecursive(startNode, objectId);
        size -= removed;

        {
            u_lock lock(objectsMutex_);
            objects_.erase(objectId);
        }
        return true;
    }

    ///@brief Looks up a render material by its grid-global index
    ///@param idx Index into the grid-wide render material store
    ///@return The material, or a default RenderMaterial if idx is out of range
    RenderMaterial getRenderMaterial(uint32_t idx) const {
        return renderMaterials_.get(idx);
    }

    ///@brief Interns a render material in the grid-global store, deduplicating
    ///@param mat The material to insert or look up
    ///@return The grid-global index for the material
    uint32_t getOrAddRenderMaterial(const RenderMaterial& mat) {
        return renderMaterials_.getOrAdd(mat);
    }
    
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
                        Vec3 linear = srgbToLinear(color);   // the sky is authored in display colours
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

    ///@brief Rebuilds the air's sky map when a lit body has moved or changed, and uploads the sky
    void updateSky(size_t& skyW, size_t& skyH);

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
        airBuilt_ = false;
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
    ///@brief Distance beyond which data regions can be paged to disk
    float keepDistance_ = maxDistance_ * 1.2;
    ///@brief Precalculated square of keepDistance_
    float keepDistSq = keepDistance_ * keepDistance_;

    ///@brief Finds which octant index a coordinate lands into based on a core point
    ///@param point Coordinate being tested
    ///@param center The dividing pivot coordinate
    ///@return Binary bitmasked octant slot [0..7]
    inline uint8_t getOctant(const Vec3& point, const Vec3& center) const {
        return (point[0] >= center[0]) | ((point[1] >= center[1]) << 1) | ((point[2] >= center[2]) << 2);
    }

    ///@brief Constructs the specific cubic bounding dimensions for an explicit child index
    ///@param node The active parent node
    ///@param octant Index ID mapping the 3D grid [0..7]
    ///@return Bounding min/max array for the child zone
    inline BoundingBox createChildBounds(const OctreeNode* node, uint8_t octant) const {
        Vec3 childMin, childMax;
        const Vec3& center = node->center;
        const BoundingBox bounds = node->bounds();
        
        childMin[0] = (octant & 1) ? center[0] : bounds.first[0];
        childMax[0] = (octant & 1) ? bounds.second[0] : center[0];
        
        childMin[1] = (octant & 2) ? center[1] : bounds.first[1];
        childMax[1] = (octant & 2) ? bounds.second[1] : center[1];
        
        childMin[2] = (octant & 4) ? center[2] : bounds.first[2];
        childMax[2] = (octant & 4) ? bounds.second[2] : center[2];

        return {childMin, childMax};
    }

    ///@brief Determines if bounding box A overlaps bounding box B
    ///@param a Reference box A
    ///@param b Reference box B
    ///@return True if their volumes intersect
    inline bool boxIntersectsBox(const BoundingBox& a, const BoundingBox& b) const {
        return ((a.first.array() <= b.second.array()) && (a.second.array() >= b.first.array())).all();
    }

    ///@brief Verifies if bounding box Inner is totally encapsulated by box Outer
    ///@param outer Evaluation perimeter
    ///@param inner Geometry being enclosed
    ///@return True if the entire inner box resides inside the outer box limits
    inline bool boxContainsBox(const BoundingBox& outer, const BoundingBox& inner) const {
        return ((inner.first.array() >= outer.first.array()) && (inner.second.array() <= outer.second.array())).all();
    }

    ///@brief Subdivides an active leaf node into 8 smaller octant child nodes
    ///@param node The full node pending division
    ///@param depth Internal recursive tracker
    void splitNodeRecursive(uint32_t idx, int depth) {
        OctreeNode* node = nodeAt(idx);
        if (!node) return;

        uint32_t first = store_.allocChildren();
        if (first == INVALID_IDX) return;

        for (int i = 0; i < 8; ++i) {
            BoundingBox cb = createChildBounds(node, i);
            store_[first + i] = OctreeNode(cb.first, cb.second);
        }

        auto pts = pointsOf(idx);
        std::vector<std::shared_ptr<NodeData>> keep;
        keep.reserve(pts.size());
        std::array<std::vector<std::shared_ptr<NodeData>>, 8> buckets;

        for (auto& pointData : pts) {
            if (!pointData) continue;
            BoundingBox cubeBounds = pointData->getCubeBounds();
            uint8_t targetIndex = getOctant(pointData->position, node->center);
            if (boxContainsBox(store_[first + targetIndex].bounds(), cubeBounds)) {
                buckets[targetIndex].emplace_back(std::move(pointData));
            } else {
                keep.emplace_back(std::move(pointData));
            }
        }

        node = nodeAt(idx);
        node->firstChild = first;
        node->childMask = 0xFF;
        node->setLeaf(false);
        setPoints(idx, keep);

        for (int i = 0; i < 8; ++i) {
            if (!buckets[i].empty()) setPoints(first + i, buckets[i]);
        }

        for (int i = 0; i < 8; ++i) {
            if (pointCountOf(first + i) > maxPointsPerNode) {
                splitNodeRecursive(first + i, depth + 1);
            }
        }
    }
    
    ///@brief Steps down tree paths attempting to graft new node point data accurately
    ///@param node Base node validating geometric rules
    ///@param pointData Populated element to be stored
    ///@param depth Hierarchy loop tracker
    ///@return True if insertion successfully found an appropriate branch
    inline bool insertRecursive(uint32_t idx, const std::shared_ptr<NodeData>& pointData, int depth) {
        if (idx == INVALID_IDX) return false;
        ensureLoaded(idx);
        OctreeNode* node = nodeAt(idx);
        if (!node) return false;

        BoundingBox cubeBounds = pointData->getCubeBounds();
        if (!boxContainsBox(node->bounds(), cubeBounds)) return false;

        node->lodIdx = INVALID_IDX;

        if (node->isLeaf() && pointCountOf(idx) >= maxPointsPerNode) {
            splitNodeRecursive(idx, depth);
            node = nodeAt(idx);
        }

        if (node->isLeaf()) {
            u_lock lock(store_.stripe(idx));
            node->pointBlock = store_.points.push(node->pointBlock, pointData);
            node->setDirty(true);
            return true;
        }

        uint8_t targetIndex = getOctant(pointData->position, node->center);
        bool insertedInChild = false;
        if (node->hasChild(targetIndex)) {
            insertedInChild = insertRecursive(node->firstChild + targetIndex, pointData, depth);
        }

        if (!insertedInChild) {
            node = nodeAt(idx);
            u_lock lock(store_.stripe(idx));
            node->pointBlock = store_.points.push(node->pointBlock, pointData);
            node->setDirty(true);
        }
        return true;
    }

    ///@brief Wipes out generated cache details downward for a mutated physical space
    ///@param node Scope root node
    ///@param bounds Targeted refresh footprint
    ///@return True if any bounding intersection verified cleanup
    bool invalidateNodeLODRecursive(uint32_t idx, const BoundingBox& bounds) {
        OctreeNode* node = nodeAt(idx);
        if (!node) return false;
        if (!boxIntersectsBox(node->bounds(), bounds)) return false;
        ensureLoaded(idx);
        node = nodeAt(idx);

        std::array<uint32_t, 8> safeChildren;
        safeChildren.fill(INVALID_IDX);
        {
            u_lock lock(store_.stripe(idx));
            node->lodIdx = INVALID_IDX;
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
            invalidateNodeLODRecursive(root_, pointData->getCubeBounds());
        }
    }

    ///@brief After a voxel's look changed in place (colour, material, visibility): drops the LOD
    ///       proxies over it and re-rasterizes it into the brick world, so the next frame shows it
    void brickRefreshVoxel(const std::shared_ptr<NodeData>& pointData) {
        invalidateLODForPoint(pointData);
        if (pointData) brickMoveVoxel(*pointData, pointData->position);
    }

    ///@brief Repopulates LOD proxies utilizing volumetric rendering logic
    ///@param node Operation target
    void ensureLOD(uint32_t idx) {
        ensureLoaded(idx);
        OctreeNode* node = nodeAt(idx);
        if (!node) return;
        if (node->lodIdx != INVALID_IDX) return;

        const auto nodePoints = pointsOf(idx);

        if (node->isLeaf()) {
            if (nodePoints.empty()) {
                auto lod = std::make_shared<NodeData>();
                lod->position = node->center;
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
                lod->position = node->center;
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

        auto accumulate = [&](const std::shared_ptr<NodeData>& item) {
            if (!item || !item->isActive() || !item->isVisible()) return;
            float v = item->size * item->size * item->size;
            if (v <= 0.0) return;

            totalVolume += v;
            avgPos += item->position * v;
            avgColor += item->color() * v;
            
            RenderMaterial mat = renderMaterials_.get(item->renderMatIdx);
            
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
            lod->position = (avgPos * invVol);
            lod->size = std::cbrt(totalVolume);

            lod->setColor(avgColor * float(invVol));
            Vec3 e = avgChromaticity * float(invVol);
            Grid::v3half B = (avgSellB * invVol).cast<Eigen::half>();
            Grid::v3half C = (avgSellC * invVol).cast<Eigen::half>();
            RenderMaterial avgMat(packRGB9E5(e), float(avgRoughness * invVol),
                            float(avgMetallic * invVol), B, C);
            
            lod->renderMatIdx = renderMaterials_.getOrAdd(avgMat);
            
            lod->setActive(true);
            lod->setVisible(true);
            lod->objectId = -1;
            setLod(idx, lod);
        } else {
            auto lod = std::make_shared<NodeData>();
            lod->position = node->center;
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
        BoundingBox nb = node->bounds();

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
            loadAndLodSubtreeRecursive(idx);
            return;
        }
        
        if (minDistSq > keepDistSq) {
            if (!node->isLoaded()) return;
            size_t subPoints = subtreePointCount(idx);
            bool fullyLoaded = subtreeFullyLoaded(idx);

            if ((subPoints > regionTargetPoints_ || node->isLeaf()) && fullyLoaded) {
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

        if (minDistSq > lodMinDistanceSq) {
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

    ///@brief Pathfinding helper isolating specific point entities across distances
    ///@param node Starting domain
    ///@param pos The 3D position to match
    ///@param objectId Target identity filter
    ///@param tolerance Accepted drift scale
    ///@return Located physical voxel data structure or nullptr
    std::shared_ptr<NodeData> findRecursive(uint32_t idx, const Vec3& pos, int objectId, float tolerance) {
        const OctreeNode* node = nodeAt(idx);
        if (!node || !node->contains(pos)) return nullptr;
        ensureLoaded(idx, false);
        node = nodeAt(idx);

        for (const auto& pointData : pointsView(idx)) {
            if (!pointData) continue;
            if (pointData->objectId != objectId && objectId >= 0) continue;
            float distSq = (pointData->position - pos).squaredNorm();
            if (distSq <= tolerance * tolerance) return pointData;
        }

        if (!node->isLeaf()) {
            int octant = getOctant(pos, node->center);
            if (node->hasChild(octant)) {
                return findRecursive(node->firstChild + octant, pos, objectId, tolerance);
            }
        }
        return nullptr;
    }

    ///@brief Hunts and deletes explicit pointer references recursively
    ///@param node Operation bounding parent
    ///@param bounds Targeted boundary region containing element
    ///@param targetPt Specific node item pointer targeting cleanup
    ///@return True if an actual element erasure triggered
    bool removeRecursive(uint32_t idx, const BoundingBox& bounds, const std::shared_ptr<NodeData>& targetPt) {
        OctreeNode* node = nodeAt(idx);
        if (!node || !boxIntersectsBox(node->bounds(), bounds)) return false;
        ensureLoaded(idx, false);
        node = nodeAt(idx);
        bool foundAny = false;
        
        {
            u_lock lock(store_.stripe(idx));
            auto pts = pointsOf(idx);
            size_t oldSize = pts.size();
            std::erase_if(pts, [&targetPt](const std::shared_ptr<NodeData>& pointData) {
                return pointData == targetPt;
            });
            if (oldSize > pts.size()) {
                foundAny = true;
                setPoints(idx, pts);
                node->lodIdx = INVALID_IDX;
                node->setDirty(true);
            }
        }
        if (!node->isLeaf()) {
            for (int i = 0; i < 8; ++i) {
                if (node->hasChild(i)) {
                    foundAny |= removeRecursive(node->firstChild + i, bounds, targetPt);
                }
            }
            if (foundAny) {
                u_lock lock(store_.stripe(idx));
                node->lodIdx = INVALID_IDX;
                node->setDirty(true);
            }
        }
        return foundAny;
    }

    ///@brief Sweeps an exact geometric distance aggregating elements satisfying boundaries
    ///@param node Active boundary search step
    ///@param center The spatial pivot center for capture sphere
    ///@param radiusSq Radial mathematical max extent
    ///@param objectid Filter for collecting specific object segments
    ///@param results Target return collection passed functionally
    void searchNodeRecursive(uint32_t idx, const Vec3& center, float radiusSq, int objectid,
                               std::vector<std::shared_ptr<NodeData>>& results) {
        if (idx == INVALID_IDX) return;
        ensureLoaded(idx, false);
        const OctreeNode* node = nodeAt(idx);
        if (!node) return;

        for (const auto& pointData : pointsView(idx)) {
            if (!pointData || !pointData->isActive()) continue;
            float pointDistSq = (pointData->position - center).squaredNorm();
            if (pointDistSq <= radiusSq && (pointData->objectId == objectid || objectid < 0)) {
                results.emplace_back(pointData);
            }
        }
        
        if (!node->isLeaf()) {
            for (int i = 0; i < 8; ++i) {
                if (node->hasChild(i)) {
                    searchNodeRecursive(node->firstChild + i, center, radiusSq, objectid, results);
                }
            }
        }
    }
    
    ///@brief Brute force destructive wipe of all components cascading down from a block
    ///@param node Element marked for termination
    void clearNode(uint32_t idx) {
        bricksDirty_ = true;
        OctreeNode* node = nodeAt(idx);
        if (!node) return;

        store_.points.release(node->pointBlock);
        node->pointBlock = INVALID_IDX;
        node->lodIdx = INVALID_IDX;

        if (!node->isLeaf() && node->firstChild != INVALID_IDX) {
            uint32_t first = node->firstChild;
            for (int i = 0; i < 8; ++i) {
                if (node->hasChild(i)) clearNode(first + i);
            }
            store_.freeChildren(first);
        }

        node = nodeAt(idx);
        node->firstChild = INVALID_IDX;
        node->childMask = 0;
        node->setLeaf(true);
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
                            size_t& maxTreeDepth, size_t& maxPointsInLeaf, size_t& minPointsInLeaf, size_t& lodGeneratedNodes, size_t& unloaded) const {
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
        } else {
            for (int i = 0; i < 8; ++i) {
                if (node->hasChild(i)) {
                    printStatsRecursive(node->firstChild + i, depth + 1, totalNodes, leafNodes, actualPoints,
                                        maxTreeDepth, maxPointsInLeaf, minPointsInLeaf, lodGeneratedNodes, unloaded);
                }
            }
        }
    }

    ///@brief Merges sparse nodes into shared parents restoring tree performance density
    ///@param node Evaluation starting anchor
    void optimizeRecursive(uint32_t idx) {
        OctreeNode* node = nodeAt(idx);
        if (!node) return;
        if (!node->isLoaded() || node->isLeaf()) return;

        uint32_t first = node->firstChild;
        uint8_t mask = node->childMask;

        for (int i = 0; i < 8; ++i) {
            if ((mask >> i) & 1) optimizeRecursive(first + i);
        }

        node = nodeAt(idx);
        if (node->isLeaf()) return;

        bool childrenAreLeaves = true;
        for (int i = 0; i < 8; ++i) {
            if (node->hasChild(i) && !store_[node->firstChild + i].isLeaf()) {
                childrenAreLeaves = false;
                break;
            }
        }
        if (!childrenAreLeaves) return;

        u_lock lock(store_.stripe(idx));
        std::vector<std::shared_ptr<NodeData>> allPoints = pointsOf(idx);
        for (int i = 0; i < 8; ++i) {
            if (node->hasChild(i)) {
                auto cp = pointsOf(node->firstChild + i);
                allPoints.insert(allPoints.end(), cp.begin(), cp.end());
            }
        }

        if (allPoints.size() <= maxPointsPerNode) {
            setPoints(idx, allPoints);
            uint32_t block = node->firstChild;
            for (int i = 0; i < 8; ++i) {
                if (node->hasChild(i)) {
                    OctreeNode& c = store_[block + i];
                    store_.points.release(c.pointBlock);
                    c.pointBlock = INVALID_IDX;
                    c.lodIdx = INVALID_IDX;
                }
            }
            store_.freeChildren(block);
            node = nodeAt(idx);
            node->firstChild = INVALID_IDX;
            node->childMask = 0;
            node->setLeaf(true);
            node->setDirty(true);
            node->lodIdx = INVALID_IDX;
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
            }
            return;
        }

        if (!node->isLeaf()) {
            for (int i = 0; i < 8; ++i) {
                if (node->hasChild(i)) offloadRecursive(node->firstChild + i);
            }
        }
    }

    ///@brief Mathematical test identifying ray penetration path spanning a boundary box
    ///@param ray Directional unit query line
    ///@param box Defined 3D span tested
    ///@param tMin Extracted entrance magnitude
    ///@param tMax Extracted exit magnitude
    ///@return True if a legitimate pass-through happened
    inline bool rayBoxIntersect(const Ray& ray, const BoundingBox& box, float& tMin, float& tMax) const {
        float tx1 = (box.first[0] - ray.origin[0]) * ray.invDir[0];
        float tx2 = (box.second[0] - ray.origin[0]) * ray.invDir[0];

        tMin = std::min(tx1, tx2);
        tMax = std::max(tx1, tx2);

        float ty1 = (box.first[1] - ray.origin[1]) * ray.invDir[1];
        float ty2 = (box.second[1] - ray.origin[1]) * ray.invDir[1];

        tMin = std::max(tMin, std::min(ty1, ty2));
        tMax = std::min(tMax, std::max(ty1, ty2));

        float tz1 = (box.first[2] - ray.origin[2]) * ray.invDir[2];
        float tz2 = (box.second[2] - ray.origin[2]) * ray.invDir[2];

        tMin = std::max(tMin, std::min(tz1, tz2));
        tMax = std::min(tMax, std::max(tz1, tz2));

        return tMax >= std::max(0.0f, tMin);
    }


public:
    ///@brief Primary instantiation configuring bounding parameters mapping to disk
    ///@param minBound Coordinate floor extent corner
    ///@param maxBound Coordinate ceiling extent corner
    ///@param storagepath Relative or direct string referencing save directory
    ///@param maxPointsPerNode Scaling threshold managing recursive depth optimization
    Octree(const Vec3& minBound, const Vec3& maxBound, std::string storagepath, size_t maxPointsPerNode=8) :
            maxPointsPerNode(maxPointsPerNode),
            size(0), skybox_(1024, 1024), storagepath(storagepath),
            streamingQueued_(false) {
        root_ = store_.add(OctreeNode(minBound, maxBound));
        skybox_.setBackground(backgroundColor_.x(), backgroundColor_.y(), backgroundColor_.z(), 1.0f);
        startWorkerThread();
    }

    ///@brief Defualt parameter-less initializer building 1.0x1.0 core unit block footprint
    Octree() : maxPointsPerNode(8), size(0), skybox_(1024, 1024), streamingQueued_(false) {
        root_ = store_.add(OctreeNode(Vec3::Constant(-0.5f), Vec3::Constant(0.5f)));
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
        storagepath = path;
    }

    ///@brief Extracts current storage operation directory assigned to the structure
    ///@return Configured persistent file string
    const std::string& getGridStoragePath() const {
        return storagepath;
    }
    
    ///@brief Copy construction duplicating entire data structure accurately mapping references
    ///@param other Instance being cloned
    Octree(const Octree& other) : size(other.size), maxPointsPerNode(other.maxPointsPerNode),
            skylight_(other.skylight_), backgroundColor_(other.backgroundColor_), autoOptimize_(other.autoOptimize_.load()),
            streamingQueued_(false), skybox_(other.skybox_), regionTargetPoints_(other.regionTargetPoints_),
            minLodSize_(other.minLodSize_), minLodVolume_(other.minLodVolume_) {
        if (other.root_ != INVALID_IDX) root_ = cloneSubtree(other, other.root_);
        
        {
            s_lock lockOther(other.objectsMutex_);
            u_lock lockThis(objectsMutex_);
            for (const auto& pair : other.objects_) {
                objects_[pair.first] = std::make_shared<GridObject>(*pair.second);
            }
        }
        {
            s_lock lockOther(other.renderMaterials_.mutex);
            renderMaterials_.materials = other.renderMaterials_.materials;
            renderMaterials_.matMap = other.renderMaterials_.matMap;
            renderMaterials_.version = other.renderMaterials_.version;
        }
        startWorkerThread();
    }

    ///@brief Movement constructor handing off dynamic instances natively blocking old access
    ///@param other Target framework yielding data ownership gracefully
    Octree(Octree&& other) noexcept : size(other.size), maxPointsPerNode(other.maxPointsPerNode),
            skylight_(std::move(other.skylight_)), backgroundColor_(std::move(other.backgroundColor_)),
            autoOptimize_(other.autoOptimize_.load()),
            streamingQueued_(false), skybox_(std::move(other.skybox_)), regionTargetPoints_(other.regionTargetPoints_),
            minLodSize_(other.minLodSize_), minLodVolume_(other.minLodVolume_) {
        other.stopWorkerThread();
        root_ = other.root_;
        other.root_ = INVALID_IDX;
        
        {
            u_lock lockOther(other.objectsMutex_);
            u_lock lockThis(objectsMutex_);
            objects_ = std::move(other.objects_);
        }
        {
            u_lock lockOther(other.renderMaterials_.mutex);
            renderMaterials_.materials = std::move(other.renderMaterials_.materials);
            renderMaterials_.matMap = std::move(other.renderMaterials_.matMap);
            renderMaterials_.version = other.renderMaterials_.version;
        }
        
        {
            std::lock_guard<std::mutex> lock(other.taskMutex_);
            taskQueue_ = std::move(other.taskQueue_);
        }
        
        other.size = 0;
        startWorkerThread();
    }

    ///@brief Deep overriding assignment wiping internal state with new copy layout
    ///@param other The host structure defining copy overrides
    ///@return Current instance pointer modifying variables
    Octree& operator=(const Octree& other) {
        if (this == &other) return *this;
        
        stopWorkerThread();
        clear();
        
        size = other.size;
        maxPointsPerNode = other.maxPointsPerNode;
        skylight_ = other.skylight_;
        backgroundColor_ = other.backgroundColor_;
        autoOptimize_.store(other.autoOptimize_.load());
        streamingQueued_.store(false);
        skybox_ = other.skybox_;
        regionTargetPoints_ = other.regionTargetPoints_;
        minLodSize_ = other.minLodSize_;
        minLodVolume_ = other.minLodVolume_;

        if (other.root_ != INVALID_IDX) root_ = cloneSubtree(other, other.root_);
        
        {
            s_lock lockOther(other.objectsMutex_);
            u_lock lockThis(objectsMutex_);
            objects_.clear();
            for (const auto& pair : other.objects_) {
                objects_[pair.first] = std::make_shared<GridObject>(*pair.second);
            }
        }
        {
            s_lock lockOther(other.renderMaterials_.mutex);
            u_lock lockThis(renderMaterials_.mutex);
            renderMaterials_.materials = other.renderMaterials_.materials;
            renderMaterials_.matMap = other.renderMaterials_.matMap;
            renderMaterials_.version = other.renderMaterials_.version;
        }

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

        size = other.size;
        maxPointsPerNode = other.maxPointsPerNode;
        skylight_ = std::move(other.skylight_);
        backgroundColor_ = std::move(other.backgroundColor_);
        autoOptimize_.store(other.autoOptimize_.load());
        streamingQueued_.store(false);
        skybox_ = std::move(other.skybox_);
        regionTargetPoints_ = std::move(other.regionTargetPoints_);
        minLodSize_ = other.minLodSize_;
        minLodVolume_ = other.minLodVolume_;
        
        root_ = other.root_;
        other.root_ = INVALID_IDX;
        
        {
            u_lock lockOther(other.objectsMutex_);
            u_lock lockThis(objectsMutex_);
            objects_ = std::move(other.objects_);
        }
        {
            u_lock lockOther(other.renderMaterials_.mutex);
            u_lock lockThis(renderMaterials_.mutex);
            renderMaterials_.materials = std::move(other.renderMaterials_.materials);
            renderMaterials_.matMap = std::move(other.renderMaterials_.matMap);
            renderMaterials_.version = other.renderMaterials_.version;
        }

        {
            std::lock_guard<std::mutex> lock(other.taskMutex_);
            taskQueue_ = std::move(other.taskQueue_);
        }
        
        other.size = 0;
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
    size_t addFogVolume(const Vec3& minB, const Vec3& maxB, float density,
                        const Vec3& scatterColor = Vec3(0.9f, 0.86f, 0.78f),
                        const Vec3& absorption = Vec3::Zero(), float anisotropy = 0.0f) {
        fogVolumes_.push_back({minB.cwiseMin(maxB), minB.cwiseMax(maxB),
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

    ///@brief Brightens the finished picture and rolls off its highlights instead of clipping them. 0 turns both off
    void setExposure(float exposure) { vkCtx.exposure = std::max(0.0f, exposure); }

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
    ///@brief Most brick data to send to the GPU per frame, 0 to load everything a frame needs before drawing it
    void setBrickLoadLimit(uint64_t megabytes) { brickLoadLimit_ = megabytes * 1048576ull; }
    uint64_t getBrickLoadedBytes() const { return Grid::vkCtx.brickLoadedBytes; }
    uint32_t getBrickRegionsWaiting() const { return Grid::vkCtx.brickRegionsWaiting; }
    uint64_t getBrickMemoryBudget() const { return brickMemoryBudget_ / 1048576ull; }

    ///@brief Distance out to which bricks drew in full detail last frame
    float getBrickFullDetailDistance() const { return Grid::vkCtx.brickFullDetailDistance; }

    ///@brief Hard distance threshold where nodes will not render
    ///@param dist Absolute radius offset limiter value
    void setMaxDistance(float dist) {
        maxDistance_ = dist;
        keepDistance_ = dist * 1.2;
        maxDistSq_max = dist * dist;
        keepDistSq = keepDistance_ * keepDistance_;
    }
    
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
    bool insert(const T& data, const Vec3& pos, bool visible, Vec3 color, float size = 0.01f, bool active = true,
             int objectId = -1, float emittance = 0.0f, float roughness = 1.0f, float metallic = 0.0f, float transmission = 0.0f,
             float ior = 1.45f, Vec3 absorp = Vec3::Zero(), BodyType bType = BodyType::STATIC, float mass = 1.0f,
             float stiffness = 4000.0f, float breakForce = 60.0f, float damping = 0.4f) {
        return insertMaterial(data, pos, visible, color, size, active, objectId,
                              RenderMaterial(emittance, roughness, metallic, ior, absorp), transmission,
                              bType, mass, stiffness, breakForce, damping);
    }

    ///@brief insert with the render material given whole (Sellmeier coefficients included, so a
    ///       voxel needs no lookup after it is inserted to set them)
    bool insertMaterial(const T& data, const Vec3& pos, bool visible, Vec3 color, float size, bool active,
                        int objectId, const RenderMaterial& rmat, float transmission, BodyType bType, float mass,
                        float stiffness = 4000.0f, float breakForce = 60.0f, float damping = 0.4f, uint8_t colorBits = 0) {
        if (!pos.allFinite() || !nodeAt(root_)->contains(pos)) {
            return false;
        }
        bricksDirty_ = true;
        auto obj = getOrCreateObject(objectId);
        uint32_t rIdx = renderMaterials_.getOrAdd(rmat);
        
        PhysicsMaterial_ pmat{bType, mass, stiffness, breakForce, damping};
        uint16_t pIdx = obj->getOrAddPhysicsMaterial(pmat);
        Eigen::Vector4f color4(color.x(), color.y(), color.z(), std::clamp(1.0f - transmission, 0.0f, 1.0f));

        auto pointData = std::make_shared<NodeData>(data, pos, visible, color4, size, active, obj->id, rIdx, pIdx, bType == BodyType::STATIC);
        pointData->setColorBits(colorBits);
        
        if (insertRecursive(root_, pointData, 0)) {
            this->size++;
            obj->noteVoxel(pos, size);
            if (bType != BodyType::STATIC) {
                std::lock_guard<std::mutex> lock(physicsMutex_);
                activePhysicsNodes_.push_back(pointData);
            }
            if (bType == BodyType::RIGID) {
                bondRigidVoxel(pointData);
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
        auto neighbors = findInRadius(node->position, reach, -1);

        float strength = 60.0f;
        if (auto obj = getObject(node->objectId))
            strength = obj->getPhysicsMaterial(node->physMatIdx).breakForce;

        for (auto& nb : neighbors) {
            if (nb.get() == node.get() || !nb->isActive()) continue;

            BodyType nbType = BodyType::STATIC;
            if (auto obj = getObject(nb->objectId))
                nbType = obj->getPhysicsMaterial(nb->physMatIdx).type;

            float restLen = (node->position - nb->position).norm();
            if (restLen < 1e-5f) continue;

            if (nbType == BodyType::STATIC) {
                if (nb->objectId != node->objectId)
                    createBond(node, nb, restLen, strength, true);
            } else if (nbType == BodyType::RIGID && nb->objectId == node->objectId) {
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
        if (restLen < 0.0f) restLen = (a->position - b->position).norm();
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
        float restLen = (a->position - b->position).norm();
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
        std::vector<std::shared_ptr<NodeData>> nodes;
        collectNodesByObjectId(id, nodes);
        auto obj = getObject(id);
        if (!obj || nodes.empty()) return false;

        uint32_t omagic = 0x6f626a31;
        writeVal(out, omagic);

        Vec3 center;
        SplitPolicy sp;
        uint8_t oflags;
        {
            s_lock objLock(obj->objMutex);
            center = obj->centerPosition;
            sp = obj->splitPolicy;
            oflags = obj->objectFlags;
        }
        writeVec3(out, center);
        writeVal(out, sp);
        writeVal(out, oflags);

        uint32_t numVox = static_cast<uint32_t>(nodes.size());
        writeVal(out, numVox);
        for (const auto& pt : nodes) {
            writeVec3(out, pt->position - center);
            writeVal(out, pt->size);
            writeVec4(out, pt->color());
            uint8_t f = pt->flags.load(std::memory_order_relaxed);
            writeVal(out, f);
            RenderMaterial rmat = getRenderMaterial(pt->renderMatIdx);
            writeVal(out, rmat);
            PhysicsMaterial_ pmat = obj->getPhysicsMaterial(pt->physMatIdx);
            writeVal(out, pmat);
        }
        return true;
    }

    ///@brief Rebuilds an object from a stream, re-centered at placeAt.
    ///@param newObjectId Target id, or -1 to auto-assign.
    int deserializeObject(std::ifstream& in, const Vec3& placeAt, int newObjectId = -1) {
        bricksDirty_ = true;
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
        int assignedId = obj->id;
        {
            u_lock objLock(obj->objMutex);
            obj->centerPosition = placeAt;
            obj->splitPolicy = sp;
            obj->objectFlags = oflags;
        }

        uint32_t numVox = 0;
        readVal(in, numVox);
        for (uint32_t i = 0; i < numVox; ++i) {
            Vec3 relPos;
            float size;
            Eigen::Vector4f color;
            uint8_t f;
            RenderMaterial rmat;
            PhysicsMaterial_ pmat;
            readVec3(in, relPos);
            readVal(in, size);
            readVec4(in, color);
            readVal(in, f);
            readVal(in, rmat);
            readVal(in, pmat);

            uint32_t rIdx = getOrAddRenderMaterial(rmat);
            uint16_t pIdx = obj->getOrAddPhysicsMaterial(pmat);
            Vec3 worldPos = placeAt + relPos;

            bool visible = (f & VISIBLE_BIT) != 0;
            bool active  = (f & ACTIVE_BIT) != 0;
            bool staticb = pmat.type == BodyType::STATIC;

            auto pointData = std::make_shared<NodeData>(
                T{}, worldPos, visible, color, size, active, assignedId, rIdx, pIdx, staticb);
            if (insertRecursive(root_, pointData, 0)) {
                this->size++;
                obj->noteVoxel(pointData->position, size);
                if (pmat.type != BodyType::STATIC) {
                    std::lock_guard<std::mutex> lock(physicsMutex_);
                    activePhysicsNodes_.push_back(pointData);
                }
                if (pmat.type == BodyType::RIGID) bondRigidVoxel(pointData);
            }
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
    int loadObject(const std::string& filename, const Vec3& placeAt, int newObjectId = -1) {
        std::ifstream in(filename, std::ios::binary);
        if (!in) return -1;
        return deserializeObject(in, placeAt, newObjectId);
    }

    ///@brief Inserts a single voxel with a shared material/body config.
    bool addVoxel(const Vec3& pos, int objectId, Vec3 color, float voxel,
                  BodyType bType = BodyType::STATIC, float mass = 1.0f,
                  float emittance = 0.0f, float roughness = 1.0f, float metallic = 0.0f,
                  float transmission = 0.0f, float ior = 1.45f) {
        return insert(T{}, pos, true, color, voxel, true, objectId, emittance,
                      roughness, metallic, transmission, ior, Vec3::Zero(), bType, mass);
    }

    ///@brief Inserts a single voxel with a full material spec.
    bool addVoxel(const Vec3& pos, int objectId, float voxel, const VoxelMat& m) {
        return insertMaterial(T{}, pos, true, m.albedo, voxel, true, objectId, m.renderMaterial(), m.transmission, m.bType, m.mass,
                              4000.0f, 60.0f, 0.4f, m.colorBits());
    }

    ///@brief Filled or hollow axis-aligned box from a voxel lattice.
    ///@param dims Full extents in world units.
    int insertCube(const Vec3& center, const Vec3& dims, float voxel, Vec3 color,
                   int objectId = -1, bool hollow = false,
                   BodyType bType = BodyType::STATIC, float mass = 1.0f) {
        if (voxel <= 0.0f) return -1;
        auto obj = getOrCreateObject(objectId);
        int id = obj->id;
        {
            u_lock lock(obj->objMutex);
            obj->centerPosition = center;
        }
        Vec3 half = dims * 0.5f;
        int nx = std::max(1, (int)std::round(dims.x() / voxel));
        int ny = std::max(1, (int)std::round(dims.y() / voxel));
        int nz = std::max(1, (int)std::round(dims.z() / voxel));
        for (int i = 0; i < nx; ++i)
        for (int j = 0; j < ny; ++j)
        for (int k = 0; k < nz; ++k) {
            if (hollow && i > 0 && i < nx - 1 && j > 0 && j < ny - 1 && k > 0 && k < nz - 1)
                continue;
            Vec3 p = center - half + Vec3((i + 0.5f) * voxel, (j + 0.5f) * voxel, (k + 0.5f) * voxel);
            addVoxel(p, id, color, voxel, bType, mass);
        }
        return id;
    }

    ///@brief Filled or hollow sphere from a voxel lattice.
    ///@param shellThickness Hollow shell thickness, defaults to one voxel.
    int insertSphere(const Vec3& center, float radius, float voxel, Vec3 color,
                     int objectId = -1, bool hollow = false, float shellThickness = -1.0f,
                     BodyType bType = BodyType::STATIC, float mass = 1.0f) {
        if (voxel <= 0.0f || radius <= 0.0f) return -1;
        if (shellThickness <= 0.0f) shellThickness = voxel;
        auto obj = getOrCreateObject(objectId);
        int id = obj->id;
        {
            u_lock lock(obj->objMutex);
            obj->centerPosition = center;
        }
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
    int insertPyramid(const Vec3& center, float baseSize, float height, float voxel,
                      Vec3 color, int objectId = -1, bool hollow = false,
                      BodyType bType = BodyType::STATIC, float mass = 1.0f) {
        if (voxel <= 0.0f || height <= 0.0f) return -1;
        auto obj = getOrCreateObject(objectId);
        int id = obj->id;
        {
            u_lock lock(obj->objMutex);
            obj->centerPosition = center;
        }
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
    int insertCylinder(const Vec3& center, float radius, float height, float voxel,
                       Vec3 color, int objectId = -1, bool hollow = false,
                       float shellThickness = -1.0f,
                       BodyType bType = BodyType::STATIC, float mass = 1.0f) {
        if (voxel <= 0.0f || radius <= 0.0f || height <= 0.0f) return -1;
        if (shellThickness <= 0.0f) shellThickness = voxel;
        auto obj = getOrCreateObject(objectId);
        int id = obj->id;
        {
            u_lock lock(obj->objMutex);
            obj->centerPosition = center;
        }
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
    int insertCube(const Vec3& center, const Vec3& dims, float voxel, const VoxelMat& mat,
                   int objectId = -1, bool hollow = false) {
        if (voxel <= 0.0f) return -1;
        auto obj = getOrCreateObject(objectId);
        int id = obj->id;
        { u_lock lock(obj->objMutex); obj->centerPosition = center; }
        Vec3 half = dims * 0.5f;
        int nx = std::max(1, (int)std::round(dims.x() / voxel));
        int ny = std::max(1, (int)std::round(dims.y() / voxel));
        int nz = std::max(1, (int)std::round(dims.z() / voxel));
        for (int i = 0; i < nx; ++i)
        for (int j = 0; j < ny; ++j)
        for (int k = 0; k < nz; ++k) {
            if (hollow && i > 0 && i < nx - 1 && j > 0 && j < ny - 1 && k > 0 && k < nz - 1) continue;
            Vec3 p = center - half + Vec3((i + 0.5f) * voxel, (j + 0.5f) * voxel, (k + 0.5f) * voxel);
            addVoxel(p, id, voxel, mat);
        }
        return id;
    }

    ///@brief Filled or hollow sphere using a full material spec.
    int insertSphere(const Vec3& center, float radius, float voxel, const VoxelMat& mat,
                     int objectId = -1, bool hollow = false, float shellThickness = -1.0f) {
        if (voxel <= 0.0f || radius <= 0.0f) return -1;
        if (shellThickness <= 0.0f) shellThickness = voxel;
        auto obj = getOrCreateObject(objectId);
        int id = obj->id;
        { u_lock lock(obj->objMutex); obj->centerPosition = center; }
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
    int insertPyramid(const Vec3& center, float baseSize, float height, float voxel, const VoxelMat& mat,
                      int objectId = -1, bool hollow = false) {
        if (voxel <= 0.0f || height <= 0.0f) return -1;
        auto obj = getOrCreateObject(objectId);
        int id = obj->id;
        { u_lock lock(obj->objMutex); obj->centerPosition = center; }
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
    int insertCylinder(const Vec3& center, float radius, float height, float voxel, const VoxelMat& mat,
                       int objectId = -1, bool hollow = false, float shellThickness = -1.0f) {
        if (voxel <= 0.0f || radius <= 0.0f || height <= 0.0f) return -1;
        if (shellThickness <= 0.0f) shellThickness = voxel;
        auto obj = getOrCreateObject(objectId);
        int id = obj->id;
        { u_lock lock(obj->objMutex); obj->centerPosition = center; }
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
    int getRenderMaterialIndex(const Vec3& pos, float tolerance = 0.0001f) {
        auto pt = find(pos, -2, tolerance);
        if (!pt) return -1;
        return pt->renderMatIdx;
    }

    int getPhysicsMaterialIndex(const Vec3& pos, float tolerance = 0.0001f) {
        auto pt = find(pos, -2, tolerance);
        if (!pt) return -1;
        return pt->physMatIdx;
    }
    
    void collectObjectRecursive(uint32_t idx, const BoundingBox& bounds, int id, std::vector<std::shared_ptr<NodeData>>& results) {
        const OctreeNode* node = nodeAt(idx);
        if (!node || !boxIntersectsBox(node->bounds(), bounds)) return;
        ensureLoaded(idx, false);
        node = nodeAt(idx);
        for (const std::shared_ptr<NodeData>& pt : pointsView(idx))
            if (pt && pt->objectId == id && pt->isActive()) results.push_back(pt);
        if (node->isLeaf()) return;
        for (int i = 0; i < 8; ++i)
            if (node->hasChild(i)) collectObjectRecursive(node->firstChild + i, bounds, id, results);
    }

    ///@brief Keeps the box of a voxel's object around it after it moved
    void noteMoved(const NodeData& node) {
        const std::shared_ptr<GridObject> obj = getObject(node.objectId);
        if (obj) obj->noteReach(node.position, node.size);
    }

    uint32_t collectNodesByObjectId(int id, std::vector<std::shared_ptr<NodeData>>& results, int* outDepth = nullptr) {
        auto obj = getObject(id);
        if (!obj) return INVALID_IDX;
        
        BoundingBox bounds;
        {
            s_lock lock(obj->objMutex);
            if (obj->extent.isEmpty()) return INVALID_IDX;
            bounds = {obj->extent.min(), obj->extent.max()};
        }
        int depth = 0;
        const uint32_t commonNode = getHighestCommonNode(bounds, root_, 0, depth);
        if (outDepth) *outDepth = depth;
        collectObjectRecursive(commonNode, bounds, id, results);
        return commonNode;
    }

    bool updateRenderMaterial(int objectId, uint32_t index, const RenderMaterial& mat) {
        {
            u_lock lock(renderMaterials_.mutex);
            if (index >= renderMaterials_.materials.size()) return false;
            renderMaterials_.matMap.erase(renderMaterials_.materials[index]);
            renderMaterials_.materials[index] = mat;
            renderMaterials_.matMap[mat] = index;
            ++renderMaterials_.version;
        }
        std::vector<std::shared_ptr<NodeData>> nodes;
        if (root_ != INVALID_IDX) collectNodesByObjectId(objectId, nodes);
        for (auto& n : nodes) invalidateLODForPoint(n);
        return true;
    }
    
    bool updatePhysicsMaterial(int objectId, uint16_t index, const PhysicsMaterial_& pmat) {
        auto obj = getObject(objectId);
        if (!obj) return false;
        {
            u_lock lock(obj->objMutex);
            if (index >= obj->physicsMaterials.size()) return false;
            obj->physicsMaterialIndex.erase(obj->physicsMaterials[index]);
            obj->physicsMaterials[index] = pmat;
            obj->physicsMaterialIndex[pmat] = index;
        }
        markPhysicsCollidersDirty();
        return true;
    }

    bool rotateObject(int objectId, const Eigen::Matrix3f& rotation, const Vec3& pivot) {
        bricksDirty_ = true;
        if (root_ == INVALID_IDX) return false;
        std::vector<std::shared_ptr<NodeData>> nodes;
        collectNodesByObjectId(objectId, nodes);
        if (nodes.empty()) return false;

        BoundingBox oldBounds = getNodesBounds(nodes);
        int oldDepth = 0;
        uint32_t oldStart = getHighestCommonNode(oldBounds, root_, 0, oldDepth);

        size_t removed = removeObjectBatchRecursive(oldStart, objectId);
        size -= removed;

        for (auto& n : nodes) {
            Vec3 offset = n->position - pivot;
            n->position = pivot + (rotation * offset);
        }

        BoundingBox newBounds = getNodesBounds(nodes);

        int newDepth = 0;
        uint32_t newStart = getHighestCommonNode(newBounds, root_, 0, newDepth);

        size_t added = 0;
        for (auto& n : nodes) {
            if (insertRecursive(newStart, n, newDepth)) {
                added++;
            }
        }
        size += added;
        
        auto obj = getObject(objectId);
        if (obj) {
            u_lock lock(obj->objMutex);
            obj->centerPosition = pivot + (rotation * (obj->centerPosition - pivot));
            obj->frame.move(Eigen::Quaternionf(rotation), pivot, pivot);
            obj->extent = Eigen::AlignedBox3f(newBounds.first, newBounds.second);
        }
        
        return true;
    }

    bool rotateObjectCenter(int objectId, const Eigen::Matrix3f& rotation) {
        auto obj = getObject(objectId);
        if (!obj) return false;
        return rotateObject(objectId, rotation, obj->centerPosition);
    }

    bool subdivideObject(int objectId) {
        bricksDirty_ = true;
        if (root_ == INVALID_IDX) return false;
        std::vector<std::shared_ptr<NodeData>> nodes;
        int oldDepth = 0;
        uint32_t oldStart = collectNodesByObjectId(objectId, nodes, &oldDepth);
        if (nodes.empty()) return false;

        size_t removed = removeObjectBatchRecursive(oldStart, objectId);
        size -= removed;

        const std::shared_ptr<GridObject> sizeRecord = getObject(objectId);
        size_t added = 0;
        for (auto& n : nodes) {
            float newSize = n->size * 0.5f;
            float offset = newSize * 0.5f;
            
            for (int i = 0; i < 8; ++i) {
                Vec3 newPos = n->position;
                newPos.x() += (i & 1) ? offset : -offset;
                newPos.y() += (i & 2) ? offset : -offset;
                newPos.z() += (i & 4) ? offset : -offset;

                auto childNode = std::make_shared<NodeData>(*n);
                childNode->position = newPos;
                childNode->size = newSize;

                if (insertRecursive(oldStart, childNode, oldDepth)) {
                    added++;
                    if (sizeRecord) sizeRecord->noteVoxel(newPos, newSize);
                }
            }
        }
        size += added;
        return true;
    }

    bool smoothObject(int objectId) {
        bricksDirty_ = true;
        if (!subdivideObject(objectId)) return false;

        std::vector<std::shared_ptr<NodeData>> nodes;
        collectNodesByObjectId(objectId, nodes);

        std::unordered_set<std::shared_ptr<NodeData>> toRemove;
        std::vector<std::shared_ptr<NodeData>> toRemoveVec;
        
        for (auto& n : nodes) {
            int exposedFaces = 0;
            float step = n->size;
            const std::array<Vec3, 6> dirs = {
                Vec3(1, 0, 0), Vec3(-1, 0, 0),
                Vec3(0, 1, 0), Vec3(0, -1, 0),
                Vec3(0, 0, 1), Vec3(0, 0, -1)
            };
            
            for (const auto& dir : dirs) {
                auto neighbor = find(n->position + (dir * step), objectId, step * 0.25f);
                if (!neighbor || !neighbor->isActive() || neighbor->objectId != objectId) {
                    exposedFaces++;
                }
            }
            
            if (exposedFaces >= 3) {
                toRemove.insert(n);
                toRemoveVec.push_back(n);
            }
        }

        if (!toRemoveVec.empty()) {
            BoundingBox remBounds = getNodesBounds(toRemoveVec);
            int remDepth = 0;
            uint32_t start = getHighestCommonNode(remBounds, root_, 0, remDepth);
            size_t removed = removeSpecificNodesBatchRecursive(start, toRemove);
            size -= removed;
            const std::shared_ptr<GridObject> sizeRecord = getObject(objectId);
            if (sizeRecord) for (const auto& n : toRemoveVec) sizeRecord->noteVoxelRemoved(n->size);
        }
        
        return true;
    }

    void queuedset(const T& data, const Vec3& pos, bool visible, Vec3 color, float size = 0.01f, bool active = true,
             int objectId = -1, float emittance = 0.0f, float roughness = 1.0f, float metallic = 0.0f, float transmission = 0.0f,
             float ior = 1.45f, Vec3 absorp = Vec3::Zero(),
             BodyType bType = BodyType::STATIC, float mass = 1.0f) {
        enqueueTask([this, data, pos, visible, color, size, active, objectId, emittance, roughness, metallic, transmission, ior, absorp, bType, mass]() {
            if (!pos.allFinite() || !nodeAt(root_)->contains(pos)) {
                return;
            }
            auto obj = getOrCreateObject(objectId);
            RenderMaterial mat(emittance, roughness, metallic, ior, absorp);
            uint32_t rIdx = renderMaterials_.getOrAdd(mat);
            
            PhysicsMaterial_ pmat{bType, mass};
            uint16_t pIdx = obj->getOrAddPhysicsMaterial(pmat);

            Eigen::Vector4f color4(color.x(), color.y(), color.z(), std::clamp(1.0f - transmission, 0.0f, 1.0f));
            auto pointData = std::make_shared<NodeData>(data, pos, visible, color4, size, active, obj->id, rIdx, pIdx, bType == BodyType::STATIC);
            
            if (insertRecursive(root_, pointData, 0)) {
                this->size++;
                obj->noteVoxel(pointData->position, size);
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
        if (streamingQueued_.exchange(true, std::memory_order_acquire)) return;
        Vec3 camPos = cam.origin;
        Vec3 camDir = cam.direction.normalized();
        enqueueTask([this, camPos, camDir]() {
            if (root_ != INVALID_IDX) {
                updateStreamingRecursive(root_, camPos, camDir);
            }
            streamingQueued_.store(false, std::memory_order_release);
        });
    }

    bool save(const std::string& filename) {
        if (root_ == INVALID_IDX) return false;

        std::ofstream out(filename, std::ios::binary);
        if (!out) return false;

        uint32_t magic = 0x79676733;
        writeVal(out, magic);
        writeVal(out, maxPointsPerNode);
        writeVal(out, size);
        writeVal(out, regionTargetPoints_);
        
        writeVec3(out, skylight_);
        writeVec3(out, backgroundColor_);
        
        writeVec3(out, nodeAt(root_)->bounds().first);
        writeVec3(out, nodeAt(root_)->bounds().second);

        {
            s_lock matLock(renderMaterials_.mutex);
            uint32_t numRMat = renderMaterials_.materials.size();
            writeVal(out, numRMat);
            for (const auto& mat : renderMaterials_.materials) {
                writeVal(out, mat);
            }
        }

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
                writeVec3(out, obj->centerPosition);
                
                uint32_t numPMat = obj->physicsMaterials.size();
                writeVal(out, numPMat);
                for (const auto& pmat : obj->physicsMaterials) {
                    writeVal(out, pmat);
                }
            }
        }

        serializeSubtree(out, root_);
        
        out.close();
        std::cout << "successfully saved grid to " << filename << std::endl;
        return true;
    }

    bool load(const std::string& filename) {
        std::ifstream in(filename, std::ios::binary);
        if (!in) return false;

        uint32_t magic;
        readVal(in, magic);
        if (magic != 0x79676733) {
            std::cerr << "Invalid Octree file format" << std::endl;
            return false;
        }

        readVal(in, maxPointsPerNode);
        readVal(in, size);
        readVal(in, regionTargetPoints_);
        
        readVec3(in, skylight_);
        readVec3(in, backgroundColor_);

        Vec3 minBound, maxBound;
        readVec3(in, minBound);
        readVec3(in, maxBound);

        {
            u_lock matLock(renderMaterials_.mutex);
            renderMaterials_.materials.clear();
            renderMaterials_.matMap.clear();
            uint32_t numRMat = 0;
            readVal(in, numRMat);
            renderMaterials_.materials.resize(numRMat);
            for (uint32_t j = 0; j < numRMat; ++j) {
                readVal(in, renderMaterials_.materials[j]);
                renderMaterials_.matMap[renderMaterials_.materials[j]] = j;
            }
            ++renderMaterials_.version;
        }

        {
            u_lock lock(objectsMutex_);
            objects_.clear();
            uint32_t numObjects = 0;
            readVal(in, numObjects);
            for (uint32_t i = 0; i < numObjects; ++i) {
                int id;
                readVal(in, id);
                auto obj = std::make_shared<GridObject>(id);
                readVal(in, obj->objectFlags);
                readVal(in, obj->splitPolicy);
                readVec3(in, obj->centerPosition);
                
                uint32_t numPMat;
                readVal(in, numPMat);
                obj->physicsMaterials.resize(numPMat);
                for (uint32_t j = 0; j < numPMat; ++j) {
                    readVal(in, obj->physicsMaterials[j]);
                }
                objects_[id] = obj;
            }
        }

        store_.clear();
        root_ = store_.add(OctreeNode(minBound, maxBound));
        deserializeSubtree(in, root_);

        in.close();
        std::cout << "successfully loaded grid from " << filename << std::endl;
        return true;
    }

    std::shared_ptr<NodeData> find(const Vec3& pos, int objectId = -2, float tolerance = EPSILON, uint32_t node = INVALID_IDX) {
        if (node == INVALID_IDX) node = root_;
        return findRecursive(node, pos, objectId, tolerance);
    }

    std::shared_ptr<NodeData> findwNode(const Vec3& pos, uint32_t node, int objectId = -2, float tolerance = EPSILON) {
        return findRecursive(node, pos, objectId, tolerance);
    }

    bool inGrid(Vec3 pos) {
        return nodeAt(root_)->contains(pos);
    }

    bool remove(const Vec3& pos, float tolerance = EPSILON) {
        bricksDirty_ = true;
        auto pt = find(pos, -2, tolerance);
        if (!pt) return false;
        if (removeRecursive(root_, pt->getCubeBounds(), pt)) {
            size--;
            const std::shared_ptr<GridObject> sizeRecord = getObject(pt->objectId);
            if (sizeRecord) sizeRecord->noteVoxelRemoved(pt->size);
            return true;
        }
        return false;
    }

    std::vector<std::shared_ptr<NodeData>> findInRadius(const Vec3& center, float radius, int objectid = -1) {
        std::vector<std::shared_ptr<NodeData>> results;
        
        float radiusSq = radius * radius;
        int depth = 0;
        uint32_t startingPoint = getHighestCommonNodeRecursive(center - Vec3::Constant(radius), center + Vec3::Constant(radius), root_, depth);
        searchNodeRecursive(startingPoint, center, radiusSq, objectid, results);
        
        return results;
    }
    
    void makeObjectFluid(int objectId, float newMass, BodyType newType = BodyType::FLUID) {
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

    std::vector<std::weak_ptr<NodeData>> getWeakNodesByObjectId(int objectId) {
        std::vector<std::shared_ptr<NodeData>> nodes;
        if (root_ != INVALID_IDX) collectNodesByObjectId(objectId, nodes);
        std::vector<std::weak_ptr<NodeData>> weakNodes;
        weakNodes.reserve(nodes.size());
        for (auto& n : nodes) weakNodes.push_back(n);
        return weakNodes;
    }

    bool update(const Vec3& pos, const T& newData) {
        auto pointData = find(pos);
        if (!pointData) return false;
        else pointData->data = newData;
        invalidateLODForPoint(pointData);
        return true;
    }

    void queuedupdate(const Vec3 pos, const T newData) {
        bricksDirty_ = true;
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

    bool update(const Vec3& oldPos, const Vec3& newPos, const T& newData, bool newVisible = true, 
                Vec3 newColor = Vec3(1.0f, 1.0f, 1.0f), float newSize = 0.01f, bool newActive = true,
                int newObjectId = -2, float newEmittance = -1.0f, float newRoughness = -1.0f, 
                float newMetallic = -1.0f, float newTransmission = -1.0f, float newIor = -1.0f, float tolerance = EPSILON) {

        auto pointData = find(oldPos, -2, tolerance);
        if (!pointData) return false;

        const std::shared_ptr<GridObject> sizeRecord = getOrCreateObject(newObjectId != -2 ? newObjectId : pointData->objectId);
        const float oldSize = pointData->size;
        const std::shared_ptr<GridObject> oldSizeRecord = getObject(pointData->objectId);
        
        removeRecursive(root_, pointData->getCubeBounds(), pointData);
        
        pointData->data = newData;
        pointData->position = newPos;
        pointData->setVisible(newVisible);
        
        if (newColor != Vec3(1.0f, 1.0f, 1.0f)) {
            pointData->setRgb(newColor);
        }
        if (newSize > 0) pointData->size = newSize;
        pointData->setActive(newActive);
        pointData->objectId = sizeRecord->id;
        
        RenderMaterial mat = renderMaterials_.get(pointData->renderMatIdx);
        
        if (newEmittance >= 0) mat.chromaticity = packRGB9E5(Vec3::Constant(newEmittance));
        if (newRoughness >= 0) mat.roughness = newRoughness;
        if (newMetallic >= 0) mat.metallic = newMetallic;
        if (newTransmission >= 0) pointData->setOpacity(1.0f - newTransmission);
        if (newIor >= 0) sellmeierFromConstant(newIor, mat.sellB, mat.sellC);
        
        pointData->renderMatIdx = renderMaterials_.getOrAdd(mat);
        
        bool res = insertRecursive(root_, pointData, 0);
        
        if(!res) {
            size--;
        }
        if (res) sizeRecord->noteVoxel(pointData->position, pointData->size);
        if (oldSizeRecord && (!res || sizeRecord != oldSizeRecord || pointData->size != oldSize)) {
            oldSizeRecord->noteVoxelRemoved(oldSize);
        }

        return res;
    }

    bool move(const Vec3& pos, const Vec3& newPos) {
        bricksDirty_ = true;
        auto pointData = find(pos);
        if (!pointData) return false;

        removeRecursive(root_, pointData->getCubeBounds(), pointData);
        pointData->position = newPos;

        if (insertRecursive(root_, pointData, 0)) {
            return true;
        }
        size--;
        return false;
    }

    void queuedmove(const Vec3 pos, const Vec3 newPos) {
        bricksDirty_ = true;
        enqueueTask([this, pos, newPos]() {
            auto pointData = find(pos);
            if (!pointData) return;

            removeRecursive(root_, pointData->getCubeBounds(), pointData);
            pointData->position = newPos;

            if (insertRecursive(root_, pointData, 0)) {
                return;
            }
            size--;
            return;
        });
    }

    void queuedupdate(const Vec3 pos, const Vec3 newPos, const T newData) {
        bricksDirty_ = true;
        enqueueTask([this, pos, newPos, newData]() {
            auto pointData = find(pos);
            if (!pointData) return;
            
            removeRecursive(root_, pointData->getCubeBounds(), pointData);
            
            auto newPointData = std::make_shared<NodeData>(*pointData);
            newPointData->position = newPos;
            newPointData->data = newData;
            
            if (!insertRecursive(root_, newPointData, 0)) {
                size--;
            }
        });
    }

    bool setObjectId(const Vec3& pos, int objectId, float tolerance = EPSILON) {
        auto pointData = find(pos, -2, tolerance);
        if (!pointData) return false;
        const std::shared_ptr<GridObject> oldSizeRecord = getObject(pointData->objectId);
        const std::shared_ptr<GridObject> sizeRecord = getOrCreateObject(objectId);
        pointData->objectId = sizeRecord->id;
        sizeRecord->noteVoxel(pointData->position, pointData->size);
        if (oldSizeRecord && oldSizeRecord != sizeRecord) oldSizeRecord->noteVoxelRemoved(pointData->size);
        invalidateLODForPoint(pointData);
        bricksDirty_ = true;   // the voxel moves to another brick object
        return true;
    }

    bool updateData(const Vec3& pos, const T& newData, float tolerance = EPSILON) {
        auto pointData = find(pos, -2, tolerance);
        if (!pointData) return false;
        pointData->data = newData;
        invalidateLODForPoint(pointData);
        return true;
    }

    bool setActive(const Vec3& pos, bool active, float tolerance = EPSILON) {
        auto pointData = find(pos, -2, tolerance);
        if (!pointData) return false;
        pointData->setActive(active);
        brickRefreshVoxel(pointData);
        return true;
    }

    bool setVisible(const Vec3& pos, bool visible, float tolerance = EPSILON) {
        auto pointData = find(pos, -2, tolerance);
        if (!pointData) return false;
        pointData->setVisible(visible);
        brickRefreshVoxel(pointData);
        return true;
    }

    bool setColor(const Vec3& pos, Vec3 color, float tolerance = EPSILON) {
        auto pointData = find(pos, -2, tolerance);
        if (!pointData) return false;
        pointData->setRgb(color);
        brickRefreshVoxel(pointData);
        return true;
    }

    void queuedsetColor(const Vec3& pos, Vec3 color, float tolerance = EPSILON) {
        bricksDirty_ = true;
        enqueueTask([this, pos, color, tolerance]() {
            uint32_t node = root_;
            auto pointData = findwNode(pos, node, -2, tolerance);
            if (!pointData) return;
            {
                u_lock lock(store_.stripe(node));
                pointData->setRgb(color);
            }
            invalidateLODForPoint(pointData);
            return;
        });
    }

    bool setEmittance(const Vec3& pos, float emittance, float tolerance = EPSILON) {
        return setEmittance(pos, Vec3::Constant(emittance), tolerance);
    }

    bool setEmittance(const Vec3& pos, const Vec3& chromaticity, float tolerance = EPSILON) {
        auto pointData = find(pos, -2, tolerance);
        if (!pointData) return false;
        RenderMaterial mat = renderMaterials_.get(pointData->renderMatIdx);
        mat.chromaticity = packRGB9E5(chromaticity);
        pointData->renderMatIdx = renderMaterials_.getOrAdd(mat);
        brickRefreshVoxel(pointData);
        return true;
    }

    bool setIor(const Vec3& pos, float ior, float tolerance = EPSILON) {
        auto pointData = find(pos, -2, tolerance);
        if (!pointData) return false;
        RenderMaterial mat = renderMaterials_.get(pointData->renderMatIdx);
        sellmeierFromConstant(ior, mat.sellB, mat.sellC);
        pointData->renderMatIdx = renderMaterials_.getOrAdd(mat);
        brickRefreshVoxel(pointData);
        return true;
    }

    bool setSellmeier(const Vec3& pos, const v3half& B, const v3half& C, float tolerance = EPSILON) {
        auto pointData = find(pos, -2, tolerance);
        if (!pointData) return false;
        RenderMaterial mat = renderMaterials_.get(pointData->renderMatIdx);
        mat.sellB = B;
        mat.sellC = C;
        pointData->renderMatIdx = renderMaterials_.getOrAdd(mat);
        brickRefreshVoxel(pointData);
        return true;
    }

    bool setRoughness(const Vec3& pos, float roughness, float tolerance = EPSILON) {
        auto pointData = find(pos, -2, tolerance);
        if (!pointData) return false;
        RenderMaterial mat = renderMaterials_.get(pointData->renderMatIdx);
        mat.roughness = roughness;
        pointData->renderMatIdx = renderMaterials_.getOrAdd(mat);
        brickRefreshVoxel(pointData);
        return true;
    }

    bool setMetallic(const Vec3& pos, float metallic, float tolerance = EPSILON) {
        auto pointData = find(pos, -2, tolerance);
        if (!pointData) return false;
        RenderMaterial mat = renderMaterials_.get(pointData->renderMatIdx);
        mat.metallic = metallic;
        pointData->renderMatIdx = renderMaterials_.getOrAdd(mat);
        brickRefreshVoxel(pointData);
        return true;
    }

    bool setTransmission(const Vec3& pos, float transmission, float tolerance = EPSILON) {
        auto pointData = find(pos, -2, tolerance);
        if (!pointData) return false;
        pointData->setOpacity(1.0f - transmission);
        brickRefreshVoxel(pointData);
        return true;
    }

    ///@param amount How round an object is shaded: 0 shows every voxel's faces, 1 only its overall shape
    void setObjectSmoothness(int objectId, float amount) {
        getOrCreateObject(objectId)->setSmoothness(amount);
        bricksDirty_ = true;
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
        std::array<uint32_t, COLOR_GROUPS>& noise = getOrCreateObject(objectId)->noise;
        if (group < 0) noise.fill(packNoise(range, size));
        else noise[size_t(group) % COLOR_GROUPS] = packNoise(range, size);
        bricksDirty_ = true;
    }

    void setMaterialByObjectId(int objectId, float emittance, float roughness, float metallic) {
        getOrCreateObject(objectId);
        std::vector<std::shared_ptr<NodeData>> nodes;
        collectNodesByObjectId(objectId, nodes);
        for (auto& n : nodes) {
            RenderMaterial mat = renderMaterials_.get(n->renderMatIdx);
            mat.chromaticity = packRGB9E5(Vec3::Constant(emittance));
            mat.roughness = roughness;
            mat.metallic = metallic;
            n->renderMatIdx = renderMaterials_.getOrAdd(mat);
            invalidateLODForPoint(n);
        }
    }

    bool raycast(const Vec3& origin, const Vec3& direction, float maxDist, RayHit& hit,
                 const std::shared_ptr<NodeData>& ignoreNode = nullptr, bool hitOnlySolid = false, bool resolvePenetration = false,
                 const std::vector<std::vector<PhysicsMaterial_>>* solidClassMats = nullptr) {
        if (root_ == INVALID_IDX) return false;

        Ray ray(origin, direction.normalized());
        
        float tMin, tMax;
        if (!rayBoxIntersect(ray, nodeAt(root_)->bounds(), tMin, tMax)) return false;
        tMax = std::min(tMax, maxDist);
        
        float currentMaxDist = maxDist;
        std::shared_ptr<NodeData> bestNode = nullptr;

        struct StackItem {
            uint32_t node;
            float tMin;
            float tMax;
        };
        
        StackItem stack[128];
        int stackPtr = 0;
        stack[stackPtr++] = {root_, std::max(0.0f, tMin), tMax};

        const float ro[3] = {ray.origin.x(), ray.origin.y(), ray.origin.z()};
        const float rd_inv[3] = {ray.invDir.x(), ray.invDir.y(), ray.invDir.z()};
        const int s[3] = {ray.sign[0], ray.sign[1], ray.sign[2]};

        while(stackPtr > 0) {
            StackItem current = stack[--stackPtr];
            
            if (current.tMin > currentMaxDist) continue;

            uint32_t nodeIdx = current.node;
            OctreeNode* node = nodeAt(nodeIdx);
            if (!node) continue;

            if (!node->isLoaded()) {
                ensureLoaded(nodeIdx, true);
                continue;
            }

            for (const auto& pt : pointsView(nodeIdx)) {
                if (!pt || !pt->isActive() || pt == ignoreNode) continue;
                if (hitOnlySolid) {
                    bool isFluid = false;
                    if (solidClassMats) {
                        int oi = pt->objectId + 1;
                        if (oi >= 0 && oi < (int)solidClassMats->size()) {
                            const auto& mats = (*solidClassMats)[oi];
                            if (pt->physMatIdx < mats.size() && mats[pt->physMatIdx].type == BodyType::FLUID)
                                isFluid = true;
                        }
                    } else {
                        s_lock objLock(objectsMutex_);
                        auto it = objects_.find(pt->objectId);
                        if (it != objects_.end() && it->second->getPhysicsMaterial(pt->physMatIdx).type == BodyType::FLUID)
                            isFluid = true;
                    }
                    if (isFluid) continue;
                }
                
                BoundingBox bounds = pt->getCubeBounds();
                const float b[2][3] = {
                    {bounds.first.x(), bounds.first.y(), bounds.first.z()},
                    {bounds.second.x(), bounds.second.y(), bounds.second.z()}
                };

                float tmin_pt = (b[s[0]][0] - ro[0]) * rd_inv[0];
                float tmax_pt = (b[1 - s[0]][0] - ro[0]) * rd_inv[0];

                float tymin = (b[s[1]][1] - ro[1]) * rd_inv[1];
                float tymax = (b[1 - s[1]][1] - ro[1]) * rd_inv[1];

                if ((tmin_pt > tymax) || (tymin > tmax_pt)) continue;
                if (tymin > tmin_pt) tmin_pt = tymin;
                if (tymax < tmax_pt) tmax_pt = tymax;

                float tzmin = (b[s[2]][2] - ro[2]) * rd_inv[2];
                float tzmax = (b[1 - s[2]][2] - ro[2]) * rd_inv[2];

                if ((tmin_pt > tzmax) || (tzmin > tmax_pt)) continue;
                if (tzmin > tmin_pt) tmin_pt = tzmin;
                if (tzmax < tmax_pt) tmax_pt = tzmax;

                if (tmax_pt >= std::max(0.0f, tmin_pt) && tmax_pt >= 0.0f) {
                    float t = (tmin_pt < 0.0f) ? (resolvePenetration ? 0.0f : tmax_pt) : tmin_pt;
                    
                    if (t >= 0 && t <= currentMaxDist && t <= current.tMax + 0.001f) {
                        currentMaxDist = t;
                        bestNode = pt;
                    }
                }
            }

            if (node->isLeaf()) continue;

            // Traverse children
            float t0 = current.tMin;
            float t1 = current.tMax;

            float ttt_x = (node->center.x() - ro[0]) * rd_inv[0];
            float ttt_y = (node->center.y() - ro[1]) * rd_inv[1];
            float ttt_z = (node->center.z() - ro[2]) * rd_inv[2];

            int currIdx = ((t0 >= ttt_x) ? 1 : 0) | ((t0 >= ttt_y) ? 2 : 0) | ((t0 >= ttt_z) ? 4 : 0);

            struct ChildInterval { uint32_t node; float tMin; float tMax; };
            ChildInterval children[4];
            int childCount = 0;

            while (t0 < t1 && t0 <= currentMaxDist) {
                float next_tx = (currIdx & 1) ? t1 : ttt_x;
                float next_ty = (currIdx & 2) ? t1 : ttt_y;
                float next_tz = (currIdx & 4) ? t1 : ttt_z;

                float tNext = std::min({next_tx, next_ty, next_tz});
                int physIdx = currIdx ^ ray.signMask;

                if (node->hasChild(physIdx)) {
                    children[childCount++] = {node->firstChild + (uint32_t)physIdx, t0, tNext};
                }

                t0 = tNext;
                currIdx |= ((next_tx <= tNext) ? 1 : 0) | ((next_ty <= tNext) ? 2 : 0) | ((next_tz <= tNext) ? 4 : 0);
            }

            if (stackPtr + childCount > 128) continue;

            for (int i = childCount - 1; i >= 0; --i) {
                stack[stackPtr++] = {children[i].node, children[i].tMin, children[i].tMax};
            }
        }
        
        if (bestNode) {
            hit.node = bestNode;
            hit.distance = currentMaxDist;
            hit.hitPoint = ray.origin + ray.dir * currentMaxDist;

            BoundingBox bounds = bestNode->getCubeBounds();
            Vec3 dMin = (hit.hitPoint - bounds.first).cwiseAbs();
            Vec3 dMax = (hit.hitPoint - bounds.second).cwiseAbs();
            
            float minDist = std::numeric_limits<float>::max();
            int minAxis = 0;
            float sign = 1.0f;
            
            for (int i = 0; i < Dim; ++i) {
                if (dMin[i] < minDist) {
                    minDist = dMin[i];
                    minAxis = i;
                    sign = -1.0f;
                }
                if (dMax[i] < minDist) {
                    minDist = dMax[i];
                    minAxis = i;
                    sign = 1.0f;
                }
            }
            hit.normal = Vec3::Zero();
            hit.normal[minAxis] = sign;
            return true;
        }
        
        return false;
    }

    ///@brief Builds a world-space ray for pixel (px,py) matching the render convention.
    ///@param outOrigin,outDir Receives the ray origin and normalized direction.
    void pixelToRay(const Camera& cam, int px, int py, int width, int height, Vec3& outOrigin, Vec3& outDir) const;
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

    ///@brief Supersamples the guide's colour where voxels are small on screen: pixels whose voxel
    ///       covers fewer than voxelPixels pixels take 4 more colour samples. Steadies far thin
    ///       geometry (on a far-heavy view: 21% less colour shimmer beyond 40 m, about 3x the guide's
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
    void rebuildBricks(float voxelSize = 0.0f);
    void markBricksDirty() { bricksDirty_ = true; }
    void brickSetVoxel(int objectId, const Vec3& worldPos, uint8_t paletteIdx);
    const BrickWorld& brickWorld() const { return brickWorld_; }
    ///@brief Bytes of brick data last laid out for the GPU (headers, object records, palette data,
    ///       occupancy, palettes, boxes), without buffer slack or acceleration structures
    size_t brickGpuBytes() const { return brickGpu_.bytes(); }

private:
    BrickWorld brickWorld_;
    BrickGPUData brickGpu_;
    ///@brief Emissive voxels of the brick world as light proxies, in the point-array format
    std::vector<GPURenderData> brickLightPoints_;
    uint64_t lightsVersion_ = 1;
    uint64_t uploadedLightsVersion_ = 0;
    uint64_t uploadedMaterialVersion_ = ~0ull;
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
    bool bricksDirty_ = true;
    bool bricksUploaded_ = false;
    ///@brief What the last ensureBricksUploaded changed, for the radiance volume update
    bool brickUploadWasFull_ = false;
    std::vector<uint32_t> brickUploadTouched_;
    std::vector<GPUAabb> brickUploadVacated_;
    ///@property Bounds of every full-detail brick box, kept between frames (widened by changed boxes,
    ///       recomputed on a full upload)
    Vec3 brickBoundsMin_ = Vec3::Zero();
    Vec3 brickBoundsMax_ = Vec3::Ones();

    ///@brief Whether a GPU brick index lies in the moving objects' region
    bool brickInDynamicRegion(uint32_t brick) const;
    ///@brief Widens lo/hi by the boxes of bricks first .. first + count - 1
    void brickBoxesBounds(uint32_t first, uint32_t count, Vec3& lo, Vec3& hi) const;
    ///@brief Full rebuild or partial upload as needed; returns the bounds of all bricks
    void ensureBricksUploaded(Vec3& boundsMin, Vec3& boundsMax);
    ///@brief Scene setup shared by the wavefront paths: bricks, materials, light proxies on
    ///       every GPU. Returns whether the geometry changed since the previous frame.
    bool prepareWavefrontScene(Vec3& boundsMin, Vec3& boundsMax, int& emissiveCount);
    ///@brief Queue the radiance volume update matching the last ensureBricksUploaded
    void updateBrickRadianceVolume(const Camera& cam, const Vec3& boundsMin, const Vec3& boundsMax);
    void refreshObjectFrames();
    ///@brief Gives palette entries their group's noise and marks those whose surfaces can use cached lighting
    ///@param g Flattened brick world, before upload
    void finishPalette(BrickGPUData& g) const;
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
    void placeProbeGrid(const Camera& cam, const Vec3& sceneMin, const Vec3& sceneMax,
                        Vec3& origin, Vec3& spacing, Eigen::Vector3i& scroll) const;

    ///@brief Edge length of the radiance volume once the scene is larger; it then follows the camera
    float giVolumeSize_ = 64.0f;
    ///@brief Probe spacing once the scene is larger than the probe grid; it then follows the camera
    float giProbeSpacing_ = 2.0f;
    ///@brief ensureBricksUploaded + materials, brick light proxies and the radiance volume.
    ///       Used by the fast and gamestyle frames, which have no other light list.
    void prepareBrickFrame(const Camera& cam, int& emissiveCount);
    void rebuildBrickLights();
    ///@brief Whether any object owning one of these GPU brick slots has an emissive palette entry
    bool touchedBricksCanEmit(const std::vector<uint32_t>& touched) const;

    ///@brief Lists an object's lattice pitch: its smallest voxel, rounded to 1e-5
    static void setBrickPitch(BrickWorld& world, int objectId, float smallestVoxel) {
        if (smallestVoxel > 0.0f) world.objectPitch[objectId] = std::round(smallestVoxel * 1e5f) / 1e5f;
    }

    ///@brief Lowers smallest to pitch if that is smaller (0 in smallest: none yet)
    static void lowerPitch(float& smallest, float pitch) {
        if (pitch > 0.0f && (smallest <= 0.0f || pitch < smallest)) smallest = pitch;
    }

    ///@brief Adds the visible voxels of a subtree's loaded part to the bricks
    void insertBrickVoxels(uint32_t idx, BrickWorld& world) const {
        const OctreeNode* n = store_.ptr(idx);
        if (!n) return;
        if (n->isLoaded()) {
            for (const std::shared_ptr<NodeData>& pt : pointsView(idx)) {
                if (!pt || !pt->isActive() || !pt->isVisible()) continue;
                brickInsertVoxel(world, VoxelSource{pt->position, pt->size, pt->rgba,
                                                    pt->renderMatIdx, pt->physMatIdx, pt->objectId,
                                                    uint16_t((pt->isStatic() ? PALETTE_FLAG_STATIC : 0) | pt->colorBits())});
            }
        }
        if (n->isLeaf() || n->firstChild == INVALID_IDX) return;
        for (int i = 7; i >= 0; --i) {
            if (n->hasChild(i)) insertBrickVoxels(n->firstChild + i, world);
        }
    }

    void copyObjectLook(BrickObject& obj) const {
        const std::shared_ptr<GridObject> from = getObject(obj.objectId);
        if (!from) return;
        obj.smoothness = from->smoothness();
        obj.noise = from->noise;
        obj.frame = from->frame;
    }

    ///@brief Builds the bricks of every visible voxel in the tree
    ///@param voxelSize Lattice pitch for every object, 0 for each object's own smallest voxel
    BrickWorld buildBrickWorld(float voxelSize) const {
        BrickWorld world;
        if (voxelSize > 0.0f) {
            world.voxelSize = voxelSize;
        } else {
            measureVoxelSizes(true);
            s_lock lock(objectsMutex_);
            for (const auto& kv : objects_) setBrickPitch(world, kv.first, kv.second->smallestVoxel.load());
        }
        insertBrickVoxels(root_, world);
        for (auto& kv : world.objects) {
            kv.second.pruneEmpty();
            copyObjectLook(kv.second);
        }
        if (voxelSize <= 0.0f) {
            for (const auto& kv : world.objects) lowerPitch(world.voxelSize, kv.second.voxelSize);
            if (world.objects.empty()) {
                for (const auto& kv : movingObjects_) lowerPitch(world.voxelSize, kv.second.voxelSize);
            }
        }
        return world;
    }

    ///@brief Keep the brick world in sync with a voxel that physics moved from oldPos to
    ///       its current position. Cheap; the GPU copy is refreshed on the next brick frame.
    void brickMoveVoxel(const NodeData& node, const Vec3& oldPos) {
        if (!bricksUploaded_ || bricksDirty_) return;
        auto it = brickWorld_.objects.find(node.objectId);
        if (it == brickWorld_.objects.end()) {
            bricksDirty_ = true;
            return;
        }
        BrickObject& obj = it->second;
        if (node.size < obj.voxelSize * 0.999f) {   // finer than the object's lattice: re-pitch it
            bricksDirty_ = true;
            return;
        }
        const uint32_t color = node.rgba;
        VoxelSource v{oldPos, node.size, color, node.renderMatIdx, node.physMatIdx, node.objectId};
        brickRasterizeVoxel(brickWorld_, obj, v, BRICK_EMPTY);
        if (!node.isActive() || !node.isVisible()) return;

        size_t brickCountBefore = obj.bricks.size();
        size_t paletteBefore = obj.palette.size();
        v.position = node.position;
        uint8_t pal = obj.paletteIndex(PaletteEntry{color, node.renderMatIdx, node.physMatIdx,
                                                    uint16_t((node.isStatic() ? PALETTE_FLAG_STATIC : 0) | node.colorBits())});
        brickRasterizeVoxel(brickWorld_, obj, v, pal);
        obj.recolor = true;
        // a new brick changes the BLAS primitive set, and a new palette entry does not fit the
        // GPU palette packed per object (an edit made a new colour or material): both need a full rebuild
        if (obj.bricks.size() != brickCountBefore || obj.palette.size() != paletteBefore) bricksDirty_ = true;
    }

    ///@brief An object drawn from a voxel list each frame instead of from the tree (setMovingObject)
    struct MovingObject {
        float voxelSize = 0.0f;
        Vec3 anchor = Vec3::Zero();
        Vec3 extentMin = Vec3::Zero();
        Vec3 extentMax = Vec3::Zero();
        std::vector<ObjectVoxel> voxels;
        uint32_t renderMatIdx = 0;
        float transmission = 0.0f;
    };
    std::unordered_map<int, MovingObject> movingObjects_;

    ///@brief Lays a moving object into its brick object: a fixed block of bricks covering its
    ///       extent, whose lattice origin follows the anchor, cleared and filled with the voxels.
    ///       The block never changes shape, so a moving object only rewrites those bricks
    ///@param allocate Create the block's bricks (a full rebuild); otherwise they must exist
    ///@return False when the palette had to grow (a new colour), which needs a full upload
    bool layOutMovingObject(BrickObject& obj, const MovingObject& m, bool allocate) {
        const float v = m.voxelSize;
        Eigen::Vector3i cells;
        for (int a = 0; a < 3; ++a) {
            obj.origin[a] = std::floor((m.anchor[a] + m.extentMin[a]) / v) * v;
            cells[a] = int(std::ceil((m.extentMax[a] - m.extentMin[a]) / v)) + 1;   // +1: the origin snaps down
        }
        obj.originSet = true;
        obj.frame.origin = m.anchor;
        const Eigen::Vector3i bricks = (cells.array() + (BRICK_DIM - 1)) / BRICK_DIM;
        if (allocate) {
            for (int z = 0; z < bricks.z(); ++z)
                for (int y = 0; y < bricks.y(); ++y)
                    for (int x = 0; x < bricks.x(); ++x) obj.brickAt(BrickKey{x, y, z});
        }
        for (Brick& b : obj.bricks) {
            b.occ.fill(0);
            b.mat.fill(0);
            b.count = 0;
            b.dirty = true;
        }
        obj.dirty = true;
        obj.voxelCount = 0;
        const Eigen::Vector3i limit = bricks * BRICK_DIM;
        bool paletteFits = true;
        for (const ObjectVoxel& vox : m.voxels) {
            const Eigen::Vector3i c = obj.toLattice(vox.position);
            if ((c.array() < 0).any() || (c.array() >= limit.array()).any()) continue;   // outside the extent
            const Eigen::Vector4f rgba(vox.color.x(), vox.color.y(), vox.color.z(), std::clamp(1.0f - m.transmission, 0.0f, 1.0f));
            const size_t before = obj.palette.size();
            const uint8_t pal = obj.paletteIndex(PaletteEntry{packRGBA8(rgba), m.renderMatIdx, 0, 0});
            if (obj.palette.size() != before && !allocate) paletteFits = false;
            obj.setVoxel(c.x(), c.y(), c.z(), pal);
        }
        return paletteFits;
    }

public:
    ///@brief Draws an object from a list of voxels that changes every frame (a walking character).
    ///       It lives only in the renderer for now: not in the tree, so raycasts and physics do not
    ///       see it. It gets a fixed block of bricks covering its extent around the anchor; each
    ///       call clears those bricks, moves them with the anchor and fills them, so moving costs a
    ///       few bricks' upload instead of a rebuild. The first call, a new colour or a changed
    ///       extent rebuilds the bricks once
    ///@param objectId Object id, not used by any voxel in the tree
    ///@param voxelSize Edge of every voxel
    ///@param anchor Where the object is this frame
    ///@param extentMin Box around the anchor that holds every voxel it will have (voxels outside are dropped)
    ///@param extentMax
    ///@param voxels This frame's voxels, cell centres at (k + 0.5) * voxelSize
    ///@param mat Material of every voxel (its albedo is replaced by each voxel's colour)
    void setMovingObject(int objectId, float voxelSize, const Vec3& anchor, const Vec3& extentMin, const Vec3& extentMax,
                         const std::vector<ObjectVoxel>& voxels, const VoxelMat& mat) {
        MovingObject& m = movingObjects_[objectId];
        const bool layoutChanged = m.voxelSize != voxelSize || m.extentMin != extentMin || m.extentMax != extentMax;
        m.voxelSize = voxelSize;
        m.anchor = anchor;
        m.extentMin = extentMin;
        m.extentMax = extentMax;
        m.voxels = voxels;
        m.transmission = mat.transmission;
        m.renderMatIdx = renderMaterials_.getOrAdd(mat.renderMaterial());
        auto it = brickWorld_.objects.find(objectId);
        if (layoutChanged || !bricksUploaded_ || bricksDirty_ || it == brickWorld_.objects.end()) {
            bricksDirty_ = true;
            return;
        }
        if (!layOutMovingObject(it->second, m, false)) bricksDirty_ = true;
    }

    ///@brief Stops drawing a moving object
    void removeMovingObject(int objectId) {
        if (movingObjects_.erase(objectId)) bricksDirty_ = true;
    }
private:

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

    void optimize() {
        if (root_ != INVALID_IDX) {
            optimizeRecursive(root_);
            generateLODs();
            measureVoxelSizes(false);
        }
        if (pointPoolFragmentation() > 1.5f) compactPointPool();
        if (bondArenaFragmentation() > 1.5f) compactBonds();
    }

    void printStats(std::ostream& os = std::cout) const {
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

        printStatsRecursive(root_, 0, totalNodes, leafNodes, actualPoints, 
                            maxTreeDepth, maxPointsInLeaf, minPointsInLeaf, lodGeneratedNodes, unloaded);

        if (leafNodes == 0) minPointsInLeaf = 0;
        double avgPointsPerLeaf = totalNodes > 0 ? (double)actualPoints / totalNodes : 0.0;
        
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
        os << "  Non-Leaf Nodes    : " << (totalNodes - leafNodes) << "\n";
        os << "  LODs Generated    : " << lodGeneratedNodes << "\n";
        os << "  Tree Height       : " << maxTreeDepth << "\n";
        os << "  Unloaded Nodes    : " << unloaded << "\n";
        os << "Data:\n";
        os << "  Total Points      : " << size << " (Tracked) / " << actualPoints << " (Counted)\n";
        os << "  Points/Leaf (Avg) : " << std::fixed << std::setprecision(2) << avgPointsPerLeaf << "\n";
        os << "  Points/Leaf (Min) : " << minPointsInLeaf << "\n";
        os << "  Points/Leaf (Max) : " << maxPointsInLeaf << "\n";
        os << "Bounds:\n";
        os << "  Min               : [" << nodeAt(root_)->bounds().first.transpose() << "]\n";
        os << "  Max               : [" << nodeAt(root_)->bounds().second.transpose() << "]\n";
        os << "Memory (Approx):\n";
        os << "  Node Structure    : " << (nodeMem / 1024.0) << " KB\n";
        os << "  Point Data        : " << (dataMem / 1024.0) << " KB\n";
        os << "========================================\n" << std::defaultfloat;
    }

    bool empty() const { return size == 0; }

    void clear(Vec3 minBound = Vec3::Constant(-1.0), Vec3 maxBound = Vec3::Constant(1.0)) {
        if (root_ != INVALID_IDX) {
            clearNode(root_);
            clearNode(root_);
        }
        store_.clear();
        root_ = store_.add(OctreeNode(minBound, maxBound));
        size = 0;
        s_lock lock(objectsMutex_);
        for (const auto& kv : objects_) kv.second->forgetVoxelSizes();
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

    size_t getEstimatedMemoryUsageMB() const {
        size_t loadedNodes = 0;
        size_t loadedPoints = 0;
        getLoadedStatsSafe(root_, loadedNodes, loadedPoints);
        
        size_t nodeMem = loadedNodes * sizeof(OctreeNode);
        size_t pointMem = loadedPoints * (sizeof(NodeData) + sizeof(std::shared_ptr<NodeData>));
        
        return (nodeMem + pointMem) / (1024 * 1024);
    }

    size_t getLoadedPointCount() const {
        size_t loadedNodes = 0;
        size_t loadedPoints = 0;
        getLoadedStatsSafe(root_, loadedNodes, loadedPoints);
        return loadedPoints;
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