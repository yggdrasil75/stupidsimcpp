#include "grid3eigen.hpp"

namespace Grid {

static const std::array<Vec3, 6> kFaceDirs = {
    Vec3(1, 0, 0), Vec3(-1, 0, 0),
    Vec3(0, 1, 0), Vec3(0, -1, 0),
    Vec3(0, 0, 1), Vec3(0, 0, -1)
};

template<typename T>
void Octree<T>::pixelToRay(const Camera& cam, int px, int py, int width, int height, ExactPosition& outOrigin, Vec3& outDir) const {
    const float aspect = static_cast<float>(width) / height;
    const float tanHalfFov = std::tan(cam.fovRad() * 0.5f);
    const float tanfovx = tanHalfFov * aspect;
    const float tanfovy = tanHalfFov;
    Vec3 dir, right, up;
    cam.orthonormalBasis(right, up, dir);
    float sx = (2.0f * (px + 0.5f) / width - 1.0f) * tanfovx;
    float sy = (1.0f - 2.0f * (py + 0.5f) / height) * tanfovy;
    outOrigin = cam.origin;
    outDir = (dir + right * sx + up * sy).normalized();
}

template<typename T>
bool Octree<T>::raycastFromCamera(const Camera& cam, int px, int py, int width, int height, RayHit& hit, float maxDist) {
    ExactPosition origin;
    Vec3 dir;
    pixelToRay(cam, px, py, width, height, origin, dir);
    return raycast(origin, dir, maxDist, hit);
}

template<typename T>
bool Octree<T>::addVoxelAtPixel(const Camera& cam, int px, int py, int width, int height, Vec3 color, int objectId) {
    RayHit hit;
    if (!raycastFromCamera(cam, px, py, width, height, hit)) return false;
    auto& src = hit.node;
    int targetObj = (objectId == -2) ? src->objectId() : objectId;
    const ExactPosition newPos = src->position() + hit.normal * src->size;
    if (find(newPos, targetObj, src->size * 0.25f)) return false;

    RenderMaterial rmat = getRenderMaterial(src->renderMatIdx);
    const PhysicsMaterial_ pmat = src->object->getPhysicsMaterial(src->physMatIdx);
    float transmission = 1.0f - src->color().w();
    return insertMaterial(T{}, newPos, true, color, src->size, true, targetObj, rmat, transmission, pmat.type, pmat.mass);
}

template<typename T>
bool Octree<T>::removeVoxelAtPixel(const Camera& cam, int px, int py, int width, int height) {
    RayHit hit;
    if (!raycastFromCamera(cam, px, py, width, height, hit)) return false;
    return remove(hit.node->position(), hit.node->size * 0.25f);
}

template<typename T>
bool Octree<T>::roundObject(int objectId, int passes) {
    if (passes < 1) return false;
    bool ok = false;
    for (int i = 0; i < passes; ++i) ok = smoothObject(objectId);
    return ok;
}

template<typename T>
bool Octree<T>::chamferObject(int objectId) {
    return bevelObject(objectId, 1);
}

template<typename T>
bool Octree<T>::bevelObject(int objectId, int layers) {
    if (root_ == INVALID_IDX || layers < 1) return false;
    bool any = false;
    for (int pass = 0; pass < layers; ++pass) {
        std::vector<std::shared_ptr<NodeData>> nodes;
        collectNodesByObjectId(objectId, nodes);
        if (nodes.empty()) break;

        std::unordered_set<std::shared_ptr<NodeData>> toRemove;
        std::vector<std::shared_ptr<NodeData>> toRemoveVec;
        for (auto& n : nodes) {
            int exposed = 0;
            for (const auto& d : kFaceDirs) {
                auto nb = find(n->position() + n->object->fromOrigin(d * n->size), objectId, n->size * 0.25f);
                if (!nb || !nb->isActive()) exposed++;
            }
            if (exposed >= 2) {
                toRemove.insert(n);
                toRemoveVec.push_back(n);
            }
        }
        if (toRemoveVec.empty()) break;
        const uint32_t start = getHighestCommonNode(getNodesBounds(toRemoveVec));
        size -= removeSpecificNodesBatchRecursive(start, toRemove);
        any = true;
    }
    return any;
}

template<typename T>
bool Octree<T>::filletObject(int objectId, int layers) {
    if (root_ == INVALID_IDX || layers < 1) return false;
    auto obj = getObject(objectId);
    if (!obj) return false;
    Vec3 color(0.5f, 0.5f, 0.5f);
    RenderMaterial rmat;
    PhysicsMaterial_ pmat;
    uint8_t colorBits = 0;
    bool any = false;
    for (int pass = 0; pass < layers; ++pass) {
        std::vector<std::shared_ptr<NodeData>> nodes;
        collectNodesByObjectId(objectId, nodes);
        if (nodes.empty()) break;

        std::vector<ExactPosition> toAdd;
        float step = nodes[0]->size;
        rmat = getRenderMaterial(nodes[0]->renderMatIdx);
        pmat = obj->getPhysicsMaterial(nodes[0]->physMatIdx);
        color = nodes[0]->rgb();
        colorBits = nodes[0]->colorBits();

        for (auto& n : nodes) {
            for (const auto& d : kFaceDirs) {
                const ExactPosition cand = n->position() + n->object->fromOrigin(d * step);
                if (find(cand, objectId, step * 0.25f)) continue;
                int solid = 0;
                for (const auto& e : kFaceDirs) {
                    auto nb = find(cand + n->object->fromOrigin(e * step), objectId, step * 0.25f);
                    if (nb && nb->isActive()) solid++;
                }
                if (solid >= 3) toAdd.push_back(cand);
            }
        }
        if (toAdd.empty()) break;
        for (const auto& p : toAdd) {
            if (find(p, objectId, step * 0.25f)) continue;
            insertMaterial(T{}, p, true, color, step, true, objectId, rmat, 0.0f, pmat.type, pmat.mass,
                           4000.0f, 60.0f, 0.4f, colorBits);
        }
        any = true;
    }
    return any;
}

template<typename T>
bool Octree<T>::extrudeFace(const Camera& cam, int px, int py, int width, int height, int layers) {
    if (layers < 1) return false;
    RayHit hit;
    if (!raycastFromCamera(cam, px, py, width, height, hit)) return false;
    auto& src = hit.node;
    int objectId = src->objectId();
    float step = src->size;
    RenderMaterial rmat = getRenderMaterial(src->renderMatIdx);
    PhysicsMaterial_ pmat;
    if (auto obj = getObject(objectId)) pmat = obj->getPhysicsMaterial(src->physMatIdx);
    Vec3 color = src->rgb();
    float transmission = 1.0f - src->color().w();

    bool any = false;
    for (int l = 1; l <= layers; ++l) {
        const ExactPosition p = src->position() + hit.normal * (step * l);
        if (find(p, objectId, step * 0.25f)) continue;
        if (insertMaterial(T{}, p, true, color, step, true, objectId, rmat, transmission, pmat.type, pmat.mass,
                           4000.0f, 60.0f, 0.4f, src->colorBits()))
            any = true;
    }
    return any;
}

template<typename T>
bool Octree<T>::flattenSurface(const Camera& cam, int px, int py, int width, int height, float radius) {
    RayHit hit;
    if (!raycastFromCamera(cam, px, py, width, height, hit)) return false;
    const ExactPosition planePoint = hit.node->position();
    Vec3 normal = hit.normal.normalized();

    auto nodes = findInRadius(hit.node->position(), radius, hit.node->objectId());
    if (nodes.empty()) return false;

    std::unordered_set<std::shared_ptr<NodeData>> toRemove;
    std::vector<std::shared_ptr<NodeData>> toRemoveVec;
    for (auto& n : nodes) {
        if (normal.dot(n->position() - planePoint) > n->size * 0.5f) {
            toRemove.insert(n);
            toRemoveVec.push_back(n);
        }
    }
    if (toRemoveVec.empty()) return false;
    const uint32_t start = getHighestCommonNode(getNodesBounds(toRemoveVec));
    size -= removeSpecificNodesBatchRecursive(start, toRemove);
    return true;
}

}