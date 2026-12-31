#pragma once
#include <fstream>
#include <sstream>
#include <cmath>
#include <algorithm>
#include <vector>
#include <array>
#include <memory>
#include <mutex>
#include <atomic>
#include <shared_mutex>
#include <unordered_map>
#include <deque>
#include <cstring>
#include <limits>
#include <functional>
#include <utility>
#include <concepts>
#include <thread>
#include <chrono>

namespace Grid{

constexpr int Dim = 3;

static constexpr uint8_t ACTIVE_BIT = 1 << 0;
static constexpr uint8_t VISIBLE_BIT = 1 << 1;
static constexpr uint8_t COLOR_SHIFT = 2;
static constexpr uint8_t COLOR_BITS = 31 << COLOR_SHIFT;
static constexpr uint8_t STATIC_BIT = 1 << 7;
static constexpr uint8_t MATERIAL_SHIFT = 8;
static constexpr uint16_t MATERIAL_BITS = 31 << MATERIAL_SHIFT;

static constexpr uint8_t LEAF_BIT = 1 << 0;
static constexpr uint8_t LOADED_BIT = 1 << 1;
static constexpr uint8_t DIRTY_BIT = 1 << 2;
static constexpr uint8_t LOADQUEUED = 1 << 3;
static constexpr uint8_t SAVEDQUEUED = 1 << 4;
static constexpr uint8_t KEEPLOADED_BIT = 1 << 5;
static constexpr uint8_t CHANGED_BIT = 1 << 6;

static constexpr uint8_t OBJ_ALLOW_PARTIAL_UNLOAD_BIT = 1 << 0;
static constexpr uint8_t OBJ_KEEP_IN_TREE_BIT = 1 << 1;
static constexpr uint8_t OBJ_SMOOTH_SHIFT = 2;
static constexpr uint8_t OBJ_SMOOTH_MAX = 63;

static constexpr uint8_t REUSE_SETTLE_FRAMES = 3;

///@property Constants of the 64-bit FNV-1a hash
static constexpr uint64_t FNV_OFFSET = 14695981039346656037ull;
static constexpr uint64_t FNV_PRIME = 1099511628211ull;

///@brief 64-bit FNV-1a over the bytes, eight at a time
///@param hash Hash of what came before, to go on from it
static inline uint64_t hashBytes(const void* data, size_t size, uint64_t hash = FNV_OFFSET) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    hash ^= uint64_t(size);
    size_t i = 0;
    for (; i + 8 <= size; i += 8) {
        uint64_t word;
        std::memcpy(&word, p + i, 8);
        hash = (hash ^ word) * FNV_PRIME;
    }
    for (; i < size; ++i) hash = (hash ^ p[i]) * FNV_PRIME;
    return hash;
}

static constexpr uint32_t WC_INVALID_KEY = 0u;
static constexpr int WC_MAX_AGE = 32;

static constexpr int DDGI_IRR_RES = 8;
static constexpr int DDGI_DEPTH_RES = 16;
static constexpr int DDGI_RAYS_PER_PROBE = 1024;
static constexpr int DDGI_PROBES_X = 16;
static constexpr int DDGI_PROBES_Y = 16;
static constexpr int DDGI_PROBES_Z = 16;
static constexpr int DDGI_PROBE_GRIDS = 2;
static constexpr int DDGI_PROBES_PER_FRAME = 256;
static constexpr float DDGI_HYSTERESIS = 0.80f;
static constexpr float DDGI_DEPTH_SHARPNESS = 50.0f;
static constexpr float DDGI_NORMAL_BIAS = 0.25f;

static constexpr size_t PACKED_SHARE = 8;

static constexpr uint32_t SMALL_PART = 1u << 31;
static constexpr uint32_t GRAIN_PART = 1u << 30;

template<typename> struct is_shared_ptr : std::false_type {};
template<typename T> struct is_shared_ptr<std::shared_ptr<T>> : std::true_type {};
using Vec3 = Eigen::Vector3f;
using u_lock = std::unique_lock<std::shared_mutex>;
using s_lock = std::shared_lock<std::shared_mutex>;
namespace fs = std::filesystem;
constexpr uint32_t u32M = std::numeric_limits<uint32_t>::max();
constexpr uint32_t INVALID_IDX = std::numeric_limits<uint32_t>::max();

enum class BodyType : uint8_t {
    STATIC = 0,
    KINEMATIC = 1,
    RIGID = 2,
    SOFT = 3,
    FLUID = 4
};

// whether to use a blending from surface texturing or not. (spread: source. fixed: dont. blended: do.)
enum class ColorRole : uint8_t { SPREADS = 0, FIXED = 1, BLENDED = 2 };

static constexpr int COLOR_GROUPS = 8;

constexpr uint8_t packColorBits(ColorRole role, int group) {
    return uint8_t((uint32_t(role) | (uint32_t(group) & 7u) << 2) << COLOR_SHIFT);
}
constexpr ColorRole colorRoleOf(uint32_t flags) { return ColorRole((flags >> COLOR_SHIFT) & 3u); }
constexpr int colorGroupOf(uint32_t flags) { return int((flags >> (COLOR_SHIFT + 2)) & 7u); }

///@brief A role and group for the material alone. Without these bits it follows the color
constexpr uint16_t packMaterialBits(ColorRole role, int group) {
    return uint16_t(((uint32_t(role) + 1u) | (uint32_t(group) & 7u) << 2) << MATERIAL_SHIFT);
}
constexpr bool materialFollows(uint32_t flags) { return ((flags >> MATERIAL_SHIFT) & 3u) == 0u; }
constexpr ColorRole materialRoleOf(uint32_t flags) { return materialFollows(flags) ? colorRoleOf(flags) : ColorRole(((flags >> MATERIAL_SHIFT) & 3u) - 1u); }
constexpr int materialGroupOf(uint32_t flags) { return materialFollows(flags) ? colorGroupOf(flags) : int((flags >> (MATERIAL_SHIFT + 2)) & 7u); }

///@brief A place in the world in whole steps of 1/256 mm, as exact at its edge as in its middle
using WorldPoint = Eigen::Vector3i;
static constexpr double WORLD_UNITS = 256000.0;
using WorldBox = Eigen::AlignedBox3i;

static constexpr double WORLD_CELL = 32.0;

inline int worldStep(double meters) {
    constexpr double EDGE = 2147000000.0;
    return int(std::rint(std::clamp(meters * WORLD_UNITS, -EDGE, EDGE)));
}
inline WorldPoint worldPoint(const Eigen::Vector3d& meters) { return WorldPoint(worldStep(meters.x()), worldStep(meters.y()), worldStep(meters.z())); }
inline Eigen::Vector3d worldMeters(const WorldPoint& p) { return Eigen::Vector3d(p.x() / WORLD_UNITS, p.y() / WORLD_UNITS, p.z() / WORLD_UNITS); }

inline WorldBox worldBox(const ExactPosition& center, float half) {
    return WorldBox(worldPoint(center.exact() - Eigen::Vector3d::Constant(half)), worldPoint(center.exact() + Eigen::Vector3d::Constant(half)));
}

///@brief What happens to fragments when a rigid body's bond graph splits apart
enum class SplitPolicy : uint8_t {
    NEW_OID = 0,
    KEEP_OID = 1,
    SHED_STATIC = 2,
    DISSOLVE = 3
};

struct Vec3i64Hash {
    std::size_t operator()(const std::array<int64_t, 3>& v) const {
        return (std::size_t)((v[0] * 73856093) ^ (v[1] * 19349663) ^ (v[2] * 83492791));
    }
};

struct Vec3fHash {
    std::size_t operator()(const std::array<int64_t, 3>& v) const {
        return (std::size_t)((v[0] * 73856093) ^ (v[1] * 19349663) ^ (v[2] * 83492791));
    }
};

static inline uint32_t packRGB9E5(const Vec3& c) {
    float rc = std::max(0.0f, c.x());
    float gc = std::max(0.0f, c.y());
    float bc = std::max(0.0f, c.z());
    float max_c = c.maxCoeff();
    if (max_c <= 0.0f) return 0;

    int exp_val;
    std::frexp(max_c, &exp_val);
    exp_val = std::clamp(exp_val, -15, 16);
    float scale = std::pow(2.0f, -(exp_val - 9));
    
    uint32_t r = static_cast<uint32_t>(std::clamp(rc * scale, 0.0f, 511.0f));
    uint32_t g = static_cast<uint32_t>(std::clamp(gc * scale, 0.0f, 511.0f));
    uint32_t b = static_cast<uint32_t>(std::clamp(bc * scale, 0.0f, 511.0f));
    uint32_t e = static_cast<uint32_t>(exp_val + 15);
    
    return r | (g << 9) | (b << 18) | (e << 27);
}

static inline Vec3 unpackRGB9E5(uint32_t c) {
    if (c == 0) return Vec3::Zero();
    int e = static_cast<int>(c >> 27) - 15;
    float scale = std::pow(2.0f, static_cast<float>(e - 9));
    float r = static_cast<float>(c & 0x1FF) * scale;
    float g = static_cast<float>((c >> 9) & 0x1FF) * scale;
    float b = static_cast<float>((c >> 18) & 0x1FF) * scale;
    return Vec3(r, g, b);
}

static inline uint32_t packRGB8(const Vec3& c) {
    uint32_t r = static_cast<uint32_t>(std::clamp(c.x(), 0.0f, 1.0f) * 255.0f + 0.001f);
    uint32_t g = static_cast<uint32_t>(std::clamp(c.y(), 0.0f, 1.0f) * 255.0f + 0.001f);
    uint32_t b = static_cast<uint32_t>(std::clamp(c.z(), 0.0f, 1.0f) * 255.0f + 0.001f);
    return r | (g << 8) | (b << 16);
}

static inline uint32_t packRGBA8(const Eigen::Vector4f& c) {
    uint32_t r = static_cast<uint32_t>(std::clamp(c.x(), 0.0f, 1.0f) * 255.0f + 0.001f);
    uint32_t g = static_cast<uint32_t>(std::clamp(c.y(), 0.0f, 1.0f) * 255.0f + 0.001f);
    uint32_t b = static_cast<uint32_t>(std::clamp(c.z(), 0.0f, 1.0f) * 255.0f + 0.001f);
    uint32_t a = static_cast<uint32_t>(std::clamp(c.w(), 0.0f, 1.0f) * 255.0f + 0.001f);
    return r | (g << 8) | (b << 16) | (a << 24);
}

static constexpr uint32_t EXTENT_UNIT = 0u; // 1,1,1 packed; fields store count-1
static constexpr float LATTICE_EPS = 1e-3f; // cell fractions; merge only near-exact grid points
static constexpr uint32_t EXTENT_MAX  = 1024u;
static constexpr uint32_t EXTENT_STATIC_BIT = 1u << 30;
static constexpr uint32_t EXTENT_REUSE_BIT  = 1u << 31;

static inline bool extentIsStatic(uint32_t e) {
    return (e & EXTENT_STATIC_BIT) != 0u;
}
static inline uint32_t extentSetStatic(uint32_t e, bool v) {
    return v ? (e | EXTENT_STATIC_BIT) : (e & ~EXTENT_STATIC_BIT);
}
static inline bool extentIsReusable(uint32_t e) {
    return (e & EXTENT_REUSE_BIT) != 0u;
}
static inline uint32_t extentSetReusable(uint32_t e, bool v) {
    return v ? (e | EXTENT_REUSE_BIT) : (e & ~EXTENT_REUSE_BIT);
}

///@brief Packs a per-axis cell count into three 10-bit fields
///@param ex Cell span along x, clamped to [1, EXTENT_MAX]
///@param ey Cell span along y
///@param ez Cell span along z
///@return Packed extent, x in bits 0-9, y in 10-19, z in 20-29
static inline uint32_t packExtent(uint32_t ex, uint32_t ey, uint32_t ez) {
    uint32_t x = std::clamp(ex, 1u, EXTENT_MAX) - 1u;
    uint32_t y = std::clamp(ey, 1u, EXTENT_MAX) - 1u;
    uint32_t z = std::clamp(ez, 1u, EXTENT_MAX) - 1u;
    return x | (y << 10) | (z << 20);
}

static inline uint32_t quantizeNormal(const Vec3& n) {
    uint32_t major = 0;
    Vec3 a = n.cwiseAbs();
    if (a.y() > a.x() && a.y() >= a.z()) major = 1;
    else if (a.z() > a.x() && a.z() > a.y()) major = 2;
    const uint32_t sign = (n[major] < 0.0f) ? 1u : 0u;
    return major * 2u + sign;
}

static inline uint32_t worldCacheKey(int64_t cx, int64_t cy, int64_t cz, uint32_t nb) {
    uint32_t h = static_cast<uint32_t>(cx) * 73856093u;
    h ^= static_cast<uint32_t>(cy) * 19349663u;
    h ^= static_cast<uint32_t>(cz) * 83492791u;
    h ^= nb * 0x9e3779b9u;
    h ^= h >> 16;
    return h == WC_INVALID_KEY ? 1u : h;
}

///@brief Expands a packed extent into per-axis cell counts
///@param e Packed extent as produced by packExtent
///@return Cell spans as floats, each at least 1.0f
static inline Vec3 unpackExtent(uint32_t e) {
    return Vec3(static_cast<float>((e         & 0x3FFu) + 1u),
                static_cast<float>(((e >> 10) & 0x3FFu) + 1u),
                static_cast<float>(((e >> 20) & 0x3FFu) + 1u));
}

static inline uint32_t packMaterialProps(float roughness, float metallic, float sheen, float translucency) {
    uint32_t r8 = static_cast<uint32_t>(std::clamp(roughness, 0.0f, 1.0f) * 255.0f);
    uint32_t m8 = static_cast<uint32_t>(std::clamp(metallic, 0.0f, 1.0f) * 255.0f);
    uint32_t s8 = static_cast<uint32_t>(std::clamp(sheen, 0.0f, 1.0f) * 255.0f);
    uint32_t t8 = static_cast<uint32_t>(std::clamp(translucency, 0.0f, 1.0f) * 255.0f);
    return r8 | (m8 << 8) | (s8 << 16) | (t8 << 24);
}

///@brief Refractive indices for red, green and blue, 1 to 3
static inline uint32_t packRefraction(const Vec3& n) {
    const Vec3 v = ((n - Vec3::Ones()) * 0.5f).cwiseMax(0.0f).cwiseMin(1.0f);
    return uint32_t(std::lround(v.x() * 2047.0f)) | uint32_t(std::lround(v.y() * 2047.0f)) << 11 | uint32_t(std::lround(v.z() * 1023.0f)) << 22;
}

static inline Vec3 unpackRefraction(uint32_t v) {
    return Vec3::Ones() + 2.0f * Vec3(float(v & 0x7FFu) / 2047.0f, float((v >> 11) & 0x7FFu) / 2047.0f, float(v >> 22) / 1023.0f);
}

inline float srgbToLinear(float c) {
    return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
}

inline Eigen::Vector3f srgbToLinear(const Eigen::Vector3f& c) {
    return Eigen::Vector3f(srgbToLinear(c.x()), srgbToLinear(c.y()), srgbToLinear(c.z()));
}

template<typename V>
static void writeVal(std::ostream& out, const V& val) {
    out.write(reinterpret_cast<const char*>(&val), sizeof(V));
}

template<typename V>
static void appendVal(std::string& out, const V& val) {
    out.append(reinterpret_cast<const char*>(&val), sizeof(V));
}

template<typename V>
static void readVal(std::istream& in, V& val) {
    in.read(reinterpret_cast<char*>(&val), sizeof(V));
}

static inline void writeVec3(std::ostream& out, const Vec3& vec) {
    writeVal(out, vec.x());
    writeVal(out, vec.y());
    writeVal(out, vec.z());
}

static inline void readVec3(std::istream& in, Vec3& vec) {
    float x, y, z;
    readVal(in, x);
    readVal(in, y);
    readVal(in, z);
    vec = Vec3(x, y, z);
}

static inline void writeVec4(std::ostream& out, const Eigen::Vector4f& vec) {
    writeVal(out, vec.x());
    writeVal(out, vec.y());
    writeVal(out, vec.z());
    writeVal(out, vec.w());
}

static inline void readVec4(std::istream& in, Eigen::Vector4f& vec) {
    float x, y, z, w;
    readVal(in, x);
    readVal(in, y);
    readVal(in, z);
    readVal(in, w);
    vec = Eigen::Vector4f(x, y, z, w);
}

template<typename T>
struct NodeData_;

template<typename T>
struct Bond_ {
    uint32_t idA = INVALID_IDX;
    uint32_t idB = INVALID_IDX;
    uint32_t nextA = INVALID_IDX;
    uint32_t nextB = INVALID_IDX;
    float restLength = 0.0f;
    float strength   = 0.0f;
    float damage     = 0.0f;
    bool  toAnchor   = false;
    bool  broken     = false;
    bool  live       = false;
    float stiffnessOverride = 0.0f;

    bool  isFiber = false;
    float restLengthRelaxed = 0.0f;
    float maxContraction = 0.35f;
    int   actuatorId = -1;

    uint32_t other(uint32_t self) const { return self == idA ? idB : idA; }
    uint32_t nextFor(uint32_t self) const { return self == idA ? nextA : nextB; }
};

template<typename T>
struct PhysicsState_ {
    Vec3 velocity{0.0f, 0.0f, 0.0f};
    Vec3 force{0.0f, 0.0f, 0.0f};
    Vec3 lastTreeLocal{0.0f, 0.0f, 0.0f};
    float density = 1.0f;
    float pressure = 0.0f;
    uint32_t bondHead = INVALID_IDX;
    bool bondsBuilt = false;
};

///@brief A voxel's motion, stored only once something moves or bonds it
template<typename T>
class PhysicsSlot_ {
    std::atomic<PhysicsState_<T>*> state{nullptr};

public:
    PhysicsSlot_() = default;
    PhysicsSlot_(const PhysicsSlot_& other) { *this = other; }
    ~PhysicsSlot_() { delete state.load(std::memory_order_relaxed); }

    PhysicsSlot_& operator=(const PhysicsSlot_& other) {
        if (this == &other) return *this;
        const PhysicsState_<T>* from = other.state.load(std::memory_order_acquire);
        delete state.exchange(from ? new PhysicsState_<T>(*from) : nullptr, std::memory_order_acq_rel);
        return *this;
    }

    PhysicsState_<T>& operator*() {
        PhysicsState_<T>* current = state.load(std::memory_order_acquire);
        if (current) return *current;
        PhysicsState_<T>* fresh = new PhysicsState_<T>();
        if (state.compare_exchange_strong(current, fresh, std::memory_order_acq_rel)) return *fresh;
        delete fresh;
        return *current;
    }
    PhysicsState_<T>* operator->() { return &**this; }

    bool empty() const { return !state.load(std::memory_order_acquire); }

    const PhysicsState_<T>& read() const {
        static const PhysicsState_<T> REST;
        const PhysicsState_<T>* current = state.load(std::memory_order_acquire);
        return current ? *current : REST;
    }
};

struct SPHKernels {
    float h, h2, h3, h4, h6, h9;
    float poly6_k, spiky_k, visc_k, visc_l_k, gauss_k, wendland_k, spline_k;

    SPHKernels(float smoothingRadius = 0.2f) {
        update(smoothingRadius);
    }

    void update(float smoothingRadius) {
        h = std::max(smoothingRadius, 0.0001f);
        h2 = h * h;
        h3 = h2 * h;
        h4 = h2 * h2;
        h6 = h3 * h3;
        h9 = h6 * h3;

        constexpr float pi = 3.14159265358979323846f;
        poly6_k = 315.0f / (64.0f * pi * h9);
        spiky_k = 15.0f / (pi * h6);
        visc_k = 15.0f / (2.0f * pi * h3);
        visc_l_k = 45.0f / (pi * h6);
        gauss_k = 1.0f / std::pow(pi * h2, 1.5f);
        wendland_k = 21.0f / (16.0f * pi * h3);
        spline_k = 8.0f / (pi * h3);
    }

    inline float Poly6(float r) const {
        if (r >= h) return 0.0f;
        float hr2 = h2 - r*r;
        return poly6_k * hr2 * hr2 * hr2;
    }

    inline float Poly6Grad(float r) const {
        if (r >= h) return 0.0f;
        float hr2 = h2 - r*r;
        return -6.0f * poly6_k * r * hr2 * hr2;
    }

    inline float Poly6Laplacian(float r) const {
        if (r >= h) return 0.0f;
        float hr2 = h2 - r*r;
        return -6.0f * poly6_k * hr2 * (3.0f * h2 - 7.0f * r*r);
    }

    inline float Spiky(float r) const {
        if (r >= h) return 0.0f;
        float hr = h - r;
        return spiky_k * hr * hr * hr;
    }

    inline float SpikyGrad(float r) const {
        if (r >= h) return 0.0f;
        float hr = h - r;
        return -3.0f * spiky_k * hr * hr;
    }

    inline float SpikyLaplacian(float r) const {
        if (r >= h || r < 0.0001f) return 0.0f;
        float hr = h - r;
        return -6.0f * spiky_k * hr * (h - 2.0f * r) / r;
    }

    inline float Visc(float r) const {
        if (r >= h || r < 0.0001f) return 0.0f;
        return visc_k * (-(r*r*r)/(2.0f*h3) + (r*r)/h2 + h/(2.0f*r) - 1.0f);
    }

    inline float ViscGrad(float r) const {
        if (r >= h || r < 0.0001f) return 0.0f;
        return visc_k * (-1.5f*(r*r)/h3 + 2.0f*r/h2 - h/(2.0f*r*r));
    }

    inline float ViscLaplacian(float r) const {
        if (r >= h) return 0.0f;
        return visc_l_k * (h - r);
    }

    inline float Gauss(float r) const {
        if (r >= h) return 0.0f;
        return gauss_k * std::exp(-(r*r)/h2);
    }

    inline float GaussGrad(float r) const {
        if (r >= h) return 0.0f;
        return Gauss(r) * (-2.0f * r / h2);
    }
    
    inline float GaussLaplacian(float r) const {
        if (r >= h) return 0.0f;
        return Gauss(r) * (4.0f*r*r - 6.0f*h2) / h4;
    }

    inline float Wendland(float r) const {
        if (r >= h) return 0.0f;
        float q = r / h;
        float oq = 1.0f - q;
        return wendland_k * (oq*oq*oq*oq) * (4.0f*q + 1.0f);
    }

    inline float WendlandGrad(float r) const {
        if (r >= h) return 0.0f;
        float q = r / h;
        float oq = 1.0f - q;
        return -20.0f * wendland_k / h * q * (oq*oq*oq);
    }

    inline float WendlandLaplacian(float r) const {
        if (r >= h) return 0.0f;
        float q = r / h;
        float oq = 1.0f - q;
        return -60.0f * wendland_k / h2 * (oq*oq) * (1.0f - 2.0f*q);
    }

    inline float CubicSpline(float r) const {
        if (r >= h) return 0.0f;
        float q = r / h;
        if (q < 0.5f) return spline_k * (1.0f - 6.0f*q*q + 6.0f*q*q*q);
        float oq = 1.0f - q;
        return spline_k * 2.0f * (oq*oq*oq);
    }

    inline float CubicSplineGrad(float r) const {
        if (r >= h) return 0.0f;
        float q = r / h;
        if (q < 0.5f) return spline_k * (6.0f/h) * q * (3.0f*q - 2.0f);
        float oq = 1.0f - q;
        return -6.0f * spline_k / h * (oq*oq);
    }
    
    inline float CubicSplineLaplacian(float r) const {
        if (r >= h) return 0.0f;
        float q = std::max(r / h, 0.0001f);
        if (q < 0.5f) return spline_k * (36.0f/h2) * (2.0f*q - 1.0f);
        return -12.0f * spline_k / h2 * (1.0f - q) * (1.0f - 2.0f*q) / q;
    }
};

using v3half = Eigen::Matrix<Eigen::half, 3, 1>;
static constexpr float SELL_LAMBDA_R = 0.610f;
static constexpr float SELL_LAMBDA_G = 0.550f;
static constexpr float SELL_LAMBDA_B = 0.465f;

static inline float sellmeierN(const v3half& B, const v3half& C, float lambdaUm) {
    float l2 = lambdaUm * lambdaUm;
    float n2 = 1.0f;
    for (int j = 0; j < 3; ++j) {
        float Bj = static_cast<float>(B[j]);
        float Cj = static_cast<float>(C[j]);
        float denom = l2 - Cj;
        if (std::abs(denom) > 1e-8f) n2 += Bj * l2 / denom;
    }
    return std::sqrt(std::max(1.0f, n2));
}

static inline void sellmeierFromConstant(float n, v3half& B, v3half& C) {
    float n2 = n * n;

    if (n >= 1.0f) {
        float n2_minus_1 = n2 - 1.0f;
        float c1 = 0.0106f; 
        float c2 = 100.0f;  
        float b1 = n2_minus_1 / 1.030788f;
        float b2 = b1 * 0.2f; 

        B = v3half(Eigen::half(b1), Eigen::half(b2), Eigen::half(0.0f));
        C = v3half(Eigen::half(c1), Eigen::half(c2), Eigen::half(0.0f));

    } else {
        n2 = std::max(0.00001f, n2); 
        float c1 = 0.0f;
        float c2 = -0.1f;
        float b1 = 0.611792f * n2 - 1.0f;
        float b2 = 0.5f * n2;

        B = v3half(Eigen::half(b1), Eigen::half(b2), Eigen::half(0.0f));
        C = v3half(Eigen::half(c1), Eigen::half(c2), Eigen::half(0.0f));
    }
}

struct GPUMaterial {
    ///@property RGB9E5
    uint32_t chromaticity;
    ///@property Bytes of roughness, metallic, sheen, and translucency or haze
    uint32_t materialProps;
    ///@property RGB9E5
    uint32_t absorption;
    ///@property packRefraction
    uint32_t refraction;
};

struct RenderMaterial {
    uint32_t chromaticity;
    float roughness;
    float metallic;
    v3half sellB;
    v3half sellC;
    Vec3 absorption;
    float sheen = 0.0f;
    float translucency = 0.0f;
    float haze = 0.0f;
    //vec3 scattering? // sigma_s (The "diffuse color" of the leaf/wood)
    //float phase_g? // Forward/backward scattering bias (-1.0 to 1.0)
    //float anistropy? // Wood grain highlight stretching
    //float porosity? // Rain simulation without rain voxels?

    RenderMaterial(uint32_t e, float r, float m, const v3half& B, const v3half& C,
              Vec3 a = Eigen::Vector3f::Zero())
        : chromaticity(e), roughness(r), metallic(m), sellB(B), sellC(C), absorption(a) {}

    RenderMaterial(float e = 0.0f, float r = 1.0f, float m = 0.0f, float i = 1.45f, Eigen::Vector3f a = Eigen::Vector3f::Zero())
        : chromaticity(packRGB9E5(Eigen::Vector3f(e, e, e))), roughness(r), metallic(m), absorption(a) {
        sellmeierFromConstant(i, sellB, sellC);
    }
    float iorGreen() const { return sellmeierN(sellB, sellC, SELL_LAMBDA_G); }
    Vec3 emittanceRGB() const { return unpackRGB9E5(chromaticity); }

    bool operator==(const RenderMaterial& o) const {
        return chromaticity == o.chromaticity && roughness == o.roughness &&
               metallic == o.metallic && sellB == o.sellB && sellC == o.sellC
               && absorption == o.absorption && sheen == o.sheen && translucency == o.translucency
               && haze == o.haze;
    }
    
    bool operator<(const RenderMaterial& o) const {
        if (chromaticity != o.chromaticity) return chromaticity < o.chromaticity;
        if (roughness != o.roughness) return roughness < o.roughness;
        if (metallic != o.metallic) return metallic < o.metallic;
        return iorGreen() < o.iorGreen();
    }

    float dist(const RenderMaterial& o) const {
        float dr = roughness - o.roughness;
        float dm = metallic - o.metallic;
        float di = iorGreen() - o.iorGreen();
        Vec3 de = emittanceRGB() - o.emittanceRGB();
        float empenalty = de.norm();
        float absPenalty = (absorption != o.absorption) ? 0.5f : 0.0f;
        float ds = sheen - o.sheen;
        float dt = translucency - o.translucency;
        return dr*dr + dm*dm + di*di + ds*ds + dt*dt + std::abs(haze - o.haze) + empenalty + absPenalty;
    }
};

inline float packHaze(float haze) {
    constexpr float LEAST = 0.005f, STEPS = 16.0f;
    return std::min(std::max(1.5f + STEPS * std::log2(haze / LEAST), 1.5f) / 255.0f, 1.0f);
}

static inline GPUMaterial gpuMaterial(const RenderMaterial& m) {
    const Vec3 n(sellmeierN(m.sellB, m.sellC, SELL_LAMBDA_R), sellmeierN(m.sellB, m.sellC, SELL_LAMBDA_G), sellmeierN(m.sellB, m.sellC, SELL_LAMBDA_B));
    return GPUMaterial{m.chromaticity, packMaterialProps(m.roughness, m.metallic, m.sheen, m.haze > 0.0f ? packHaze(m.haze) : m.translucency), packRGB9E5(m.absorption), packRefraction(n)};
}

struct RMatHash {
    size_t operator()(const RenderMaterial& m) const {
        std::hash<float> hf;
        size_t h = std::hash<uint32_t>()(m.chromaticity);
        h ^= hf(m.roughness) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= hf(m.metallic) + 0x9e3779b9 + (h << 6) + (h >> 2);
        for (int j = 0; j < 3; ++j)
            h ^= hf(static_cast<float>(m.sellB[j])) + 0x9e3779b9 + (h << 6) + (h >> 2);
        for (int j = 0; j < 3; ++j)
            h ^= hf(static_cast<float>(m.sellC[j])) + 0x9e3779b9 + (h << 6) + (h >> 2);
        for (int j = 0; j < 3; ++j)
            h ^= hf(m.absorption[j]) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= hf(m.sheen) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= hf(m.translucency) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= hf(m.haze) + 0x9e3779b9 + (h << 6) + (h >> 2);
        return h;
    }
};

struct PhysicsMaterial_ {
    BodyType type = BodyType::STATIC;
    float mass = 1.0f;
    float stiffness  = 4000.0f;
    float breakForce = 60.0f;
    float damping    = 0.4f;
    ///TODO: restitution, density

    float breakCompressionScale = 4.0f;
    float breakTorque = 0.0f;
    float fatigue = 0.0f;
    uint32_t minFragmentVoxels = 1;

    bool operator==(const PhysicsMaterial_& o) const {
        return type == o.type && mass == o.mass && stiffness == o.stiffness &&
               breakForce == o.breakForce && damping == o.damping &&
               breakCompressionScale == o.breakCompressionScale &&
               breakTorque == o.breakTorque && fatigue == o.fatigue &&
               minFragmentVoxels == o.minFragmentVoxels;
    }

    float dist(const PhysicsMaterial_& o) const {
        float dm = mass - o.mass;
        float ds = (stiffness - o.stiffness) * 0.001f;
        float db = (breakForce - o.breakForce) * 0.01f;
        float dc = breakCompressionScale - o.breakCompressionScale;
        float dt = (breakTorque - o.breakTorque) * 0.01f;
        float df = fatigue - o.fatigue;
        float typePenalty = (type != o.type) ? 10.0f : 0.0f;
        return dm*dm + ds*ds + db*db + dc*dc + dt*dt + df*df + typePenalty;
    }
};

struct PMatHash {
    size_t operator()(const PhysicsMaterial_& m) const {
        std::hash<float> hf;
        size_t h = std::hash<uint8_t>()(static_cast<uint8_t>(m.type));
        h ^= hf(m.mass) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= hf(m.stiffness) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= hf(m.breakForce) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= hf(m.breakCompressionScale) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= hf(m.breakTorque) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= hf(m.fatigue) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= std::hash<uint32_t>()(m.minFragmentVoxels) + 0x9e3779b9 + (h << 6) + (h >> 2);
        return h;
    }
};

///@brief How far each channel of a color varies, 0 to 1 of itself, and how wide the variations are
///@param size Width in meters, 0 for one voxel
inline uint32_t packNoise(const Vec3& range, float size) {
    const uint32_t step = size > 0.0f ? uint32_t(std::clamp(std::lround(12.0f * std::log2(size / 0.0005f)), 1l, 255l)) : 0u;
    return (packRGBA8(Eigen::Vector4f(range.x(), range.y(), range.z(), 0.0f)) & 0xFFFFFFu) | (step << 24);
}

inline uint32_t packMaterialNoise(const Vec3& range, float size) {
    uint32_t packed = packNoise(Vec3::Zero(), size);
    for (int c = 0; c < 3; ++c) packed |= uint32_t(uint8_t(int8_t(std::lround(std::clamp(range[c], -1.0f, 1.0f) * 127.0f)))) << (c * 8);
    return packed;
}

static constexpr int EFFECT_STRETCH = 0;
static constexpr int EFFECT_HIGHLIGHT = 8;
static constexpr int EFFECT_SUBSURFACE = 16;
static constexpr int EFFECT_FLICKER = 24;

inline uint8_t packGrain(const Vec3& direction) {
    constexpr float STEPS = 7.0f;
    Vec3 d = direction.z() < 0.0f ? Vec3(-direction) : direction;
    const float sum = d.lpNorm<1>();
    if (sum <= 0.0f) return 0;
    d /= sum;
    return uint8_t(1 + std::lround((d.x() + d.y() + 1.0f) * STEPS) + 15 * std::lround((d.x() - d.y() + 1.0f) * STEPS));
}

///@brief Full per-voxel material spec used by detailed primitive insertion.
struct VoxelMat {
    Vec3 albedo{0.7f, 0.7f, 0.7f};
    float emittance = 0.0f;
    float roughness = 1.0f;
    float metallic = 0.0f;
    float transmission = 0.0f;
    float ior = 1.45f;
    Vec3 absorption = Vec3::Zero();
    v3half sellB = v3half::Zero();
    v3half sellC = v3half::Zero();
    bool useSellmeier = false;
    BodyType bType = BodyType::STATIC;
    float mass = 1.0f;
    float sheen = 0.0f;
    float translucency = 0.0f;
    float haze = 0.0f;
    ColorRole role = ColorRole::SPREADS;
    uint8_t group = 0;
    bool materialApart = false;
    ColorRole materialRole = ColorRole::SPREADS;
    uint8_t materialGroup = 0;

    uint16_t colorBits() const { return packColorBits(role, group) | (materialApart ? packMaterialBits(materialRole, materialGroup) : 0); }

    RenderMaterial renderMaterial() const {
        RenderMaterial m(emittance, roughness, metallic, ior, absorption);
        if (useSellmeier) {
            m.sellB = sellB;
            m.sellC = sellC;
        }
        m.sheen = sheen;
        m.translucency = translucency;
        m.haze = haze;
        return m;
    }

    bool operator==(const VoxelMat&) const = default;
};

struct VoxelBatch {
    struct Look {
        int objectId;
        float size;
        VoxelMat mat;
        size_t first;
    };
    struct Voxel {
        ExactPosition at;
        uint32_t look;
        uint32_t count : 24 = 1;
        uint32_t grain : 8 = 0;
    };
    std::vector<Look> looks;
    std::vector<Voxel> voxels;
    uint8_t grain = 0;

    void addVoxel(const ExactPosition& pos, int objectId, float voxel, const VoxelMat& m) {
        voxels.push_back({pos, lookOf(objectId, voxel, m), 1, grain});
    }

    void addColumn(const ExactPosition& top, uint32_t count, int objectId, float voxel, const VoxelMat& m) {
        voxels.push_back({top, lookOf(objectId, voxel, m), count, grain});
    }

    void splitColumns() {
        std::vector<Voxel> all;
        for (const Voxel& v : voxels)
            for (uint32_t k = 0; k < v.count; ++k)
                all.push_back({ExactPosition(v.at.exact() - Eigen::Vector3d(0.0, 0.0, double(k) * looks[v.look].size)), v.look, 1, v.grain});
        for (size_t i = all.size(); i-- > 0;) looks[all[i].look].first = i;
        voxels = std::move(all);
    }

    std::unordered_map<size_t, uint32_t> known;
    uint32_t last = 0, before = 0;

    bool matches(uint32_t look, int objectId, float size, const VoxelMat& m) const {
        return look < looks.size() && looks[look].objectId == objectId && looks[look].size == size && looks[look].mat == m;
    }

    uint32_t lookOf(int objectId, float size, const VoxelMat& m) {
        if (matches(last, objectId, size, m)) return last;
        std::swap(last, before);
        if (matches(last, objectId, size, m)) return last;
        size_t h = RMatHash()(m.renderMaterial());
        for (float v : {m.albedo.x(), m.albedo.y(), m.albedo.z(), m.transmission, size}) h = h * 31 + std::hash<float>()(v);
        h = (h * 31 + m.colorBits()) * 31 + size_t(objectId);
        for (;; ++h) {
            const std::pair<std::unordered_map<size_t, uint32_t>::iterator, bool> at = known.try_emplace(h, uint32_t(looks.size()));
            if (at.second) looks.push_back({objectId, size, m, voxels.size()});
            last = at.first->second;
            if (at.second || matches(last, objectId, size, m)) return last;
        }
    }
};

///@brief Kind of a sub-object part within a composite object.
enum class SubObjectKind : uint8_t {
    GENERIC = 0,
    BONE    = 1,
    MUSCLE  = 2,
    TENDON  = 3,
    LIGAMENT = 4,
    ORGAN   = 5,
};

///@brief Verb for a command sent to a muscle-like sub-object.
enum class MuscleVerb : uint8_t {
    SET_ACTIVATION = 0,
    CONTRACT = 1,
    DECOMPRESS = 2,
    RELAX = 3,
};

///@brief A command addressed to (objectId, subObjectId).
struct MuscleCommand {
    int objectId = -1;
    int subObjectId = -1;
    MuscleVerb verb = MuscleVerb::SET_ACTIVATION;
    float amount = 0.0f;
};

///@brief A named, addressable part of a composite object (e.g. "left femur",
///       "achilles tendon").
template<typename T>
struct SubObject_ {
    int id = -1;
    std::string name;
    SubObjectKind kind = SubObjectKind::GENERIC;

    int originSubObj = -1;
    int insertSubObj = -1;

    struct FiberRef {
        std::weak_ptr<NodeData_<T>> node;
        int bondIndex = -1;
    };
    std::vector<FiberRef> fibers;

    float activation = 0.0f;
    float maxContraction = 0.35f;

    bool isActuator() const {
        return kind == SubObjectKind::MUSCLE || kind == SubObjectKind::TENDON;
    }
};

///@brief Lowers target to voxelEdge if that is smaller (0 in target: nothing recorded yet)
inline void lowerVoxelSize(std::atomic<float>& target, float voxelEdge) {
    if (voxelEdge <= 0.0f) return;
    float current = target.load();
    while ((current <= 0.0f || voxelEdge < current) && !target.compare_exchange_weak(current, voxelEdge)) {}
}

template<typename T>
struct GridObject_ {
    const int id;
    uint8_t objectFlags;
    SplitPolicy splitPolicy = SplitPolicy::NEW_OID;
    WorldPoint origin = WorldPoint::Zero();
    Eigen::Quaternionf turn = Eigen::Quaternionf::Identity();
    Vec3 center = Vec3::Zero();

    std::vector<RenderMaterial> renderMaterials;
    std::unordered_map<RenderMaterial, uint8_t, RMatHash> renderMatMap;
    std::vector<uint8_t> spareMaterials;
    std::atomic<uint32_t> freeWait{0};
    std::chrono::steady_clock::time_point turnedAt{};
    std::vector<PhysicsMaterial_> physicsMaterials;
    std::unordered_map<PhysicsMaterial_, uint16_t, PMatHash> physicsMatMap;

    WorldBox extent;

    std::array<uint32_t, COLOR_GROUPS> noise{};
    std::array<uint32_t, COLOR_GROUPS> materialNoise{};
    std::array<uint32_t, COLOR_GROUPS> effects{};
    uint8_t grain = 0;
    std::atomic<bool> placed{false};
    bool moves = false;

    mutable std::shared_mutex objMutex;

    explicit GridObject_(int id) : id(id), objectFlags(OBJ_ALLOW_PARTIAL_UNLOAD_BIT) {}
    GridObject_(const GridObject_& o) : id(o.id), objectFlags(o.objectFlags), splitPolicy(o.splitPolicy), origin(o.origin), turn(o.turn),
            center(o.center), renderMaterials(o.renderMaterials), renderMatMap(o.renderMatMap), spareMaterials(o.spareMaterials), 
            physicsMaterials(o.physicsMaterials), physicsMatMap(o.physicsMatMap), extent(o.extent), noise(o.noise), 
            materialNoise(o.materialNoise), effects(o.effects), grain(o.grain), placed(o.placed.load()), 
            moves(o.moves), smallestVoxel(o.smallestVoxel.load()), smallestSinceScan(o.smallestSinceScan.load()),
            voxelSizeStale(o.voxelSizeStale.load()) {
        for (const std::pair<const int, SubObject_<T>>& s : o.subObjects) {
            SubObject_<T>& mine = subObjects.emplace(s.first, s.second).first->second;
            mine.fibers.clear();
        }
    }
    std::atomic<float> smallestVoxel{0.0f};
    std::atomic<float> smallestSinceScan{0.0f};
    std::atomic<bool> voxelSizeStale{true};

    void setEffect(int which, uint32_t value, int group) {
        for (int g = 0; g < COLOR_GROUPS; ++g)
            if (group < 0 || g == group) effects[g] = (effects[g] & ~(0xFFu << which)) | std::min(value, 255u) << which;
    }

    void placeNear(const ExactPosition& first) {
        if (placed.load()) return;
        u_lock lock(objMutex);
        if (placed.load()) return;
        origin = worldPoint(first.exact().array().round().matrix());
        turn.setIdentity();
        placed.store(true);
    }

    void setCenter(const ExactPosition& at) {
        placeNear(at);
        u_lock lock(objMutex);
        center = toLocal(at.exact());
    }

    bool turned() const { return turn.x() != 0.0f || turn.y() != 0.0f || turn.z() != 0.0f; }

    void rotate(const Eigen::Quaternionf& by, const Eigen::Vector3d& pivot) {
        turn = (by * turn).normalized();
        origin = worldPoint(pivot + by.cast<double>() * (worldMeters(origin) - pivot));
    }

    Vec3 fromOrigin(const Vec3& local) const { return turned() ? Vec3(turn * local) : local; }
    Vec3 toLocal(const Eigen::Vector3d& world) const {
        const Vec3 p(float(world.x() - origin.x() / WORLD_UNITS), float(world.y() - origin.y() / WORLD_UNITS), float(world.z() - origin.z() / WORLD_UNITS));
        return turned() ? Vec3(turn.conjugate() * p) : p;
    }
    Eigen::Vector3d toWorld(const Vec3& local) const {
        const Vec3 p = fromOrigin(local);
        return Eigen::Vector3d(origin.x() / WORLD_UNITS + p.x(), origin.y() / WORLD_UNITS + p.y(), origin.z() / WORLD_UNITS + p.z());
    }
    WorldPoint toGrid(const Vec3& local) const {
        const Vec3 p = fromOrigin(local);
        return WorldPoint(origin.x() + worldStep(p.x()), origin.y() + worldStep(p.y()), origin.z() + worldStep(p.z()));
    }

    void noteVoxel(const NodeData_<T>& voxel) {
        growExtent(voxel);
        lowerVoxelSize(smallestSinceScan, voxel.size);
        lowerVoxelSize(smallestVoxel, voxel.size);
    }

    void growExtent(const NodeData_<T>& voxel) {
        const WorldBox box = voxel.box();
        u_lock lock(objMutex);
        extent.extend(box);
    }

    void forgetVoxels() {
        forgetVoxelSizes();
        u_lock lock(objMutex);
        extent.setEmpty();
        placed.store(false);
    }

    void noteVoxelRemoved(float voxelEdge) {
        if (voxelEdge <= smallestVoxel.load() * 1.001f) voxelSizeStale.store(true);
    }

    void beginVoxelSizeScan() {
        voxelSizeStale.store(false);
        smallestSinceScan.store(0.0f);
    }

    void forgetVoxelSizes() {
        beginVoxelSizeScan();
        smallestVoxel.store(0.0f);
    }

    void endVoxelSizeScan(float found) {
        smallestVoxel.store(found);
        lowerVoxelSize(smallestVoxel, smallestSinceScan.load());
    }

    bool isPartialUnloadAllowed() const {
        return objectFlags & OBJ_ALLOW_PARTIAL_UNLOAD_BIT;
    }
    void setPartialUnloadAllowed(bool v) {
        if (v) objectFlags |= OBJ_ALLOW_PARTIAL_UNLOAD_BIT;
        else objectFlags &= ~OBJ_ALLOW_PARTIAL_UNLOAD_BIT;
    }
    std::atomic<bool> inUse{false};

    bool keepsInTree() const { return objectFlags & OBJ_KEEP_IN_TREE_BIT; }
    void keepInTree() { objectFlags |= OBJ_KEEP_IN_TREE_BIT; }

    float smoothness() const {
        return float(objectFlags >> OBJ_SMOOTH_SHIFT) / float(OBJ_SMOOTH_MAX);
    }
    void setSmoothness(float v) {
        const uint8_t amount = uint8_t(std::lround(std::clamp(v, 0.0f, 1.0f) * float(OBJ_SMOOTH_MAX)));
        objectFlags = uint8_t((objectFlags & ((1 << OBJ_SMOOTH_SHIFT) - 1)) | (amount << OBJ_SMOOTH_SHIFT));
    }

    bool hasRoomFor(const RenderMaterial& mat) const {
        s_lock lock(objMutex);
        return renderMaterials.size() < 255 || !spareMaterials.empty() || renderMatMap.contains(mat);
    }

    bool freeMaterials(const std::array<bool, 256>& used) {
        u_lock lock(objMutex);
        const size_t before = spareMaterials.size();
        for (size_t i = 1; i < renderMaterials.size(); ++i) {
            if (used[i] || std::find(spareMaterials.begin(), spareMaterials.end(), uint8_t(i)) != spareMaterials.end()) continue;
            const auto known = renderMatMap.find(renderMaterials[i]);
            if (known != renderMatMap.end() && known->second == i) renderMatMap.erase(known);
            renderMaterials[i] = RenderMaterial();
            spareMaterials.push_back(uint8_t(i));
        }
        return spareMaterials.size() > before;
    }

    uint8_t getOrAddRenderMaterial(const RenderMaterial& mat) {
        {
            s_lock readLock(objMutex);
            const std::unordered_map<RenderMaterial, uint8_t, RMatHash>::const_iterator a = renderMatMap.find(mat);
            if (a != renderMatMap.end()) return a->second;
        }
        u_lock writeLock(objMutex);
        const std::unordered_map<RenderMaterial, uint8_t, RMatHash>::const_iterator a = renderMatMap.find(mat);
        if (a != renderMatMap.end()) return a->second;
        if (!spareMaterials.empty()) {
            const uint8_t at = spareMaterials.back();
            spareMaterials.pop_back();
            renderMaterials[at] = mat;
            return renderMatMap[mat] = at;
        }
        if (renderMaterials.size() < 255) {
            renderMaterials.push_back(mat);
            return renderMatMap[mat] = uint8_t(renderMaterials.size() - 1);
        }
        size_t best = 0;
        for (size_t i = 1; i < renderMaterials.size(); ++i)
            if (renderMaterials[i].dist(mat) < renderMaterials[best].dist(mat)) best = i;
        return uint8_t(best);
    }

    RenderMaterial getRenderMaterial(uint8_t idx) const {
        s_lock lock(objMutex);
        return idx < renderMaterials.size() ? renderMaterials[idx] : RenderMaterial();
    }

    uint16_t getOrAddPhysicsMaterial(const PhysicsMaterial_& pmat) {
        {
            s_lock readLock(objMutex);
            auto a = physicsMatMap.find(pmat);
            if (a != physicsMatMap.end()) {
                return a->second;
            }
        }

        if (physicsMaterials.size() < std::numeric_limits<uint16_t>::max()) {
            u_lock writeLock(objMutex);
            auto a = physicsMatMap.find(pmat);
            if (a != physicsMatMap.end()) {
                return a->second;
            }
            uint16_t newIndex = static_cast<uint16_t>(physicsMaterials.size());
            physicsMaterials.push_back(pmat);
            physicsMatMap[pmat] = newIndex;
            return newIndex;
        } else {
            s_lock readLock(objMutex);
            uint16_t bestIndex = 0;
            float dist = std::numeric_limits<float>::max();
            for (uint16_t i = 0; i < static_cast<uint16_t>(physicsMaterials.size()); ++i) {
                float dist2 = physicsMaterials[i].dist(pmat);
                if (dist2 < dist) {
                    dist = dist2;
                    bestIndex = i;
                }
            }
            return bestIndex;
        }
    }
    
    PhysicsMaterial_ getPhysicsMaterial(uint16_t idx) const {
        s_lock lock(objMutex);
        if (idx < physicsMaterials.size()) return physicsMaterials[idx];
        return PhysicsMaterial_();
    }

    std::unordered_map<int, SubObject_<T>> subObjects;

    SubObject_<T>& getOrCreateSubObject(int subId, const std::string& name = "",
                                        SubObjectKind kind = SubObjectKind::GENERIC) {
        u_lock lock(objMutex);
        auto it = subObjects.find(subId);
        if (it != subObjects.end()) return it->second;
        SubObject_<T> so;
        so.id = subId;
        so.name = name;
        so.kind = kind;
        auto res = subObjects.emplace(subId, std::move(so));
        return res.first->second;
    }

    const SubObject_<T>* getSubObject(int subId) const {
        s_lock lock(objMutex);
        auto it = subObjects.find(subId);
        return it != subObjects.end() ? &it->second : nullptr;
    }

    int findSubObjectByName(const std::string& name) const {
        s_lock lock(objMutex);
        for (const auto& kv : subObjects)
            if (kv.second.name == name) return kv.first;
        return -1;
    }
};

template<typename T>
struct NodeData_ {
    uint32_t id = INVALID_IDX;
    T data;
    GridObject_<T>* object = nullptr;
    Vec3 local = Vec3::Zero();
    int subObjectId = -1;
    float size;
    uint32_t rgba;
    uint16_t physMatIdx;
    std::atomic<uint16_t> flags;
    uint8_t renderMatIdx;
    std::atomic<uint8_t> settledFrames;
    PhysicsSlot_<T> physics;

    NodeData_(const T& data, GridObject_<T>* object, const ExactPosition& pos, bool visible, const Eigen::Vector4f& color, float size = 0.01f,
                bool active = true, uint8_t rIdx = 0, uint16_t pIdx = 0, bool staticbit = 0)
            : data(data), object(object), local(object->toLocal(pos.exact())), size(size),
                rgba(packRGBA8(color)), renderMatIdx(rIdx), physMatIdx(pIdx), flags(0), settledFrames(0) {
        setActive(active);
        setVisible(visible);
        setStatic(staticbit);
        setSettled(staticbit);
    }
    
    NodeData_() : size(0.0f), rgba(0u), renderMatIdx(0), physMatIdx(0), flags(0), settledFrames(0) {}

    NodeData_(const NodeData_& other) : data(other.data), object(other.object), local(other.local),
            subObjectId(other.subObjectId), size(other.size), rgba(other.rgba), renderMatIdx(other.renderMatIdx),
            physMatIdx(other.physMatIdx), flags(other.flags.load(std::memory_order_relaxed)),
            settledFrames(other.settledFrames.load(std::memory_order_relaxed)), physics(other.physics) {}

    NodeData_& operator=(const NodeData_& other) {
        if (this != &other) {
            data = other.data;
            object = other.object;
            local = other.local;
            subObjectId = other.subObjectId;
            size = other.size;
            rgba = other.rgba;
            renderMatIdx = other.renderMatIdx;
            physMatIdx = other.physMatIdx;
            physics = other.physics;
            flags.store(other.flags.load(std::memory_order_relaxed), std::memory_order_relaxed);
            settledFrames.store(other.settledFrames.load(std::memory_order_relaxed), std::memory_order_relaxed);
        }
        return *this;
    }

    int objectId() const { return object ? object->id : -1; }
    ExactPosition position() const { return object ? ExactPosition(object->toWorld(local)) : ExactPosition(local); }
    void setPosition(const ExactPosition& p) { local = object ? object->toLocal(p.exact()) : Vec3(p); }
    WorldPoint place() const { return object->toGrid(local); }

    void setObject(GridObject_<T>* to) {
        if (to != object) renderMatIdx = to->getOrAddRenderMaterial(renderMaterial());
        if (to->origin != object->origin || to->turn.coeffs() != object->turn.coeffs()) local = to->toLocal(object->toWorld(local));
        object = to;
    }

    float halfWidth() const { return size * (object->turned() ? 0.8661f : 0.5f); }
    WorldBox box() const {
        const WorldPoint at = place(), half = WorldPoint::Constant(int(std::ceil(halfWidth() * WORLD_UNITS)));
        return WorldBox(at - half, at + half);
    }

    Eigen::Vector4f color() const {
        return Eigen::Vector4f(float(rgba & 0xFFu), float((rgba >> 8) & 0xFFu), float((rgba >> 16) & 0xFFu), float(rgba >> 24)) / 255.0f;
    }
    Vec3 rgb() const { return color().template head<3>(); }
    void setColor(const Eigen::Vector4f& c) { rgba = packRGBA8(c); }
    void setRgb(const Vec3& c) {
        setColor(Eigen::Vector4f(c.x(), c.y(), c.z(), float(rgba >> 24) / 255.0f));
        if (colorRoleOf(colorBits()) == ColorRole::BLENDED) setColorBits((colorBits() & MATERIAL_BITS) | packColorBits(ColorRole::SPREADS, colorGroupOf(colorBits())));
    }
    void setOpacity(float a) { rgba = (rgba & 0xFFFFFFu) | (packRGBA8(Eigen::Vector4f(0.0f, 0.0f, 0.0f, a)) & 0xFF000000u); }

    RenderMaterial renderMaterial() const { return object ? object->getRenderMaterial(renderMatIdx) : RenderMaterial(); }

    void setMaterial(const RenderMaterial& mat) {
        renderMatIdx = object->getOrAddRenderMaterial(mat);
        if (materialRoleOf(colorBits()) == ColorRole::BLENDED) setColorBits((colorBits() & COLOR_BITS) | packMaterialBits(ColorRole::SPREADS, materialGroupOf(colorBits())));
    }

    uint16_t colorBits() const { return flags.load(std::memory_order_relaxed) & (COLOR_BITS | MATERIAL_BITS); }
    void setColorBits(uint16_t bits) {
        flags.fetch_and(uint16_t(~(COLOR_BITS | MATERIAL_BITS)), std::memory_order_relaxed);
        flags.fetch_or(bits, std::memory_order_relaxed);
    }

    bool isActive() const {
        return flags.load(std::memory_order_relaxed) & ACTIVE_BIT;
    }
    bool isVisible() const {
        return flags.load(std::memory_order_relaxed) & VISIBLE_BIT;
    }
    bool isStatic() const {
        return flags.load(std::memory_order_relaxed) & STATIC_BIT;
    }
    bool isActiveAndVisible() const {
        return (flags.load(std::memory_order_relaxed) & (ACTIVE_BIT | VISIBLE_BIT)) != (ACTIVE_BIT | VISIBLE_BIT);
    }
    bool isSettled() const {
        if (physics.read().velocity.squaredNorm() <= 0.0f
            && (flags.load(std::memory_order_relaxed) & STATIC_BIT)) return true;
        return settledFrames.load(std::memory_order_relaxed) >= REUSE_SETTLE_FRAMES;
    }

    void setActive(bool v) {
        if (v) flags.fetch_or(ACTIVE_BIT, std::memory_order_relaxed);
        else flags.fetch_and(~ACTIVE_BIT, std::memory_order_relaxed);
    }
    void setVisible(bool v) {
        if (v) flags.fetch_or(VISIBLE_BIT, std::memory_order_relaxed);
        else flags.fetch_and(~VISIBLE_BIT, std::memory_order_relaxed);
    }
    void setStatic(bool v) {
        if (v) flags.fetch_or(STATIC_BIT, std::memory_order_relaxed);
        else flags.fetch_and(~STATIC_BIT, std::memory_order_relaxed);
    }
    void setSettled(bool asleep) {
        if (!asleep) {
            settledFrames.store(0, std::memory_order_relaxed);
            return;
        }
        uint8_t s = settledFrames.load(std::memory_order_relaxed);
        if (s < REUSE_SETTLE_FRAMES) settledFrames.store(s + 1, std::memory_order_relaxed);
    }
};

template<typename T>
struct OctreeNode_ {
    WorldPoint center = WorldPoint::Zero();
    ///@property How far any voxel in it sticks out from its center
    float overhang = 0.0f;
    uint32_t firstChild = INVALID_IDX;
    uint32_t pointBlock = INVALID_IDX;
    uint32_t lodIdx = INVALID_IDX;
    uint32_t firstBrick = INVALID_IDX;
    uint8_t childMask = 0;
    ///@property It spans 2^level world steps to each side
    uint8_t level = 0;
    std::atomic<uint8_t> flags{LEAF_BIT | LOADED_BIT | DIRTY_BIT};

    OctreeNode_() = default;

    ///@brief The smallest node that covers a box
    OctreeNode_(const ExactPosition& min, const ExactPosition& max) : center(worldPoint(0.5 * (min.exact() + max.exact()))) {
        const double half = 0.5 * (max.exact() - min.exact()).maxCoeff() * WORLD_UNITS;
        while (level < 31 && std::exp2(level) < half) ++level;
        if (level == 31 || center.cast<double>().cwiseAbs().maxCoeff() + std::exp2(level) > std::exp2(31)) {
            center.setZero();
            level = 31;
        }
    }

    OctreeNode_(const OctreeNode_& parent, int octant) : center(parent.center), level(parent.level - 1) {
        for (int a = 0; a < 3; ++a) center[a] += (octant >> a) & 1 ? 1 << level : -(1 << level);
    }

    OctreeNode_(const OctreeNode_& other) { *this = other; }

    OctreeNode_& operator=(const OctreeNode_& other) {
        if (this != &other) {
            center = other.center;
            overhang = other.overhang;
            firstChild = other.firstChild;
            pointBlock = other.pointBlock;
            lodIdx = other.lodIdx;
            firstBrick = other.firstBrick;
            childMask = other.childMask;
            level = other.level;
            flags.store(other.flags.load(std::memory_order_relaxed), std::memory_order_relaxed);
        }
        return *this;
    }
    
    bool isLeaf() const {
        return flags.load(std::memory_order_relaxed) & LEAF_BIT;
    }
    bool isLoaded() const {
        return flags.load(std::memory_order_relaxed) & LOADED_BIT;
    }
    bool isDirty() const {
        return flags.load(std::memory_order_relaxed) & DIRTY_BIT;
    }
    bool isQueued() const {
        return flags.load(std::memory_order_relaxed) & LOADQUEUED;
    }
    bool isSaveQueued() const {
        return flags.load(std::memory_order_relaxed) & SAVEDQUEUED;
    }
    bool isKeepLoaded() const {
        return flags.load(std::memory_order_relaxed) & KEEPLOADED_BIT;
    }
    bool isChanged() const {
        return flags.load(std::memory_order_relaxed) & CHANGED_BIT;
    }

    void setLeaf(bool v) {
        if (v) flags.fetch_or(LEAF_BIT, std::memory_order_relaxed);
        else flags.fetch_and(~LEAF_BIT, std::memory_order_relaxed);
    }
    void setLoaded(bool v) {
        if (v) flags.fetch_or(LOADED_BIT, std::memory_order_relaxed);
        else flags.fetch_and(~LOADED_BIT, std::memory_order_relaxed);
    }
    void setDirty(bool v) {
        if (v == isDirty()) return;
        if (v) flags.fetch_or(DIRTY_BIT, std::memory_order_relaxed);
        else flags.fetch_and(~DIRTY_BIT, std::memory_order_relaxed);
    }
    void setLoadQueued(bool v) {
        if (v) flags.fetch_or(LOADQUEUED, std::memory_order_relaxed);
        else flags.fetch_and(~LOADQUEUED, std::memory_order_relaxed);
    }
    void setSaveQueued(bool v) {
        if (v) flags.fetch_or(SAVEDQUEUED, std::memory_order_relaxed);
        else flags.fetch_and(~SAVEDQUEUED, std::memory_order_relaxed);
    }
    void setKeepLoaded(bool v) {
        if (v) flags.fetch_or(KEEPLOADED_BIT, std::memory_order_relaxed);
        else flags.fetch_and(~KEEPLOADED_BIT, std::memory_order_relaxed);
    }
    void setChanged(bool v) {
        if (v == isChanged()) return;
        if (v) flags.fetch_or(CHANGED_BIT, std::memory_order_relaxed);
        else flags.fetch_and(uint8_t(~CHANGED_BIT), std::memory_order_relaxed);
    }

    bool hasChild(int i) const { return (childMask >> i) & 1; }

    uint32_t child(int i) const {
        return hasChild(i) ? firstChild + static_cast<uint32_t>(i) : INVALID_IDX;
    }

    uint8_t octantOf(const WorldPoint& p) const { return uint8_t((p.x() >= center.x()) | ((p.y() >= center.y()) << 1) | ((p.z() >= center.z()) << 2)); }

    bool contains(const WorldPoint& p) const { return bounds().contains(p); }

    bool passesDown(float voxelEdge) const { return level > 0 && double(voxelEdge) * WORLD_UNITS <= double(int64_t(1) << level); }

    bool isEmpty() const {
        return pointBlock == INVALID_IDX && firstBrick == INVALID_IDX && childMask == 0;
    }

    std::string getRegionPath(const std::string storagepath) const {
        fs::path p(storagepath);
        p /= std::to_string(level);
        p /= std::to_string(center.x());
        p /= std::to_string(center.y());
        p /= std::to_string(center.z());
        
        std::error_code ec;
        fs::create_directories(p, ec);
        
        p /= "data.region";
        return p.string();
    }

    static void serializeData(std::ostream& out, const T& data) {
        if constexpr (is_shared_ptr<T>::value) {
            bool hasData = (data != nullptr);
            writeVal(out, hasData);
            if (hasData) data->serialize(out);
        } else if constexpr (std::is_pointer_v<T>) {
            bool hasData = (data != nullptr);
            writeVal(out, hasData);
            if (hasData) data->serialize(out);
        } else if constexpr (std::is_class_v<T>) {
            data.serialize(out);
        } else {
            writeVal(out, data);
        }
    }

    static void deserializeData(std::istream& in, T& data) {
        if constexpr (is_shared_ptr<T>::value) {
            bool hasData;
            readVal(in, hasData);
            if (hasData) {
                using ElemType = typename T::element_type;
                data = ElemType::deserialize(in);
            } else {
                data = nullptr;
            }
        } else if constexpr (std::is_pointer_v<T>) {
            bool hasData;
            readVal(in, hasData);
            if (hasData) {
                using ElemType = std::remove_pointer_t<T>;
                data = ElemType::deserialize(in);
            } else {
                data = nullptr;
            }
        } else if constexpr (std::is_class_v<T>) {
            data = T::deserialize(in);
        } else {
            readVal(in, data);
        }
    }

    WorldBox bounds() const {
        const int64_t half = int64_t(1) << level;
        const Eigen::Matrix<int64_t, 3, 1> c = center.cast<int64_t>(), h = Eigen::Matrix<int64_t, 3, 1>::Constant(half);
        return WorldBox(WorldPoint((c - h).cast<int>()), WorldPoint((c + h - Eigen::Matrix<int64_t, 3, 1>::Ones()).cast<int>()));
    }
};

template<typename T>
struct PointStore {

    struct Block {
        uint32_t offset = 0;
        uint32_t count = 0;
        uint32_t capacity = 0;
    };

    std::vector<std::shared_ptr<NodeData_<T>>> pool;
    std::vector<Block> blocks;
    std::vector<uint32_t> freeBlocks;
    mutable std::shared_mutex mutex;

    std::vector<std::shared_ptr<NodeData_<T>>> slots;
    std::vector<uint32_t> freeIds;
    std::array<std::vector<uint32_t>, 32> freeSpans;

    Block takeSpanLocked(uint32_t n) {
        const uint32_t capacity = std::bit_ceil(std::max(n, 1u));
        std::vector<uint32_t>& spans = freeSpans[std::countr_zero(capacity)];
        Block b{static_cast<uint32_t>(pool.size()), 0, capacity};
        if (spans.empty()) pool.resize(pool.size() + capacity);
        else {
            b.offset = spans.back();
            spans.pop_back();
        }
        return b;
    }

    void giveSpanLocked(const Block& b) {
        if (std::has_single_bit(b.capacity) && size_t(b.offset) + b.capacity <= pool.size())
            freeSpans[std::countr_zero(b.capacity)].push_back(b.offset);
    }

    uint32_t idOf(const std::shared_ptr<NodeData_<T>>& pt) {
        u_lock lock(mutex);
        return registerIdLocked(pt);
    }

    uint32_t registerIdLocked(const std::shared_ptr<NodeData_<T>>& pt) {
        if (!pt) return INVALID_IDX;
        if (pt->id != INVALID_IDX && pt->id < slots.size() && slots[pt->id] == pt)
            return pt->id;
        uint32_t id;
        if (!freeIds.empty()) {
            id = freeIds.back();
            freeIds.pop_back();
            slots[id] = pt;
        } else {
            id = static_cast<uint32_t>(slots.size());
            slots.push_back(pt);
        }
        pt->id = id;
        return id;
    }

    void releaseIdLocked(uint32_t id) {
        if (id == INVALID_IDX || id >= slots.size()) return;
        if (!slots[id]) return;
        slots[id].reset();
        freeIds.push_back(id);
    }

    std::shared_ptr<NodeData_<T>> byId(uint32_t id) const {
        s_lock lock(mutex);
        if (id == INVALID_IDX || id >= slots.size()) return nullptr;
        return slots[id];
    }

    std::shared_ptr<NodeData_<T>> byIdLocked(uint32_t id) const {
        if (id == INVALID_IDX || id >= slots.size()) return nullptr;
        return slots[id];
    }

    size_t liveIdCount() const {
        s_lock lock(mutex);
        return slots.size() - freeIds.size();
    }

    uint32_t alloc(const std::vector<std::shared_ptr<NodeData_<T>>>& pts) {
        u_lock lock(mutex);
        return allocLocked(pts);
    }

    uint32_t allocLocked(const std::vector<std::shared_ptr<NodeData_<T>>>& pts) {
        Block b = takeSpanLocked(static_cast<uint32_t>(pts.size()));
        for (const std::shared_ptr<NodeData_<T>>& p : pts) pool[b.offset + b.count++] = p;
        if (!freeBlocks.empty()) {
            uint32_t idx = freeBlocks.back();
            freeBlocks.pop_back();
            blocks[idx] = b;
            return idx;
        }
        blocks.push_back(b);
        return static_cast<uint32_t>(blocks.size() - 1);
    }

    uint32_t count(uint32_t blockIdx) const {
        s_lock lock(mutex);
        if (blockIdx == INVALID_IDX) return 0;
        if (blockIdx >= blocks.size()) return 0;
        return blocks[blockIdx].count;
    }

    struct View {
        const std::shared_ptr<NodeData_<T>>* data = nullptr;
        uint32_t n = 0;
        const std::shared_ptr<NodeData_<T>>* begin() const { return data; }
        const std::shared_ptr<NodeData_<T>>* end()   const { return data + n; }
        uint32_t size() const { return n; }
        bool empty() const { return n == 0; }
        const std::shared_ptr<NodeData_<T>>& operator[](uint32_t i) const { return data[i]; }
    };

    View view(uint32_t blockIdx) const {
        s_lock lock(mutex);
        if (blockIdx == INVALID_IDX) return {};
        if (blockIdx >= blocks.size()) return {};
        const Block& b = blocks[blockIdx];
        if (b.count == 0) return {};
        return View{pool.data() + b.offset, b.count};
    }

    std::vector<std::shared_ptr<NodeData_<T>>> get(uint32_t blockIdx) const {
        s_lock lock(mutex);
        std::vector<std::shared_ptr<NodeData_<T>>> out;
        if (blockIdx == INVALID_IDX) return out;
        if (blockIdx >= blocks.size()) return out;
        const Block& b = blocks[blockIdx];
        out.reserve(b.count);
        for (uint32_t i = 0; i < b.count; ++i) out.push_back(pool[b.offset + i]);
        return out;
    }

    std::shared_ptr<NodeData_<T>> at(uint32_t blockIdx, uint32_t i) const {
        s_lock lock(mutex);
        if (blockIdx == INVALID_IDX) return nullptr;
        if (blockIdx >= blocks.size()) return nullptr;
        const Block& b = blocks[blockIdx];
        if (i >= b.count) return nullptr;
        return pool[b.offset + i];
    }

    uint32_t push(uint32_t blockIdx, const std::shared_ptr<NodeData_<T>>& pt) {
        u_lock lock(mutex);
        if (blockIdx == INVALID_IDX || blockIdx >= blocks.size()) return allocLocked({pt});
        const Block old = blocks[blockIdx];
        if (old.count == old.capacity) {
            Block moved = takeSpanLocked(std::max(4u, old.count + 1));
            for (; moved.count < old.count; ++moved.count) pool[moved.offset + moved.count] = std::move(pool[old.offset + moved.count]);
            if (old.capacity > 0) giveSpanLocked(old);
            blocks[blockIdx] = moved;
        }
        Block& b = blocks[blockIdx];
        pool[b.offset + b.count++] = pt;
        return blockIdx;
    }

    uint32_t assign(uint32_t blockIdx, const std::vector<std::shared_ptr<NodeData_<T>>>& pts) {
        u_lock lock(mutex);
        if (blockIdx != INVALID_IDX && blockIdx < blocks.size()) {
            Block& b = blocks[blockIdx];
            if (pts.size() <= b.capacity) {
                for (size_t i = 0; i < pts.size(); ++i) pool[b.offset + i] = pts[i];
                for (size_t i = pts.size(); i < b.count; ++i) pool[b.offset + i] = nullptr;
                b.count = static_cast<uint32_t>(pts.size());
                return blockIdx;
            }
            releaseLocked(blockIdx);
        }
        return allocLocked(pts);
    }

    void release(uint32_t blockIdx) {
        if (blockIdx == INVALID_IDX) return;
        u_lock lock(mutex);
        if (blockIdx < blocks.size()) releaseLocked(blockIdx);
    }

    void releaseLocked(uint32_t blockIdx) {
        Block& b = blocks[blockIdx];
        if (b.capacity == 0) return;
        for (uint32_t i = 0; i < b.count; ++i) pool[b.offset + i] = nullptr;
        giveSpanLocked(b);
        b.count = 0;
        b.capacity = 0;
        freeBlocks.push_back(blockIdx);
    }

    uint32_t addSingle(const std::shared_ptr<NodeData_<T>>& pt) {
        u_lock lock(mutex);
        return allocLocked({pt});
    }

    ///@brief Bytes held for n voxels: the voxels as the allocator rounds them, their pointers and ids
    size_t memoryUsage(size_t n) const {
        constexpr size_t COUNTERS = 16, HEADER = 8, STEP = 16;
        s_lock lock(mutex);
        return n * ((sizeof(NodeData_<T>) + COUNTERS + HEADER + STEP - 1) / STEP * STEP)
             + (pool.capacity() + slots.capacity()) * sizeof(std::shared_ptr<NodeData_<T>>) + blocks.capacity() * sizeof(Block);
    }

    void drop(uint32_t blockIdx, uint32_t i) {
        u_lock lock(mutex);
        pool[blocks[blockIdx].offset + i].reset();
    }

    uint32_t closeGaps(uint32_t blockIdx) {
        u_lock lock(mutex);
        Block& b = blocks[blockIdx];
        const uint32_t before = std::exchange(b.count, 0u);
        for (uint32_t i = 0; i < before; ++i)
            if (pool[b.offset + i]) std::swap(pool[b.offset + b.count++], pool[b.offset + i]);
        if (b.count > 0) return blockIdx;
        releaseLocked(blockIdx);
        return INVALID_IDX;
    }

    void clear() {
        u_lock lock(mutex);
        pool.clear();
        blocks.clear();
        freeBlocks.clear();
        slots.clear();
        freeIds.clear();
        for (std::vector<uint32_t>& spans : freeSpans) spans.clear();
    }

    void swap(PointStore& o) {
        pool.swap(o.pool);
        blocks.swap(o.blocks);
        freeBlocks.swap(o.freeBlocks);
        slots.swap(o.slots);
        freeIds.swap(o.freeIds);
        freeSpans.swap(o.freeSpans);
    }

    size_t totalPoints() const {
        s_lock lock(mutex);
        size_t n = 0;
        for (const auto& b : blocks) n += b.count;
        return n;
    }

    size_t poolSlots() const {
        s_lock lock(mutex);
        return pool.size();
    }

    size_t compact() {
        u_lock lock(mutex);
        if (pool.empty()) return 0;
        std::vector<std::shared_ptr<NodeData_<T>>> fresh;
        fresh.reserve(pool.size());
        for (auto& b : blocks) {
            if (b.count == 0) { b.offset = 0; b.capacity = 0; continue; }
            if (static_cast<size_t>(b.offset) + b.count > pool.size()) {
                b.count = 0; b.capacity = 0; b.offset = 0;
                continue;
            }
            uint32_t newOffset = static_cast<uint32_t>(fresh.size());
            for (uint32_t i = 0; i < b.count; ++i)
                fresh.push_back(pool[b.offset + i]);
            b.offset = newOffset;
            b.capacity = b.count;
        }
        size_t freed = pool.size() - fresh.size();
        pool.swap(fresh);
        for (std::vector<uint32_t>& spans : freeSpans) spans.clear();
        trimSlotsLocked();
        return freed;
    }

    ///@brief Reclaims trailing dead entries in the id slot table. Only trims
    ///       contiguous freed ids at the tail; interior holes remain in freeIds
    ///       for reuse. Never renumbers live ids, so all stable handles (bond
    ///       endpoints, fiber refs) stay valid. Caller must hold the write lock.
    size_t trimSlotsLocked() {
        size_t before = slots.size();
        while (!slots.empty() && !slots.back()) slots.pop_back();
        if (slots.size() == before) return 0;
        uint32_t newSize = static_cast<uint32_t>(slots.size());
        std::vector<uint32_t> kept;
        kept.reserve(freeIds.size());
        for (uint32_t id : freeIds) if (id < newSize) kept.push_back(id);
        freeIds.swap(kept);
        return before - slots.size();
    }
};

template<typename T>
struct BondStore {
    std::vector<Bond_<T>> arena;
    std::vector<uint32_t> freeList;
    mutable std::shared_mutex mutex;

    Bond_<T>* at(uint32_t bid) {
        if (bid == INVALID_IDX || bid >= arena.size()) return nullptr;
        if (!arena[bid].live) return nullptr;
        return &arena[bid];
    }
    const Bond_<T>* at(uint32_t bid) const {
        if (bid == INVALID_IDX || bid >= arena.size()) return nullptr;
        if (!arena[bid].live) return nullptr;
        return &arena[bid];
    }

    uint32_t allocLocked() {
        if (!freeList.empty()) {
            uint32_t bid = freeList.back();
            freeList.pop_back();
            arena[bid] = Bond_<T>();
            return bid;
        }
        arena.emplace_back();
        return static_cast<uint32_t>(arena.size() - 1);
    }

    void linkLocked(uint32_t bid, PhysicsState_<T>& a, PhysicsState_<T>& b) {
        Bond_<T>& bond = arena[bid];
        bond.nextA = a.bondHead;
        a.bondHead = bid;
        bond.nextB = b.bondHead;
        b.bondHead = bid;
    }

    void unlinkFromLocked(uint32_t bid, uint32_t self, PhysicsState_<T>& ps) {
        uint32_t cur = ps.bondHead;
        uint32_t prev = INVALID_IDX;
        while (cur != INVALID_IDX) {
            Bond_<T>& c = arena[cur];
            if (cur == bid) {
                uint32_t nxt = c.nextFor(self);
                if (prev == INVALID_IDX) ps.bondHead = nxt;
                else {
                    Bond_<T>& p = arena[prev];
                    if (p.idA == self) p.nextA = nxt;
                    else p.nextB = nxt;
                }
                return;
            }
            prev = cur;
            cur = c.nextFor(self);
        }
    }

    void clear() {
        u_lock lock(mutex);
        arena.clear();
        freeList.clear();
    }

    size_t liveCount() const {
        s_lock lock(mutex);
        size_t n = 0;
        for (const auto& b : arena) if (b.live) ++n;
        return n;
    }

    size_t arenaSlots() const {
        s_lock lock(mutex);
        return arena.size();
    }

    size_t compactLocked(const std::vector<std::shared_ptr<NodeData_<T>>>& slots,
                         std::vector<uint32_t>& remap) {
        size_t oldSize = arena.size();
        remap.assign(oldSize, INVALID_IDX);
        std::vector<Bond_<T>> fresh;
        fresh.reserve(oldSize);
        for (uint32_t old = 0; old < oldSize; ++old) {
            if (!arena[old].live) continue;
            remap[old] = static_cast<uint32_t>(fresh.size());
            fresh.push_back(arena[old]);
        }
        for (auto& b : fresh) {
            if (b.nextA != INVALID_IDX) b.nextA = remap[b.nextA];
            if (b.nextB != INVALID_IDX) b.nextB = remap[b.nextB];
        }
        arena.swap(fresh);
        freeList.clear();
        for (uint32_t id = 0; id < slots.size(); ++id) {
            auto& node = slots[id];
            if (!node) continue;
            const uint32_t head = node->physics.read().bondHead;
            if (head != INVALID_IDX) node->physics->bondHead = remap[head];
        }
        return oldSize - arena.size();
    }
};

class TreeGate {
    std::shared_mutex mutex;
    std::atomic<std::thread::id> changer{};
public:
    bool isChanging() const { return changer.load(std::memory_order_relaxed) == std::this_thread::get_id(); }

    void enter() { mutex.lock_shared(); }
    void leave() { mutex.unlock_shared(); }

    bool tryClose() {
        if (isChanging() || !mutex.try_lock()) return false;
        changer.store(std::this_thread::get_id(), std::memory_order_relaxed);
        return true;
    }
    void close() {
        for (int wait = 20; !tryClose(); wait = std::min(wait * 2, 1000)) std::this_thread::sleep_for(std::chrono::microseconds(wait));
    }
    void open() {
        changer.store(std::thread::id(), std::memory_order_relaxed);
        mutex.unlock();
    }
};

class TreeUse {
    TreeGate* gate;
    bool inside = false;
public:
    explicit TreeUse(TreeGate& g) : gate(g.isChanging() ? nullptr : &g) { begin(); }
    ~TreeUse() { end(); }
    void begin() { if (gate && !std::exchange(inside, true)) gate->enter(); }
    void end() { if (std::exchange(inside, false)) gate->leave(); }
    TreeUse(const TreeUse&) = delete;
    TreeUse& operator=(const TreeUse&) = delete;
};

class TreeChange {
    TreeGate* gate;
public:
    explicit TreeChange(TreeGate& g) : gate(g.isChanging() ? nullptr : &g) { if (gate) gate->close(); }
    ~TreeChange() { if (gate) gate->open(); }
    TreeChange(const TreeChange&) = delete;
    TreeChange& operator=(const TreeChange&) = delete;
};

template<typename T>
struct OctreeNodeStore {
    static constexpr size_t StripeCount = 1024;

    std::deque<OctreeNode_<T>> NodeList;
    std::vector<uint32_t> freeBlocks;
    mutable std::shared_mutex mutex;
    mutable std::unique_ptr<std::shared_mutex[]> stripes;

    PointStore<T> points;
    BondStore<T> bonds;

    OctreeNodeStore() : stripes(new std::shared_mutex[StripeCount]) {}

    std::shared_mutex& stripe(uint32_t idx) const {
        return stripes[idx % StripeCount];
    }

    size_t size() const {
        s_lock lock(mutex);
        return NodeList.size();
    }

    size_t nodesInUse() const {
        s_lock lock(mutex);
        return NodeList.size() - freeBlocks.size() * 8;
    }

    uint32_t add(const OctreeNode_<T>& node) {
        u_lock lock(mutex);
        if (NodeList.size() >= u32M) return INVALID_IDX;
        NodeList.push_back(node);
        return static_cast<uint32_t>(NodeList.size() - 1);
    }

    ///@brief Makes nodes up front, so that allocChildren(false) leaves the others where they are
    void reserveChildren(size_t blocks) {
        u_lock lock(mutex);
        while (freeBlocks.size() < blocks && NodeList.size() + 8 < u32M) {
            freeBlocks.push_back(static_cast<uint32_t>(NodeList.size()));
            for (int i = 0; i < 8; ++i) NodeList.emplace_back();
        }
    }

    uint32_t allocChildren(bool mayGrow = true) {
        u_lock lock(mutex);
        if (!freeBlocks.empty()) {
            uint32_t idx = freeBlocks.back();
            freeBlocks.pop_back();
            for (int i = 0; i < 8; ++i) NodeList[idx + i] = OctreeNode_<T>();
            return idx;
        }
        if (!mayGrow || NodeList.size() + 8 >= u32M) return INVALID_IDX;
        uint32_t first = static_cast<uint32_t>(NodeList.size());
        for (int i = 0; i < 8; ++i) NodeList.emplace_back();
        return first;
    }

    void freeChildren(uint32_t firstChild) {
        if (firstChild == INVALID_IDX) return;
        u_lock lock(mutex);
        if (firstChild + 7 >= NodeList.size()) return;
        for (int i = 0; i < 8; ++i) NodeList[firstChild + i] = OctreeNode_<T>();
        freeBlocks.push_back(firstChild);
    }

    OctreeNode_<T>* ptr(uint32_t idx) {
        if (idx == INVALID_IDX || idx >= NodeList.size()) return nullptr;
        return &NodeList[idx];
    }

    const OctreeNode_<T>* ptr(uint32_t idx) const {
        if (idx == INVALID_IDX || idx >= NodeList.size()) return nullptr;
        return &NodeList[idx];
    }

    OctreeNode_<T>& operator[](uint32_t idx) { return NodeList[idx]; }
    const OctreeNode_<T>& operator[](uint32_t idx) const { return NodeList[idx]; }

    OctreeNode_<T> get(uint32_t idx) const {
        s_lock lock(mutex);
        if (idx < NodeList.size()) return NodeList[idx];
        return OctreeNode_<T>();
    }

    bool valid(uint32_t idx) const {
        s_lock lock(mutex);
        return idx != INVALID_IDX && idx < NodeList.size();
    }

    void clear() {
        u_lock lock(mutex);
        NodeList.clear();
        freeBlocks.clear();
        points.clear();
        bonds.clear();
    }

    void swap(OctreeNodeStore& o) {
        NodeList.swap(o.NodeList);
        freeBlocks.swap(o.freeBlocks);
        points.swap(o.points);
        bonds.arena.swap(o.bonds.arena);
        bonds.freeList.swap(o.bonds.freeList);
    }

    size_t memoryUsage() const {
        s_lock lock(mutex);
        return NodeList.size() * sizeof(OctreeNode_<T>);
    }
};

template<typename T>
struct RayHit_ {
    std::shared_ptr<NodeData_<T>> node;
    float distance = 0;
    Vec3 normal;
    ExactPosition hitPoint;
};

struct SolidNb {
    Vec3 pos;
    float size;
};

template<typename T>
struct PhysicsFrameContext_ {
    std::vector<std::vector<PhysicsMaterial_>> fastMats;
    size_t fastMatsSize = 0;
    std::vector<std::shared_ptr<NodeData_<T>>> sphNodes;
    std::vector<std::shared_ptr<NodeData_<T>>> rigidNodes;
    std::unordered_map<std::array<int64_t,3>, std::vector<SolidNb>, Vec3i64Hash> solidCells;
    Vec3 domLo;
    Vec3 domHi;
    float solidCellSize = 0.0f;
    bool valid = false;
};

constexpr int BRICK_DIM = 8;
constexpr int BRICK_VOXELS = BRICK_DIM * BRICK_DIM * BRICK_DIM;
constexpr uint32_t BRICK_OCC_WORDS = BRICK_VOXELS / 64;
constexpr uint32_t BRICK_MAT_WORDS = BRICK_VOXELS / 4;
constexpr uint8_t BRICK_EMPTY = 0;
constexpr uint32_t BRICK_PALETTE_MAX = 255;

// Coarser levels of a brick for distant geometry: level 1 is 4^3 cells of 2^3 voxels,
// level 2 is 2^3 cells of 4^3 voxels, level 3 is the whole brick. A coarse cell is occupied
// when any voxel under it is, and shows the palette entry most of them use.
constexpr uint32_t BRICK_LOD_LEVELS = 3;
///@brief GPU occupancy words per brick: 16 for the voxels, 2 for level 1, 1 for levels 2 and 3
constexpr uint32_t BRICK_OCC_STRIDE = BRICK_OCC_WORDS * 2 + 3;
///@brief Palette bytes per brick: 512 voxels, then 64 + 8 + 1 coarse cells (585, padded to words)
constexpr uint32_t BRICK_LOD_BYTE_BASE[BRICK_LOD_LEVELS + 1] = {0, 512, 576, 584};

struct BrickKey {
    int32_t x = 0;
    int32_t y = 0;
    int32_t z = 0;

    bool operator==(const BrickKey& o) const {
        return x == o.x && y == o.y && z == o.z;
    }
};

struct BrickKeyHash {
    size_t operator()(const BrickKey& k) const {
        uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(k.x)) * 73856093ull;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.y)) * 19349663ull;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.z)) * 83492791ull;
        return static_cast<size_t>(h ^ (h >> 29));
    }
};

///@brief One entry of an object's material palette. Voxels store a uint8 index into this.
constexpr uint16_t PALETTE_FLAG_STATIC = 1u << 0;
constexpr uint16_t PALETTE_FLAG_REUSE = 1u << 1;
constexpr uint16_t PALETTE_FLAG_CLOUDY = 1u << 13;
constexpr uint32_t PALETTE_FLAG_GLOWS = 1u << 14;
constexpr uint32_t PALETTE_FLAG_NOISE = 1u << 15;
constexpr uint32_t PALETTE_FLAG_MATERIAL_NOISE = 1u << 16;
constexpr uint32_t PALETTE_FLAG_HAZE = 1u << 17;
static_assert(((PALETTE_FLAG_STATIC | PALETTE_FLAG_REUSE) & COLOR_BITS) == 0);

struct PaletteEntry {
    uint32_t colorRGBA8 = 0;
    uint8_t renderMatIdx = 0;
    uint16_t physMatIdx = 0;
    uint16_t flags = 0;

    bool operator==(const PaletteEntry& o) const {
        return colorRGBA8 == o.colorRGBA8 && renderMatIdx == o.renderMatIdx && physMatIdx == o.physMatIdx
            && flags == o.flags;
    }
};

struct PaletteEntryHash {
    size_t operator()(const PaletteEntry& p) const {
        uint64_t h = p.colorRGBA8;
        h = h * 0x9E3779B97F4A7C15ull ^ p.renderMatIdx;
        h = h * 0x9E3779B97F4A7C15ull ^ p.physMatIdx;
        h = h * 0x9E3779B97F4A7C15ull ^ p.flags;
        return static_cast<size_t>(h ^ (h >> 31));
    }
};

static constexpr BrickKey BRICK_NO_KEY{INT32_MIN, INT32_MIN, INT32_MIN};

struct Brick {
    BrickKey key;
    uint32_t place = INVALID_IDX;
    uint16_t count = 0;
    bool dirty = false;
    bool listed = false;
    uint8_t bits = 0;
    uint8_t colors = 0;
    uint8_t single = BRICK_EMPTY;
    uint8_t grain = 0;
    std::array<uint64_t, BRICK_OCC_WORDS> occ{};
    std::unique_ptr<uint8_t[]> cells;
    std::unique_ptr<std::array<uint64_t, BRICK_OCC_WORDS>> treeCells;

    static size_t listSize(uint8_t bits) { return bits < 8 ? size_t(1) << bits : 0; }
    static size_t cellBytes(uint8_t bits) { return bits == 0 ? 0 : listSize(bits) + BRICK_VOXELS / 8 * bits; }

    void write(int i, uint8_t n) {
        uint8_t& at = cells[listSize(bits) + size_t(i) * bits / 8];
        const int shift = i * bits & 7;
        at = uint8_t((at & ~(((1 << bits) - 1) << shift)) | (n << shift));
    }

    ///@brief Makes room for another color, after forgetting the ones no voxel has any more
    void widen(uint8_t added) {
        uint8_t mats[BRICK_VOXELS], list[256];
        int8_t known[256];
        std::memset(known, -1, sizeof(known));
        unpackMats(mats);
        int n = 0;
        list[n++] = added;
        known[added] = 0;
        for (int w = 0; w < BRICK_OCC_WORDS && n <= 16; ++w)
            for (uint64_t b = occ[w]; b != 0u && n <= 16; b &= b - 1u) {
                const uint8_t m = mats[w * 64 + std::countr_zero(b)];
                if (known[m] >= 0) continue;
                known[m] = int8_t(n);
                list[n++] = m;
            }
        bits = n <= 2 ? 1 : n <= 4 ? 2 : n <= 16 ? 4 : 8;
        cells = std::make_unique<uint8_t[]>(cellBytes(bits));
        colors = uint8_t(bits < 8 ? n : 0);
        std::memcpy(cells.get(), list, colors);
        for (int w = 0; w < BRICK_OCC_WORDS; ++w)
            for (uint64_t b = occ[w]; b != 0u; b &= b - 1u) {
                const int i = w * 64 + std::countr_zero(b);
                write(i, bits < 8 ? uint8_t(known[mats[i]]) : mats[i]);
            }
    }

    Brick() = default;
    Brick(Brick&&) = default;
    Brick& operator=(Brick&&) = default;
    Brick(const Brick& o) : key(o.key), place(o.place), count(o.count), dirty(o.dirty), listed(o.listed), bits(o.bits), colors(o.colors), single(o.single), grain(o.grain), occ(o.occ) {
        if (o.cells) {
            cells = std::make_unique<uint8_t[]>(cellBytes(bits));
            std::memcpy(cells.get(), o.cells.get(), cellBytes(bits));
        }
        if (o.treeCells) treeCells = std::make_unique<std::array<uint64_t, BRICK_OCC_WORDS>>(*o.treeCells);
    }
    Brick& operator=(const Brick& o) { return *this = Brick(o); }

    ///@brief What a block of memory takes up with what malloc adds to it
    static size_t blockBytes(size_t bytes) { return (bytes + 23) / 16 * 16; }
    size_t memory() const { return sizeof(Brick) + (cells ? blockBytes(cellBytes(bits)) : 0) + (treeCells ? blockBytes(sizeof(occ)) : 0); }

    bool showsTree() const { return treeCells && *treeCells != std::array<uint64_t, BRICK_OCC_WORDS>{}; }

    ///@brief Fills an empty brick
    ///@param mats A palette entry for each voxel
    ///@param plain Whether the first of them stands for all
    void fill(const std::array<uint64_t, BRICK_OCC_WORDS>& shape, const uint8_t* mats, bool plain) {
        occ = shape;
        for (uint64_t word : occ) count += uint16_t(std::popcount(word));
        if (plain) {
            single = mats[0];
            return;
        }
        int16_t known[256];
        uint8_t list[256];
        std::memset(known, -1, sizeof(known));
        int n = 0;
        for (int w = 0; w < BRICK_OCC_WORDS; ++w)
            for (uint64_t left = occ[w]; left != 0u; left &= left - 1u) {
                const uint8_t m = mats[w * 64 + std::countr_zero(left)];
                if (known[m] >= 0) continue;
                known[m] = int16_t(n);
                list[n++] = m;
            }
        if (n == 1) {
            single = list[0];
            return;
        }
        bits = n <= 2 ? 1 : n <= 4 ? 2 : n <= 16 ? 4 : 8;
        cells = std::make_unique<uint8_t[]>(cellBytes(bits));
        colors = uint8_t(bits < 8 ? n : 0);
        std::memcpy(cells.get(), list, colors);
        for (int w = 0; w < BRICK_OCC_WORDS; ++w)
            for (uint64_t left = occ[w]; left != 0u; left &= left - 1u) {
                const int i = w * 64 + std::countr_zero(left);
                write(i, bits < 8 ? uint8_t(known[mats[i]]) : mats[i]);
            }
    }

    static constexpr int idx(int lx, int ly, int lz) {
        return lx + ly * BRICK_DIM + lz * BRICK_DIM * BRICK_DIM;
    }

    bool get(int lx, int ly, int lz) const {
        int i = idx(lx, ly, lz);
        return (occ[i >> 6] >> (i & 63)) & 1ull;
    }

    ///@brief The palette entry of an occupied cell
    uint8_t matAt(int i) const {
        if (bits == 0) return single;
        const uint8_t n = uint8_t(cells[listSize(bits) + size_t(i) * bits / 8] >> (i * bits & 7)) & uint8_t((1 << bits) - 1);
        return bits < 8 ? cells[n] : n;
    }
    uint8_t matAt(int lx, int ly, int lz) const { return matAt(idx(lx, ly, lz)); }

    ///@brief Whether all of its voxels have one palette entry
    bool isPlain() const { return bits == 0; }

    void markColors(uint8_t* used) const {
        if (bits == 0 && count > 0) used[single] = 1;
        if (bits == 0) return;
        for (int w = 0; w < BRICK_OCC_WORDS; ++w)
            for (uint64_t b = occ[w]; b != 0u; b &= b - 1u) used[matAt(w * 64 + std::countr_zero(b))] = 1;
    }

    ///@brief matAt of every cell. Empty ones get anything
    void unpackMats(uint8_t mats[BRICK_VOXELS]) const {
        if (bits == 0) std::memset(mats, single, BRICK_VOXELS);
        else if (bits == 8) std::memcpy(mats, cells.get(), BRICK_VOXELS);
        else for (int i = 0; i < BRICK_VOXELS; ++i) mats[i] = matAt(i);
    }

    void setMat(int i, uint8_t palIdx) {
        const uint64_t bit = 1ull << (i & 63);
        if (bits == 0) {
            if (single == palIdx || count == 0 || (count == 1 && (occ[i >> 6] & bit))) {
                single = palIdx;
                return;
            }
            widen(palIdx);
        }
        if (bits == 8) return write(i, palIdx);
        uint8_t n = 0;
        while (n < colors && cells[n] != palIdx) ++n;
        if (n == colors) {
            if (colors == listSize(bits)) return widen(palIdx), setMat(i, palIdx);
            cells[colors++] = palIdx;
        }
        write(i, n);
    }

    ///@brief Shows the voxels of the tree that another brick at its place shows, where it has none
    ///@return How many had no room
    uint32_t showAlso(const Brick& other) {
        uint32_t hidden = 0;
        for (int w = 0; w < BRICK_OCC_WORDS; ++w)
            for (uint64_t from = other.occ[w]; from != 0u; from &= from - 1u) {
                const int i = w * 64 + std::countr_zero(from);
                if ((occ[w] >> (i & 63)) & 1u) {
                    ++hidden;
                    continue;
                }
                set(i % BRICK_DIM, i / BRICK_DIM % BRICK_DIM, i / (BRICK_DIM * BRICK_DIM), other.matAt(i));
                setInTree(i, true);
            }
        dirty = other.dirty;
        listed = other.listed;
        return hidden;
    }

    uint64_t inTree(int word) const { return treeCells ? (*treeCells)[word] : 0u; }
    void setInTree(int i, bool v) {
        if (!treeCells) {
            if (!v) return;
            treeCells = std::make_unique<std::array<uint64_t, BRICK_OCC_WORDS>>();
            treeCells->fill(0u);
        }
        uint64_t& word = (*treeCells)[i >> 6];
        word = v ? word | 1ull << (i & 63) : word & ~(1ull << (i & 63));
    }

    ///@return True if the voxel changed
    bool set(int lx, int ly, int lz, uint8_t palIdx) {
        int i = idx(lx, ly, lz);
        uint64_t bit = 1ull << (i & 63);
        bool was = (occ[i >> 6] & bit) != 0;
        if (palIdx == BRICK_EMPTY) {
            if (!was) return false;
            occ[i >> 6] &= ~bit;
            setInTree(i, false);
            --count;
            return true;
        }
        if (was && matAt(i) == palIdx) return false;
        setMat(i, palIdx);
        if (!was) {
            occ[i >> 6] |= bit;
            ++count;
        }
        return true;
    }

    bool empty() const {
        return count == 0;
    }

    uint64_t compacted(int word) const { return occ[word] & ~inTree(word); }
    bool isCompacted(int i) const { return (compacted(i >> 6) >> (i & 63)) & 1u; }
    uint32_t compactedCount() const {
        uint32_t n = 0;
        for (int w = 0; w < BRICK_OCC_WORDS; ++w) n += uint32_t(std::popcount(compacted(w)));
        return n;
    }
    static Eigen::Vector3i cellAt(int i) { return Eigen::Vector3i(i % BRICK_DIM, i / BRICK_DIM % BRICK_DIM, i / (BRICK_DIM * BRICK_DIM)); }

    uint32_t dropTreeVoxels() {
        if (!treeCells) return 0;
        const uint32_t before = count;
        count = 0;
        for (int w = 0; w < BRICK_OCC_WORDS; ++w) {
            occ[w] = compacted(w);
            count += uint32_t(std::popcount(occ[w]));
        }
        treeCells.reset();
        return before - count;
    }

    ///@brief The box of occupied cells, in cells: lo inclusive, hi exclusive. Empty bricks give the whole brick
    void occupiedBounds(int lo[3], int hi[3]) const {
        lo[0] = lo[1] = lo[2] = 0;
        hi[0] = hi[1] = hi[2] = BRICK_DIM;
        if (count == 0) return;
        uint64_t layer = 0u;
        for (int z = 0; z < BRICK_DIM; ++z) layer |= occ[z];
        uint32_t row = 0u, column = 0u;
        for (int y = 0; y < BRICK_DIM; ++y) {
            const uint32_t xs = uint32_t(layer >> (y * BRICK_DIM)) & 0xFFu;
            row |= xs;
            if (xs) column |= 1u << y;
        }
        lo[0] = std::countr_zero(row);
        hi[0] = std::bit_width(row);
        lo[1] = std::countr_zero(column);
        hi[1] = std::bit_width(column);
        while (!occ[lo[2]]) ++lo[2];
        while (!occ[hi[2] - 1]) --hi[2];
    }
};

///@brief Finds bricks by key. Holds only their numbers, the keys stay in the bricks
class BrickIndex {
    std::vector<uint32_t> slots;

    static size_t spread(const BrickKey& k) { return size_t(uint64_t(BrickKeyHash()(k)) * 0x9E3779B97F4A7C15ull >> 20); }

public:
    void clear() { slots.clear(); }
    size_t memory() const { return slots.capacity() * sizeof(uint32_t); }

    uint32_t find(const std::deque<Brick>& bricks, const BrickKey& k) const {
        if (slots.empty()) return INVALID_IDX;
        for (size_t s = spread(k);; ++s) {
            const uint32_t i = slots[s & (slots.size() - 1)];
            if (i == INVALID_IDX || bricks[i].key == k) return i;
        }
    }

    ///@brief Adds a brick whose key it does not have
    void add(const std::deque<Brick>& bricks, uint32_t brick) {
        if (slots.size() < 2 * bricks.size()) return rebuild(bricks);
        size_t s = spread(bricks[brick].key);
        while (slots[s & (slots.size() - 1)] != INVALID_IDX) ++s;
        slots[s & (slots.size() - 1)] = brick;
    }

    void remove(const std::deque<Brick>& bricks, uint32_t brick) {
        const size_t mask = slots.size() - 1;
        size_t gap = spread(bricks[brick].key) & mask;
        while (slots[gap] != brick) gap = (gap + 1) & mask;
        for (size_t s = (gap + 1) & mask; slots[s] != INVALID_IDX; s = (s + 1) & mask) {
            if (((s - spread(bricks[slots[s]].key)) & mask) < ((s - gap) & mask)) continue;
            slots[gap] = slots[s];
            gap = s;
        }
        slots[gap] = INVALID_IDX;
    }

    ///@brief Lists all bricks, with room for more
    void rebuild(const std::deque<Brick>& bricks) {
        slots.assign(std::bit_ceil(bricks.size() * 2 + 16), INVALID_IDX);
        for (uint32_t i = 0; i < bricks.size(); ++i) {
            if (bricks[i].key == BRICK_NO_KEY) continue;
            size_t s = spread(bricks[i].key);
            while (slots[s & (slots.size() - 1)] != INVALID_IDX) ++s;
            slots[s & (slots.size() - 1)] = i;
        }
    }
};

///@brief All bricks belonging to one objectId, sharing one palette.
struct BrickObject {
    int objectId = -1;
    float voxelSize = 0.0f;
    WorldPoint objectOrigin = WorldPoint::Zero();
    Eigen::Matrix3f turn = Eigen::Matrix3f::Identity();
    bool turned = false;
    bool originSet = false;
    Eigen::Vector3i base = Eigen::Vector3i::Zero();
    Vec3 origin = Vec3::Zero();
    Eigen::Vector3d start = Eigen::Vector3d::Zero();
    std::vector<PaletteEntry> palette;
    std::unordered_map<PaletteEntry, uint8_t, PaletteEntryHash> paletteLookup;
    std::vector<uint8_t> spareColors;
    std::vector<uint32_t> storedColors;
    std::deque<Brick> bricks;
    BrickIndex lookup;
    bool onGpu = false;
    std::vector<uint32_t> changed;
    std::vector<uint32_t> spare;
    size_t colorsUploaded = 0;
    BrickKey keyMin{INT32_MAX, INT32_MAX, INT32_MAX};
    BrickKey keyMax{INT32_MIN, INT32_MIN, INT32_MIN};
    uint64_t voxelCount = 0;
    uint64_t compacted = 0;
    uint32_t paletteOverflowHits = 0;
    float smoothness = 0.0f;
    std::array<uint32_t, COLOR_GROUPS> noise{};
    std::array<uint32_t, COLOR_GROUPS> materialNoise{};
    std::array<uint32_t, COLOR_GROUPS> effects{};
    uint8_t grain = 0;
    std::vector<GPUMaterial> materials;
    std::vector<uint8_t> materialOf;

    BrickObject() {
        palette.push_back(PaletteEntry{});
    }

    void copyAllButBricks(const BrickObject& o) {
        objectId = o.objectId;
        voxelSize = o.voxelSize;
        objectOrigin = o.objectOrigin;
        turn = o.turn;
        turned = o.turned;
        originSet = o.originSet;
        base = o.base;
        origin = o.origin;
        start = o.start;
        palette = o.palette;
        spareColors = o.spareColors;
        keyMin = o.keyMin;
        keyMax = o.keyMax;
        smoothness = o.smoothness;
        noise = o.noise;
        materialNoise = o.materialNoise;
        effects = o.effects;
        grain = o.grain;
        materials = o.materials;
        materialOf = o.materialOf;
    }

    uint8_t exactPaletteIndex(const PaletteEntry& e) {
        auto it = paletteLookup.find(e);
        if (it != paletteLookup.end()) return it->second;
        if (!spareColors.empty()) {
            const uint8_t at = spareColors.back();
            spareColors.pop_back();
            palette[at] = e;
            paletteLookup.emplace(e, at);
            colorsUploaded = 0;
            return at;
        }
        if (palette.size() > BRICK_PALETTE_MAX) return BRICK_EMPTY;
        uint8_t idx = static_cast<uint8_t>(palette.size());
        palette.push_back(e);
        paletteLookup.emplace(e, idx);
        return idx;
    }

    uint8_t paletteIndex(const PaletteEntry& e) {
        const uint8_t exact = exactPaletteIndex(e);
        if (exact != BRICK_EMPTY) return exact;
        ++paletteOverflowHits;
        uint8_t best = 1;
        uint64_t bestDist = std::numeric_limits<uint64_t>::max();
        for (size_t i = 1; i < palette.size(); ++i) {
            const PaletteEntry& p = palette[i];
            uint64_t d = 0;
            if (p.renderMatIdx != e.renderMatIdx) d += 1ull << 40;
            if (p.physMatIdx != e.physMatIdx) d += 1ull << 36;
            for (int c = 0; c < 4; ++c) {
                int a = (p.colorRGBA8 >> (c * 8)) & 0xFF;
                int b = (e.colorRGBA8 >> (c * 8)) & 0xFF;
                d += static_cast<uint64_t>((a - b) * (a - b));
            }
            if (d < bestDist) {
                bestDist = d;
                best = static_cast<uint8_t>(i);
            }
        }
        return best;
    }

    bool blends() const {
        for (const PaletteEntry& p : palette)
            if (colorRoleOf(p.flags) == ColorRole::BLENDED || materialRoleOf(p.flags) == ColorRole::BLENDED) return true;
        return false;
    }

    static int32_t floorDiv(int32_t v) {
        if (v >= 0) return v / BRICK_DIM;
        return -((-v + BRICK_DIM - 1) / BRICK_DIM);
    }

    ///@brief Aligns the lattice to a voxel: its min corner lands on a cell boundary
    void setOriginFrom(const Vec3& local, float size) {
        const double pitch = voxelSize;
        Eigen::Vector3d toBase = Eigen::Vector3d::Zero();
        if (!turned) {
            double perCell = WORLD_CELL / pitch;
            if (std::abs(perCell - std::round(perCell)) < 1e-7 * perCell) perCell = std::round(perCell);
            const Eigen::Vector3d cells = objectOrigin.cast<double>() * (perCell / (WORLD_CELL * WORLD_UNITS));
            base = cells.array().round().matrix().cast<int>();
            toBase = (base.cast<double>() - cells) * pitch;
        }
        const double rounding = double(local.cwiseAbs().maxCoeff() + size) * std::numeric_limits<float>::epsilon();
        const double steps = std::exp2(std::clamp(std::floor(std::log2(pitch / (4.0 * rounding))), 1.0, 5.0));
        const Eigen::Array3d cells = (local.cast<double>().array() - 0.5 * double(size) - toBase.array()) / pitch;
        Eigen::Array3d part = ((cells - cells.floor()) * steps).round() / steps;
        part = (part < 1.0).select(part, 0.0);
        const Eigen::Vector3d first = toBase + (part * pitch).matrix();
        origin = first.cast<float>();
        start = first - base.cast<double>() * pitch;
        if (!turned) start += worldMeters(objectOrigin);
        originSet = true;
    }

    Eigen::Vector3i toLattice(const Vec3& local) const {
        return Eigen::Vector3i(base.x() + int(std::floor((local.x() - origin.x()) / voxelSize)),
                               base.y() + int(std::floor((local.y() - origin.y()) / voxelSize)),
                               base.z() + int(std::floor((local.z() - origin.z()) / voxelSize)));
    }

    Vec3 latticeCenter(const Eigen::Vector3i& cell) const {
        return origin + ((cell - base).cast<float>() + Vec3::Constant(0.5f)) * voxelSize;
    }

    ///@brief The middle of a cell, `span` voxels wide, as `start` is given
    Eigen::Vector3d middleOf(const Eigen::Vector3i& cell, int span) const {
        return start + (cell.cast<double>() + Eigen::Vector3d::Constant(0.5)) * (double(voxelSize) * span);
    }

    static BrickKey keyOf(const Eigen::Vector3i& cell) { return BrickKey{floorDiv(cell.x()), floorDiv(cell.y()), floorDiv(cell.z())}; }
    static Eigen::Vector3i firstCell(const BrickKey& k) { return Eigen::Vector3i(k.x, k.y, k.z) * BRICK_DIM; }

    ///@brief The middle of a voxel in a brick, from the object's origin
    Vec3 voxelMiddle(const Brick& b, int i) const { return latticeCenter(firstCell(b.key) + Brick::cellAt(i)); }

    Eigen::Vector3d brickMiddle(const BrickKey& k) const { return middleOf(Eigen::Vector3i(k.x, k.y, k.z), BRICK_DIM); }

    void noteChange(uint32_t brick) {
        if (!onGpu || std::exchange(bricks[brick].dirty, true)) return;
        changed.push_back(brick);
    }

    Brick& brickAt(const BrickKey& k) { return bricks[addBrick(k)]; }

    ///@brief The number of the brick with a key, a new one if there is none
    uint32_t addBrick(const BrickKey& k) {
        const uint32_t known = indexOf(k);
        if (known != INVALID_IDX) return known;
        uint32_t idx = static_cast<uint32_t>(bricks.size());
        if (spare.empty()) bricks.emplace_back();
        else {
            idx = spare.back();
            spare.pop_back();
        }
        bricks[idx].key = k;
        lookup.add(bricks, idx);
        extendBounds(k);
        return idx;
    }

    ///@brief Forgets what a brick holds, not that the object has it
    void dropBrick(uint32_t brick) {
        lookup.remove(bricks, brick);
        bricks[brick] = Brick();
        bricks[brick].key = BRICK_NO_KEY;
        spare.push_back(brick);
    }

    ///@brief Moves the bricks together where others went to disk
    ///@return The new number of each brick
    std::vector<uint32_t> closeGaps() {
        std::vector<uint32_t> now(bricks.size(), INVALID_IDX);
        uint32_t kept = 0;
        for (uint32_t i = 0; i < bricks.size(); ++i) {
            if (bricks[i].key == BRICK_NO_KEY) continue;
            now[i] = kept;
            if (kept != i) bricks[kept] = std::move(bricks[i]);
            ++kept;
        }
        bricks.resize(kept);
        bricks.shrink_to_fit();
        spare = std::vector<uint32_t>();
        lookup.rebuild(bricks);
        for (uint32_t& c : changed) c = now[c];
        return now;
    }

    uint32_t indexOf(const BrickKey& k) const { return lookup.find(bricks, k); }

    const Brick* findBrick(const BrickKey& k) const {
        const uint32_t known = indexOf(k);
        return known == INVALID_IDX ? nullptr : &bricks[known];
    }

    ///@brief Set one voxel by integer lattice coordinate. Clearing a voxel never allocates a brick.
    void setVoxel(int32_t vx, int32_t vy, int32_t vz, uint8_t palIdx) {
        BrickKey k{floorDiv(vx), floorDiv(vy), floorDiv(vz)};
        if (palIdx == BRICK_EMPTY && indexOf(k) == INVALID_IDX) return;
        const uint32_t at = addBrick(k);
        Brick& b = bricks[at];
        const int lx = vx - k.x * BRICK_DIM, ly = vy - k.y * BRICK_DIM, lz = vz - k.z * BRICK_DIM, i = Brick::idx(lx, ly, lz);
        if (b.isCompacted(i)) return;
        uint32_t before = b.count;
        if (b.set(lx, ly, lz, palIdx)) noteChange(at);
        if (palIdx != BRICK_EMPTY) b.setInTree(i, true);
        voxelCount += static_cast<int64_t>(b.count) - static_cast<int64_t>(before);
    }

    bool getVoxel(int32_t vx, int32_t vy, int32_t vz, uint8_t* palOut = nullptr) const {
        BrickKey k{floorDiv(vx), floorDiv(vy), floorDiv(vz)};
        const Brick* b = findBrick(k);
        if (!b) return false;
        int lx = vx - k.x * BRICK_DIM;
        int ly = vy - k.y * BRICK_DIM;
        int lz = vz - k.z * BRICK_DIM;
        if (!b->get(lx, ly, lz)) return false;
        if (palOut) *palOut = b->matAt(lx, ly, lz);
        return true;
    }

    bool isStored(size_t color) const { return color < storedColors.size() && storedColors[color] > 0; }

    void noteStored(const uint8_t* used) {
        storedColors.resize(BRICK_PALETTE_MAX + 1);
        for (size_t i = 0; i < storedColors.size(); ++i) storedColors[i] += used[i];
    }

    bool isFull() const { return palette.size() > BRICK_PALETTE_MAX && spareColors.empty(); }

    void freeColors() {
        uint8_t used[BRICK_PALETTE_MAX + 1] = {};
        #pragma omp parallel for schedule(static) if (bricks.size() > 4096) reduction(max : used[:BRICK_PALETTE_MAX + 1])
        for (size_t i = 0; i < bricks.size(); ++i) bricks[i].markColors(used);
        for (size_t i = 1; i < palette.size(); ++i) {
            if (used[i] || palette[i] == PaletteEntry{} || isStored(i)) continue;
            paletteLookup.erase(palette[i]);
            palette[i] = PaletteEntry{};
            spareColors.push_back(uint8_t(i));
        }
    }

    void dropTreeVoxels() {
        for (Brick& b : bricks) voxelCount -= b.dropTreeVoxels();
        if (palette.size() > BRICK_PALETTE_MAX / 2) freeColors();
        paletteOverflowHits = 0;
    }

    ///@brief Drop empty bricks, compact the vector and rebuild the lookup
    void pruneEmpty() {
        if (std::erase_if(bricks, std::mem_fn(&Brick::empty)) == 0) return;
        lookup.clear();
        keyMin = BrickKey{INT32_MAX, INT32_MAX, INT32_MAX};
        keyMax = BrickKey{INT32_MIN, INT32_MIN, INT32_MIN};
        for (uint32_t i = 0; i < bricks.size(); ++i) {
            extendBounds(bricks[i].key);
        }
        spare.clear();
        lookup.rebuild(bricks);
    }

    void extendBounds(const BrickKey& k) {
        keyMin.x = std::min(keyMin.x, k.x);
        keyMin.y = std::min(keyMin.y, k.y);
        keyMin.z = std::min(keyMin.z, k.z);
        keyMax.x = std::max(keyMax.x, k.x);
        keyMax.y = std::max(keyMax.y, k.y);
        keyMax.z = std::max(keyMax.z, k.z);
    }
};

///@brief Whole scene as bricks on a world-aligned lattice
struct BrickWorld {
    float voxelSize = 0.0f;
    bool onGpu = false;
    std::unordered_map<int, float> objectPitch;
    std::unordered_map<int, BrickObject> objects;

    BrickObject& object(int objectId) {
        auto it = objects.find(objectId);
        if (it != objects.end()) return it->second;
        BrickObject& o = objects[objectId];
        o.objectId = objectId;
        o.onGpu = onGpu;
        std::unordered_map<int, float>::const_iterator p = objectPitch.find(objectId);
        o.voxelSize = p != objectPitch.end() ? p->second : voxelSize;
        return o;
    }

    uint64_t totalVoxels() const {
        uint64_t n = 0;
        for (const auto& kv : objects) n += kv.second.voxelCount;
        return n;
    }

    ///@brief Bytes in use, from a sample of the bricks
    size_t memory() const {
        size_t n = 0;
        for (const auto& kv : objects) {
            const BrickObject& obj = kv.second;
            const size_t step = obj.bricks.size() / 4096 + 1;
            size_t bytes = 0;
            for (size_t i = 0; i < obj.bricks.size(); i += step) bytes += obj.bricks[i].memory() - sizeof(Brick);
            n += obj.lookup.memory() + (obj.bricks.size() - obj.spare.size()) * sizeof(Brick) + bytes * step;
        }
        return n;
    }

    uint64_t totalBricks() const {
        uint64_t n = 0;
        for (const auto& kv : objects) n += kv.second.bricks.size();
        return n;
    }
};

template<typename T>
struct BrickPlace_ {
    GridObject_<T>* object = nullptr;
    BrickObject* bricks = nullptr;
    uint32_t brick = INVALID_IDX;
    uint32_t next = INVALID_IDX;

    const Brick* get() const { return brick == INVALID_IDX ? nullptr : &bricks->bricks[brick]; }

    const BrickKey& key() const { return bricks->bricks[brick].key; }
    float edge() const { return bricks->voxelSize * BRICK_DIM; }
    float halfWidth() const { return edge() * (object->turned() ? 0.8661f : 0.5f); }

    WorldPoint middle() const {
        const Eigen::Vector3d at = bricks->brickMiddle(key());
        return bricks->turned ? object->toGrid(at.cast<float>()) : worldPoint(at);
    }
};

///@brief Minimal description of one source voxel. Filled from NodeData.
struct VoxelSource {
    Vec3 local;
    float size;
    uint32_t colorRGBA8;
    uint8_t renderMatIdx;
    uint16_t physMatIdx;
    uint16_t flags = 0;
};

///@brief Sets a cell, unless a blended voxel would hide the color of one already there
inline void brickPlaceVoxel(BrickObject& obj, int x, int y, int z, uint8_t pal) {
    uint8_t there = BRICK_EMPTY;
    if (colorRoleOf(obj.palette[pal].flags) == ColorRole::BLENDED && obj.getVoxel(x, y, z, &there)
        && colorRoleOf(obj.palette[there].flags) != ColorRole::BLENDED) return;
    obj.setVoxel(x, y, z, pal);
}

///@brief Rasterize one voxel into the lattice.
inline void brickRasterizeVoxel(BrickObject& obj, const VoxelSource& v, uint8_t pal) {
    const float pitch = obj.voxelSize;
    if (!obj.originSet) obj.setOriginFrom(v.local, v.size);
    if (v.size <= pitch * 1.001f) {
        Eigen::Vector3i c = obj.toLattice(v.local);
        brickPlaceVoxel(obj, c.x(), c.y(), c.z(), pal);
        return;
    }

    const float h = 0.5f * v.size;
    const float eps = pitch * 1e-4f;
    Eigen::Vector3i lo = obj.toLattice(v.local - Vec3::Constant(h)) - Eigen::Vector3i::Ones();
    Eigen::Vector3i hi = obj.toLattice(v.local + Vec3::Constant(h)) + Eigen::Vector3i::Ones();

    for (int z = lo.z(); z <= hi.z(); ++z) {
        for (int y = lo.y(); y <= hi.y(); ++y) {
            for (int x = lo.x(); x <= hi.x(); ++x) {
                const Vec3 d = obj.latticeCenter(Eigen::Vector3i(x, y, z)) - v.local;
                bool inside = true;
                for (int a = 0; a < 3 && inside; ++a)
                    inside = d[a] >= -h - eps && d[a] < h - eps;
                if (!inside) continue;
                brickPlaceVoxel(obj, x, y, z, pal);
            }
        }
    }
}

inline void brickInsertVoxel(BrickObject& obj, const VoxelSource& v) {
    if (obj.voxelSize <= 0.0f) obj.voxelSize = v.size;
    if (obj.voxelSize <= 0.0f) return;
    uint8_t pal = obj.paletteIndex(PaletteEntry{v.colorRGBA8, v.renderMatIdx, v.physMatIdx, v.flags});
    brickRasterizeVoxel(obj, v, pal);
}

}