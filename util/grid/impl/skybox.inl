#pragma once
#include "atmosphere.inl"
namespace Grid {

static constexpr float SUN_RADIUS = 0.27f * float(M_PI) / 180.0f;
static constexpr float MOON_RADIUS = 0.26f * float(M_PI) / 180.0f;

struct CelestialBody {
    Vec3 direction;
    float angularRadius;
    float cosAngularRadius;
    uint8_t r, g, b, emittance;
    float irradiance;
    float face = 0.0f;
    bool baked;
    struct PixelBackup {
        size_t x, y;
        std::vector<uint8_t> data;
    };
    std::vector<PixelBackup> backup;

    CelestialBody() : angularRadius(0), cosAngularRadius(1), r(255), g(255), b(255), 
                    emittance(255), irradiance(0.0f), baked(false) {}

    ///@brief Linear color times irradiance
    Vec3 light() const { return srgbToLinear(Vec3(r, g, b) / 255.0f) * irradiance; }
};

struct Skybox {
    frame skybox;
    std::map<int, CelestialBody> bodies;
    ///@property Turns a world direction into the sky's own space, where the texture and the bodies are
    Eigen::Quaternionf skyRotation;
    ///@property Up over a flat world, zero where there is no one horizon
    Vec3 horizonUp = Vec3::Zero();
    float horizonAngle = 0.0f;
    float starlight = 0.0f;
    ///@property Brightness of the star in each texel, 0 for none
    std::vector<float> stars;
    Atmosphere air;

    Skybox(size_t w = 1024, size_t h = 1024) : skybox(w, h, frame::colormap::RGBA), skyRotation(Eigen::Quaternionf::Identity()) { }

    void dirToUV(const Vec3& dir, float& u, float& v) const {
        Vec3 d = dir.normalized();
        u = 0.5f + (std::atan2(d.z(), d.x()) / (2.0f * M_PI));
        v = 0.5f - (std::asin(d.y()) / M_PI);
    }

    const Vec3 uvToDir(float u, float v) const {
        float theta = (u - 0.5f) * 2.0f * M_PI;
        float phi = (0.5f - v) * M_PI;
        float y = std::sin(phi);
        float cosphi = std::cos(phi);
        float x = std::cos(theta) * cosphi;
        float z = std::sin(theta) * cosphi;
        return Vec3(x, y, z);
    }
    
    ///@brief Where a body is in the world as the sky is turned now
    Vec3 bodyDirection(const CelestialBody& body) const { return skyRotation.conjugate() * body.direction; }

    ///@brief Whether a body's whole disc is further below the horizon than horizonAngle
    bool bodyHasSet(const CelestialBody& body) const {
        if (horizonUp.squaredNorm() < 0.5f) return false;
        return std::asin(std::clamp(bodyDirection(body).dot(horizonUp), -1.0f, 1.0f)) < -(horizonAngle + body.angularRadius);
    }

    ///@param dir Direction in the sky's own space
    std::vector<uint8_t> sample(const Vec3& dir) {
        for (auto it = bodies.rbegin(); it != bodies.rend(); ++it) {
            if (!it->second.baked && it->second.irradiance <= 0.0f) {
                if (dir.dot(it->second.direction) >= it->second.cosAngularRadius) {
                    return {it->second.r, it->second.g, it->second.b, it->second.emittance};
                }
            }
        }

        float u, v;
        dirToUV(dir, u, v);

        u = std::clamp(u, 0.0f, 0.9999f);
        v = std::clamp(v, 0.0f, 0.9999f);
        size_t x = static_cast<size_t>(u * skybox.getWidth());
        size_t y = static_cast<size_t>(v * skybox.getHeight());

        return skybox.getPixel(x, y);
    }

    Vec3 sampleVector(const Vec3& dir) {
        std::vector<uint8_t> px = sample(dir);
        if (px.size() >= 3) {
            float r = px[0] / 255.0f;
            float g = px[1] / 255.0f;
            float b = px[2] / 255.0f;
            float e = px.size() >= 4 ? (px[3] / 255.0f) : 1.0f;
            return Vec3(r, g, b) * e;
        }
        return Vec3::Zero();
    }

    void setBackground(float r, float g, float b, float e) {
        size_t w = skybox.getWidth();
        size_t h = skybox.getHeight();
        std::vector<float> data(w * h * 4);

        for (size_t i = 0; i < data.size(); i += 4) {
            data[i] = r;
            data[i + 1] = g;
            data[i + 2] = b;
            data[i + 3] = e;
        }
        skybox.setData(data, frame::colormap::RGBA);
    }
    
    ///@brief Scatters about 6000 stars over the texture, few bright ones and many faint
    void bakeStars(float brightness) {
        starlight = brightness;
        stars.clear();
        if (brightness <= 0.0f) return;
        constexpr float COUNT = 6000.0f, FAINTEST = 0.15f;
        const size_t w = skybox.getWidth(), h = skybox.getHeight();
        std::mt19937 random(7);
        std::uniform_real_distribution<float> unit(0.0f, 1.0f);
        stars.assign(w * h, 0.0f);
        for (size_t y = 0; y < h; ++y) {
            const float chance = COUNT / float(w * h) * 1.5708f * std::cos((0.5f - (float(y) + 0.5f) / float(h)) * float(M_PI));
            for (size_t x = 0; x < w; ++x)
                if (unit(random) < chance) stars[y * w + x] = brightness * std::min(1.0f, FAINTEST * std::pow(std::max(unit(random), 1e-4f), -0.67f));
        }
    }

    void addBody(int id, const Vec3& dir, float angularRadius, uint8_t r, uint8_t g, uint8_t b, uint8_t emittance,
                 float irradiance = 0.0f) {
        removeBody(id);
        CelestialBody body;
        body.direction = dir.normalized();
        body.angularRadius = angularRadius;
        body.cosAngularRadius = std::cos(angularRadius);
        body.r = r;
        body.g = g;
        body.b = b;
        body.emittance = emittance;
        body.irradiance = std::max(0.0f, irradiance);
        body.baked = false;
        bodies[id] = std::move(body);
    }

    void removeBody(int id) {
        auto it = bodies.find(id);
        if (it != bodies.end()) {
            if (it->second.baked) {
                resetBody(id);
            }
            bodies.erase(it);
        }
    }

    void moveBody(int id, const Vec3& newDir) {
        auto it = bodies.find(id);
        if (it != bodies.end()) {
            bool wasBaked = it->second.baked;
            if (wasBaked) resetBody(id);
            
            it->second.direction = newDir.normalized();
            
            if (wasBaked) bakeBody(id);
        }
    }

    void bakeBody(int id) {
        auto it = bodies.find(id);
        if (it == bodies.end() || it->second.baked || it->second.irradiance > 0.0f) return;

        size_t w = skybox.getWidth();
        size_t h = skybox.getHeight();
        std::vector<uint8_t> newColor = {it->second.r, it->second.g, it->second.b, it->second.emittance};
        
        it->second.backup.clear();

        for (size_t y = 0; y < h; ++y) {
            float v = (static_cast<float>(y) + 0.5f) / h; 
            for (size_t x = 0; x < w; ++x) {
                float u = (static_cast<float>(x) + 0.5f) / w;
                Vec3 pixelDir = uvToDir(u, v);
                
                if (pixelDir.dot(it->second.direction) >= it->second.cosAngularRadius) {
                    typename CelestialBody::PixelBackup backup;
                    backup.x = x;
                    backup.y = y;
                    backup.data = skybox.getPixel(x, y);
                    it->second.backup.push_back(std::move(backup));
                    
                    skybox.setPixel(x, y, newColor);
                }
            }
        }
        it->second.baked = true;
    }

    void resetBody(int id) {
        auto it = bodies.find(id);
        if (it == bodies.end() || !it->second.baked) return;

        for (const auto& backup : it->second.backup) {
            skybox.setPixel(backup.x, backup.y, backup.data);
        }
        
        it->second.backup.clear();
        it->second.backup.shrink_to_fit();
        it->second.baked = false;
    }
};

}