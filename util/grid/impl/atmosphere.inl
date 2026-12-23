#pragma once
namespace Grid {

///@property altitude Metres above the sea the sky is seen from; at 1000 the horizon lies 1 degree below level
///@property adaptation How far eyes adjust as a body sinks: 0 not at all, 1 completely
struct AtmosphereSettings {
    Vec3 up = Vec3::UnitZ();
    float air = 1.0f;
    float haze = 1.0f;
    float ozone = 1.0f;
    float groundAlbedo = 0.15f;
    float altitude = 1000.0f;
    float adaptation = 0.5f;
};

///@property light Linear color times irradiance, before the air
struct AtmosphereLight {
    Vec3 direction;
    Vec3 light;
};

///@brief Rayleigh, Mie and ozone scattering of the sky bodies' light, at 8 wavelengths. Distances in km
class Atmosphere {
public:
    using Spectrum = Eigen::Array<float, 8, 1>;
    static constexpr int WIDTH = 256;
    static constexpr int HEIGHT = 128;

    bool enabled = false;
    AtmosphereSettings settings;
    Vec3 up = Vec3::UnitZ(), east = Vec3::UnitX(), north = Vec3::UnitY();
    float horizon = 0.0f;
    std::vector<Eigen::Vector4f> map;
    Vec3 skyIrradiance = Vec3::Zero();

    void setup(const AtmosphereSettings& s) {
        enabled = true;
        settings = s;
        up = s.up.normalized();
        east = (std::abs(up.x()) < 0.9f ? Vec3::UnitX() : Vec3::UnitY());
        east = (east - up * east.dot(up)).normalized();
        north = up.cross(east);
        viewRadius_ = GROUND + std::max(s.altitude, 1.0f) * 0.001f;
        horizon = -std::acos(GROUND / viewRadius_);
        setupSpectra();
        buildTransmittance();
        buildScattered();
        overhead_ = brightness(bodySky(1.0f));
    }

    ///@brief Rebuilds the sky map for these bodies
    void build(const std::vector<AtmosphereLight>& lights) {
        map.assign(size_t(WIDTH) * HEIGHT, Eigen::Vector4f::Zero());
        gains_.assign(lights.size(), 1.0f);
        for (int y = 0; y < HEIGHT; ++y) {
            const float clear = luminance(toRgb(viewTransmittance(rowElevation(y))));
            for (int x = 0; x < WIDTH; ++x) map[size_t(y) * WIDTH + x].w() = clear;
        }
        for (size_t i = 0; i < lights.size(); ++i) {
            const BodySky sky = bodySky(lights[i].direction.dot(up));
            gains_[i] = std::pow(std::max(brightness(sky) / overhead_, 1e-7f), -settings.adaptation);
            const Vec3 light = lights[i].light * gains_[i];
            const float azimuth = std::atan2(lights[i].direction.dot(north), lights[i].direction.dot(east));
            for (int x = 0; x < WIDTH; ++x) {
                float a = std::abs(std::remainder((x + 0.5f) / WIDTH * TAU - azimuth, TAU)) / PI_F * HALF_WIDTH - 0.5f;
                a = std::clamp(a, 0.0f, HALF_WIDTH - 1.0f);
                const int a0 = std::min(int(a), HALF_WIDTH - 2);
                for (int y = 0; y < HEIGHT; ++y) {
                    const Vec3* row = &sky.radiance[size_t(y) * HALF_WIDTH + a0];
                    map[size_t(y) * WIDTH + x].head<3>() += (row[0] + (row[1] - row[0]) * (a - a0)).cwiseProduct(light);
                }
            }
        }
        skyIrradiance.setZero();
        for (int y = 0; y < HEIGHT; ++y) {
            const float weight = std::max(0.0f, std::sin(rowElevation(y))) * rowSolidAngle(y);
            for (int x = 0; x < WIDTH; ++x) skyIrradiance += map[size_t(y) * WIDTH + x].head<3>() * weight;
        }
    }

    ///@brief Share of a body's light that comes through the air, averaged over its disc, and the eyes' adjustment
    ///@param i Index in the lights last given to build
    Vec3 directLight(size_t i, const Vec3& direction, float angularRadius) const {
        return bodyTransmittance(std::asin(std::clamp(direction.dot(up), -1.0f, 1.0f)), angularRadius) * gains_[i];
    }

    ///@brief Sky map at a direction, as sky.glsl reads it
    Eigen::Vector4f sample(const Vec3& d) const {
        const float elevation = std::asin(std::clamp(d.dot(up), -1.0f, 1.0f));
        const bool sky = elevation >= horizon;
        const float part = sky ? (elevation - horizon) / (PI_F * 0.5f - horizon) : (horizon - elevation) / (PI_F * 0.5f + horizon);
        const float fy = std::clamp(std::sqrt(part) * (HEIGHT / 2) - 0.5f, 0.0f, HEIGHT / 2 - 1.0f);
        const float turns = std::atan2(d.dot(north), d.dot(east)) / TAU;
        const float fx = (turns - std::floor(turns)) * WIDTH - 0.5f + WIDTH;
        const int x0 = int(fx) % WIDTH, x1 = (x0 + 1) % WIDTH;
        const int y0 = int(fy), y1 = std::min(y0 + 1, HEIGHT / 2 - 1), first = sky ? 0 : HEIGHT / 2;
        const float tx = fx - std::floor(fx), ty = fy - y0;
        const Eigen::Vector4f a = map[size_t(first + y0) * WIDTH + x0] * (1.0f - tx) + map[size_t(first + y0) * WIDTH + x1] * tx;
        const Eigen::Vector4f b = map[size_t(first + y1) * WIDTH + x0] * (1.0f - tx) + map[size_t(first + y1) * WIDTH + x1] * tx;
        return a * (1.0f - ty) + b * ty;
    }

private:
    static constexpr float PI_F = float(M_PI);
    static constexpr float TAU = 2.0f * float(M_PI);
    static constexpr float GROUND = 6360.0f;
    static constexpr float TOP = 6460.0f;
    static constexpr float MIE_G = 0.8f;
    static constexpr float DISC = 0.005f;
    static constexpr int HALF_WIDTH = 96;
    static constexpr int TRANS_W = 256, TRANS_H = 64;
    static constexpr int SCATTER_SIZE = 32;
    static constexpr int VIEW_STEPS = 40;

    struct Medium {
        Spectrum rayleigh, mie, extinction;
    };
    struct BodySky {
        std::vector<Vec3> radiance;
        Vec3 direct;
        Vec3 irradiance;
    };

    float viewRadius_ = GROUND + 1.0f;
    float overhead_ = 1.0f;
    Spectrum rayleigh_, mie_, ozone_;
    Eigen::Matrix<float, 3, 8> toRgb_;
    std::vector<Spectrum> transmittance_, scattered_;
    std::vector<float> gains_;

    static float luminance(const Vec3& c) { return c.dot(Vec3(0.2126f, 0.7152f, 0.0722f)); }
    Vec3 toRgb(const Spectrum& s) const { return (toRgb_ * s.matrix()).cwiseMax(0.0f); }

    ///@brief Two-sided gaussian of the CIE color matching fits (Wyman, Sloan and Shirley 2013)
    static float lobe(float x, float mean, float below, float above) {
        const float t = (x - mean) * (x < mean ? below : above);
        return std::exp(-0.5f * t * t);
    }

    ///@brief Coefficients per km at sea level, and wavelengths to linear sRGB with sunlight as white.
    ///       Sun and ozone tables are 10 nm steps from 360 nm (Bruneton 2017)
    void setupSpectra() {
        static constexpr float SUN[48] = {
            1.11776f, 1.14259f, 1.01249f, 1.14716f, 1.72765f, 1.73054f, 1.6887f, 1.61253f, 1.91198f, 2.03474f, 2.02042f, 2.02212f,
            1.93377f, 1.95809f, 1.91686f, 1.8298f, 1.8685f, 1.8931f, 1.85149f, 1.8504f, 1.8341f, 1.8345f, 1.8147f, 1.78158f,
            1.7533f, 1.6965f, 1.68194f, 1.64654f, 1.6048f, 1.52143f, 1.55622f, 1.5113f, 1.474f, 1.4482f, 1.41018f, 1.36775f,
            1.34188f, 1.31429f, 1.28303f, 1.26758f, 1.2367f, 1.2082f, 1.18737f, 1.14683f, 1.12362f, 1.1058f, 1.07124f, 1.04992f};
        static constexpr float OZONE[48] = {
            1.18e-27f, 2.182e-28f, 2.818e-28f, 6.636e-28f, 1.527e-27f, 2.763e-27f, 5.52e-27f, 8.451e-27f, 1.582e-26f, 2.316e-26f, 3.669e-26f, 4.924e-26f,
            7.752e-26f, 9.016e-26f, 1.48e-25f, 1.602e-25f, 2.139e-25f, 2.755e-25f, 3.091e-25f, 3.5e-25f, 4.266e-25f, 4.672e-25f, 4.398e-25f, 4.701e-25f,
            5.019e-25f, 4.305e-25f, 3.74e-25f, 3.215e-25f, 2.662e-25f, 2.238e-25f, 1.852e-25f, 1.473e-25f, 1.209e-25f, 9.423e-26f, 7.455e-26f, 6.566e-26f,
            5.105e-26f, 4.15e-26f, 4.228e-26f, 3.237e-26f, 2.451e-26f, 2.801e-26f, 2.534e-26f, 1.624e-26f, 1.465e-26f, 2.078e-26f, 1.383e-26f, 7.105e-27f};
        constexpr float OZONE_PER_KM = 300.0f * 2.687e20f / 15000.0f * 1000.0f;
        constexpr float HAZE_DEPTH = 0.04f, HAZE_SCALE_HEIGHT = 1.2f, HAZE_ANGSTROM = 1.2f;
        Eigen::Matrix3f xyzToRgb;
        xyzToRgb << 3.2406f, -1.5372f, -0.4986f, -0.9689f, 1.8758f, 0.0415f, 0.0557f, -0.2040f, 1.0570f;
        rayleigh_.setZero();
        ozone_.setZero();
        toRgb_.setZero();
        Spectrum count = Spectrum::Zero();
        for (int i = 2; i < 38; ++i) {
            const float nm = 360.0f + 10.0f * i, um = nm * 0.001f;
            const int k = std::min((i - 2) * 8 / 36, 7);
            const Vec3 xyz(1.056f * lobe(nm, 599.8f, 0.0264f, 0.0323f) + 0.362f * lobe(nm, 442.0f, 0.0624f, 0.0374f) - 0.065f * lobe(nm, 501.1f, 0.0490f, 0.0382f),
                           0.821f * lobe(nm, 568.8f, 0.0213f, 0.0247f) + 0.286f * lobe(nm, 530.9f, 0.0613f, 0.0322f),
                           1.217f * lobe(nm, 437.0f, 0.0845f, 0.0278f) + 0.681f * lobe(nm, 459.0f, 0.0385f, 0.0725f));
            toRgb_.col(k) += xyzToRgb * xyz * SUN[i];
            rayleigh_[k] += 1.24062e-3f / (um * um * um * um);
            ozone_[k] += OZONE[i] * OZONE_PER_KM;
            mie_[k] = HAZE_DEPTH / HAZE_SCALE_HEIGHT * std::pow(um / 0.55f, -HAZE_ANGSTROM);
            count[k] += 1.0f;
        }
        rayleigh_ *= settings.air / count;
        ozone_ *= settings.ozone / count;
        mie_ *= settings.haze;
        const Vec3 white = toRgb_.rowwise().sum();
        for (int c = 0; c < 3; ++c) toRgb_.row(c) /= white[c];
    }

    Medium mediumAt(float radius) const {
        constexpr float MIE_ALBEDO = 0.93f;
        const float h = std::max(0.0f, radius - GROUND);
        Medium m;
        m.rayleigh = rayleigh_ * std::exp(-h / 8.0f);
        const Spectrum mie = mie_ * std::exp(-h / 1.2f);
        m.mie = mie * MIE_ALBEDO;
        m.extinction = m.rayleigh + mie + ozone_ * std::max(0.0f, 1.0f - std::abs(h - 25.0f) / 15.0f);
        return m;
    }

    static float toTop(float r, float mu) { return std::max(0.0f, -r * mu + std::sqrt(std::max(0.0f, r * r * (mu * mu - 1.0f) + TOP * TOP))); }

    ///@return Distance to the ground, or -1 if the ray misses it
    static float toGround(float r, float mu) {
        const float d = r * r * (mu * mu - 1.0f) + GROUND * GROUND;
        return mu < 0.0f && d >= 0.0f ? std::max(0.0f, -r * mu - std::sqrt(d)) : -1.0f;
    }

    void buildTransmittance() {
        transmittance_.resize(size_t(TRANS_W) * TRANS_H);
        const float toRim = std::sqrt(TOP * TOP - GROUND * GROUND);
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < TRANS_H; ++y) {
            const float rho = toRim * y / (TRANS_H - 1), r = std::sqrt(rho * rho + GROUND * GROUND);
            for (int x = 0; x < TRANS_W; ++x) {
                const float d = (TOP - r) + (rho + toRim - (TOP - r)) * x / (TRANS_W - 1);
                const float mu = d <= 0.0f ? 1.0f : std::clamp((toRim * toRim - rho * rho - d * d) / (2.0f * r * d), -1.0f, 1.0f);
                Spectrum depth = Spectrum::Zero();
                constexpr int STEPS = 80;
                for (int i = 0; i < STEPS; ++i) {
                    const float t = d * (i + 0.5f) / STEPS;
                    depth += mediumAt(std::sqrt(r * r + t * t + 2.0f * r * mu * t)).extinction * (d / STEPS);
                }
                transmittance_[size_t(y) * TRANS_W + x] = (-depth).exp();
            }
        }
    }

    ///@brief Transmittance from radius r out of the air, along a ray that misses the ground
    Spectrum transmittance(float r, float mu) const {
        const float toRim = std::sqrt(TOP * TOP - GROUND * GROUND);
        const float rho = std::sqrt(std::max(0.0f, r * r - GROUND * GROUND));
        const float shortest = TOP - r;
        const float x = std::clamp((toTop(r, mu) - shortest) / (rho + toRim - shortest), 0.0f, 1.0f) * (TRANS_W - 1);
        const float y = std::clamp(rho / toRim, 0.0f, 1.0f) * (TRANS_H - 1);
        return bilinear(transmittance_, TRANS_W, TRANS_H, x, y);
    }

    static Spectrum bilinear(const std::vector<Spectrum>& table, int w, int h, float x, float y) {
        const int x0 = std::min(int(x), w - 2), y0 = std::min(int(y), h - 2);
        const float tx = x - x0, ty = y - y0;
        const Spectrum* row = &table[size_t(y0) * w + x0];
        return (row[0] * (1.0f - tx) + row[1] * tx) * (1.0f - ty) + (row[w] * (1.0f - tx) + row[w + 1] * tx) * ty;
    }

    ///@brief Sunlight reaching radius r, fading as the disc sinks behind the ground
    Spectrum lightAt(float r, float mu) const {
        const float horizonMu = -std::sqrt(std::max(0.0f, 1.0f - (GROUND / r) * (GROUND / r)));
        const float up = std::clamp((mu - horizonMu) / (2.0f * DISC) + 0.5f, 0.0f, 1.0f);
        if (up <= 0.0f) return Spectrum::Zero();
        return transmittance(r, std::max(mu, horizonMu)) * (up * up * (3.0f - 2.0f * up));
    }

    Spectrum scatteredAt(float r, float mu) const {
        const float x = std::clamp(mu * 0.5f + 0.5f, 0.0f, 1.0f) * (SCATTER_SIZE - 1);
        const float y = std::sqrt(std::clamp((r - GROUND) / (TOP - GROUND), 0.0f, 1.0f)) * (SCATTER_SIZE - 1);
        return bilinear(scattered_, SCATTER_SIZE, SCATTER_SIZE, x, y);
    }

    ///@brief Light scattered more than once, taken as even from all sides (Hillaire 2020)
    void buildScattered() {
        scattered_.assign(size_t(SCATTER_SIZE) * SCATTER_SIZE, Spectrum::Zero());
        constexpr int DIRECTIONS = 64, STEPS = 20;
        #pragma omp parallel for schedule(dynamic)
        for (int cell = 0; cell < SCATTER_SIZE * SCATTER_SIZE; ++cell) {
            const float mu = 2.0f * (cell % SCATTER_SIZE) / (SCATTER_SIZE - 1) - 1.0f;
            const float level = float(cell / SCATTER_SIZE) / (SCATTER_SIZE - 1);
            const float r = std::clamp(GROUND + level * level * (TOP - GROUND), GROUND + 0.001f, TOP - 0.001f);
            const Vec3 light(std::sqrt(std::max(0.0f, 1.0f - mu * mu)), 0.0f, mu);
            Spectrum twice = Spectrum::Zero(), again = Spectrum::Zero();
            for (int i = 0; i < DIRECTIONS; ++i) {
                const float z = 1.0f - 2.0f * (i + 0.5f) / DIRECTIONS, a = 2.39996f * i, s = std::sqrt(1.0f - z * z);
                const Vec3 view(s * std::cos(a), s * std::sin(a), z);
                const float ground = toGround(r, z), end = ground >= 0.0f ? ground : toTop(r, z), dt = end / STEPS;
                Spectrum through = Spectrum::Ones();
                for (int k = 0; k < STEPS; ++k) {
                    const Vec3 p = Vec3(0.0f, 0.0f, r) + view * ((k + 0.5f) * dt);
                    const float pr = p.norm();
                    const Medium m = mediumAt(pr);
                    const Spectrum step = (-m.extinction * dt).exp(), share = (m.rayleigh + m.mie) * (1.0f - step) / m.extinction.max(1e-9f);
                    twice += through * share * lightAt(pr, p.dot(light) / pr) / (4.0f * PI_F);
                    again += through * share;
                    through *= step;
                }
                if (ground >= 0.0f) {
                    const Vec3 n = (Vec3(0.0f, 0.0f, r) + view * end).normalized();
                    twice += through * lightAt(GROUND, n.dot(light)) * (std::max(0.0f, n.dot(light)) * settings.groundAlbedo / PI_F);
                }
            }
            scattered_[cell] = (twice / DIRECTIONS) / (1.0f - again / DIRECTIONS).max(0.05f);
        }
    }

    float rowElevation(int y) const {
        const int half = HEIGHT / 2;
        const float x = ((y % half) + 0.5f) / half;
        return y < half ? horizon + (PI_F * 0.5f - horizon) * x * x : horizon - (PI_F * 0.5f + horizon) * x * x;
    }

    float rowSolidAngle(int y) const {
        const int half = HEIGHT / 2;
        const float span = y < half ? PI_F * 0.5f - horizon : PI_F * 0.5f + horizon;
        const float a = float(y % half) / half, b = float(y % half + 1) / half;
        return span * (b * b - a * a) * std::cos(rowElevation(y)) * TAU / WIDTH;
    }

    Spectrum viewTransmittance(float elevation) const {
        return elevation < horizon ? Spectrum(Spectrum::Zero()) : transmittance(viewRadius_, std::sin(elevation));
    }

    Vec3 bodyTransmittance(float elevation, float angularRadius) const {
        constexpr int PARTS = 5;
        Vec3 sum = Vec3::Zero();
        for (int i = 0; i < PARTS; ++i) sum += toRgb(viewTransmittance(elevation + angularRadius * (0.8f * (i - 2) / 2.0f)));
        return sum / PARTS;
    }

    ///@brief The sky a body of white light and irradiance 1 makes, by row and by angle from the body's azimuth
    BodySky bodySky(float mu) const {
        BodySky sky;
        sky.radiance.assign(size_t(HEIGHT) * HALF_WIDTH, Vec3::Zero());
        const Vec3 light(std::sqrt(std::max(0.0f, 1.0f - mu * mu)), 0.0f, mu);
        #pragma omp parallel for schedule(dynamic)
        for (int y = 0; y < HEIGHT; ++y) {
            const float e = rowElevation(y), z = std::sin(e), s = std::cos(e);
            const float ground = y < HEIGHT / 2 ? -1.0f : toGround(viewRadius_, z);
            const float end = ground >= 0.0f ? ground : toTop(viewRadius_, z);
            for (int x = 0; x < HALF_WIDTH; ++x) {
                const float a = (x + 0.5f) / HALF_WIDTH * PI_F;
                const Vec3 view(s * std::cos(a), s * std::sin(a), z);
                const float nu = view.dot(light), g2 = MIE_G * MIE_G;
                const float rayleighPhase = 3.0f / (16.0f * PI_F) * (1.0f + nu * nu);
                const float miePhase = 3.0f / (8.0f * PI_F) * (1.0f - g2) * (1.0f + nu * nu) / ((2.0f + g2) * std::pow(1.0f + g2 - 2.0f * MIE_G * nu, 1.5f));
                Spectrum through = Spectrum::Ones(), sum = Spectrum::Zero();
                for (int k = 0; k < VIEW_STEPS; ++k) {
                    const float t0 = float(k) / VIEW_STEPS, t1 = float(k + 1) / VIEW_STEPS;
                    const float dt = end * (t1 * t1 - t0 * t0);
                    const Vec3 p = Vec3(0.0f, 0.0f, viewRadius_) + view * (end * 0.5f * (t0 * t0 + t1 * t1));
                    const float r = p.norm(), lightMu = p.dot(light) / r;
                    const Medium m = mediumAt(r);
                    const Spectrum step = (-m.extinction * dt).exp();
                    const Spectrum source = lightAt(r, lightMu) * (m.rayleigh * rayleighPhase + m.mie * miePhase) + scatteredAt(r, lightMu) * (m.rayleigh + m.mie);
                    sum += through * source * (1.0f - step) / m.extinction.max(1e-9f);
                    through *= step;
                }
                if (ground >= 0.0f) {
                    const float n = (Vec3(0.0f, 0.0f, viewRadius_) + view * end).normalized().dot(light);
                    sum += through * (lightAt(GROUND, n) * std::max(0.0f, n) + scatteredAt(GROUND, n) * PI_F) * (settings.groundAlbedo / PI_F);
                }
                sky.radiance[size_t(y) * HALF_WIDTH + x] = toRgb(sum);
            }
        }
        sky.direct = bodyTransmittance(std::asin(std::clamp(mu, -1.0f, 1.0f)), DISC);
        sky.irradiance.setZero();
        for (int y = 0; y < HEIGHT / 2; ++y)
            for (int x = 0; x < HALF_WIDTH; ++x)
                sky.irradiance += sky.radiance[size_t(y) * HALF_WIDTH + x] * (std::max(0.0f, std::sin(rowElevation(y))) * rowSolidAngle(y) * WIDTH / HALF_WIDTH);
        return sky;
    }

    static float brightness(const BodySky& sky) { return 0.3f * luminance(sky.direct) + luminance(sky.irradiance); }
};

}
