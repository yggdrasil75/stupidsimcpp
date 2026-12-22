#pragma once

#include "anatomy.hpp"

namespace Anatomy {
///@brief Human body plan. Lengths are fractions of standing height
class Human : public Creature {
public:
    explicit Human(const CreatureDNA& from = CreatureDNA{}) {
        buildRegions();
        buildSpineAndRibs();
        buildSkull();
        buildArmBones();
        buildHand();
        buildLegBones();
        buildFoot();
        buildTrunkMuscles();
        buildNeckAndFaceMuscles();
        buildArmMuscles();
        buildLegMuscles();
        buildOrgans();
        buildFat();
        buildFaceDetails();
        crown_ = Vec3(0.0f, -0.0130f, 0.9985f);
        crownBone_ = "skull";
        sole_ = Vec3::Zero();
        soleBone_ = "heel";
        skullId_ = boneId("skull");
        jawId_ = boneId("jaw");
        pelvisId_ = boneId("pelvis");
        chestId_ = boneId("thorax");
        humerusId_ = boneId("humerus");
        femurId_ = boneId("femur");
        sleeveRegion = regionId("arm");
        growFrom(from);
    }

protected:
    using M = MuscleShape;

    Vec3 shoulder_{0.1000f, -0.0140f, 0.8000f};
    Vec3 elbow_{0.1235f, -0.0220f, 0.6290f};
    Vec3 wrist_{0.1375f, -0.0010f, 0.4850f};
    Vec3 hip_{0.0500f, 0.0000f, 0.5200f};
    Vec3 knee_{0.0465f, 0.0020f, 0.2830f};
    Vec3 ankle_{0.0450f, -0.0140f, 0.0430f};
    Vec3 handDown_ = Vec3::UnitZ(), handAcross_ = Vec3::UnitY(), handIn_ = Vec3::UnitX();
    Vec3 knuckles_ = Vec3::Zero();
    float mouth_ = 0.8980f;
    int skullId_ = 0, jawId_ = 0, pelvisId_ = 0, chestId_ = 0, humerusId_ = 0, femurId_ = 0;

    static Mat3 turned(float degrees, const Vec3& about) {
        return Eigen::AngleAxisf(degrees * float(M_PI) / 180.0f, about.normalized()).toRotationMatrix();
    }

    static M round(const Vec3& from, const Vec3& to, float radius, float belly = 0.45f) {
        M m;
        m.from = {from, from};
        m.to = {to, to};
        m.wide = m.thick = radius;
        m.belly = belly;
        return m;
    }

    static M bentRound(const Vec3& from, const Vec3& over, const Vec3& to, float radius, float belly = 0.45f) {
        M m = round(from, to, radius, belly);
        m.over = {over, over};
        m.bent = true;
        return m;
    }

    static M around(M m) {
        m.wraps = true;
        return m;
    }

    static M fan(const Vec3& from0, const Vec3& from1, const Vec3& over0, const Vec3& over1, const Vec3& to0, const Vec3& to1,
                 int strands, float wide, float thick, const Vec3& facing) {
        M m;
        m.from = {from0, from1};
        m.over = {over0, over1};
        m.to = {to0, to1};
        m.bent = true;
        m.strands = strands;
        m.wide = wide;
        m.thick = thick;
        m.tendon = 0.5f;
        m.facing = facing;
        return m;
    }

    void buildRegions() {
        addRegion("trunk", "", Vec3::Zero(), 0.0f, 0.0f, 0.0070f, 0.024f, true);
        addRegion("head", "trunk", Vec3(0.0f, -0.012f, 0.840f), 0.070f, 0.032f, 0.0024f, 0.015f, true);
        addRegion("arm", "trunk", Vec3(0.094f, -0.010f, 0.790f), 0.090f, 0.034f, 0.0038f, 0.014f);
        addRegion("hand", "arm", wrist_, 0.040f, 0.012f, 0.0014f, 0.006f);
        addRegion("leg", "trunk", Vec3(0.056f, -0.002f, 0.520f), 0.115f, 0.036f, 0.0050f, 0.016f);
        addRegion("foot", "leg", ankle_, 0.055f, 0.016f, 0.0014f, 0.007f);
        const char* fingers[5] = {"thumb", "index", "middle", "ring", "little"};
        const char* toes[5] = {"toe1", "toe2", "toe3", "toe4", "toe5"};
        placeHand();
        for (int i = 0; i < 5; ++i)
            addRegion(fingers[i], "hand", i == 0 ? thumbRoot() : fingerRoot(i), 0.022f, i == 0 ? 0.012f : 0.006f, 0.0011f, 0.004f);
        for (int i = 0; i < 5; ++i) addRegion(toes[i], "foot", toeRoot(i), 0.018f, 0.005f, 0.0012f, 0.004f);
    }

    void buildSpineAndRibs() {
        const std::vector<Knot> curve = {
            {Vec3(0, -0.026f, 0.548f), 0, 0}, {Vec3(0, -0.016f, 0.590f), 0, 0}, {Vec3(0, -0.024f, 0.640f), 0, 0},
            {Vec3(0, -0.041f, 0.700f), 0, 0}, {Vec3(0, -0.044f, 0.760f), 0, 0}, {Vec3(0, -0.030f, 0.825f), 0, 0},
            {Vec3(0, -0.012f, 0.862f), 0, 0}, {Vec3(0, -0.009f, 0.897f), 0, 0}};
        const Sweep line(curve, Vec3::UnitY(), 8);
        describing(BodyPart::PELVIS);
        addBone("pelvis", "", "trunk", Vec3(0, -0.02f, 0.545f));
        buildPelvis();

        const char* parts[3] = {"lumbar", "thorax", "cervical"};
        const int first[4] = {0, 5, 17, 24};
        for (int part = 0; part < 3; ++part) {
            describing(part == 0 ? BodyPart::SPINE : (part == 1 ? BodyPart::CHEST : BodyPart::NECK));
            addBone(parts[part], part == 0 ? "pelvis" : parts[part - 1], part == 2 ? "head" : "trunk", alongLine(line, vertebra(first[part])));
            for (int v = first[part]; v < first[part + 1]; ++v) {
                const Vec3 c = alongLine(line, vertebra(v));
                const float size = 0.0135f - 0.0072f * float(v) / 23.0f;
                lump(c, Vec3(size, 0.80f * size, 0.62f * (vertebra(v + 1) - vertebra(v)) * 0.36f + 0.0032f), 0.0015f);
                const float spine = v < 5 ? 0.020f : (v < 17 ? 0.014f : 0.015f + 0.003f * float(v == 17));
                const Vec3 tip = c + Vec3(0, -0.72f * spine - size * 0.5f, v < 5 ? -0.003f : (v < 17 ? -0.012f : -0.005f));
                shaft({{c, 0.0035f, 0.0035f}, {tip, 0.0018f, 0.0018f}}, 0.003f);
                shaft({{c, 0.003f, 0.003f}, {c + Vec3(size + 0.007f, -0.011f, 0.001f), 0.0022f, 0.0022f}}, 0.003f);
            }
        }
        describing(BodyPart::CHEST);
        addBone("ribs", "thorax", "trunk", bones[boneId("thorax")].joint);
        const float half[12] = {0.034f, 0.055f, 0.067f, 0.074f, 0.0785f, 0.0810f, 0.0820f, 0.0815f, 0.0790f, 0.0730f, 0.0620f, 0.0500f};
        const float front[12] = {0.018f, 0.030f, 0.039f, 0.045f, 0.049f, 0.052f, 0.053f, 0.051f, 0.046f, 0.036f, 0.0f, -0.020f};
        const float drop[12] = {0.018f, 0.026f, 0.034f, 0.041f, 0.047f, 0.052f, 0.056f, 0.058f, 0.057f, 0.052f, 0.044f, 0.032f};
        for (int r = 0; r < 12; ++r) {
            const Vec3 c = alongLine(line, vertebra(16 - r));
            const float back = c.y() - 0.010f, w = half[r], f = front[r], z = c.z(), d = drop[r];
            const float middle = 0.5f * (back + f);
            std::vector<Knot> rib = {
                {c + Vec3(0.006f, -0.006f, 0.0f), 0.0026f, 0.0026f},
                {Vec3(0.45f * w, back - 0.006f, z - 0.05f * d), 0.0034f, 0.0022f},
                {Vec3(0.88f * w, 0.6f * back + 0.4f * middle - 0.004f, z - 0.32f * d), 0.0036f, 0.0022f},
                {Vec3(w, middle + 0.004f, z - 0.62f * d), 0.0036f, 0.0022f}};
            if (r < 10) rib.push_back({Vec3(0.80f * w, middle + 0.72f * (f - middle), z - 0.92f * d), 0.0036f, 0.0024f});
            if (r < 10) rib.push_back({Vec3(0.56f * w, middle + 0.92f * (f - middle), z - d), 0.0038f, 0.0026f});
            shaft(rib, 0.0f, Vec3(1.0f, 0.15f, 0.0f));
        }
        addBone("sternum", "thorax", "trunk", Vec3(0, 0.026f, 0.800f));
        shaft({{Vec3(0, 0.0215f, 0.8120f), 0.0140f, 0.0040f}, {Vec3(0, 0.0310f, 0.7860f), 0.0100f, 0.0038f},
               {Vec3(0, 0.0420f, 0.7500f), 0.0110f, 0.0036f}, {Vec3(0, 0.0480f, 0.7160f), 0.0070f, 0.0028f}});
        buildCostalCartilage(front, half, drop, line);
    }

    static float vertebra(int i) { return std::pow(float(i) / 24.0f, 0.86f); }

    static Vec3 alongLine(const Sweep& s, float t) {
        const float at = std::clamp(t, 0.0f, 1.0f) * float(s.line().size() - 1);
        const int i = std::min(int(at), int(s.line().size()) - 2);
        return s.line()[i].at + (s.line()[i + 1].at - s.line()[i].at) * (at - float(i));
    }

    void buildCostalCartilage(const float* front, const float* half, const float* drop, const Sweep& line) {
        for (int r = 0; r < 10; ++r) {
            const Vec3 c = alongLine(line, vertebra(16 - r));
            const float middle = 0.5f * (c.y() - 0.010f + front[r]);
            const Vec3 end(0.56f * half[r], middle + 0.92f * (front[r] - middle), c.z() - drop[r]);
            const float up = r < 7 ? 0.804f - 0.0125f * float(r) : 0.722f - 0.006f * float(r - 7);
            const Vec3 to = r < 7 ? Vec3(0.009f, 0.0225f + 0.0036f * float(r), up) : Vec3(0.020f + 0.009f * float(r - 7), 0.047f - 0.003f * float(r - 7), up - 0.010f * float(r - 7));
            const Vec3 bend = 0.5f * (end + to) + Vec3(0.0f, 0.003f, -0.006f);
            addCartilage("trunk", sweepPiece({{end, 0.0034f, 0.0024f}, {bend, 0.0034f, 0.0024f}, {to, 0.0032f, 0.0024f}}, 0.0f, Vec3::UnitY()));
        }
    }

    void buildPelvis() {
        shaft({{Vec3(0, -0.030f, 0.560f), 0.026f, 0.010f}, {Vec3(0, -0.043f, 0.530f), 0.017f, 0.008f}, {Vec3(0, -0.041f, 0.500f), 0.005f, 0.004f}});
        shaft({{Vec3(0.018f, -0.044f, 0.556f), 0.014f, 0.0040f}, {Vec3(0.045f, -0.030f, 0.572f), 0.020f, 0.0034f},
               {Vec3(0.069f, -0.002f, 0.571f), 0.019f, 0.0034f}, {Vec3(0.067f, 0.028f, 0.556f), 0.008f, 0.0036f}}, 0.006f, Vec3(1.0f, -0.4f, 0.35f));
        shaft({{Vec3(0.020f, -0.044f, 0.572f), 0.0040f, 0.0040f}, {Vec3(0.048f, -0.034f, 0.591f), 0.0046f, 0.0046f},
               {Vec3(0.072f, -0.004f, 0.592f), 0.0048f, 0.0048f}, {Vec3(0.069f, 0.029f, 0.565f), 0.0052f, 0.0052f}}, 0.006f);
        lump(Vec3(0.055f, 0.000f, 0.527f), Vec3(0.015f, 0.018f, 0.019f), 0.010f);
        shaft({{Vec3(0.050f, 0.010f, 0.526f), 0.0070f, 0.0070f}, {Vec3(0.026f, 0.028f, 0.519f), 0.0050f, 0.0050f}, {Vec3(0.0f, 0.034f, 0.508f), 0.0070f, 0.0070f}}, 0.006f);
        shaft({{Vec3(0.050f, -0.012f, 0.515f), 0.0085f, 0.0085f}, {Vec3(0.034f, -0.024f, 0.482f), 0.0085f, 0.0085f}, {Vec3(0.018f, 0.006f, 0.485f), 0.0045f, 0.0045f}, {Vec3(0.003f, 0.031f, 0.500f), 0.0050f, 0.0050f}}, 0.006f);
    }

    void buildSkull() {
        describing(BodyPart::SKULL);
        addBone("skull", "cervical", "head", Vec3(0, -0.008f, 0.902f));
        lump(Vec3(0, -0.0130f, 0.9480f), Vec3(0.0405f, 0.0515f, 0.0455f));
        lump(Vec3(0, 0.0100f, 0.9470f), Vec3(0.0350f, 0.0310f, 0.0350f), 0.016f);
        lump(Vec3(0, -0.0300f, 0.9250f), Vec3(0.0300f, 0.0280f, 0.0240f), 0.014f);
        shaft({{Vec3(0.0f, 0.0400f, 0.9440f), 0.0040f, 0.0040f}, {Vec3(0.018f, 0.0385f, 0.9470f), 0.0040f, 0.0040f}, {Vec3(0.0315f, 0.0260f, 0.9430f), 0.0040f, 0.0040f}}, 0.007f);
        lump(Vec3(0, 0.0235f, 0.9130f), Vec3(0.0195f, 0.0185f, 0.0170f), 0.008f);
        shaft({{Vec3(0.0310f, 0.0270f, 0.9410f), 0.0036f, 0.0036f}, {Vec3(0.0310f, 0.0280f, 0.9260f), 0.0050f, 0.0050f}, {Vec3(0.0200f, 0.0345f, 0.9180f), 0.0050f, 0.0050f}}, 0.006f);
        shaft({{Vec3(0.0310f, 0.0265f, 0.9245f), 0.0036f, 0.0024f}, {Vec3(0.0328f, 0.0100f, 0.9245f), 0.0034f, 0.0020f}, {Vec3(0.0325f, -0.0060f, 0.9235f), 0.0034f, 0.0024f}}, 0.003f, Vec3::UnitX());
        shaft({{Vec3(0.0f, 0.0405f, 0.9420f), 0.0042f, 0.0036f}, {Vec3(0.0f, 0.0460f, 0.9300f), 0.0042f, 0.0032f}}, 0.005f);
        shaft({{Vec3(0.0170f, 0.0190f, 0.9015f), 0.0040f, 0.0046f}, {Vec3(0.0125f, 0.0330f, 0.9015f), 0.0040f, 0.0044f}, {Vec3(0.0f, 0.0395f, 0.9015f), 0.0040f, 0.0044f}}, 0.003f);
        shaft({{Vec3(0.0320f, -0.0130f, 0.9180f), 0.0060f, 0.0060f}, {Vec3(0.0310f, -0.0120f, 0.9060f), 0.0040f, 0.0040f}}, 0.006f);
        hollow(Vec3(0.0180f, 0.0440f, 0.9355f), Vec3(0.0110f, 0.0190f, 0.0095f));
        hollow(Vec3(0.0f, 0.0460f, 0.9190f), Vec3(0.0055f, 0.0110f, 0.0085f));

        describing(BodyPart::JAW);
        addBone("jaw", "skull", "head", Vec3(0.0340f, -0.0020f, 0.9190f));
        shaft({{Vec3(0.0300f, -0.0010f, 0.9190f), 0.0060f, 0.0024f}, {Vec3(0.0272f, 0.0000f, 0.9040f), 0.0080f, 0.0024f}, {Vec3(0.0238f, 0.0030f, 0.8910f), 0.0065f, 0.0026f}}, 0.004f, Vec3::UnitX());
        shaft({{Vec3(0.0238f, 0.0010f, 0.8915f), 0.0056f, 0.0030f}, {Vec3(0.0190f, 0.0190f, 0.8840f), 0.0060f, 0.0034f}, {Vec3(0.0115f, 0.0350f, 0.8800f), 0.0066f, 0.0038f}, {Vec3(0.0f, 0.0415f, 0.8795f), 0.0072f, 0.0042f}}, 0.005f, Vec3(0.7f, 0.7f, 0.0f));
        shaft({{Vec3(0.0160f, 0.0190f, 0.8925f), 0.0040f, 0.0040f}, {Vec3(0.0115f, 0.0315f, 0.8925f), 0.0040f, 0.0040f}, {Vec3(0.0f, 0.0375f, 0.8925f), 0.0040f, 0.0040f}}, 0.004f);
    }

    void buildArmBones() {
        describing(BodyPart::SHOULDER);
        addBone("clavicle", "sternum", "trunk", Vec3(0.010f, 0.0190f, 0.8150f));
        shaft({{Vec3(0.0110f, 0.0190f, 0.8150f), 0.0052f, 0.0052f}, {Vec3(0.0400f, 0.0180f, 0.8200f), 0.0036f, 0.0036f}, {Vec3(0.0700f, -0.0020f, 0.8225f), 0.0036f, 0.0036f}, {Vec3(0.0920f, -0.0120f, 0.8205f), 0.0044f, 0.0044f}});
        addBone("scapula", "clavicle", "trunk", Vec3(0.0920f, -0.0120f, 0.8205f));
        shaft({{Vec3(0.0570f, -0.0470f, 0.8130f), 0.0080f, 0.0022f}, {Vec3(0.0590f, -0.0530f, 0.7750f), 0.0220f, 0.0022f}, {Vec3(0.0600f, -0.0560f, 0.7200f), 0.0050f, 0.0024f}}, 0.004f, Vec3(0.35f, -1.0f, 0.1f));
        shaft({{Vec3(0.0400f, -0.0530f, 0.7960f), 0.0024f, 0.0024f}, {Vec3(0.0700f, -0.0490f, 0.8090f), 0.0034f, 0.0034f}, {Vec3(0.0960f, -0.0260f, 0.8200f), 0.0060f, 0.0036f}, {Vec3(0.1010f, -0.0130f, 0.8210f), 0.0060f, 0.0032f}}, 0.004f, Vec3::UnitZ());
        lump(Vec3(0.0860f, -0.0200f, 0.7990f), Vec3(0.0060f, 0.0080f, 0.0110f), 0.006f);
        shaft({{Vec3(0.0800f, -0.0200f, 0.8100f), 0.0034f, 0.0034f}, {Vec3(0.0850f, -0.0020f, 0.8080f), 0.0036f, 0.0036f}}, 0.004f);

        const Vec3 down = (elbow_ - shoulder_).normalized();
        describing(BodyPart::ARM);
        addBone("humerus", "scapula", "arm", shoulder_);
        lump(shoulder_, Vec3(0.0132f, 0.0132f, 0.0132f));
        shaft({{shoulder_ + Vec3(0.004f, 0.002f, -0.002f), 0.0120f, 0.0120f}, {shoulder_ + down * 0.030f, 0.0070f, 0.0070f}, {shoulder_ + down * 0.090f, 0.0062f, 0.0062f},
               {shoulder_ + down * 0.145f, 0.0078f, 0.0060f}, {elbow_, 0.0155f, 0.0060f}}, 0.006f);
        lump(elbow_ + Vec3(-0.0135f, -0.001f, 0.004f), Vec3(0.0052f, 0.0050f, 0.0060f), 0.005f);
        addBone("ulna", "humerus", "arm", elbow_);
        shaft({{elbow_ + Vec3(-0.003f, -0.0095f, 0.008f), 0.0062f, 0.0062f}, {elbow_ + Vec3(-0.004f, -0.004f, -0.020f), 0.0056f, 0.0056f}, {0.5f * (elbow_ + wrist_) + Vec3(0.001f, -0.0080f, 0), 0.0040f, 0.0040f}, {wrist_ + Vec3(0.001f, -0.0095f, 0.006f), 0.0044f, 0.0044f}});
        addBone("radius", "ulna", "arm", elbow_ + Vec3(0.008f, 0.002f, -0.006f));
        shaft({{elbow_ + Vec3(0.009f, 0.002f, -0.008f), 0.0060f, 0.0060f}, {elbow_ + Vec3(0.008f, 0.004f, -0.026f), 0.0044f, 0.0044f}, {0.5f * (elbow_ + wrist_) + Vec3(0.005f, 0.0065f, 0), 0.0046f, 0.0046f}, {wrist_ + Vec3(0, 0.0050f, 0.005f), 0.0100f, 0.0062f}}, 0.004f, Vec3::UnitX());
    }

    static constexpr float FINGER_OFF[5] = {0.0f, 0.0162f, 0.0054f, -0.0054f, -0.0156f};
    static constexpr float FINGER_LONG[5] = {0.0f, 0.0500f, 0.0560f, 0.0520f, 0.0410f};
    static constexpr float FINGER_THICK[5] = {0.0f, 0.0035f, 0.0036f, 0.0034f, 0.0030f};

    void placeHand() {
        handDown_ = Vec3(0.02f, 0.12f, -1.0f).normalized();
        const Vec3 fwd(-0.25f, 1.0f, 0.0f);
        handAcross_ = (fwd - handDown_ * fwd.dot(handDown_)).normalized();
        handIn_ = handDown_.cross(handAcross_);
        if (handIn_.x() > 0.0f) handIn_ = -handIn_;
        knuckles_ = wrist_ + handDown_ * 0.0530f;
    }
    Vec3 fingerRoot(int i) const {
        const float back = i == 4 ? 0.0055f : (i == 1 ? 0.0010f : 0.0f);
        return knuckles_ + handAcross_ * FINGER_OFF[i] - handDown_ * back;
    }
    Vec3 thumbRoot() const { return wrist_ + handDown_ * 0.0300f + handAcross_ * 0.0220f + handIn_ * 0.0070f; }

    void buildHand() {
        describing(BodyPart::HAND);
        addBone("carpals", "radius", "hand", wrist_);
        lump(wrist_ + handDown_ * 0.007f, Vec3(0.0070f, 0.0135f, 0.0085f), 0.004f);
        const char* names[5] = {"thumb", "index", "middle", "ring", "little"};
        for (int i = 1; i < 5; ++i) {
            const Vec3 root = fingerRoot(i), start = wrist_ + handDown_ * 0.012f + handAcross_ * FINGER_OFF[i] * 0.55f;
            addBone(std::string(names[i]) + " palm", "carpals", "hand", start);
            shaft({{start, 0.0042f, 0.0042f}, {0.5f * (start + root) - handIn_ * 0.0016f, 0.0030f, 0.0030f}, {root, 0.0046f, 0.0046f}});
            const float share[3] = {0.47f, 0.29f, 0.24f};
            Vec3 at = root;
            float curl = 0.14f + 0.05f * float(i);
            const Vec3 aim = (handDown_ + handAcross_ * (FINGER_OFF[i] * 3.4f)).normalized();
            for (int j = 0; j < 3; ++j) {
                const Vec3 dir = (aim * std::cos(curl) + handIn_ * std::sin(curl)).normalized();
                const float r = FINGER_THICK[i] * (1.0f - 0.10f * float(j));
                const Vec3 to = at + dir * (FINGER_LONG[i] * share[j] - (j == 2 ? r : 0.0f));
                const std::string name = std::string(names[i]) + " " + std::to_string(j + 1);
                addBone(name, j == 0 ? std::string(names[i]) + " palm" : std::string(names[i]) + " " + std::to_string(j), names[i], at);
                shaft({{at, r * 1.10f, r * 1.10f}, {0.5f * (at + to), r * 0.80f, r * 0.80f}, {to, r * (j == 2 ? 0.80f : 1.02f), r * (j == 2 ? 0.70f : 1.02f)}}, 0.002f, handIn_);
                addFat("finger pad", names[i], 0.5f * (at + to) + handIn_ * 0.0040f, Vec3(0.006f, 0.006f, 0.006f), 0.0012f);
                at = to;
                curl += 0.20f;
            }
        }
        const Vec3 base = wrist_ + handDown_ * 0.009f + handAcross_ * 0.0105f + handIn_ * 0.0040f, root = thumbRoot();
        addBone("thumb palm", "carpals", "hand", base);
        shaft({{base, 0.0048f, 0.0048f}, {0.5f * (base + root), 0.0036f, 0.0036f}, {root, 0.0050f, 0.0050f}});
        const Vec3 d1 = (handDown_ + handAcross_ * 0.42f + handIn_ * 0.18f).normalized(), d2 = (handDown_ + handAcross_ * 0.18f + handIn_ * 0.30f).normalized();
        addBone("thumb 1", "thumb palm", "thumb", root);
        shaft({{root, 0.0048f, 0.0048f}, {root + d1 * 0.0095f, 0.0036f, 0.0036f}, {root + d1 * 0.0190f, 0.0044f, 0.0044f}}, 0.002f);
        addBone("thumb 2", "thumb 1", "thumb", root + d1 * 0.0190f);
        shaft({{root + d1 * 0.0190f, 0.0044f, 0.0044f}, {root + d1 * 0.0190f + d2 * 0.0080f, 0.0040f, 0.0034f}, {root + d1 * 0.0190f + d2 * 0.0145f, 0.0036f, 0.0028f}}, 0.002f, handIn_);
    }

    void buildLegBones() {
        describing(BodyPart::LEG);
        addBone("femur", "pelvis", "leg", hip_);
        lump(hip_, Vec3(0.0135f, 0.0135f, 0.0135f));
        const Vec3 troch(0.0820f, -0.0080f, 0.5170f);
        shaft({{hip_, 0.0095f, 0.0095f}, {troch + Vec3(-0.006f, 0, -0.006f), 0.0105f, 0.0105f}}, 0.006f);
        lump(troch, Vec3(0.0090f, 0.0110f, 0.0150f), 0.008f);
        shaft({{troch + Vec3(-0.005f, 0.001f, -0.008f), 0.0105f, 0.0105f}, {Vec3(0.0700f, 0.0070f, 0.4300f), 0.0084f, 0.0084f}, {Vec3(0.0560f, 0.0080f, 0.3500f), 0.0084f, 0.0084f}, {Vec3(0.0480f, 0.0010f, 0.3020f), 0.0170f, 0.0110f}}, 0.006f);
        lump(knee_ + Vec3(-0.0125f, -0.0060f, 0.0100f), Vec3(0.0100f, 0.0170f, 0.0120f), 0.008f);
        lump(knee_ + Vec3(0.0125f, -0.0060f, 0.0100f), Vec3(0.0095f, 0.0165f, 0.0120f), 0.008f);
        addBone("patella", "femur", "leg", knee_ + Vec3(0, 0.0200f, 0.0120f));
        lump(knee_ + Vec3(0.001f, 0.0195f, 0.0130f), Vec3(0.0110f, 0.0052f, 0.0120f));
        addBone("tibia", "femur", "leg", knee_);
        shaft({{knee_ + Vec3(0, -0.0040f, -0.0060f), 0.0215f, 0.0150f}, {knee_ + Vec3(-0.001f, 0.0010f, -0.0280f), 0.0125f, 0.0125f}, {Vec3(0.0430f, 0.0020f, 0.1600f), 0.0082f, 0.0092f}, {Vec3(0.0430f, -0.0080f, 0.0750f), 0.0082f, 0.0082f}, {ankle_ + Vec3(-0.002f, 0.002f, 0.006f), 0.0110f, 0.0105f}}, 0.006f);
        lump(ankle_ + Vec3(-0.0112f, 0.0010f, 0.0040f), Vec3(0.0046f, 0.0075f, 0.0100f), 0.005f);
        shaft({{knee_ + Vec3(-0.002f, 0.0130f, -0.0220f), 0.0060f, 0.0050f}, {Vec3(0.0425f, 0.0100f, 0.2100f), 0.0040f, 0.0040f}}, 0.006f);
        addBone("fibula", "tibia", "leg", knee_ + Vec3(0.0195f, -0.0140f, -0.0170f));
        shaft({{knee_ + Vec3(0.0190f, -0.0140f, -0.0160f), 0.0062f, 0.0062f}, {Vec3(0.0600f, -0.0130f, 0.1600f), 0.0038f, 0.0038f}, {ankle_ + Vec3(0.0132f, -0.0040f, 0.0050f), 0.0048f, 0.0058f}, {ankle_ + Vec3(0.0130f, -0.0040f, -0.0060f), 0.0044f, 0.0052f}});
    }

    static Vec3 outward(float across, float forward, float up) {
        const float c = std::cos(0.12f), s = std::sin(0.12f);
        return Vec3(0.0450f + across * c + forward * s, -0.0140f + forward * c - across * s, up);
    }
    static Vec3 toeRoot(int i) {
        const float x[5] = {-0.0165f, -0.0040f, 0.0060f, 0.0150f, 0.0232f}, y[5] = {0.0800f, 0.0830f, 0.0790f, 0.0725f, 0.0640f};
        return outward(x[i], y[i], 0.0085f);
    }

    void buildFoot() {
        describing(BodyPart::FOOT);
        addBone("heel", "tibia", "foot", ankle_);
        lump(outward(0.0f, 0.0060f, 0.0310f), Vec3(0.0120f, 0.0170f, 0.0095f), 0.006f);
        shaft({{outward(0.0f, 0.0060f, 0.0230f), 0.0100f, 0.0090f}, {outward(-0.001f, -0.0140f, 0.0190f), 0.0098f, 0.0115f}, {outward(-0.001f, -0.0250f, 0.0165f), 0.0100f, 0.0110f}}, 0.006f, Vec3::UnitZ());
        lump(outward(-0.0040f, 0.0290f, 0.0290f), Vec3(0.0150f, 0.0120f, 0.0095f), 0.008f);
        lump(outward(0.0100f, 0.0270f, 0.0200f), Vec3(0.0100f, 0.0130f, 0.0075f), 0.008f);
        const char* toes[5] = {"toe1", "toe2", "toe3", "toe4", "toe5"};
        const float length[5] = {0.0300f, 0.0260f, 0.0230f, 0.0200f, 0.0175f}, r[5] = {0.0056f, 0.0034f, 0.0032f, 0.0030f, 0.0030f};
        for (int i = 0; i < 5; ++i) {
            const Vec3 root = toeRoot(i), start = outward(-0.0100f + 0.0070f * float(i), 0.0370f - 0.0020f * float(i), 0.0280f - 0.0030f * float(i));
            addBone(std::string(toes[i]) + " foot", "heel", "foot", start);
            shaft({{start, r[i] * 1.15f, r[i] * 1.15f}, {0.5f * (start + root) + Vec3(0, 0, 0.002f), r[i] * 0.85f, r[i] * 0.85f}, {root, r[i] * 1.2f, r[i] * 1.2f}});
            addBone(std::string(toes[i]) + " 1", std::string(toes[i]) + " foot", toes[i], root);
            const Vec3 fwd = (outward(i == 0 ? 0.10f : -0.05f, 1.0f, 0.0f) - outward(0, 0, 0)).normalized();
            const Vec3 middle = root + fwd * (0.55f * length[i]) + Vec3(0, 0, i == 0 ? 0.0f : 0.0018f), tip = root + fwd * (length[i] - r[i]) + Vec3(0, 0, i == 0 ? -0.0010f : -0.0032f);
            shaft({{root, r[i] * 1.1f, r[i] * 1.1f}, {middle, r[i] * 0.9f, r[i] * 0.9f}, {tip, r[i] * 1.0f, r[i] * 0.85f}}, 0.002f, Vec3::UnitZ());
            addFat("toe pad", toes[i], tip, Vec3::Constant(0.006f), 0.0010f);
        }
    }

    void buildTrunkMuscles() {
        const Vec3 fwd = Vec3::UnitY(), back = -Vec3::UnitY(), left = Vec3::UnitX();
        const Vec3 arm = (elbow_ - shoulder_).normalized();
        addMuscle("pectoralis major", "sternum", "humerus", "trunk",
                  fan(Vec3(0.050f, 0.0190f, 0.8160f), Vec3(0.0110f, 0.0480f, 0.7270f), Vec3(0.0760f, 0.0220f, 0.7960f), Vec3(0.0620f, 0.0430f, 0.7440f),
                      shoulder_ + arm * 0.046f + Vec3(0.004f, 0.009f, 0), shoulder_ + arm * 0.026f + Vec3(0.004f, 0.009f, 0), 7, 0.0135f, 0.0062f, Vec3(0.4f, 0.9f, 0.0f)));
        addMuscle("latissimus dorsi", "lumbar", "humerus", "trunk",
                  around(fan(Vec3(0.008f, -0.0600f, 0.7200f), Vec3(0.0480f, -0.0400f, 0.5930f), Vec3(0.0680f, -0.0540f, 0.7280f), Vec3(0.0830f, -0.0180f, 0.6700f),
                      shoulder_ + arm * 0.026f + Vec3(-0.006f, 0.004f, 0), shoulder_ + arm * 0.040f + Vec3(-0.006f, 0.002f, 0), 7, 0.0180f, 0.0044f, back)));
        addMuscle("trapezius upper", "cervical", "clavicle", "trunk",
                  fan(Vec3(0.004f, -0.0340f, 0.8850f), Vec3(0.004f, -0.0480f, 0.8350f), Vec3(0.0340f, -0.0230f, 0.8460f), Vec3(0.0400f, -0.0430f, 0.8300f),
                      Vec3(0.0800f, -0.0060f, 0.8250f), Vec3(0.0900f, -0.0240f, 0.8230f), 5, 0.0090f, 0.0070f, Vec3(0.2f, -0.6f, 0.8f)));
        addMuscle("trapezius lower", "thorax", "scapula", "trunk",
                  fan(Vec3(0.004f, -0.0520f, 0.8250f), Vec3(0.004f, -0.0600f, 0.6900f), Vec3(0.0360f, -0.0580f, 0.8150f), Vec3(0.0260f, -0.0620f, 0.7480f),
                      Vec3(0.0850f, -0.0360f, 0.8180f), Vec3(0.0440f, -0.0560f, 0.8000f), 6, 0.0110f, 0.0040f, back));
        addMuscle("infraspinatus", "scapula", "humerus", "trunk",
                  fan(Vec3(0.0440f, -0.0560f, 0.7860f), Vec3(0.0580f, -0.0590f, 0.7280f), Vec3(0.0720f, -0.0560f, 0.7880f), Vec3(0.0780f, -0.0500f, 0.7600f),
                      Vec3(0.1080f, -0.0220f, 0.8000f), Vec3(0.1080f, -0.0230f, 0.7880f), 4, 0.0095f, 0.0072f, back));
        addMuscle("serratus", "ribs", "scapula", "trunk",
                  fan(Vec3(0.0700f, 0.0200f, 0.7560f), Vec3(0.0800f, 0.0080f, 0.6760f), Vec3(0.0790f, -0.0100f, 0.7640f), Vec3(0.0840f, -0.0140f, 0.7060f),
                      Vec3(0.0660f, -0.0420f, 0.7900f), Vec3(0.0620f, -0.0500f, 0.7280f), 5, 0.0080f, 0.0042f, left));
        M spine = fan(Vec3(0.0160f, -0.0450f, 0.5500f), Vec3(0.0310f, -0.0420f, 0.5600f), Vec3(0.0160f, -0.0480f, 0.6300f), Vec3(0.0330f, -0.0450f, 0.6400f),
                      Vec3(0.0130f, -0.0590f, 0.7600f), Vec3(0.0300f, -0.0590f, 0.7500f), 2, 0.0120f, 0.0120f, back);
        spine.belly = 0.3f;
        addMuscle("erector spinae", "pelvis", "thorax", "trunk", spine);
        M deep = bentRound(Vec3(0.0070f, -0.0380f, 0.5600f), Vec3(0.0075f, -0.0470f, 0.7200f), Vec3(0.0060f, -0.0330f, 0.8600f), 0.0100f);
        deep.tendon = 0.8f;
        addMuscle("multifidus", "pelvis", "cervical", "trunk", deep);
        addMuscle("rectus abdominis", "pelvis", "ribs", "trunk",
                  fan(Vec3(0.0060f, 0.0360f, 0.5120f), Vec3(0.0160f, 0.0330f, 0.5160f), Vec3(0.0100f, 0.0560f, 0.6100f), Vec3(0.0340f, 0.0500f, 0.6120f),
                      Vec3(0.0100f, 0.0490f, 0.7180f), Vec3(0.0370f, 0.0420f, 0.7080f), 4, 0.0125f, 0.0046f, fwd));
        addMuscle("oblique front", "ribs", "pelvis", "trunk",
                  around(fan(Vec3(0.0480f, 0.0500f, 0.7260f), Vec3(0.0805f, 0.0200f, 0.7160f), Vec3(0.0520f, 0.0440f, 0.6300f), Vec3(0.0745f, 0.0180f, 0.6300f),
                      Vec3(0.0400f, 0.0270f, 0.5400f), Vec3(0.0660f, 0.0200f, 0.5750f), 4, 0.0145f, 0.0050f, left)));
        addMuscle("oblique side", "ribs", "pelvis", "trunk",
                  around(fan(Vec3(0.0840f, 0.0140f, 0.7100f), Vec3(0.0815f, -0.0200f, 0.6900f), Vec3(0.0765f, 0.0110f, 0.6300f), Vec3(0.0740f, -0.0220f, 0.6300f),
                      Vec3(0.0680f, 0.0140f, 0.5880f), Vec3(0.0620f, -0.0220f, 0.5900f), 4, 0.0135f, 0.0050f, left)));
    }

    void buildNeckAndFaceMuscles() {
        const Vec3 fwd = Vec3::UnitY(), left = Vec3::UnitX();
        addMuscle("sternocleidomastoid", "sternum", "skull", "head", bentRound(Vec3(0.0080f, 0.0220f, 0.8180f), Vec3(0.0195f, 0.0060f, 0.8600f), Vec3(0.0295f, -0.0150f, 0.9080f), 0.0062f, 0.5f));
        addMuscle("splenius", "thorax", "skull", "head", bentRound(Vec3(0.0100f, -0.0420f, 0.8150f), Vec3(0.0150f, -0.0270f, 0.8650f), Vec3(0.0190f, -0.0350f, 0.9150f), 0.0118f, 0.55f));
        addMuscle("scalenes", "ribs", "cervical", "head", round(Vec3(0.0210f, -0.0080f, 0.8180f), Vec3(0.0120f, -0.0060f, 0.8860f), 0.0085f, 0.4f));
        addMuscle("masseter", "skull", "jaw", "head", fan(Vec3(0.0280f, 0.0220f, 0.9210f), Vec3(0.0310f, 0.0080f, 0.9225f), Vec3(0.0270f, 0.0160f, 0.9040f), Vec3(0.0288f, 0.0070f, 0.9040f),
                      Vec3(0.0222f, 0.0100f, 0.8870f), Vec3(0.0242f, 0.0020f, 0.8900f), 3, 0.0062f, 0.0026f, left));
        addMuscle("temporalis", "skull", "jaw", "head", fan(Vec3(0.0330f, 0.0190f, 0.9560f), Vec3(0.0385f, -0.0220f, 0.9520f), Vec3(0.0345f, 0.0150f, 0.9400f), Vec3(0.0380f, -0.0020f, 0.9400f),
                      Vec3(0.0345f, 0.0120f, 0.9200f), Vec3(0.0355f, 0.0060f, 0.9200f), 5, 0.0060f, 0.0030f, left));
        addMuscle("zygomaticus", "skull", "jaw", "head", bentRound(Vec3(0.0285f, 0.0320f, 0.9210f), Vec3(0.0225f, 0.0375f, 0.9090f), Vec3(0.0140f, 0.0400f, 0.8980f), 0.0036f, 0.4f));
        addMuscle("buccinator", "skull", "jaw", "head", fan(Vec3(0.0260f, 0.0170f, 0.9060f), Vec3(0.0250f, 0.0180f, 0.8930f), Vec3(0.0220f, 0.0290f, 0.9050f), Vec3(0.0210f, 0.0290f, 0.8940f),
                      Vec3(0.0130f, 0.0380f, 0.9000f), Vec3(0.0130f, 0.0380f, 0.8950f), 3, 0.0050f, 0.0034f, Vec3(0.7f, 0.7f, 0)));
        addMuscle("orbicularis oris", "skull", "jaw", "head", fan(Vec3(0.0135f, 0.0392f, 0.9010f), Vec3(0.0130f, 0.0390f, 0.8890f), Vec3(0.0075f, 0.0428f, 0.9040f), Vec3(0.0075f, 0.0418f, 0.8870f),
                      Vec3(0.0f, 0.0442f, 0.9045f), Vec3(0.0f, 0.0432f, 0.8865f), 5, 0.0036f, 0.0028f, fwd));
        addMuscle("mentalis", "jaw", "jaw", "head", round(Vec3(0.0050f, 0.0395f, 0.8870f), Vec3(0.0050f, 0.0430f, 0.8770f), 0.0040f, 0.7f));
        addMuscle("orbicularis oculi", "skull", "skull", "head", fan(Vec3(0.0070f, 0.0420f, 0.9330f), Vec3(0.0070f, 0.0420f, 0.9310f), Vec3(0.0180f, 0.0400f, 0.9460f), Vec3(0.0190f, 0.0390f, 0.9235f),
                      Vec3(0.0300f, 0.0300f, 0.9370f), Vec3(0.0300f, 0.0300f, 0.9350f), 2, 0.0022f, 0.0022f, fwd));
    }

    void buildArmMuscles() {
        const Vec3 down = (elbow_ - shoulder_).normalized(), low = (wrist_ - elbow_).normalized();
        const Vec3 tuber = shoulder_ + down * 0.080f + Vec3(0.005f, 0.002f, 0);
        const Vec3 left = Vec3::UnitX();
        addMuscle("deltoid front", "clavicle", "humerus", "arm", fan(Vec3(0.0700f, 0.0020f, 0.8200f), Vec3(0.0940f, -0.0070f, 0.8210f), Vec3(0.0980f, 0.0100f, 0.7880f), Vec3(0.1100f, 0.0040f, 0.7900f), tuber, tuber, 3, 0.0115f, 0.0080f, Vec3(0.6f, 0.8f, 0)));
        addMuscle("deltoid middle", "scapula", "humerus", "arm", fan(Vec3(0.0990f, -0.0100f, 0.8220f), Vec3(0.0990f, -0.0230f, 0.8210f), Vec3(0.1150f, -0.0040f, 0.7860f), Vec3(0.1140f, -0.0250f, 0.7860f), tuber, tuber, 3, 0.0115f, 0.0080f, left));
        addMuscle("deltoid back", "scapula", "humerus", "arm", fan(Vec3(0.0920f, -0.0320f, 0.8180f), Vec3(0.0600f, -0.0520f, 0.8060f), Vec3(0.1090f, -0.0390f, 0.7840f), Vec3(0.0950f, -0.0470f, 0.7800f), tuber, tuber, 3, 0.0105f, 0.0080f, Vec3(0.4f, -0.9f, 0)));
        addMuscle("biceps long", "scapula", "radius", "arm", bentRound(shoulder_ + Vec3(0.006f, 0.012f, 0.004f), shoulder_ + down * 0.100f + Vec3(0.0050f, 0.0170f, 0), elbow_ + low * 0.022f + Vec3(0.004f, 0.007f, 0), 0.0122f, 0.58f));
        addMuscle("biceps short", "scapula", "radius", "arm", bentRound(Vec3(0.0850f, 0.0000f, 0.8060f), shoulder_ + down * 0.100f + Vec3(-0.0070f, 0.0150f, 0), elbow_ + low * 0.022f + Vec3(0.004f, 0.007f, 0), 0.0112f, 0.58f));
        addMuscle("brachialis", "humerus", "ulna", "arm", bentRound(shoulder_ + down * 0.088f + Vec3(0.002f, 0.004f, 0), shoulder_ + down * 0.135f + Vec3(0.0020f, 0.0090f, 0), elbow_ + low * 0.018f + Vec3(-0.002f, 0.004f, 0), 0.0125f, 0.5f));
        const Vec3 olecranon = elbow_ + Vec3(-0.002f, -0.0125f, 0.008f);
        addMuscle("triceps long", "scapula", "ulna", "arm", bentRound(Vec3(0.0860f, -0.0270f, 0.7870f), shoulder_ + down * 0.085f + Vec3(-0.0080f, -0.0200f, 0), olecranon, 0.0125f, 0.45f));
        addMuscle("triceps lateral", "humerus", "ulna", "arm", bentRound(shoulder_ + down * 0.030f + Vec3(0.006f, -0.009f, 0), shoulder_ + down * 0.090f + Vec3(0.0080f, -0.0175f, 0), olecranon, 0.0118f, 0.42f));
        addMuscle("triceps medial", "humerus", "ulna", "arm", round(shoulder_ + down * 0.080f + Vec3(-0.002f, -0.008f, 0), olecranon, 0.0110f, 0.6f));
        const Vec3 inner = elbow_ + Vec3(-0.0140f, 0.0000f, 0.0050f), outer = elbow_ + Vec3(0.0110f, -0.0010f, 0.0080f);
        addMuscle("brachioradialis", "humerus", "radius", "arm", bentRound(outer + Vec3(0.0f, 0.0040f, 0.0300f), elbow_ + low * 0.040f + Vec3(0.0100f, 0.0145f, 0), wrist_ + Vec3(0.0020f, 0.0120f, 0.0120f), 0.0100f, 0.36f));
        addMuscle("wrist flexors", "humerus", "carpals", "arm", fan(inner, inner + Vec3(0, -0.006f, 0), elbow_ + low * 0.050f + Vec3(-0.0110f, 0.0110f, 0), elbow_ + low * 0.050f + Vec3(-0.0110f, -0.0080f, 0),
                      wrist_ + Vec3(-0.0040f, 0.0060f, 0), wrist_ + Vec3(-0.0040f, -0.0080f, 0), 3, 0.0105f, 0.0105f, left));
        addMuscle("wrist extensors", "humerus", "carpals", "arm", fan(outer + Vec3(0, 0.004f, 0), outer + Vec3(0, -0.006f, 0), elbow_ + low * 0.050f + Vec3(0.0110f, 0.0060f, 0), elbow_ + low * 0.050f + Vec3(0.0080f, -0.0120f, 0),
                      wrist_ + Vec3(0.0060f, 0.0070f, 0), wrist_ + Vec3(0.0060f, -0.0080f, 0), 3, 0.0098f, 0.0098f, left));
        muscles.back().tendonEnd = muscles[muscles.size() - 2].tendonEnd = 0.38f;
        const Vec3 palm = wrist_ + handDown_ * 0.010f + handIn_ * 0.0050f;
        addMuscle("thenar", "carpals", "thumb 1", "hand", bentRound(palm + handAcross_ * 0.006f, wrist_ + handDown_ * 0.0220f + handAcross_ * 0.0150f + handIn_ * 0.0085f, thumbRoot() + handIn_ * 0.001f, 0.0088f, 0.5f));
        addMuscle("hypothenar", "carpals", "little 1", "hand", bentRound(palm - handAcross_ * 0.0080f, wrist_ + handDown_ * 0.0280f - handAcross_ * 0.0155f + handIn_ * 0.0045f, fingerRoot(4) + handIn_ * 0.0020f, 0.0074f, 0.45f));
        addMuscle("interossei", "carpals", "middle 1", "hand", fan(palm + handAcross_ * 0.0080f, palm - handAcross_ * 0.0080f, wrist_ + handDown_ * 0.0340f + handAcross_ * 0.0130f + handIn_ * 0.001f, wrist_ + handDown_ * 0.0340f - handAcross_ * 0.0120f + handIn_ * 0.001f,
                      fingerRoot(1), fingerRoot(4), 5, 0.0052f, 0.0056f, handIn_));
    }

    void buildLegMuscles() {
        const Vec3 fwd = Vec3::UnitY(), back = -Vec3::UnitY(), left = Vec3::UnitX();
        const Vec3 cap = knee_ + Vec3(0.001f, 0.0190f, 0.0200f);
        addMuscle("gluteus maximus", "pelvis", "femur", "leg", fan(Vec3(0.0280f, -0.0460f, 0.5760f), Vec3(0.0100f, -0.0480f, 0.5020f), Vec3(0.0660f, -0.0500f, 0.5400f), Vec3(0.0460f, -0.0540f, 0.4900f),
                      Vec3(0.0880f, -0.0160f, 0.5060f), Vec3(0.0760f, -0.0100f, 0.4480f), 6, 0.0150f, 0.0150f, back));
        addMuscle("gluteus medius", "pelvis", "femur", "leg", fan(Vec3(0.0700f, 0.0220f, 0.5800f), Vec3(0.0480f, -0.0340f, 0.5880f), Vec3(0.0850f, 0.0100f, 0.5560f), Vec3(0.0770f, -0.0280f, 0.5600f),
                      Vec3(0.0870f, -0.0020f, 0.5260f), Vec3(0.0870f, -0.0120f, 0.5260f), 5, 0.0125f, 0.0090f, left));
        addMuscle("tensor fasciae latae", "pelvis", "tibia", "leg", bentRound(Vec3(0.0730f, 0.0240f, 0.5700f), Vec3(0.0830f, 0.0060f, 0.4300f), Vec3(0.0660f, 0.0000f, 0.2850f), 0.0080f, 0.18f));
        addMuscle("rectus femoris", "pelvis", "patella", "leg", bentRound(Vec3(0.0600f, 0.0230f, 0.5480f), Vec3(0.0600f, 0.0330f, 0.4300f), cap, 0.0165f, 0.42f));
        addMuscle("vastus lateralis", "femur", "patella", "leg", fan(Vec3(0.0830f, 0.0040f, 0.4980f), Vec3(0.0800f, -0.0080f, 0.4600f), Vec3(0.0760f, 0.0180f, 0.4050f), Vec3(0.0770f, 0.0040f, 0.3850f), cap + Vec3(0.009f, -0.002f, 0.004f), cap + Vec3(0.012f, -0.005f, 0), 2, 0.0165f, 0.0165f, left));
        M medial = bentRound(Vec3(0.0560f, 0.0060f, 0.4780f), Vec3(0.0420f, 0.0190f, 0.3700f), cap + Vec3(-0.0100f, -0.0030f, -0.0020f), 0.0170f, 0.66f);
        addMuscle("vastus medialis", "femur", "patella", "leg", medial);
        addMuscle("vastus intermedius", "femur", "patella", "leg", bentRound(Vec3(0.0700f, 0.0120f, 0.4800f), Vec3(0.0610f, 0.0190f, 0.3900f), cap, 0.0150f, 0.5f));
        addMuscle("patellar tendon", "patella", "tibia", "leg", round(knee_ + Vec3(0.001f, 0.0200f, 0.0060f), knee_ + Vec3(-0.001f, 0.0150f, -0.0240f), 0.0048f, 0.5f));
        addMuscle("adductors", "pelvis", "femur", "leg", fan(Vec3(0.0140f, 0.0240f, 0.5060f), Vec3(0.0260f, -0.0140f, 0.4840f), Vec3(0.0320f, 0.0110f, 0.4500f), Vec3(0.0340f, -0.0100f, 0.4280f),
                      Vec3(0.0610f, 0.0010f, 0.4200f), Vec3(0.0420f, -0.0040f, 0.3100f), 5, 0.0140f, 0.0140f, left));
        addMuscle("gracilis", "pelvis", "tibia", "leg", bentRound(Vec3(0.0100f, 0.0180f, 0.4960f), Vec3(0.0270f, -0.0060f, 0.3900f), Vec3(0.0310f, -0.0060f, 0.2700f), 0.0085f, 0.25f));
        addMuscle("sartorius", "pelvis", "tibia", "leg", bentRound(Vec3(0.0690f, 0.0290f, 0.5600f), Vec3(0.0400f, 0.0300f, 0.4200f), Vec3(0.0300f, 0.0010f, 0.2720f), 0.0068f, 0.4f));
        addMuscle("biceps femoris", "pelvis", "fibula", "leg", bentRound(Vec3(0.0360f, -0.0270f, 0.4850f), Vec3(0.0640f, -0.0330f, 0.3850f), Vec3(0.0640f, -0.0140f, 0.2740f), 0.0165f, 0.42f));
        addMuscle("semitendinosus", "pelvis", "tibia", "leg", bentRound(Vec3(0.0330f, -0.0280f, 0.4850f), Vec3(0.0420f, -0.0360f, 0.3900f), Vec3(0.0320f, -0.0110f, 0.2660f), 0.0155f, 0.40f));
        addMuscle("semimembranosus", "pelvis", "tibia", "leg", bentRound(Vec3(0.0330f, -0.0240f, 0.4850f), Vec3(0.0380f, -0.0240f, 0.3700f), Vec3(0.0320f, -0.0140f, 0.2740f), 0.0150f, 0.60f));
        const Vec3 achilles = outward(-0.0005f, -0.0275f, 0.0280f);
        addMuscle("gastrocnemius inner", "femur", "heel", "leg", bentRound(knee_ + Vec3(-0.0120f, -0.0200f, 0.0140f), Vec3(0.0360f, -0.0400f, 0.1850f), achilles, 0.0162f, 0.32f));
        addMuscle("gastrocnemius outer", "femur", "heel", "leg", bentRound(knee_ + Vec3(0.0120f, -0.0190f, 0.0140f), Vec3(0.0560f, -0.0370f, 0.1900f), achilles, 0.0150f, 0.30f));
        M soleus = fan(Vec3(0.0400f, -0.0100f, 0.2450f), Vec3(0.0600f, -0.0140f, 0.2500f), Vec3(0.0360f, -0.0240f, 0.1550f), Vec3(0.0590f, -0.0230f, 0.1550f), achilles, achilles, 2, 0.0140f, 0.0125f, back);
        soleus.tendon = 0.3f;
        addMuscle("soleus", "tibia", "heel", "leg", soleus);
        addMuscle("tibialis anterior", "tibia", "heel", "leg", bentRound(knee_ + Vec3(0.0110f, 0.0040f, -0.0200f), Vec3(0.0510f, 0.0080f, 0.1700f), outward(-0.0120f, 0.0300f, 0.0330f), 0.0105f, 0.30f));
        addMuscle("toe extensors", "fibula", "toe3 1", "leg", bentRound(knee_ + Vec3(0.0180f, -0.0040f, -0.0240f), Vec3(0.0590f, 0.0010f, 0.1600f), outward(0.0020f, 0.0260f, 0.0370f), 0.0080f, 0.35f));
        addMuscle("peroneals", "fibula", "heel", "leg", bentRound(knee_ + Vec3(0.0220f, -0.0120f, -0.0240f), Vec3(0.0660f, -0.0120f, 0.1650f), ankle_ + Vec3(0.0165f, -0.0120f, 0.0060f), 0.0082f, 0.30f));
        addMuscle("deep calf", "tibia", "heel", "leg", round(Vec3(0.0480f, -0.0100f, 0.2300f), ankle_ + Vec3(-0.0100f, -0.0120f, 0.0060f), 0.0110f, 0.4f));
        addMuscle("foot arch inner", "heel", "toe1 1", "foot", bentRound(outward(-0.0060f, -0.0150f, 0.0130f), outward(-0.0165f, 0.0250f, 0.0175f), toeRoot(0) + Vec3(-0.001f, 0, 0), 0.0078f, 0.4f));
        addMuscle("foot arch outer", "heel", "toe5 1", "foot", bentRound(outward(0.0060f, -0.0150f, 0.0110f), outward(0.0190f, 0.0220f, 0.0100f), toeRoot(4), 0.0074f, 0.4f));
        addMuscle("short toe benders", "heel", "toe3 1", "foot", fan(outward(-0.0040f, -0.0120f, 0.0110f), outward(0.0040f, -0.0120f, 0.0110f), outward(-0.0060f, 0.0300f, 0.0150f), outward(0.0110f, 0.0280f, 0.0120f), toeRoot(1), toeRoot(3), 3, 0.0085f, 0.0065f, Vec3::UnitZ()));
    }

    void buildOrgans() {
        addOrgan("lung", "trunk", Vec3(0.0280f, -0.0030f, 0.7450f), Vec3(0.0555f, 0.0560f, 0.0740f), 0.020f);
        addOrgan("liver", "trunk", Vec3(0.0f, -0.0010f, 0.6720f), Vec3(0.0840f, 0.0560f, 0.0680f), 0.020f);
        addOrgan("gut", "trunk", Vec3(0.0f, 0.0060f, 0.5980f), Vec3(0.0680f, 0.0460f, 0.0560f), 0.020f);
        organs.back().feature = Feature::GUT;
        addOrgan("bladder", "trunk", Vec3(0.0f, 0.0020f, 0.5350f), Vec3(0.0520f, 0.0340f, 0.0360f), 0.020f);
        addOrgan("bowel", "trunk", Vec3(0.0f, 0.0080f, 0.5020f), Vec3(0.0420f, 0.0290f, 0.0260f), 0.022f);
        addOrgan("windpipe", "head", {{Vec3(0, 0.0120f, 0.8150f), 0.0100f, 0.0100f}, {Vec3(0, 0.0120f, 0.8420f), 0.0115f, 0.0115f}, {Vec3(0, 0.0140f, 0.8650f), 0.0110f, 0.0110f}, {Vec3(0, 0.0120f, 0.8800f), 0.0120f, 0.0100f}}, 0.010f);
        addOrgan("knee capsule", "leg", knee_ + Vec3(0.0f, 0.0060f, 0.0000f), Vec3(0.0225f, 0.0165f, 0.0300f), 0.012f);
        addOrgan("chin pad", "head", Vec3(0.0f, 0.0335f, 0.8840f), Vec3(0.0150f, 0.0108f, 0.0080f), 0.008f);
        addOrgan("floor of the mouth", "head", Vec3(0.0f, 0.0130f, 0.8900f), Vec3(0.0230f, 0.0250f, 0.0120f), 0.008f);
        addOrgan("tongue", "head", Vec3(0.0f, 0.0130f, 0.9040f), Vec3(0.0220f, 0.0220f, 0.0140f), 0.008f);
    }

    void buildFat() {
        addFat("belly", "trunk", Vec3(0.0f, 0.0500f, 0.5800f), Vec3(0.0600f, 0.0500f, 0.0480f), 0.0062f, FatKind::BELLY);
        addFat("flank", "trunk", Vec3(0.0720f, -0.0100f, 0.6050f), Vec3(0.0350f, 0.0450f, 0.0300f), 0.0050f, FatKind::BELLY);
        addFat("chest", "trunk", Vec3(0.0420f, 0.0450f, 0.7420f), Vec3(0.0340f, 0.0300f, 0.0300f), 0.0030f, FatKind::CHEST);
        addFat("seat", "leg", Vec3(0.0480f, -0.0560f, 0.5080f), Vec3(0.0480f, 0.0420f, 0.0460f), 0.0060f, FatKind::HIP);
        addFat("hip", "leg", Vec3(0.0850f, -0.0050f, 0.4900f), Vec3(0.0280f, 0.0400f, 0.0500f), 0.0036f, FatKind::HIP);
        addFat("inner thigh", "leg", Vec3(0.0300f, 0.0000f, 0.4500f), Vec3(0.0300f, 0.0350f, 0.0450f), 0.0030f);
        addFat("shin", "leg", Vec3(0.0460f, 0.0000f, 0.1000f), Vec3(0.0600f, 0.0600f, 0.0850f), -0.0036f);
        addFat("upper arm", "arm", Vec3(0.1100f, -0.0350f, 0.7200f), Vec3(0.0300f, 0.0250f, 0.0450f), 0.0018f);
        addFat("forearm", "arm", Vec3(0.1370f, 0.0f, 0.4950f), Vec3(0.0400f, 0.0400f, 0.0600f), -0.0026f);
        addFat("cheek", "head", Vec3(0.0210f, 0.0330f, 0.9080f), Vec3(0.0140f, 0.0140f, 0.0140f), 0.0032f, FatKind::FACE);
        addFat("chin", "head", Vec3(0.0f, 0.0460f, 0.8800f), Vec3(0.0130f, 0.0120f, 0.0050f), 0.0020f);
        addFat("under the chin", "head", Vec3(0.0f, 0.0200f, 0.8720f), Vec3(0.0220f, 0.0200f, 0.0120f), 0.0020f, FatKind::FACE);
        addLeanSpot("eyelids", "head", Vec3(0.0180f, 0.0400f, 0.9348f), Vec3(0.0150f, 0.0200f, 0.0110f));
        addLeanSpot("nose", "head", Vec3(0.0f, 0.0480f, 0.9160f), Vec3(0.0120f, 0.0200f, 0.0150f));
        addLeanSpot("lips", "head", Vec3(0.0f, 0.0470f, 0.8970f), Vec3(0.0180f, 0.0160f, 0.0085f));
        addFat("neck", "head", Vec3(0.0f, -0.0050f, 0.8450f), Vec3(0.0450f, 0.0450f, 0.0250f), 0.0004f);
        addFat("heel", "foot", outward(0.0f, -0.0200f, 0.0060f), Vec3(0.0180f, 0.0200f, 0.0120f), 0.0040f);
        addFat("ball of the foot", "foot", outward(0.0f, 0.0720f, 0.0040f), Vec3(0.0300f, 0.0180f, 0.0080f), 0.0030f);
        addFat("palm", "hand", wrist_ + handDown_ * 0.0350f + handIn_ * 0.0080f, Vec3(0.0140f, 0.0200f, 0.0200f), 0.0012f);
    }

    void buildFaceDetails() {
        const Vec3 fwd = Vec3::UnitY();
        addCartilage("head", sweepPiece({{Vec3(0, 0.0445f, 0.9320f), 0.0036f, 0.0034f}, {Vec3(0, 0.0510f, 0.9200f), 0.0040f, 0.0040f}, {Vec3(0, 0.0560f, 0.9125f), 0.0050f, 0.0046f}}, 0.0070f, fwd), Feature::NOSE);
        addCartilage("head", sweepPiece({{Vec3(0.0010f, 0.0545f, 0.9110f), 0.0030f, 0.0030f}, {Vec3(0.0062f, 0.0500f, 0.9108f), 0.0034f, 0.0034f}, {Vec3(0.0078f, 0.0440f, 0.9110f), 0.0026f, 0.0026f}}, 0.0040f, fwd), Feature::NOSE);
        addCartilage("head", blobPiece(Vec3(0.0034f, 0.0500f, 0.9068f), Vec3(0.0021f, 0.0036f, 0.0030f), 0.0014f, Mat3::Identity(), true), Feature::NOSE);
        addCartilage("head", blobPiece(Vec3(0, 0.0205f, 0.8560f), Vec3(0.0070f, 0.0055f, 0.0080f), 0.0080f));
        noseRoot = Vec3(0.0f, 0.0420f, 0.9180f);
        buildEar();

        eye.present = true;
        eye.center = Vec3(0.0180f, 0.0362f, 0.9348f);
        eye.radius = 0.0070f;
        eye.gaze = Vec3(-0.02f, 1.0f, -0.03f).normalized();
        eye.lid = 0.0010f;
        eye.openWide = 0.0080f;
        eye.openUp = 0.0026f;
        eye.openDown = 0.0022f;
        eye.tilt = 0.0004f;
        eye.iris = 0.44f;
        eyeRegion = regionId("head");
    }

    void buildEar() {
        const Vec3 out = Vec3(1.0f, 0.35f, 0.0f).normalized();
        const Vec3 c(0.0390f, -0.0085f, 0.9270f);
        earRoot = c;
        const float y[8] = {0.0030f, 0.0042f, 0.0010f, -0.0050f, -0.0092f, -0.0088f, -0.0050f, -0.0010f};
        const float z[8] = {0.0010f, 0.0095f, 0.0150f, 0.0160f, 0.0105f, 0.0010f, -0.0085f, -0.0140f};
        std::vector<Knot> rim;
        for (int i = 0; i < 8; ++i) rim.push_back({c + Vec3(0.0010f + 0.0052f * ramp(0.002f, -0.009f, y[i]), y[i], z[i]), 0.0014f, 0.0014f});
        addCartilage("head", blobPiece(c + Vec3(0.0010f, -0.0030f, 0.0020f), Vec3(0.0016f, 0.0072f, 0.0135f), 0.0020f, turned(-22.0f, Vec3::UnitZ())), Feature::EAR);
        addCartilage("head", sweepPiece(rim, 0.0012f, out), Feature::EAR);
        addCartilage("head", sweepPiece({{c + Vec3(0.0030f, -0.0020f, 0.0110f), 0.0011f, 0.0011f}, {c + Vec3(0.0046f, -0.0056f, 0.0040f), 0.0012f, 0.0012f}, {c + Vec3(0.0026f, -0.0036f, -0.0070f), 0.0012f, 0.0012f}}, 0.0014f, out), Feature::EAR);
        addCartilage("head", blobPiece(c + Vec3(0.0018f, 0.0022f, -0.0020f), Vec3(0.0016f, 0.0018f, 0.0030f), 0.0016f), Feature::EAR);
        addCartilage("head", blobPiece(c + Vec3(0.0004f, -0.0012f, -0.0145f), Vec3(0.0020f, 0.0034f, 0.0042f), 0.0030f), Feature::EAR);
    }

    float finishSkin(const Vec3& p, float skin) const override {
        float d = skin;
        if (p.z() < 0.05f) d = -blend(-d, p.z(), 0.003f);
        if (d > 0.012f || p.y() < 0.0f) return d;
        const Vec3 q = atRest(skullId_, p);
        if (std::abs(q.z() - mouth_) > 0.02f || q.y() < 0.03f || q.x() > 0.03f) return d;
        const float size = dna.head.headSize;
        d = blend(d, size * std::min(lipUpper_.distance(q), lipLower_.distance(q)), 0.0028f * size);
        const float curve = 0.0008f * (q.x() / 0.0130f) * (q.x() / 0.0130f);
        const float line = std::max(std::abs(q.z() - mouth_ - curve) - 0.0003f, std::max(q.x() - 0.0142f, 0.0490f - 0.33f * q.x() - q.y()));
        return carve(d, size * line, 0.0012f * size);
    }

    Sweep lipUpper_ = Sweep({{Vec3(0.0f, 0.0508f, 0.9000f), 0.0024f, 0.0026f}, {Vec3(0.0040f, 0.0506f, 0.9006f), 0.0025f, 0.0025f}, {Vec3(0.0090f, 0.0492f, 0.8996f), 0.0019f, 0.0022f}, {Vec3(0.0138f, 0.0470f, 0.8984f), 0.0013f, 0.0015f}}, Vec3::UnitY(), 4);
    Sweep lipLower_ = Sweep({{Vec3(0.0f, 0.0506f, 0.8950f), 0.0031f, 0.0032f}, {Vec3(0.0065f, 0.0500f, 0.8952f), 0.0029f, 0.0030f}, {Vec3(0.0134f, 0.0468f, 0.8978f), 0.0013f, 0.0015f}}, Vec3::UnitY(), 4);

    Tissue skinDetail(const Vec3& point) const override {
        const Vec3 p = atRest(skullId_, point);
        const float across = p.x() / 0.0142f, up = (p.z() - mouth_ + 0.0004f) / 0.0056f;
        if (p.y() > 0.030f && across * across + up * up < 1.0f) return Tissue::LIPS;
        if (p.y() > 0.026f && p.x() > 0.0070f && p.x() < 0.0300f) {
            const float u = (p.x() - 0.0070f) / 0.0230f, at = 0.9475f + 0.0036f * std::sin(u * 2.4f);
            if (std::abs(p.z() - at) < 0.0020f - 0.0012f * u) return Tissue::BROW;
        }
        return Tissue::SKIN;
    }

    float hair(const Vec3& point, float skin) const override {
        const float length = dna.head.hairLength, size = dna.head.headSize;
        if (length < 0.05f || skin > 0.03f * std::max(1.0f, length)) return 1.0f;
        const Vec3 p = atRest(skullId_, point);
        const float extra = std::max(0.0f, length - 1.0f);
        if (p.z() < 0.895f - 0.065f * extra) return 1.0f;
        const float line = 0.9720f + 0.0050f * ramp(0.010f, 0.026f, p.x()) * ramp(0.010f, 0.026f, p.y())
                         - 0.0420f * ramp(0.026f, 0.008f, p.y()) + 0.0170f * ramp(0.004f, -0.003f, p.y()) * ramp(-0.024f, -0.018f, p.y())
                         - 0.0200f * ramp(-0.018f, -0.040f, p.y());
        const float thick = (0.0022f + 0.0055f * ramp(line, line + 0.035f, p.z())) * std::min(length, 1.3f);
        const float turn = std::atan2(p.x(), p.y() + 0.026f), out = std::hypot(p.x(), p.y() + 0.026f);
        const float wave = turn * 40.0f + 1.6f * std::sin(out * 190.0f + turn * 4.0f);
        const float locks = (0.0007f * std::sin(wave) + 0.0005f * std::sin(wave * 2.3f + 1.1f)) * ramp(0.002f, 0.020f, out);
        const Vec3 ear = (p - earRoot - Vec3(0.0070f, -0.0025f, 0.0040f)).cwiseQuotient(Vec3(0.0120f, 0.0150f, 0.0215f + 0.016f * dna.head.earPoint) * std::max(1.0f, dna.head.earSize));
        float d = carve(carve(skin - (thick + locks) * size, (p.z() - line) * size, 0.004f * size), (ear.norm() - 1.0f) * 0.012f * size, 0.003f * size);
        if (extra > 0.0f) {
            const Vec3 radii(0.0455f, 0.0330f, 0.0480f + 0.026f * extra);
            const float hanging = ellipsoid(p - Vec3(0.0f, -0.0330f, 0.9350f - 0.024f * extra), radii) - locks;
            d = blend(d, size * std::max(hanging, p.y() + 0.0180f), 0.006f * size);
        }
        return d;
    }

    float clothes(const Vec3& p, const SkinParts& skin) const override {
        if (skin.all > 0.02f) return skin.all - 0.012f;
        const float body = skin.body, arm = skin.limb;
        const Vec3 chest = atRest(chestId_, p), hips = atRest(pelvisId_, p), thigh = atRest(femurId_, p), upper = atRest(humerusId_, p);
        const Vec3 collar = (chest - Vec3(0.0f, 0.004f, 0.862f)).cwiseQuotient(Vec3(0.0470f, 0.0530f, 0.0400f));
        const float neckline = -blend((collar.norm() - 1.0f) * 0.045f, 0.845f - 0.45f * chest.y() + 0.010f * std::max(0.0f, dna.tissue.fat - 1.0f) - chest.z(), 0.030f);
        const float front = std::max(body - 0.0036f - 0.0034f * ramp(0.67f, 0.55f, chest.z()), hem_ - hips.z());
        const float sleeve = std::max(arm - 0.0042f, (upper - shoulder_).dot((elbow_ - shoulder_).normalized()) - 0.098f);
        const float shirt = std::max(neckline, blend(front, sleeve, 0.004f + 0.030f * ramp(0.730f, 0.800f, chest.z())));
        const float shorts = std::max({body - 0.0030f - 0.0056f * ramp(0.49f, 0.36f, thigh.z()), 0.335f - thigh.z(), hips.z() - hem_ - 0.015f});
        return std::min(shirt, shorts);
    }

    Tissue clothTissue(const Vec3& p) const override { return atRest(pelvisId_, p).z() > hem_ ? Tissue::CLOTH : Tissue::CLOTH2; }

    float hem_ = 0.518f;
};

///@brief Starting DNA for each of humanKinds()
inline CreatureDNA humanDNA(const std::string& kind) {
    CreatureDNA d;
    FrameDNA& f = d.frame;
    HeadDNA& h = d.head;
    TissueDNA& t = d.tissue;
    if (kind == "man") {
        f.height = 1.78f; f.shoulderWidth = 1.06f; f.hipWidth = 0.96f; f.boneGirth = 1.06f;
        h.jawSize = 1.03f;
        t.muscle = 1.10f; t.upperMuscle = 1.08f; t.fat = 0.90f;
    } else if (kind == "woman") {
        f.height = 1.64f; f.shoulderWidth = 0.90f; f.hipWidth = 1.05f; f.boneGirth = 0.86f; f.chestDepth = 0.95f; f.handSize = 0.94f; f.footSize = 0.94f;
        h.jawSize = 0.94f; h.noseSize = 0.88f; h.eyeSize = 1.05f; h.hairLength = 2.2f;
        t.muscle = 0.74f; t.upperMuscle = 0.86f; t.fat = 1.35f; t.hipFat = 1.9f; t.chestFat = 4.6f; t.bellyFat = 0.6f; t.gut = 0.88f;
    } else if (kind == "heavy") {
        f.boneGirth = 1.05f;
        t.muscle = 1.10f; t.fat = 3.4f; t.bellyFat = 2.0f; t.chestFat = 1.5f; t.faceFat = 0.9f; t.gut = 1.45f;
    } else if (kind == "slim") {
        f.shoulderWidth = 0.95f; f.hipWidth = 0.95f; f.boneGirth = 0.92f;
        t.muscle = 0.70f; t.fat = 0.62f; t.bellyFat = 0.6f; t.faceFat = 0.7f; t.gut = 0.85f;
    } else if (kind == "strong") {
        f.shoulderWidth = 1.08f; f.boneGirth = 1.08f;
        t.muscle = 1.55f; t.upperMuscle = 1.12f; t.fat = 0.72f; t.bellyFat = 0.6f;
    } else if (kind == "tall") {
        f.height = 1.98f; f.legLength = 1.06f; f.armLength = 1.04f; h.headSize = 0.92f;
    } else if (kind == "short") {
        f.height = 1.50f; f.legLength = 0.93f; f.armLength = 0.96f; h.headSize = 1.08f;
    } else if (kind == "boy" || kind == "girl") {
        f.height = 1.28f; f.legLength = 0.92f; f.armLength = 0.94f; f.neckLength = 0.90f; f.shoulderWidth = 0.92f; f.hipWidth = 0.92f; f.boneGirth = 0.86f;
        h.headSize = 1.27f; h.jawSize = 0.92f; h.noseSize = 0.72f; h.eyeSize = 1.08f; h.hairLength = kind == "girl" ? 2.2f : 1.1f;
        t.muscle = 0.66f; t.fat = 1.05f; t.chestFat = 0.4f; t.hipFat = 0.6f; t.faceFat = 1.4f;
    }
    return d;
}

inline const std::vector<std::string>& humanKinds() {
    static const std::vector<std::string> kinds = {"average", "man", "woman", "heavy", "slim", "strong", "tall", "short", "boy", "girl"};
    return kinds;
}

///@brief Children are only built dressed
inline bool isChild(const std::string& kind) { return kind == "boy" || kind == "girl"; }

}
