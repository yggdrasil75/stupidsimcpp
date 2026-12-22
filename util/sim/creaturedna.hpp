#pragma once

#include <cmath>
#include <fstream>
#include <string>
#include <vector>

#include "dna.hpp"

///@brief Skeleton proportions, 1 is the body plan
struct FrameDNA {
    float height = 1.75f;
    float legLength = 1.0f;
    float armLength = 1.0f;
    float trunkLength = 1.0f;
    float neckLength = 1.0f;
    float shoulderWidth = 1.0f;
    float chestDepth = 1.0f;
    float hipWidth = 1.0f;
    float handSize = 1.0f;
    float footSize = 1.0f;
    float boneGirth = 1.0f;
};

struct HeadDNA {
    float headSize = 1.0f;
    float jawSize = 1.0f;
    float eyeSize = 1.0f;
    float noseSize = 1.0f;
    float earSize = 1.0f;
    float earPoint = 0.0f;
    float hairLength = 1.0f;
};

///@brief Amounts of soft tissue, 1 is the body plan
struct TissueDNA {
    float muscle = 1.0f;
    float upperMuscle = 1.0f;
    float lowerMuscle = 1.0f;
    float fat = 1.0f;
    float bellyFat = 1.0f;
    float hipFat = 1.0f;
    float chestFat = 1.0f;
    float faceFat = 1.0f;
    float gut = 1.0f;
    float skinThickness = 1.0f;
};

struct ColorDNA {
    v3 skin = v3(0.72f, 0.48f, 0.36f);
    v3 hair = v3(0.12f, 0.07f, 0.04f);
    v3 iris = v3(0.16f, 0.28f, 0.34f);
};

///@brief What it moves toward (positive) or away from (negative). Unused until creatures can move
struct DriveDNA {
    float phototaxis = 0.0f;
    float thermotaxis = 0.3f;
    float hydrotaxis = 0.4f;
    float thigmotaxis = 0.0f;
    float geotaxis = 0.0f;
    float chemotaxis = 0.5f;
    float phonotaxis = 0.1f;
    float rheotaxis = 0.0f;
    float anemotaxis = 0.0f;
    float magnetotaxis = 0.0f;
    float kinotaxis = 0.4f;
    float curiosity = 0.5f;
};

struct TraitRef {
    const char* name;
    float* value;
    float low, high;
    float variance;
};

struct CreatureDNA {
    std::string speciesName = "human";
    int generation = 0;
    std::vector<float> genomeMarker = std::vector<float>(10, 0.5f);
    bool isSterile = false;

    FrameDNA frame;
    HeadDNA head;
    TissueDNA tissue;
    ColorDNA color;
    DriveDNA drive;

    ///@brief Every trait. Mutation, crossing, saving and the sliders loop over this
    std::vector<TraitRef> traits() {
        return {
            {"height", &frame.height, 0.05f, 6.0f, 0.05f},
            {"leg length", &frame.legLength, 0.3f, 2.0f, 0.03f},
            {"arm length", &frame.armLength, 0.3f, 2.0f, 0.03f},
            {"trunk length", &frame.trunkLength, 0.5f, 2.0f, 0.03f},
            {"neck length", &frame.neckLength, 0.4f, 4.0f, 0.04f},
            {"shoulder width", &frame.shoulderWidth, 0.5f, 1.8f, 0.03f},
            {"chest depth", &frame.chestDepth, 0.6f, 1.8f, 0.03f},
            {"hip width", &frame.hipWidth, 0.5f, 1.8f, 0.03f},
            {"hand size", &frame.handSize, 0.4f, 2.0f, 0.03f},
            {"foot size", &frame.footSize, 0.4f, 2.0f, 0.03f},
            {"bone girth", &frame.boneGirth, 0.5f, 2.0f, 0.03f},
            {"head size", &head.headSize, 0.5f, 2.2f, 0.03f},
            {"jaw size", &head.jawSize, 0.7f, 1.4f, 0.02f},
            {"eye size", &head.eyeSize, 0.6f, 1.6f, 0.02f},
            {"nose size", &head.noseSize, 0.5f, 1.8f, 0.04f},
            {"ear size", &head.earSize, 0.3f, 3.0f, 0.05f},
            {"ear point", &head.earPoint, 0.0f, 3.0f, 0.05f},
            {"hair length", &head.hairLength, 0.0f, 4.0f, 0.10f},
            {"muscle", &tissue.muscle, 0.3f, 2.5f, 0.06f},
            {"upper muscle", &tissue.upperMuscle, 0.4f, 2.0f, 0.05f},
            {"lower muscle", &tissue.lowerMuscle, 0.4f, 2.0f, 0.05f},
            {"fat", &tissue.fat, 0.2f, 6.0f, 0.12f},
            {"belly fat", &tissue.bellyFat, 0.0f, 5.0f, 0.12f},
            {"hip fat", &tissue.hipFat, 0.0f, 4.0f, 0.10f},
            {"chest fat", &tissue.chestFat, 0.0f, 6.0f, 0.10f},
            {"face fat", &tissue.faceFat, 0.0f, 4.0f, 0.08f},
            {"gut", &tissue.gut, 0.6f, 2.0f, 0.04f},
            {"skin thickness", &tissue.skinThickness, 0.4f, 5.0f, 0.05f},
            {"skin red", &color.skin.x(), 0.0f, 1.0f, 0.03f},
            {"skin green", &color.skin.y(), 0.0f, 1.0f, 0.03f},
            {"skin blue", &color.skin.z(), 0.0f, 1.0f, 0.03f},
            {"hair red", &color.hair.x(), 0.0f, 1.0f, 0.04f},
            {"hair green", &color.hair.y(), 0.0f, 1.0f, 0.04f},
            {"hair blue", &color.hair.z(), 0.0f, 1.0f, 0.04f},
            {"iris red", &color.iris.x(), 0.0f, 1.0f, 0.04f},
            {"iris green", &color.iris.y(), 0.0f, 1.0f, 0.04f},
            {"iris blue", &color.iris.z(), 0.0f, 1.0f, 0.04f},
            {"phototaxis", &drive.phototaxis, -1.0f, 1.0f, 0.10f},
            {"thermotaxis", &drive.thermotaxis, -1.0f, 1.0f, 0.10f},
            {"hydrotaxis", &drive.hydrotaxis, -1.0f, 1.0f, 0.10f},
            {"thigmotaxis", &drive.thigmotaxis, -1.0f, 1.0f, 0.10f},
            {"geotaxis", &drive.geotaxis, -1.0f, 1.0f, 0.10f},
            {"chemotaxis", &drive.chemotaxis, -1.0f, 1.0f, 0.10f},
            {"phonotaxis", &drive.phonotaxis, -1.0f, 1.0f, 0.10f},
            {"rheotaxis", &drive.rheotaxis, -1.0f, 1.0f, 0.10f},
            {"anemotaxis", &drive.anemotaxis, -1.0f, 1.0f, 0.10f},
            {"magnetotaxis", &drive.magnetotaxis, -1.0f, 1.0f, 0.10f},
            {"kinotaxis", &drive.kinotaxis, -1.0f, 1.0f, 0.10f},
            {"curiosity", &drive.curiosity, 0.0f, 1.0f, 0.08f},
        };
    }

    float geneticDistance(const CreatureDNA& other) const {
        float sum = 0.0f;
        for (size_t i = 0; i < std::min(genomeMarker.size(), other.genomeMarker.size()); ++i)
            sum += (genomeMarker[i] - other.genomeMarker[i]) * (genomeMarker[i] - other.genomeMarker[i]);
        return std::sqrt(sum);
    }

    void mutate(float rate, std::mt19937& rng) {
        ++generation;
        for (float& marker : genomeMarker) mutateFloat(marker, 0.0f, 1.0f, rate, 0.1f, rng);
        for (const TraitRef& t : traits()) mutateFloat(*t.value, t.low, t.high, rate, t.variance, rng);
    }

    ///@brief Mixes two parents, false if they are too far apart
    static bool crossbreed(CreatureDNA mother, CreatureDNA father, float threshold, std::mt19937& rng, CreatureDNA& child) {
        const float distance = mother.geneticDistance(father);
        if (distance > threshold || mother.isSterile || father.isSterile || mother.speciesName != father.speciesName) return false;
        std::uniform_real_distribution<float> chance(0.0f, 1.0f);
        child = mother;
        child.generation = std::max(mother.generation, father.generation);
        for (size_t i = 0; i < std::min(child.genomeMarker.size(), father.genomeMarker.size()); ++i)
            child.genomeMarker[i] = mixFloat(mother.genomeMarker[i], father.genomeMarker[i], chance(rng));
        const std::vector<TraitRef> m = mother.traits(), f = father.traits(), c = child.traits();
        for (size_t i = 0; i < c.size(); ++i) *c[i].value = mixFloat(*m[i].value, *f[i].value, chance(rng));
        child.isSterile = distance > 0.75f * threshold && chance(rng) < 0.5f;
        child.mutate(0.02f, rng);
        return true;
    }

    void save(std::ofstream& out) {
        out << "species " << speciesName << "\ngeneration " << generation << "\nsterile " << int(isSterile) << "\nmarkers";
        for (float marker : genomeMarker) out << ' ' << marker;
        out << '\n';
        for (const TraitRef& t : traits()) out << *t.value << ' ' << t.name << '\n';
        out << "end\n";
    }

    void load(std::ifstream& in) {
        std::string word;
        in >> word >> speciesName >> word >> generation >> word >> isSterile >> word;
        for (float& marker : genomeMarker) in >> marker;
        const std::vector<TraitRef> all = traits();
        while (in >> word && word != "end") {
            const float value = std::stof(word);
            std::string name;
            std::getline(in >> std::ws, name);
            for (const TraitRef& t : all)
                if (name == t.name) *t.value = std::clamp(value, t.low, t.high);
        }
    }
};
