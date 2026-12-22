#ifndef FFV1_HPP
#define FFV1_HPP

// FFV1 version 3 encoder (RFC 9043): lossless, intra-only, RGB through the JPEG 2000 reversible
// colour transform, range coded with the default state transition table, sliced so slices encode
// in parallel, and every slice carries a CRC. Written from the RFC; the RFC defines the decoder,
// so the range encoder here is the exact inverse of its get_rac.

#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>
#include "frame.hpp"

namespace ffv1 {

static constexpr int CONTEXT_SIZE = 32;   ///< range coder states per context (RFC 9043 4.2)

///@brief The range coder's state transition tables, from the RFC's default_state_transition
struct StateTables {
    std::array<uint8_t, 256> one{};
    std::array<uint8_t, 256> zero{};

    StateTables() {
        static constexpr uint8_t defaultTransition[256] = {
              0,  0,  0,  0,  0,  0,  0,  0, 20, 21, 22, 23, 24, 25, 26, 27,
             28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 37, 38, 39, 40, 41, 42,
             43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 56, 57,
             58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73,
             74, 75, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88,
             89, 90, 91, 92, 93, 94, 94, 95, 96, 97, 98, 99,100,101,102,103,
            104,105,106,107,108,109,110,111,112,113,114,114,115,116,117,118,
            119,120,121,122,123,124,125,126,127,128,129,130,131,132,133,133,
            134,135,136,137,138,139,140,141,142,143,144,145,146,147,148,149,
            150,151,152,152,153,154,155,156,157,158,159,160,161,162,163,164,
            165,166,167,168,169,170,171,171,172,173,174,175,176,177,178,179,
            180,181,182,183,184,185,186,187,188,189,190,190,191,192,194,194,
            195,196,197,198,199,200,201,202,202,204,205,206,207,208,209,209,
            210,211,212,213,215,215,216,217,218,219,220,220,222,223,224,225,
            226,227,227,229,229,230,231,232,234,234,235,236,237,238,239,240,
            241,242,243,244,245,246,247,248,248,  0,  0,  0,  0,  0,  0,  0,
        };
        for (int i = 0; i < 256; ++i) one[i] = defaultTransition[i];
        for (int i = 1; i < 256; ++i) zero[i] = uint8_t(256 - one[256 - i]);
    }

    static const StateTables& get() {
        static const StateTables tables;
        return tables;
    }
};

///@brief Range encoder: the inverse of the RFC's get_rac / refill. Bytes go to an external buffer
class RangeEncoder {
public:
    ///@param out Buffer the coded bytes are appended to
    explicit RangeEncoder(std::vector<uint8_t>& out)
            : out_(out), start_(out.size()), tables_(StateTables::get()) {
    }

    ///@brief Codes one binary value with an adaptive state, updating the state
    ///@param state Probability of a 1, times 256
    ///@param bit Value to code
    void put(uint8_t& state, int bit) {
        const uint32_t one = (range_ * state) >> 8;
        const uint32_t zero = range_ - one;
        if (bit) {
            low_ += zero;
            range_ = one;
            state = tables_.one[state];
            if (low_ >= 0x10000u) {
                carry();
                low_ -= 0x10000u;
            }
        } else {
            range_ = zero;
            state = tables_.zero[state];
        }
        if (range_ < 256) {
            out_.push_back(uint8_t(low_ >> 8));
            low_ = (low_ & 0xFFu) << 8;
            range_ <<= 8;
        }
    }

    ///@brief Codes an integer as zero flag, exponent, mantissa and sign (RFC 9043 get_symbol)
    ///@param state The context's CONTEXT_SIZE states
    ///@param v Value to code
    ///@param isSigned Whether a sign is coded
    void putSymbol(uint8_t* state, int v, bool isSigned) {
        if (v == 0) {
            put(state[0], 1);
            return;
        }
        const uint32_t a = uint32_t(v < 0 ? -v : v);
        const int e = 31 - __builtin_clz(a);
        put(state[0], 0);
        for (int i = 0; i < e; ++i) put(state[1 + (i < 9 ? i : 9)], 1);
        put(state[1 + (e < 9 ? e : 9)], 0);
        for (int i = e - 1; i >= 0; --i) put(state[22 + (i < 9 ? i : 9)], int((a >> i) & 1u));
        if (isSigned) put(state[11 + (e < 10 ? e : 10)], v < 0);
    }

    ///@brief Ends the stream in sentinel mode: a discarded 0 with state 129, after which the decoder
    ///       has read exactly one byte past the end. The last byte is chosen so that whatever byte
    ///       follows (the slice footer), every coded value still decodes
    ///@return Bytes written by this encoder
    size_t terminateSentinel() {
        const uint32_t before = range_;
        const size_t emitted = out_.size();
        uint8_t sentinel = 129;
        put(sentinel, 0);
        // The real symbols' interval starts at low_ and is the range before the sentinel, scaled
        // by one byte if the sentinel renormalised
        const uint64_t realRange = out_.size() != emitted ? uint64_t(before) << 8 : uint64_t(before);
        uint32_t v = (low_ + 255u) & ~255u;   // byte-aligned start, so the next byte is free
        if (uint64_t(v) + 255u >= uint64_t(low_) + realRange) {
            throw std::logic_error("ffv1: range coder termination does not fit");
        }
        if (v >= 0x10000u) {
            carry();
            v -= 0x10000u;
        }
        out_.push_back(uint8_t(v >> 8));
        return out_.size() - start_;
    }

    ///@brief Ends the stream in closed mode: writes the whole low value, nothing further is read
    ///@return Bytes written by this encoder
    size_t terminateClosed() {
        out_.push_back(uint8_t(low_ >> 8));
        out_.push_back(uint8_t(low_ & 0xFFu));
        return out_.size() - start_;
    }

private:
    ///@brief Adds the carry out of low into the bytes already written
    void carry() {
        size_t i = out_.size();
        while (i > start_ && out_[i - 1] == 0xFF) {
            out_[i - 1] = 0;
            --i;
        }
        if (i == start_) throw std::logic_error("ffv1: range coder carry past the start");
        ++out_[i - 1];
    }

    std::vector<uint8_t>& out_;
    size_t start_;
    uint32_t low_ = 0;
    uint32_t range_ = 0xFF00;
    const StateTables& tables_;
};

///@brief CRC-32 lookup for the IEEE polynomial, MSB first (RFC 9043 slice_crc_parity)
struct CrcTable {
    std::array<uint32_t, 256> t{};

    CrcTable() {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i << 24;
            for (int k = 0; k < 8; ++k) c = (c & 0x80000000u) ? (c << 1) ^ 0x04C11DB7u : (c << 1);
            t[i] = c;
        }
    }

    static const CrcTable& get() {
        static const CrcTable table;
        return table;
    }
};

///@brief CRC-32 with the IEEE polynomial, MSB first, no inversion
inline uint32_t crc32(const uint8_t* data, size_t size, uint32_t crc = 0) {
    const std::array<uint32_t, 256>& table = CrcTable::get().t;
    for (size_t i = 0; i < size; ++i) crc = (crc << 8) ^ table[(crc >> 24) ^ data[i]];
    return crc;
}

///@brief Appends the CRC of everything in buf from start, big-endian, so that range's CRC becomes 0
inline void appendParity(std::vector<uint8_t>& buf, size_t start) {
    const uint32_t crc = crc32(buf.data() + start, buf.size() - start);
    buf.push_back(uint8_t(crc >> 24));
    buf.push_back(uint8_t(crc >> 16));
    buf.push_back(uint8_t(crc >> 8));
    buf.push_back(uint8_t(crc));
}

///@brief FFV1 v3 encoder for 8-bit RGB frames
class Encoder {
public:
    Encoder() {
        buildQuantTables();
    }

    ///@brief Sets the frame size and slice raster. Frames over 352x288 need at least 4 slices
    ///@param width Frame width in pixels
    ///@param height Frame height in pixels
    ///@param slicesH Slices across
    ///@param slicesV Slices down
    void configure(uint32_t width, uint32_t height, uint32_t slicesH = 4, uint32_t slicesV = 4) {
        if (width == 0 || height == 0) throw std::invalid_argument("ffv1: empty frame");
        width_ = width;
        height_ = height;
        slicesH_ = slicesH < 1 ? 1 : (slicesH > width ? width : slicesH);
        slicesV_ = slicesV < 1 ? 1 : (slicesV > height ? height : slicesV);
        if (uint64_t(width) * height > 101376 && slicesH_ * slicesV_ < 4) {
            throw std::invalid_argument("ffv1: frames over 352x288 need at least 4 slices");
        }
    }

    uint32_t width() const { return width_; }
    uint32_t height() const { return height_; }

    ///@brief The Configuration Record, stored after the BITMAPINFOHEADER in the AVI's strf chunk
    std::vector<uint8_t> configurationRecord() const {
        std::vector<uint8_t> rec;
        RangeEncoder c(rec);
        uint8_t state[CONTEXT_SIZE];
        std::memset(state, 128, sizeof(state));
        c.putSymbol(state, 3, false);              // version
        c.putSymbol(state, 4, false);              // micro_version: first stable v3
        c.putSymbol(state, 1, false);              // coder_type: range coder, default table
        c.putSymbol(state, 1, false);              // colorspace_type: RGB through JPEG 2000 RCT
        c.putSymbol(state, 8, false);              // bits_per_raw_sample
        c.put(state[0], 1);                        // chroma_planes
        c.putSymbol(state, 0, false);              // log2_h_chroma_subsample
        c.putSymbol(state, 0, false);              // log2_v_chroma_subsample
        c.put(state[0], 0);                        // extra_plane: no alpha
        c.putSymbol(state, int(slicesH_ - 1), false);
        c.putSymbol(state, int(slicesV_ - 1), false);
        c.putSymbol(state, 1, false);              // quant_table_set_count
        writeQuantTableSet(c);
        c.put(state[0], 0);                        // states_coded: all initial states 128
        c.putSymbol(state, 1, false);              // ec: CRC in every slice
        c.putSymbol(state, 1, false);              // intra: every frame a keyframe
        c.terminateClosed();
        // AVI pads chunks to even sizes and the pad would land inside the CRC'd record, so the
        // record is made even here instead: one byte the decoder never reads
        if ((rec.size() + 4) & 1u) rec.push_back(0);
        appendParity(rec, 0);
        return rec;
    }

    ///@brief Encodes one frame
    ///@param pixels Top-down rows of the given format, width*channels bytes each
    ///@param format Channel layout; alpha is not stored, single-channel is stored as grey RGB
    ///@param out Receives the coded frame (replaced)
    void encode(const uint8_t* pixels, frame::colormap format, std::vector<uint8_t>& out) const {
        const int sliceCount = int(slicesH_ * slicesV_);
        std::vector<std::vector<uint8_t>> coded(static_cast<size_t>(sliceCount));
        #pragma omp parallel for schedule(dynamic, 1)
        for (int s = 0; s < sliceCount; ++s) {
            encodeSlice(pixels, format, uint32_t(s) % slicesH_, uint32_t(s) / slicesH_, coded[size_t(s)]);
        }
        size_t total = 0;
        for (const std::vector<uint8_t>& c : coded) total += c.size();
        out.clear();
        out.reserve(total);
        for (const std::vector<uint8_t>& c : coded) out.insert(out.end(), c.begin(), c.end());
    }

    ///@brief Encodes one frame object, decompressing it first if it is compressed
    void encode(const frame& f, std::vector<uint8_t>& out) const {
        if (f.getWidth() != width_ || f.getHeight() != height_) {
            throw std::invalid_argument("ffv1: frame size does not match the encoder");
        }
        encode(f.getData().data(), f.colorFormat, out);
    }

private:
    static constexpr int QUANT_LEVELS = 6;   ///< |difference| classes 0..5 per context input

    ///@brief The first half (0..127) of one context input's quantisation, as run lengths of
    ///       consecutive levels 0, 1, 2, ...: 0 | 1 | 2-3 | 4-6 | 7-11 | 12+
    static constexpr int QUANT_RUNS[QUANT_LEVELS] = {1, 1, 2, 3, 5, 116};

    ///@brief Builds the three used quantisation tables (inputs l-tl, tl-t, t-tr). The other two
    ///       inputs (L-l, T-t) are a single zero run, so they never change the context
    void buildQuantTables() {
        int scale = 1;
        for (int j = 0; j < 3; ++j) {
            int k = 0;
            for (int v = 0; v < QUANT_LEVELS; ++v) {
                for (int n = 0; n < QUANT_RUNS[v]; ++n) quant_[j][k++] = int16_t(scale * v);
            }
            for (k = 1; k < 128; ++k) quant_[j][256 - k] = int16_t(-quant_[j][k]);
            quant_[j][128] = int16_t(-quant_[j][127]);
            scale *= 2 * QUANT_LEVELS - 1;
        }
        contextCount_ = (scale + 1) / 2;
    }

    ///@brief Writes QuantizationTableSet(0): each table as len - 1 runs, with its own states
    void writeQuantTableSet(RangeEncoder& c) const {
        for (int j = 0; j < 5; ++j) {
            uint8_t state[CONTEXT_SIZE];
            std::memset(state, 128, sizeof(state));
            if (j < 3) {
                for (int v = 0; v < QUANT_LEVELS; ++v) c.putSymbol(state, QUANT_RUNS[v] - 1, false);
            } else {
                c.putSymbol(state, 127, false);   // one run of 128 zeros
            }
        }
    }

    ///@brief One plane's rows for prediction: current, above, and two above, each with two border
    ///       samples on the left and one on the right (RFC 9043 3.1)
    struct PlaneRows {
        std::vector<int> storage;
        int* row[3];   ///< 0 current, 1 above, 2 two above
        uint32_t width;

        explicit PlaneRows(uint32_t w) : storage(size_t(w + 3) * 3, 0), width(w) {
            for (int i = 0; i < 3; ++i) row[i] = storage.data() + size_t(w + 3) * size_t(i) + 2;
        }

        ///@brief Makes the current row the one above, and the oldest row the new current
        void rotate() {
            int* oldest = row[2];
            row[2] = row[1];
            row[1] = row[0];
            row[0] = oldest;
        }
    };

    static int median3(int a, int b, int c) {
        if (a > b) { int t = a; a = b; b = t; }
        return c <= a ? a : (c >= b ? b : c);
    }

    ///@brief Codes one line of one plane with the median predictor and the context's states
    void encodeLine(RangeEncoder& c, PlaneRows& rows, uint8_t* states) const {
        int* cur = rows.row[0];
        int* top = rows.row[1];
        const uint32_t w = rows.width;
        cur[-1] = top[0];        // left border: the leftmost sample one row up
        top[w] = top[w - 1];     // right border: the rightmost sample of the same row
        for (uint32_t x = 0; x < w; ++x) {
            const int l = cur[int(x) - 1];
            const int t = top[x];
            const int tl = top[int(x) - 1];
            const int tr = top[x + 1];
            int context = quant_[0][(l - tl) & 0xFF] + quant_[1][(tl - t) & 0xFF] + quant_[2][(t - tr) & 0xFF];
            int diff = cur[x] - median3(l, t, l + t - tl);
            if (context < 0) {
                context = -context;
                diff = -diff;
            }
            diff = ((diff + 256) & 511) - 256;   // RCT samples are 9 bits
            c.putSymbol(states + size_t(context) * CONTEXT_SIZE, diff, true);
        }
    }

    ///@brief Encodes one slice: header, RCT lines, sentinel termination, footer with CRC
    void encodeSlice(const uint8_t* pixels, frame::colormap format, uint32_t sx, uint32_t sy, std::vector<uint8_t>& out) const {
        const uint32_t x0 = uint32_t(uint64_t(sx) * width_ / slicesH_);
        const uint32_t x1 = uint32_t(uint64_t(sx + 1) * width_ / slicesH_);
        const uint32_t y0 = uint32_t(uint64_t(sy) * height_ / slicesV_);
        const uint32_t y1 = uint32_t(uint64_t(sy + 1) * height_ / slicesV_);
        const uint32_t w = x1 - x0;

        size_t channels = 3;
        int ri = 0, gi = 1, bi = 2;
        switch (format) {
            case frame::colormap::RGB:  channels = 3; ri = 0; gi = 1; bi = 2; break;
            case frame::colormap::RGBA: channels = 4; ri = 0; gi = 1; bi = 2; break;
            case frame::colormap::BGR:  channels = 3; ri = 2; gi = 1; bi = 0; break;
            case frame::colormap::BGRA: channels = 4; ri = 2; gi = 1; bi = 0; break;
            case frame::colormap::B:    channels = 1; ri = 0; gi = 0; bi = 0; break;
        }

        out.clear();
        out.reserve(size_t(w) * (y1 - y0) * 2 + 64);
        RangeEncoder c(out);
        if (sx == 0 && sy == 0) {
            uint8_t keystate = 128;
            c.put(keystate, 1);   // Frame: keyframe, coded at the start of the first slice
        }
        uint8_t header[CONTEXT_SIZE];
        std::memset(header, 128, sizeof(header));
        c.putSymbol(header, int(sx), false);
        c.putSymbol(header, int(sy), false);
        c.putSymbol(header, 0, false);   // slice_width - 1
        c.putSymbol(header, 0, false);   // slice_height - 1
        c.putSymbol(header, 0, false);   // quant_table_set_index[0]
        c.putSymbol(header, 0, false);   // quant_table_set_index[1]
        c.putSymbol(header, 3, false);   // picture_structure: progressive
        c.putSymbol(header, 1, false);   // sar_num: square pixels
        c.putSymbol(header, 1, false);   // sar_den

        // Contexts: luma, and chroma shared by Cb and Cr; reset every slice (all keyframes)
        std::vector<uint8_t> states(size_t(contextCount_) * CONTEXT_SIZE * 2, 128);
        uint8_t* lumaStates = states.data();
        uint8_t* chromaStates = states.data() + size_t(contextCount_) * CONTEXT_SIZE;

        PlaneRows planeY(w), planeCb(w), planeCr(w);
        for (uint32_t y = y0; y < y1; ++y) {
            const uint8_t* src = pixels + (size_t(y) * width_ + x0) * channels;
            int* py = planeY.row[0];
            int* pb = planeCb.row[0];
            int* pr = planeCr.row[0];
            for (uint32_t x = 0; x < w; ++x) {
                const uint8_t* p = src + size_t(x) * channels;
                const int g = p[gi];
                const int b = p[bi] - g;
                const int r = p[ri] - g;
                py[x] = g + ((b + r) >> 2);
                pb[x] = b + 256;
                pr[x] = r + 256;
            }
            encodeLine(c, planeY, lumaStates);
            encodeLine(c, planeCb, chromaStates);
            encodeLine(c, planeCr, chromaStates);
            planeY.rotate();
            planeCb.rotate();
            planeCr.rotate();
        }

        const size_t sliceSize = c.terminateSentinel();
        if (sliceSize >= (size_t(1) << 24)) throw std::runtime_error("ffv1: slice over 16 MB, use more slices");
        out.push_back(uint8_t(sliceSize >> 16));   // slice_size, u(24)
        out.push_back(uint8_t(sliceSize >> 8));
        out.push_back(uint8_t(sliceSize));
        out.push_back(0);                          // error_status: none
        appendParity(out, 0);
    }

    uint32_t width_ = 0;
    uint32_t height_ = 0;
    uint32_t slicesH_ = 4;
    uint32_t slicesV_ = 4;
    int contextCount_ = 0;
    int16_t quant_[3][256] = {};
};

}

#endif