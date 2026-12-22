#ifndef AVI_WRITER_HPP
#define AVI_WRITER_HPP

#include <vector>
#include <fstream>
#include <cstring>
#include <string>
#include <algorithm>
#include <filesystem>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include "frame.hpp"
#include "ffv1.hpp"

class AVIWriter {
private:
    #pragma pack(push, 1)
    struct AVIMainHeader {
        uint32_t microSecPerFrame;
        uint32_t maxBytesPerSec;
        uint32_t paddingGranularity;
        uint32_t flags;
        uint32_t totalFrames;
        uint32_t initialFrames;
        uint32_t streams;
        uint32_t suggestedBufferSize;
        uint32_t width;
        uint32_t height;
        uint32_t reserved[4];
    };

    struct AVIStreamHeader {
        uint32_t type;
        uint32_t handler;
        uint32_t flags;
        uint16_t priority;
        uint16_t language;
        uint32_t initialFrames;
        uint32_t scale;
        uint32_t rate;
        uint32_t start;
        uint32_t length;
        uint32_t suggestedBufferSize;
        uint32_t quality;
        uint32_t sampleSize;
        int16_t frameLeft;
        int16_t frameTop;
        int16_t frameRight;
        int16_t frameBottom;
    };

    struct BITMAPINFOHEADER {
        uint32_t size;
        int32_t width;
        int32_t height;
        uint16_t planes;
        uint16_t bitCount;
        uint32_t compression;
        uint32_t sizeImage;
        int32_t xPelsPerMeter;
        int32_t yPelsPerMeter;
        uint32_t clrUsed;
        uint32_t clrImportant;
    };

    struct SuperIndexHeader {
        uint16_t longsPerEntry;
        uint8_t indexSubType;
        uint8_t indexType;
        uint32_t entriesInUse;
        uint32_t chunkId;
        uint32_t reserved[3];
    };

    struct SuperIndexEntry {
        uint64_t offset;
        uint32_t size;
        uint32_t duration;
    };

    struct StandardIndexHeader {
        uint16_t longsPerEntry;
        uint8_t indexSubType;
        uint8_t indexType;
        uint32_t entriesInUse;
        uint32_t chunkId;
        uint64_t baseOffset;
        uint32_t reserved;
    };

    struct StandardIndexEntry {
        uint32_t offset;
        uint32_t size;
    };

    struct LegacyIndexEntry {
        uint32_t chunkId;
        uint32_t flags;
        uint32_t offset;
        uint32_t size;
    };
    #pragma pack(pop)

    static constexpr uint32_t fourcc(const char (&s)[5]) {
        return uint32_t(uint8_t(s[0])) | (uint32_t(uint8_t(s[1])) << 8) |
               (uint32_t(uint8_t(s[2])) << 16) | (uint32_t(uint8_t(s[3])) << 24);
    }

    static constexpr uint32_t AVIF_HASINDEX = 0x10;
    static constexpr uint32_t AVIF_TRUSTCKTYPE = 0x800;
    static constexpr uint32_t AVIIF_KEYFRAME = 0x10;
    static constexpr uint8_t AVI_INDEX_OF_INDEXES = 0x00;
    static constexpr uint8_t AVI_INDEX_OF_CHUNKS = 0x01;
    static constexpr uint32_t DMLH_SIZE = 248;

    ///@brief A frame chunk in the current segment
    struct ChunkRecord {
        uint64_t position;
        uint32_t size;
    };

    uint64_t tell() { return uint64_t(std::streamoff(file_.tellp())); }

    void seek(uint64_t pos) { file_.seekp(std::streamoff(pos)); }

    template<typename T>
    void writeRaw(const T& value) { file_.write(reinterpret_cast<const char*>(&value), sizeof(T)); }

    void writeU32(uint32_t v) { writeRaw(v); }

    void writeU32At(uint64_t pos, uint32_t v) {
        const uint64_t back = tell();
        seek(pos);
        writeU32(v);
        seek(back);
    }

    ///@brief Writes a list or RIFF header with a placeholder size
    ///@return Position of its size field
    uint64_t beginList(uint32_t id, uint32_t type) {
        writeU32(id);
        const uint64_t sizePos = tell();
        writeU32(0);
        writeU32(type);
        return sizePos;
    }

    ///@brief Fills in a list's size now that its contents are written
    void endList(uint64_t sizePos) {
        writeU32At(sizePos, uint32_t(tell() - sizePos - 4));
    }

    ///@brief Writes a whole chunk, padded to an even size
    void writeChunk(uint32_t id, const void* data, uint32_t size) {
        writeU32(id);
        writeU32(size);
        if (size) file_.write(static_cast<const char*>(data), size);
        if (size & 1u) file_.put(0);
    }

    void writeHeaders() {
        riffSizePos_ = beginList(fourcc("RIFF"), fourcc("AVI "));
        const uint64_t hdrl = beginList(fourcc("LIST"), fourcc("hdrl"));

        AVIMainHeader avih{};
        avih.microSecPerFrame = uint32_t(1000000.0 * scale_ / rate_ + 0.5);
        avih.flags = AVIF_HASINDEX | AVIF_TRUSTCKTYPE;
        avih.streams = 1;
        avih.width = width_;
        avih.height = height_;
        writeU32(fourcc("avih"));
        writeU32(sizeof(AVIMainHeader));
        avihPos_ = tell();
        writeRaw(avih);

        const uint64_t strl = beginList(fourcc("LIST"), fourcc("strl"));
        AVIStreamHeader strh{};
        strh.type = fourcc("vids");
        strh.handler = fourcc("FFV1");
        strh.scale = scale_;
        strh.rate = rate_;
        strh.quality = 0xFFFFFFFFu;
        strh.frameRight = int16_t(width_);
        strh.frameBottom = int16_t(height_);
        writeU32(fourcc("strh"));
        writeU32(sizeof(AVIStreamHeader));
        strhPos_ = tell();
        writeRaw(strh);

        const std::vector<uint8_t> record = encoder_.configurationRecord();
        BITMAPINFOHEADER strf{};
        strf.size = uint32_t(sizeof(BITMAPINFOHEADER) + record.size());
        strf.width = int32_t(width_);
        strf.height = int32_t(height_);
        strf.planes = 1;
        strf.bitCount = 24;
        strf.compression = fourcc("FFV1");
        strf.sizeImage = width_ * height_ * 3;
        std::vector<uint8_t> strfData(sizeof(BITMAPINFOHEADER) + record.size());
        std::memcpy(strfData.data(), &strf, sizeof(strf));
        std::memcpy(strfData.data() + sizeof(strf), record.data(), record.size());
        writeChunk(fourcc("strf"), strfData.data(), uint32_t(strfData.size()));

        // Super index with room for every segment; entries are filled in at close
        SuperIndexHeader indx{};
        indx.longsPerEntry = 4;
        indx.indexType = AVI_INDEX_OF_INDEXES;
        indx.chunkId = fourcc("00dc");
        writeU32(fourcc("indx"));
        writeU32(uint32_t(sizeof(SuperIndexHeader) + sizeof(SuperIndexEntry) * maxSegments_));
        indxPos_ = tell();
        writeRaw(indx);
        const std::vector<uint8_t> empty(sizeof(SuperIndexEntry) * maxSegments_, 0);
        file_.write(reinterpret_cast<const char*>(empty.data()), std::streamsize(empty.size()));
        endList(strl);

        const uint64_t odml = beginList(fourcc("LIST"), fourcc("odml"));
        writeU32(fourcc("dmlh"));
        writeU32(DMLH_SIZE);
        dmlhPos_ = tell();
        const std::vector<uint8_t> dmlh(DMLH_SIZE, 0);
        file_.write(reinterpret_cast<const char*>(dmlh.data()), DMLH_SIZE);
        endList(odml);
        endList(hdrl);
    }

    ///@brief Opens a movi list in the current RIFF segment
    void startMovi() {
        moviSizePos_ = beginList(fourcc("LIST"), fourcc("movi"));
        moviFourccPos_ = moviSizePos_ + 4;
        segmentIndex_.clear();
    }

    ///@brief Bytes the current segment's indexes will take when it is closed, plus one more frame
    uint64_t indexReserve(size_t frames) const {
        uint64_t bytes = 8 + sizeof(StandardIndexHeader) + sizeof(StandardIndexEntry) * frames;
        if (segment_ == 0) bytes += 8 + sizeof(LegacyIndexEntry) * frames;
        return bytes;
    }

    bool writeVideoChunk(const std::vector<uint8_t>& data) {
        if (data.size() > 0x7FFFFFFFu) return false;
        const uint64_t chunkBytes = 8 + data.size() + (data.size() & 1u);
        const uint64_t riffStart = riffSizePos_ - 4;
        if (!segmentIndex_.empty() &&
            tell() + chunkBytes + indexReserve(segmentIndex_.size() + 1) - riffStart > segmentLimit_) {
            if (segment_ + 1 >= maxSegments_) return false;   // super index is full
            endSegment();
            ++segment_;
            riffSizePos_ = beginList(fourcc("RIFF"), fourcc("AVIX"));
            startMovi();
        }
        const uint64_t pos = tell();
        writeChunk(fourcc("00dc"), data.data(), uint32_t(data.size()));
        segmentIndex_.push_back(ChunkRecord{pos, uint32_t(data.size())});
        maxChunk_ = std::max<uint32_t>(maxChunk_, uint32_t(data.size()));
        ++totalFrames_;
        if (segment_ == 0) ++firstSegmentFrames_;
        return bool(file_);
    }

    ///@brief Closes the current segment: its ix00 (inside movi), idx1 for the first, RIFF size
    void endSegment() {
        const uint64_t ixPos = tell();
        StandardIndexHeader ix{};
        ix.longsPerEntry = 2;
        ix.indexType = AVI_INDEX_OF_CHUNKS;
        ix.entriesInUse = uint32_t(segmentIndex_.size());
        ix.chunkId = fourcc("00dc");
        ix.baseOffset = moviFourccPos_;
        const uint32_t ixSize = uint32_t(sizeof(StandardIndexHeader) + sizeof(StandardIndexEntry) * segmentIndex_.size());
        writeU32(fourcc("ix00"));
        writeU32(ixSize);
        writeRaw(ix);
        std::vector<StandardIndexEntry> entries(segmentIndex_.size());
        for (size_t i = 0; i < segmentIndex_.size(); ++i) {
            entries[i].offset = uint32_t(segmentIndex_[i].position + 8 - moviFourccPos_);
            entries[i].size = segmentIndex_[i].size;   // keyframe: bit 31 clear
        }
        file_.write(reinterpret_cast<const char*>(entries.data()), std::streamsize(entries.size() * sizeof(StandardIndexEntry)));
        superIndex_.push_back(SuperIndexEntry{ixPos, ixSize + 8, uint32_t(segmentIndex_.size())});
        endList(moviSizePos_);

        if (segment_ == 0) {
            std::vector<LegacyIndexEntry> idx1(segmentIndex_.size());
            for (size_t i = 0; i < segmentIndex_.size(); ++i) {
                idx1[i].chunkId = fourcc("00dc");
                idx1[i].flags = AVIIF_KEYFRAME;
                idx1[i].offset = uint32_t(segmentIndex_[i].position - moviFourccPos_);
                idx1[i].size = segmentIndex_[i].size;
            }
            writeChunk(fourcc("idx1"), idx1.data(), uint32_t(idx1.size() * sizeof(LegacyIndexEntry)));
        }
        endList(riffSizePos_);
        segmentIndex_.clear();
    }

    ///@brief Fills in the totals that are only known once every frame is written
    void patchHeaders() {
        const uint64_t end = tell();
        const uint64_t bytesPerSec = uint64_t(maxChunk_) * rate_ / scale_;

        seek(avihPos_ + offsetof(AVIMainHeader, maxBytesPerSec));
        writeU32(uint32_t(std::min<uint64_t>(bytesPerSec, 0xFFFFFFFFu)));
        seek(avihPos_ + offsetof(AVIMainHeader, totalFrames));
        writeU32(firstSegmentFrames_);
        seek(avihPos_ + offsetof(AVIMainHeader, suggestedBufferSize));
        writeU32(maxChunk_ + 8);

        seek(strhPos_ + offsetof(AVIStreamHeader, length));
        writeU32(totalFrames_);
        seek(strhPos_ + offsetof(AVIStreamHeader, suggestedBufferSize));
        writeU32(maxChunk_ + 8);

        seek(indxPos_ + offsetof(SuperIndexHeader, entriesInUse));
        writeU32(uint32_t(superIndex_.size()));
        seek(indxPos_ + sizeof(SuperIndexHeader));
        file_.write(reinterpret_cast<const char*>(superIndex_.data()), std::streamsize(superIndex_.size() * sizeof(SuperIndexEntry)));

        seek(dmlhPos_);
        writeU32(totalFrames_);
        seek(end);
    }

    std::ofstream file_;
    ffv1::Encoder encoder_;
    std::vector<uint8_t> coded_;

    uint32_t width_ = 0;
    uint32_t height_ = 0;
    uint32_t rate_ = 30;
    uint32_t scale_ = 1;
    uint32_t maxSegments_ = 1024;
    uint64_t segmentLimit_ = uint64_t(1) << 30;

    uint64_t riffSizePos_ = 0;
    uint64_t moviSizePos_ = 0;
    uint64_t moviFourccPos_ = 0;
    uint64_t avihPos_ = 0;
    uint64_t strhPos_ = 0;
    uint64_t indxPos_ = 0;
    uint64_t dmlhPos_ = 0;

    uint32_t segment_ = 0;
    uint32_t totalFrames_ = 0;
    uint32_t firstSegmentFrames_ = 0;
    uint32_t maxChunk_ = 0;
    std::vector<ChunkRecord> segmentIndex_;
    std::vector<SuperIndexEntry> superIndex_;
public:
    AVIWriter() = default;

    ~AVIWriter() {
        close();
    }

    AVIWriter(const AVIWriter&) = delete;
    AVIWriter& operator=(const AVIWriter&) = delete;

    ///@brief Creates the file and writes the headers; frames follow with addFrame
    ///@param filename Output path; missing directories are created
    ///@param width Frame width in pixels
    ///@param height Frame height in pixels
    ///@param fps Frames per second (fractional rates such as 29.97 are kept exactly to 1/1000)
    ///@param maxSegments Super index capacity: the file can hold this many RIFF segments
    ///@return False if the file could not be created
    bool open(const std::string& filename, int width, int height, float fps = 30.0f, uint32_t maxSegments = 1024) {
        close();
        if (width <= 0 || height <= 0 || fps <= 0.0f || maxSegments == 0) return false;
        std::filesystem::path dir = std::filesystem::path(filename).parent_path();
        if (!dir.empty()) {
            std::error_code ec;
            std::filesystem::create_directories(dir, ec);
        }
        file_.open(filename, std::ios::binary | std::ios::trunc);
        if (!file_) return false;

        width_ = uint32_t(width);
        height_ = uint32_t(height);
        rate_ = uint32_t(fps * 1000.0f + 0.5f);
        scale_ = 1000;
        const uint32_t g = std::gcd(rate_, scale_);
        rate_ /= g;
        scale_ /= g;
        maxSegments_ = maxSegments;
        encoder_.configure(width_, height_);

        totalFrames_ = 0;
        firstSegmentFrames_ = 0;
        maxChunk_ = 0;
        segment_ = 0;
        segmentIndex_.clear();
        superIndex_.clear();

        writeHeaders();
        startMovi();
        return bool(file_);
    }

    ///@brief Encodes and appends one frame; compressed frames are decompressed first
    ///@return False if the writer is not open, the size is wrong, or the disk write failed
    bool addFrame(const frame& f) {
        if (!file_.is_open()) return false;
        if (f.getWidth() != width_ || f.getHeight() != height_) return false;
        encoder_.encode(f, coded_);
        return writeVideoChunk(coded_);
    }

    ///@brief Encodes one frame without writing it. Safe from several threads at once (frames are
    ///       coded independently), so frames can be encoded as they arrive and written in order later
    ///@param out Receives the coded frame
    ///@return False if the frame does not match the video's size
    bool encodeFrame(const frame& f, std::vector<uint8_t>& out) const {
        TIME_FUNCTION;
        if (f.getWidth() != width_ || f.getHeight() != height_) return false;
        encoder_.encode(f, out);
        return true;
    }

    ///@brief Appends a frame coded by encodeFrame
    bool addEncodedFrame(const std::vector<uint8_t>& coded) {
        if (!file_.is_open()) return false;
        return writeVideoChunk(coded);
    }

    ///@brief Encodes and appends one frame from raw pixels
    ///@param pixels Top-down rows, width * channels bytes each
    ///@param format Channel layout of pixels
    bool addFrame(const uint8_t* pixels, frame::colormap format = frame::colormap::RGB) {
        if (!file_.is_open() || !pixels) return false;
        encoder_.encode(pixels, format, coded_);
        return writeVideoChunk(coded_);
    }

    ///@brief Finishes the last segment and patches every header; safe to call more than once
    ///@return False if nothing was open or a write failed
    bool close() {
        if (!file_.is_open()) return false;
        endSegment();
        patchHeaders();
        const bool ok = bool(file_);
        file_.close();
        return ok;
    }

    bool isOpen() const { return file_.is_open(); }
    uint32_t framesWritten() const { return totalFrames_; }

    ///@brief Largest a RIFF segment may grow. 1 GB keeps old readers happy; smaller is for tests
    void setSegmentLimit(uint64_t bytes) { segmentLimit_ = bytes; }

    ///@brief Writes RGB frames to a new file
    ///@param frames Top-down RGB pixels, width*height*3 bytes each
    static bool saveAVI(const std::string& filename, const std::vector<std::vector<uint8_t>>& frames,
                        int width, int height, float fps = 30.0f) {
        TIME_FUNCTION;
        if (frames.empty()) return false;
        AVIWriter writer;
        if (!writer.open(filename, width, height, fps)) return false;
        const size_t expected = size_t(width) * size_t(height) * 3;
        for (const std::vector<uint8_t>& f : frames) {
            if (f.size() != expected || !writer.addFrame(f.data(), frame::colormap::RGB)) return false;
        }
        return writer.close();
    }

    ///@brief Writes frames (compressed or not) to a new file, freeing each one once it is written
    ///@param frames Frames to write; each is emptied as it goes
    static bool saveAVIFromCompressedFrames(const std::string& filename, std::vector<frame>& frames,
                                            int width, int height, float fps = 30.0f) {
        TIME_FUNCTION;
        if (frames.empty()) return false;
        AVIWriter writer;
        if (!writer.open(filename, width, height, fps)) return false;
        for (frame& f : frames) {
            if (!writer.addFrame(f)) return false;
            f.free();
        }
        return writer.close();
    }

};

#endif
