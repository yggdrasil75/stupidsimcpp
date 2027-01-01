#ifndef framewriter
#define framewriter

#include "frame.hpp"
#include "bmpwriter.hpp"
#include "aviwriter.hpp"

#include <string>
#include <vector>
#include <queue>
#include <map>
#include <memory>
#include <thread>
#include <mutex>
#include <shared_mutex>
#include <condition_variable>
#include <atomic>
#include <cstddef>
#include <utility>
#include <iostream>

namespace Grid {

using u_lock = std::unique_lock<std::shared_mutex>;
using s_lock = std::shared_lock<std::shared_mutex>;

///@brief Format the writer encodes a queued frame to
enum class WriteFormat : uint8_t {
    BMP = 0,
    VIDEO = 1,
};

///@brief One queued disk write; owns its pixels so the caller can reuse its own
struct FrameWriteJob {
    frame image;
    std::string path;
    WriteFormat format = WriteFormat::BMP;
    int video = -1;
    uint64_t sequence = 0;

    FrameWriteJob() = default;
    FrameWriteJob(frame&& img, const std::string& p, WriteFormat fmt = WriteFormat::BMP)
            : image(std::move(img)), path(p), format(fmt) {
    }
};

struct VideoStream {
    AVIWriter avi;
    size_t batch = 64;
    uint64_t submitted = 0;
    uint64_t written = 0;
    std::map<uint64_t, std::vector<uint8_t>> ready;
    bool flushing = false;
    bool failed = false;
};

///@brief Background frame-to-disk writer, keeps encode/IO off the submitting thread
class FrameWriter {
public:
    ///@brief Starts the worker pool
    ///@param threads Number of writer threads
    ///@param maxQueued Backpressure limit; 0 disables the cap
    explicit FrameWriter(size_t threads = 2, size_t maxQueued = 8)
            : maxQueued_(maxQueued) {
        if (threads == 0) threads = 1;
        stopWorker_.store(false, std::memory_order_relaxed);
        workers_.reserve(threads);
        for (size_t i = 0; i < threads; ++i) {
            workers_.emplace_back(&FrameWriter::workerLoop, this);
        }
    }

    ~FrameWriter() {
        shutdown();
    }

    FrameWriter(const FrameWriter&) = delete;
    FrameWriter& operator=(const FrameWriter&) = delete;

    ///@brief Queues a frame for writing, moving the pixels out of the caller
    ///@param image Frame to hand off; left empty afterwards
    ///@param path Destination file path
    ///@param format Encoder to use
    void enqueue(frame&& image, const std::string& path, WriteFormat format = WriteFormat::BMP) {
        //TIME_FUNCTION;
        u_lock lock(queueMutex_);
        if (maxQueued_ != 0) {
            while (jobs_.size() >= maxQueued_ && !stopWorker_.load(std::memory_order_relaxed)) {
                spaceCV_.wait(lock);
            }
        }
        if (stopWorker_.load(std::memory_order_relaxed)) return;
        jobs_.emplace(std::move(image), path, format);
        queued_.fetch_add(1, std::memory_order_relaxed);
        lock.unlock();
        jobCV_.notify_one();
    }

    ///@brief Opens a video that frames can be streamed into with enqueueVideo
    ///@param path Output .avi path (FFV1, lossless)
    ///@param width Frame width in pixels
    ///@param height Frame height in pixels
    ///@param fps Frames per second
    ///@param batch Frames written to the file at a time; at most two batches are held in memory
    ///@return Video id for enqueueVideo and closeVideo, or -1 if the file could not be created
    int openVideo(const std::string& path, int width, int height, float fps, size_t batch = 64) {
        std::unique_ptr<VideoStream> stream = std::make_unique<VideoStream>();
        if (!stream->avi.open(path, width, height, fps)) return -1;
        stream->batch = batch == 0 ? 1 : batch;
        u_lock lock(queueMutex_);
        videos_.push_back(std::move(stream));
        return int(videos_.size() - 1);
    }

    ///@brief Queues the next frame of a video, moving the pixels out of the caller.
    ///@param image Frame to hand off; left empty afterwards
    ///@param video Id from openVideo
    void enqueueVideo(frame&& image, int video) {
        u_lock lock(queueMutex_);
        VideoStream* stream = findVideo(video);
        if (!stream) return;
        while (stream->submitted - stream->written >= 2 * stream->batch && !stopWorker_.load(std::memory_order_relaxed)) {
            videoCV_.wait(lock);
        }
        if (maxQueued_ != 0) {
            while (jobs_.size() >= maxQueued_ && !stopWorker_.load(std::memory_order_relaxed)) {
                spaceCV_.wait(lock);
            }
        }
        if (stopWorker_.load(std::memory_order_relaxed)) return;
        FrameWriteJob job(std::move(image), std::string(), WriteFormat::VIDEO);
        job.video = video;
        job.sequence = stream->submitted++;
        jobs_.push(std::move(job));
        queued_.fetch_add(1, std::memory_order_relaxed);
        lock.unlock();
        jobCV_.notify_one();
    }

    ///@brief Writes a video's remaining frames and finishes the file. Blocks until it is on disk
    ///@param video Id from openVideo
    ///@return False if the id is unknown or any frame failed to write
    bool closeVideo(int video) {
        u_lock lock(queueMutex_);
        VideoStream* stream = findVideo(video);
        if (!stream) return false;
        while (stream->flushing || stream->written + stream->ready.size() != stream->submitted) {
            videoCV_.wait(lock);
        }
        flushVideo(lock, *stream, true);
        std::unique_ptr<VideoStream> closing = std::move(videos_[size_t(video)]);
        lock.unlock();
        const bool closed = closing->avi.close();
        return closed && !closing->failed;
    }

    ///@brief Blocks until every queued job is done. Video frames short of a full batch stay in
    ///       memory until closeVideo
    void drain() {
        //TIME_FUNCTION;
        u_lock lock(queueMutex_);
        while (!jobs_.empty() || active_.load(std::memory_order_relaxed) != 0) {
            idleCV_.wait(lock);
        }
    }

    ///@brief Drains outstanding work then joins the workers
    void shutdown() {
        if (stopWorker_.load(std::memory_order_relaxed)) return;
        drain();
        for (size_t i = 0; i < videos_.size(); ++i) {
            if (videos_[i]) closeVideo(int(i));
        }
        u_lock lock(queueMutex_);
        stopWorker_.store(true, std::memory_order_relaxed);
        lock.unlock();
        jobCV_.notify_all();
        spaceCV_.notify_all();
        for (std::thread& t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
    }

    ///@brief Frames handed to the writer since construction
    uint64_t queuedCount() const {
        return queued_.load(std::memory_order_relaxed);
    }

    ///@brief Frames fully flushed to disk
    uint64_t writtenCount() const {
        return written_.load(std::memory_order_relaxed);
    }

    ///@brief Jobs still waiting or in flight
    size_t pending() const {
        s_lock lock(queueMutex_);
        return jobs_.size() + active_.load(std::memory_order_relaxed);
    }

private:
    ///@brief Pulls jobs off the queue until shutdown
    void workerLoop() {
        for (;;) {
            u_lock lock(queueMutex_);
            while (jobs_.empty() && !stopWorker_.load(std::memory_order_relaxed)) {
                jobCV_.wait(lock);
            }
            if (jobs_.empty() && stopWorker_.load(std::memory_order_relaxed)) return;

            FrameWriteJob job = std::move(jobs_.front());
            jobs_.pop();
            active_.fetch_add(1, std::memory_order_relaxed);
            lock.unlock();
            spaceCV_.notify_one();

            writeJob(job);

            lock.lock();
            active_.fetch_sub(1, std::memory_order_relaxed);
            written_.fetch_add(1, std::memory_order_relaxed);
            lock.unlock();
            idleCV_.notify_all();
        }
    }

    ///@brief Encodes and writes a single job
    void writeJob(FrameWriteJob& job) {
        //TIME_FUNCTION;
        switch (job.format) {
            case WriteFormat::BMP:
                BMPWriter::saveBMP(job.path, job.image);
                break;
            case WriteFormat::VIDEO:
                queueVideoFrame(job);
                break;
        }
    }

    ///@brief The open video with this id, or null. Caller holds queueMutex_
    VideoStream* findVideo(int video) {
        if (video < 0 || size_t(video) >= videos_.size()) return nullptr;
        return videos_[size_t(video)].get();
    }

    ///@brief Encodes a video frame, parks the coded frame in order, and writes a batch if one is complete
    void queueVideoFrame(FrameWriteJob& job) {
        u_lock lock(queueMutex_);
        VideoStream* stream = findVideo(job.video);   // stays alive: closeVideo waits for this frame
        lock.unlock();
        if (!stream) return;
        std::vector<uint8_t> coded;
        if (!stream->avi.encodeFrame(job.image, coded)) coded.clear();   // wrong size: an empty chunk fails the write
        job.image.recycle();
        lock.lock();
        stream->ready.emplace(job.sequence, std::move(coded));
        flushVideo(lock, *stream, false);
        lock.unlock();
        videoCV_.notify_all();
    }

    ///@brief Writes the frames that are next in line, a batch at a time (or all of them when
    ///       finishing). Only one thread writes a video at once; the lock is released while writing
    ///@param lock Held on entry and on return
    ///@param finish Write a final partial batch too
    void flushVideo(u_lock& lock, VideoStream& stream, bool finish) {
        while (!stream.flushing) {
            size_t run = 0;
            for (std::map<uint64_t, std::vector<uint8_t>>::iterator it = stream.ready.begin();
                 it != stream.ready.end() && it->first == stream.written + run && run < stream.batch; ++it) {
                ++run;
            }
            if (run == 0 || (!finish && run < stream.batch)) return;

            std::vector<std::vector<uint8_t>> batch;
            batch.reserve(run);
            for (size_t i = 0; i < run; ++i) {
                std::map<uint64_t, std::vector<uint8_t>>::iterator it = stream.ready.begin();
                batch.push_back(std::move(it->second));
                stream.ready.erase(it);
            }
            stream.flushing = true;
            const bool failedBefore = stream.failed;
            lock.unlock();

            bool ok = !failedBefore;
            for (std::vector<uint8_t>& coded : batch) {
                if (ok) ok = !coded.empty() && stream.avi.addEncodedFrame(coded);
                std::vector<uint8_t>().swap(coded);   // gone from memory as soon as it is saved
            }
            if (!ok && !failedBefore) std::cerr << "FrameWriter: video write failed" << std::endl;

            lock.lock();
            stream.written += run;
            stream.failed = stream.failed || !ok;
            stream.flushing = false;
            videoCV_.notify_all();
        }
    }

    mutable std::shared_mutex queueMutex_;
    std::queue<FrameWriteJob> jobs_;
    std::condition_variable_any jobCV_;
    std::condition_variable_any spaceCV_;
    std::condition_variable_any idleCV_;
    std::condition_variable_any videoCV_;
    std::vector<std::unique_ptr<VideoStream>> videos_;
    std::vector<std::thread> workers_;
    std::atomic<bool> stopWorker_{false};
    std::atomic<size_t> active_{0};
    std::atomic<uint64_t> queued_{0};
    std::atomic<uint64_t> written_{0};
    size_t maxQueued_ = 8;
};

}

#endif