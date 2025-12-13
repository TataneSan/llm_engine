#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace moteur {

class ThreadPool {
 public:
  explicit ThreadPool(int n_threads);
  ~ThreadPool();

  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  int size() const { return static_cast<int>(workers_.size()); }

  void parallel_for(std::size_t n, std::size_t grain, const std::function<void(std::size_t, std::size_t)>& fn);

 private:
  struct Job {
    std::atomic<std::size_t> next{0};
    std::size_t n = 0;
    std::size_t grain = 1;
    const std::function<void(std::size_t, std::size_t)>* fn = nullptr;
    std::atomic<int> running{0};
    std::atomic<bool> done{false};
  };

  void worker_loop();

  std::mutex mu_;
  std::condition_variable cv_;
  bool stop_ = false;
  Job* job_ = nullptr;
  std::vector<std::thread> workers_;
};

}  // namespace moteur

