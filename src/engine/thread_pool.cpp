#include <engine/thread_pool.h>

#include <algorithm>

namespace moteur {

ThreadPool::ThreadPool(int n_threads) {
  if (n_threads <= 1) return;
  workers_.reserve(static_cast<std::size_t>(n_threads - 1));
  for (int i = 0; i < n_threads - 1; ++i) {
    workers_.emplace_back([this] { worker_loop(); });
  }
}

ThreadPool::~ThreadPool() {
  {
    std::lock_guard<std::mutex> lock(mu_);
    stop_ = true;
    cv_.notify_all();
  }
  for (auto& t : workers_) t.join();
}

void ThreadPool::parallel_for(std::size_t n, std::size_t grain, const std::function<void(std::size_t, std::size_t)>& fn) {
  if (workers_.empty() || n <= grain) {
    fn(0, n);
    return;
  }

  Job job;
  job.n = n;
  job.grain = std::max<std::size_t>(1, grain);
  job.fn = &fn;
  job.running.store(static_cast<int>(workers_.size()), std::memory_order_release);

  {
    std::lock_guard<std::mutex> lock(mu_);
    job_ = &job;
    cv_.notify_all();
  }

  // Main thread also participates.
  while (true) {
    std::size_t start = job.next.fetch_add(job.grain, std::memory_order_relaxed);
    if (start >= job.n) break;
    std::size_t end = std::min(job.n, start + job.grain);
    fn(start, end);
  }

  // Wait workers.
  while (job.running.load(std::memory_order_acquire) != 0) std::this_thread::yield();
  job.done.store(true, std::memory_order_release);

  {
    std::lock_guard<std::mutex> lock(mu_);
    job_ = nullptr;
  }
}

void ThreadPool::worker_loop() {
  while (true) {
    Job* job = nullptr;
    {
      std::unique_lock<std::mutex> lock(mu_);
      cv_.wait(lock, [&] { return stop_ || job_ != nullptr; });
      if (stop_) return;
      job = job_;
    }
    if (!job) continue;

    const auto& fn = *job->fn;
    while (true) {
      std::size_t start = job->next.fetch_add(job->grain, std::memory_order_relaxed);
      if (start >= job->n) break;
      std::size_t end = std::min(job->n, start + job->grain);
      fn(start, end);
    }
    job->running.fetch_sub(1, std::memory_order_acq_rel);

    // Wait job reset to avoid spinning if job_ stays set for next job.
    while (!job->done.load(std::memory_order_acquire)) std::this_thread::yield();
  }
}

}  // namespace moteur

