#include <engine/mapped_file.h>

#include <cerrno>
#include <cstring>
#include <stdexcept>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace moteur {

static std::runtime_error sys_err(const std::string& what) {
  return std::runtime_error(what + ": " + std::strerror(errno));
}

MappedFile::MappedFile(const std::string& path) : path_(path) {
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) throw sys_err("open(" + path + ")");

  struct stat st {};
  if (::fstat(fd, &st) != 0) {
    ::close(fd);
    throw sys_err("fstat(" + path + ")");
  }
  if (st.st_size <= 0) {
    ::close(fd);
    throw std::runtime_error("Empty file: " + path);
  }
  size_ = static_cast<std::size_t>(st.st_size);

  void* p = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (p == MAP_FAILED) throw sys_err("mmap(" + path + ")");
  data_ = static_cast<std::uint8_t*>(p);
}

MappedFile::MappedFile(MappedFile&& other) noexcept {
  path_ = std::move(other.path_);
  data_ = other.data_;
  size_ = other.size_;
  other.data_ = nullptr;
  other.size_ = 0;
}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
  if (this == &other) return *this;
  reset();
  path_ = std::move(other.path_);
  data_ = other.data_;
  size_ = other.size_;
  other.data_ = nullptr;
  other.size_ = 0;
  return *this;
}

MappedFile::~MappedFile() { reset(); }

void MappedFile::reset() {
  if (data_) {
    ::munmap(static_cast<void*>(data_), size_);
    data_ = nullptr;
    size_ = 0;
  }
}

}  // namespace moteur

