// Native C++20 Performance Core & RAM Governor for HardSub Extractor (Phase 1)
// Compiles cleanly under -std=c++20 -Wall -Wextra -Wpedantic -Werror
// -Wshadow -Wconversion -Wsign-conversion -Wnull-dereference -Wold-style-cast
// -Wcast-qual -Wformat=2 -fanalyzer -D_GLIBCXX_ASSERTIONS.

#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int kMaskHeight = 48;
constexpr int kMaskMinWidth = 48;
constexpr int kMaskMaxWidth = 240;
constexpr int kMaxImageDim = 16384;

std::wstring utf8_to_wide(const char* s) {
    if (!s || !*s) return L"";
    const int n = MultiByteToWideChar(CP_UTF8, 0, s, -1, nullptr, 0);
    if (n <= 1) return L"";
    std::wstring out(static_cast<size_t>(n - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s, -1, out.data(), n);
    return out;
}

std::wstring quote_win_arg(const std::wstring& arg) {
    if (arg.empty()) return L"\"\"";
    const bool needs_quote = arg.find_first_of(L" \t\n\v\"") != std::wstring::npos;
    if (!needs_quote) return arg;
    std::wstring out = L"\"";
    int backslashes = 0;
    for (const wchar_t ch : arg) {
        if (ch == L'\\') {
            ++backslashes;
        } else if (ch == L'"') {
            out.append(static_cast<size_t>(backslashes * 2 + 1), L'\\');
            out.push_back(L'"');
            backslashes = 0;
        } else {
            if (backslashes > 0) {
                out.append(static_cast<size_t>(backslashes), L'\\');
                backslashes = 0;
            }
            out.push_back(ch);
        }
    }
    if (backslashes > 0) {
        out.append(static_cast<size_t>(backslashes * 2), L'\\');
    }
    out.push_back(L'"');
    return out;
}

struct ScopedHandle {
    HANDLE h = nullptr;
    ScopedHandle() = default;
    explicit ScopedHandle(HANDLE handle) : h(handle) {}
    ~ScopedHandle() { reset(); }
    ScopedHandle(const ScopedHandle&) = delete;
    ScopedHandle& operator=(const ScopedHandle&) = delete;
    ScopedHandle(ScopedHandle&& o) noexcept : h(o.h) { o.h = nullptr; }
    ScopedHandle& operator=(ScopedHandle&& o) noexcept {
        if (this != &o) {
            reset();
            h = o.h;
            o.h = nullptr;
        }
        return *this;
    }
    void reset(HANDLE next = nullptr) {
        if (h && h != INVALID_HANDLE_VALUE) {
            CloseHandle(h);
        }
        h = next;
    }
    bool valid() const { return h != nullptr && h != INVALID_HANDLE_VALUE; }
};

uint64_t query_process_rss_mb() {
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    pmc.cb = sizeof(pmc);
    if (GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof(pmc))) {
        return static_cast<uint64_t>(pmc.WorkingSetSize / (1024ULL * 1024ULL));
    }
    return 0;
}

void query_system_mem_mb(uint64_t& total_mb, uint64_t& avail_mb) {
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        total_mb = static_cast<uint64_t>(ms.ullTotalPhys / (1024ULL * 1024ULL));
        avail_mb = static_cast<uint64_t>(ms.ullAvailPhys / (1024ULL * 1024ULL));
    } else {
        total_mb = 4096;
        avail_mb = 2048;
    }
}

uint64_t clamp_ram_budget_mb_impl(uint64_t requested_mb, uint64_t total_phys_mb) {
    const uint64_t max_cap_mb = std::max<uint64_t>(512ULL, total_phys_mb / 2ULL);
    if (requested_mb == 0) {
        return std::min<uint64_t>(2048ULL, max_cap_mb);
    }
    return std::clamp<uint64_t>(requested_mb, 512ULL, max_cap_mb);
}

bool valid_bgr_Dims_and_stride(int width, int height, int stride, int& effective_stride) {
    if (width <= 0 || height <= 0 || width > kMaxImageDim || height > kMaxImageDim) {
        return false;
    }
    const int min_stride = width * 3;
    if (height == 1) {
        effective_stride = min_stride;
        return true;
    }
    effective_stride = (stride == 0) ? min_stride : stride;
    return effective_stride >= min_stride;
}

// Fast integer box downsampler for BGR24 images (matches INTER_AREA on downscale).
void resize_bgr_area(
    const uint8_t* src,
    int src_w,
    int src_h,
    size_t src_stride,
    uint8_t* dst,
    int dst_w,
    int dst_h
) {
    const size_t dst_row_bytes = static_cast<size_t>(dst_w) * 3U;
    if (src_w == dst_w && src_h == dst_h) {
        for (int y = 0; y < dst_h; ++y) {
            const size_t sy = static_cast<size_t>(y);
            std::memcpy(dst + sy * dst_row_bytes, src + sy * src_stride, dst_row_bytes);
        }
        return;
    }
    if (src_w >= dst_w && src_h >= dst_h) {
        int ix0_arr[kMaskMaxWidth > 320 ? kMaskMaxWidth : 320];
        int ix1_arr[kMaskMaxWidth > 320 ? kMaskMaxWidth : 320];
        const bool cached_x = (dst_w <= 320);
        if (cached_x) {
            for (int dx = 0; dx < dst_w; ++dx) {
                const int x0 = (dx * src_w) / dst_w;
                const int x1 = std::max(x0 + 1, ((dx + 1) * src_w) / dst_w);
                ix0_arr[dx] = x0;
                ix1_arr[dx] = std::min(src_w, x1);
            }
        }
        for (int dy = 0; dy < dst_h; ++dy) {
            const int y0 = (dy * src_h) / dst_h;
            const int y1 = std::min(src_h, std::max(y0 + 1, ((dy + 1) * src_h) / dst_h));
            uint8_t* out_row = dst + static_cast<size_t>(dy) * dst_row_bytes;
            for (int dx = 0; dx < dst_w; ++dx) {
                const int x0 = cached_x ? ix0_arr[dx] : (dx * src_w) / dst_w;
                const int x1 = cached_x ? ix1_arr[dx] : std::min(src_w, std::max(x0 + 1, ((dx + 1) * src_w) / dst_w));
                uint32_t acc_b = 0U;
                uint32_t acc_g = 0U;
                uint32_t acc_r = 0U;
                uint32_t cnt = 0U;
                for (int sy = y0; sy < y1; ++sy) {
                    const uint8_t* row = src + static_cast<size_t>(sy) * src_stride;
                    for (int sx = x0; sx < x1; ++sx) {
                        const size_t off = static_cast<size_t>(sx) * 3U;
                        acc_b += row[off + 0U];
                        acc_g += row[off + 1U];
                        acc_r += row[off + 2U];
                        ++cnt;
                    }
                }
                const uint32_t half = cnt / 2U;
                const size_t doff = static_cast<size_t>(dx) * 3U;
                out_row[doff + 0U] = static_cast<uint8_t>((acc_b + half) / cnt);
                out_row[doff + 1U] = static_cast<uint8_t>((acc_g + half) / cnt);
                out_row[doff + 2U] = static_cast<uint8_t>((acc_r + half) / cnt);
            }
        }
        return;
    }

    const double scale_x = static_cast<double>(src_w) / static_cast<double>(dst_w);
    const double scale_y = static_cast<double>(src_h) / static_cast<double>(dst_h);

    for (int dy = 0; dy < dst_h; ++dy) {
        const double sy0 = static_cast<double>(dy) * scale_y;
        const double sy1 = static_cast<double>(dy + 1) * scale_y;
        const int iy0 = std::max(0, static_cast<int>(std::floor(sy0)));
        const int iy1 = std::min(src_h - 1, static_cast<int>(std::floor(sy1 - 1e-9)));

        uint8_t* out_row = dst + static_cast<size_t>(dy) * dst_row_bytes;
        for (int dx = 0; dx < dst_w; ++dx) {
            const double sx0 = static_cast<double>(dx) * scale_x;
            const double sx1 = static_cast<double>(dx + 1) * scale_x;
            const int ix0 = std::max(0, static_cast<int>(std::floor(sx0)));
            const int ix1 = std::min(src_w - 1, static_cast<int>(std::floor(sx1 - 1e-9)));

            double acc_b = 0.0;
            double acc_g = 0.0;
            double acc_r = 0.0;
            double acc_w = 0.0;
            for (int sy = iy0; sy <= iy1; ++sy) {
                const double wy = std::min(sy1, static_cast<double>(sy + 1)) -
                                  std::max(sy0, static_cast<double>(sy));
                if (wy <= 0.0) continue;
                const uint8_t* row = src + static_cast<size_t>(sy) * src_stride;
                for (int sx = ix0; sx <= ix1; ++sx) {
                    const double wx = std::min(sx1, static_cast<double>(sx + 1)) -
                                      std::max(sx0, static_cast<double>(sx));
                    if (wx <= 0.0) continue;
                    const double w = wx * wy;
                    const size_t off = static_cast<size_t>(sx) * 3U;
                    acc_b += w * static_cast<double>(row[off + 0U]);
                    acc_g += w * static_cast<double>(row[off + 1U]);
                    acc_r += w * static_cast<double>(row[off + 2U]);
                    acc_w += w;
                }
            }
            const double inv = (acc_w > 0.0) ? (1.0 / acc_w) : 1.0;
            const size_t doff = static_cast<size_t>(dx) * 3U;
            out_row[doff + 0U] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(acc_b * inv)), 0, 255));
            out_row[doff + 1U] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(acc_g * inv)), 0, 255));
            out_row[doff + 2U] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(acc_r * inv)), 0, 255));
        }
    }
}

void build_subtitle_mask_core(
    const uint8_t* roi_bgr,
    int width,
    int height,
    size_t stride,
    uint8_t* out_mask,
    int sig_w,
    int sig_h
) {
    // Scratch buffers sized for max possible sig_w * sig_h = 240 * 48 = 11520 pixels.
    constexpr size_t kMaxMaskPixels = static_cast<size_t>(kMaskMaxWidth) * static_cast<size_t>(kMaskHeight);
    uint8_t small_bgr[kMaxMaskPixels * 3U];
    uint8_t bright[kMaxMaskPixels];
    uint8_t dark[kMaxMaskPixels];
    uint8_t dark_tmp[kMaxMaskPixels];
    uint8_t dark_near[kMaxMaskPixels];

    resize_bgr_area(roi_bgr, width, height, stride, small_bgr, sig_w, sig_h);

    const size_t n = static_cast<size_t>(sig_w) * static_cast<size_t>(sig_h);
    for (size_t i = 0; i < n; ++i) {
        const size_t px = i * 3U;
        const int b = static_cast<int>(small_bgr[px + 0U]);
        const int g = static_cast<int>(small_bgr[px + 1U]);
        const int r = static_cast<int>(small_bgr[px + 2U]);

        const int vmax = std::max({b, g, r});
        const int vmin = std::min({b, g, r});
        const int diff = vmax - vmin;
        const int sat = (vmax == 0) ? 0 : (255 * diff + vmax / 2) / vmax;

        int hue = 0;
        if (diff != 0) {
            if (vmax == r) {
                hue = static_cast<int>(std::lround(30.0 * static_cast<double>(g - b) / static_cast<double>(diff)));
            } else if (vmax == g) {
                hue = 60 + static_cast<int>(std::lround(30.0 * static_cast<double>(b - r) / static_cast<double>(diff)));
            } else {
                hue = 120 + static_cast<int>(std::lround(30.0 * static_cast<double>(r - g) / static_cast<double>(diff)));
            }
            if (hue < 0) hue += 180;
            if (hue >= 180) hue -= 180;
        }

        const int gray = (1868 * b + 9617 * g + 4899 * r + 8192) >> 14;
        const bool is_white = (vmax >= 180 && sat <= 75);
        const bool is_yellow = (hue >= 14 && hue <= 44 && sat >= 70 && vmax >= 150);

        bright[i] = (is_white || is_yellow) ? 255U : 0U;
        dark[i] = (gray <= 110) ? 255U : 0U;
    }

    auto dilate3x3 = [sig_w, sig_h](const uint8_t* src, uint8_t* dst) {
        const size_t w_sz = static_cast<size_t>(sig_w);
        for (int y = 0; y < sig_h; ++y) {
            const int y0 = std::max(0, y - 1);
            const int y1 = std::min(sig_h - 1, y + 1);
            const size_t dy_off = static_cast<size_t>(y) * w_sz;
            for (int x = 0; x < sig_w; ++x) {
                const int x0 = std::max(0, x - 1);
                const int x1 = std::min(sig_w - 1, x + 1);
                uint8_t hit = 0U;
                for (int yy = y0; yy <= y1 && !hit; ++yy) {
                    const uint8_t* row = src + static_cast<size_t>(yy) * w_sz;
                    for (int xx = x0; xx <= x1; ++xx) {
                        if (row[static_cast<size_t>(xx)]) {
                            hit = 255U;
                            break;
                        }
                    }
                }
                dst[dy_off + static_cast<size_t>(x)] = hit;
            }
        }
    };

    dilate3x3(dark, dark_tmp);
    dilate3x3(dark_tmp, dark_near);

    for (size_t i = 0; i < n; ++i) {
        out_mask[i] = (bright[i] && dark_near[i]) ? 255U : 0U;
    }
}

bool has_subtitle_like_content_core(const uint8_t* mask, int w, int h, double min_ratio) {
    if (w <= 0 || h <= 0) return false;
    if (!std::isfinite(min_ratio)) min_ratio = 0.004;
    const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
    const size_t w_sz = static_cast<size_t>(w);

    size_t nonzero = 0;
    for (size_t i = 0; i < n; ++i) {
        if (mask[i]) ++nonzero;
    }
    const double ratio = static_cast<double>(nonzero) / static_cast<double>(n);
    if (ratio < min_ratio || ratio > 0.55) return false;

    int active_cols = 0;
    for (int x = 0; x < w; ++x) {
        int col_cnt = 0;
        const size_t x_sz = static_cast<size_t>(x);
        for (int y = 0; y < h; ++y) {
            if (mask[static_cast<size_t>(y) * w_sz + x_sz]) {
                if (++col_cnt >= 2) {
                    ++active_cols;
                    break;
                }
            }
        }
    }
    const int req_cols = std::max(6, static_cast<int>(static_cast<double>(w) * 0.04));
    return active_cols >= req_cols;
}

double measure_mask_change_core(const uint8_t* prev_mask, const uint8_t* curr_mask, size_t n) {
    if (!prev_mask || !curr_mask || n == 0U) return 100.0;
    size_t union_cnt = 0;
    size_t inter_cnt = 0;
    for (size_t i = 0; i < n; ++i) {
        const bool p = prev_mask[i] != 0U;
        const bool c = curr_mask[i] != 0U;
        union_cnt += (p || c) ? 1U : 0U;
        inter_cnt += (p && c) ? 1U : 0U;
    }
    if (union_cnt == 0U) return 0.0;
    return (1.0 - static_cast<double>(inter_cnt) / static_cast<double>(union_cnt)) * 100.0;
}

double measure_mask_change_stable_core(
    const uint8_t* prev_mask,
    const uint8_t* curr_mask,
    int width,
    int height
) {
    if (!prev_mask || !curr_mask || width <= 0 || height <= 0 ||
        width > kMaxImageDim || height > kMaxImageDim) {
        return 100.0;
    }
    const size_t w_sz = static_cast<size_t>(width);
    size_t union_cnt = 0;
    size_t inter_cnt = 0;
    for (int y = 0; y < height; ++y) {
        const int y0 = std::max(0, y - 1);
        const int y1 = std::min(height - 1, y + 1);
        for (int x = 0; x < width; ++x) {
            const int x0 = std::max(0, x - 1);
            const int x1 = std::min(width - 1, x + 1);
            bool p_hit = false;
            bool c_hit = false;
            for (int yy = y0; yy <= y1 && !(p_hit && c_hit); ++yy) {
                const size_t row = static_cast<size_t>(yy) * w_sz;
                for (int xx = x0; xx <= x1; ++xx) {
                    const size_t idx = row + static_cast<size_t>(xx);
                    p_hit = p_hit || (prev_mask[idx] != 0U);
                    c_hit = c_hit || (curr_mask[idx] != 0U);
                }
            }
            if (p_hit || c_hit) ++union_cnt;
            if (p_hit && c_hit) ++inter_cnt;
        }
    }
    if (union_cnt == 0U) return 0.0;
    return (1.0 - static_cast<double>(inter_cnt) / static_cast<double>(union_cnt)) * 100.0;
}

double compute_sharpness_core(const uint8_t* roi_bgr, int width, int height, size_t stride) {
    if (!roi_bgr || width < 3 || height < 3) return 0.0;
    const int dw = std::min(320, width);
    const int dh = std::min(64, height);
    const size_t dw_sz = static_cast<size_t>(dw);
    const size_t dh_sz = static_cast<size_t>(dh);
    const size_t n = dw_sz * dh_sz;

    std::vector<uint8_t> small_bgr(n * 3U);
    resize_bgr_area(roi_bgr, width, height, stride, small_bgr.data(), dw, dh);

    std::vector<uint8_t> gray(n);
    for (size_t i = 0; i < n; ++i) {
        const size_t px = i * 3U;
        const int b = static_cast<int>(small_bgr[px + 0U]);
        const int g = static_cast<int>(small_bgr[px + 1U]);
        const int r = static_cast<int>(small_bgr[px + 2U]);
        gray[i] = static_cast<uint8_t>((1868 * b + 9617 * g + 4899 * r + 8192) >> 14);
    }

    auto reflect_idx = [](int i, int limit) -> size_t {
        if (limit <= 1) return 0U;
        if (i < 0) return static_cast<size_t>(std::min(limit - 1, -i));
        if (i >= limit) return static_cast<size_t>(std::max(0, 2 * limit - 2 - i));
        return static_cast<size_t>(i);
    };

    double sum = 0.0;
    double sum_sq = 0.0;
    for (int y = 0; y < dh; ++y) {
        const size_t ym = reflect_idx(y - 1, dh) * dw_sz;
        const size_t yc = static_cast<size_t>(y) * dw_sz;
        const size_t yp = reflect_idx(y + 1, dh) * dw_sz;
        for (int x = 0; x < dw; ++x) {
            const size_t xm = reflect_idx(x - 1, dw);
            const size_t xc = static_cast<size_t>(x);
            const size_t xp = reflect_idx(x + 1, dw);
            const double lap = static_cast<double>(gray[ym + xc]) +
                               static_cast<double>(gray[yp + xc]) +
                               static_cast<double>(gray[yc + xm]) +
                               static_cast<double>(gray[yc + xp]) -
                               4.0 * static_cast<double>(gray[yc + xc]);
            sum += lap;
            sum_sq += lap * lap;
        }
    }
    const double mean = sum / static_cast<double>(n);
    return std::max(0.0, (sum_sq / static_cast<double>(n)) - mean * mean);
}

// FFmpeg stderr showinfo line parser: extracts (n, pts_time_sec)
bool parse_showinfo_pts(const std::string& line, int64_t& out_n, double& out_pts_sec) {
    const size_t pos_pts = line.find("pts_time:");
    if (pos_pts == std::string::npos) return false;
    const char* p = line.c_str() + pos_pts + 9U;
    char* endp = nullptr;
    out_pts_sec = std::strtod(p, &endp);
    if (endp == p || !std::isfinite(out_pts_sec) || out_pts_sec < 0.0) return false;

    out_n = -1;
    size_t pos_n = line.find(" n:");
    if (pos_n == std::string::npos && line.rfind("n:", 0) == 0) pos_n = 0;
    if (pos_n != std::string::npos) {
        const char* np = line.c_str() + pos_n + (line[pos_n] == ' ' ? 3U : 2U);
        while (*np == ' ') ++np;
        char* endn = nullptr;
        const long long nval = std::strtoll(np, &endn, 10);
        if (endn != np) out_n = static_cast<int64_t>(nval);
    }
    return true;
}

bool read_exact_pipe(HANDLE hPipe, uint8_t* dst, size_t n_bytes, std::atomic<bool>& stop_flag) {
    size_t got = 0;
    while (got < n_bytes) {
        if (stop_flag.load(std::memory_order_relaxed)) return false;
        const DWORD chunk_req = static_cast<DWORD>(std::min<size_t>(n_bytes - got, 65536U));
        DWORD nread = 0;
        if (!ReadFile(hPipe, dst + got, chunk_req, &nread, nullptr) || nread == 0) {
            return false;
        }
        got += static_cast<size_t>(nread);
    }
    return true;
}

}  // namespace

// --------------------------------------------------------------------------- Exported C ABI Types

extern "C" {

typedef struct HS_MemoryStats {
    uint64_t total_phys_mb;
    uint64_t avail_phys_mb;
    uint64_t process_rss_mb;
    uint64_t max_allowed_cap_mb;
    uint64_t budget_mb;
    uint64_t active_buffer_bytes;
} HS_MemoryStats;

typedef struct HS_ChunkSpec {
    int32_t chunk_idx;
    int64_t start_ms;
    int64_t end_ms;
} HS_ChunkSpec;

typedef struct HS_EventItem {
    int32_t chunk_idx;
    int64_t start_ms;
    int64_t end_ms;
    int32_t is_blank;
    int32_t width;
    int32_t height;
    const uint8_t* bgr_data;
    int32_t data_bytes;
    void* _internal_slot;
} HS_EventItem;

typedef struct HS_StreamProgress {
    int64_t current_ms;
    uint64_t sampled_frames;
    uint64_t skipped_unchanged;
    uint64_t events_emitted;
    uint64_t active_buffer_bytes;
    uint64_t process_rss_mb;
    uint64_t budget_mb;
    int32_t queue_depth;
    int32_t active_workers;
    int32_t using_hwaccel;
    int32_t finished;
    int32_t has_error;
} HS_StreamProgress;

__declspec(dllexport) int hs_get_memory_stats(uint64_t requested_budget_mb, HS_MemoryStats* out) {
    if (!out) return -1;
    uint64_t total_mb = 0;
    uint64_t avail_mb = 0;
    query_system_mem_mb(total_mb, avail_mb);
    out->total_phys_mb = total_mb;
    out->avail_phys_mb = avail_mb;
    out->process_rss_mb = query_process_rss_mb();
    out->max_allowed_cap_mb = std::max<uint64_t>(512ULL, total_mb / 2ULL);
    out->budget_mb = clamp_ram_budget_mb_impl(requested_budget_mb, total_mb);
    out->active_buffer_bytes = 0;
    return 0;
}

__declspec(dllexport) uint64_t hs_clamp_ram_budget_mb(uint64_t requested_mb) {
    uint64_t total_mb = 0;
    uint64_t avail_mb = 0;
    query_system_mem_mb(total_mb, avail_mb);
    return clamp_ram_budget_mb_impl(requested_mb, total_mb);
}

__declspec(dllexport) void hs_subtitle_mask_dims(int roi_w, int roi_h, int* out_w, int* out_h) {
    const int safe_w = std::max(1, roi_w);
    const int safe_h = std::max(1, roi_h);
    const int sh = kMaskHeight;
    const int sw = std::clamp(
        static_cast<int>(std::lround(static_cast<double>(safe_w) * (static_cast<double>(sh) / static_cast<double>(safe_h)))),
        kMaskMinWidth,
        kMaskMaxWidth
    );
    if (out_w) *out_w = sw;
    if (out_h) *out_h = sh;
}

__declspec(dllexport) int hs_build_subtitle_mask(
    const uint8_t* roi_bgr,
    int width,
    int height,
    int stride,
    uint8_t* out_mask,
    int* out_w,
    int* out_h
) {
    int eff_stride = 0;
    if (!roi_bgr || !out_mask || !valid_bgr_Dims_and_stride(width, height, stride, eff_stride)) {
        return -1;
    }
    int sw = 0;
    int sh = 0;
    hs_subtitle_mask_dims(width, height, &sw, &sh);
    build_subtitle_mask_core(roi_bgr, width, height, static_cast<size_t>(eff_stride), out_mask, sw, sh);
    if (out_w) *out_w = sw;
    if (out_h) *out_h = sh;
    return 0;
}

__declspec(dllexport) int hs_has_subtitle_like_content(
    const uint8_t* mask,
    int width,
    int height,
    double min_ratio
) {
    if (!mask || width <= 0 || height <= 0 || width > kMaxImageDim || height > kMaxImageDim) {
        return 0;
    }
    return has_subtitle_like_content_core(mask, width, height, min_ratio) ? 1 : 0;
}

__declspec(dllexport) double hs_measure_mask_change(
    const uint8_t* prev_mask,
    const uint8_t* curr_mask,
    int n_bytes
) {
    if (n_bytes <= 0) return 100.0;
    return measure_mask_change_core(prev_mask, curr_mask, static_cast<size_t>(n_bytes));
}

__declspec(dllexport) double hs_measure_mask_change_stable(
    const uint8_t* prev_mask,
    const uint8_t* curr_mask,
    int width,
    int height
) {
    return measure_mask_change_stable_core(prev_mask, curr_mask, width, height);
}

__declspec(dllexport) double hs_compute_sharpness(
    const uint8_t* roi_bgr,
    int width,
    int height,
    int stride
) {
    int eff_stride = 0;
    if (!roi_bgr || !valid_bgr_Dims_and_stride(width, height, stride, eff_stride)) {
        return 0.0;
    }
    return compute_sharpness_core(roi_bgr, width, height, static_cast<size_t>(eff_stride));
}

}  // extern "C"

// --------------------------------------------------------------------------- Streaming Native Extractor

namespace {

struct QueuedEvent {
    int32_t chunk_idx = 0;
    int64_t start_ms = 0;
    int64_t end_ms = 0;
    int32_t is_blank = 0;
    int32_t width = 0;
    int32_t height = 0;
    std::vector<uint8_t> bgr_data;
};

struct StreamSession {
    std::wstring ffmpeg_w;
    std::wstring video_w;
    std::vector<HS_ChunkSpec> chunks;
    int crop_x = 0;
    int crop_y = 0;
    int crop_w = 16;
    int crop_h = 16;
    int out_w = 16;
    int out_h = 16;
    double sample_fps = 2.0;
    double mask_diff_thr = 25.0;
    int refine_blank_transitions = 1;
    int use_hwaccel = 0;
    std::vector<std::wstring> hw_flags;
    std::wstring hw_name;

    uint64_t ram_budget_mb = 2048;
    uint64_t queue_max_bytes = 64ULL * 1024ULL * 1024ULL;
    size_t queue_max_items = 128;

    std::atomic<bool> stop_flag{false};
    std::atomic<bool> pause_flag{false};

    std::mutex q_mtx;
    std::condition_variable q_not_empty;
    std::condition_variable q_has_space;
    std::deque<std::unique_ptr<QueuedEvent>> event_queue;
    uint64_t queued_bytes = 0;
    uint64_t inflight_released_bytes = 0;

    std::mutex proc_mtx;
    std::vector<HANDLE> child_procs;

    std::atomic<int64_t> current_ms{0};
    std::atomic<uint64_t> sampled_frames{0};
    std::atomic<uint64_t> skipped_unchanged{0};
    std::atomic<uint64_t> events_emitted{0};
    std::atomic<int32_t> active_workers{0};
    std::atomic<int32_t> using_hwaccel{0};
    std::atomic<int32_t> has_error{0};
    std::atomic<bool> producers_done{false};

    std::mutex err_mtx;
    std::string error_msg;

    std::vector<std::thread> workers;

    void register_child(HANDLE h) {
        std::lock_guard<std::mutex> lk(proc_mtx);
        child_procs.push_back(h);
    }

    void unregister_child(HANDLE h) {
        std::lock_guard<std::mutex> lk(proc_mtx);
        auto it = std::find(child_procs.begin(), child_procs.end(), h);
        if (it != child_procs.end()) child_procs.erase(it);
    }

    void terminate_all_children() {
        std::lock_guard<std::mutex> lk(proc_mtx);
        for (HANDLE h : child_procs) {
            if (h && h != INVALID_HANDLE_VALUE) {
                TerminateProcess(h, 1);
            }
        }
    }

    bool push_event(std::unique_ptr<QueuedEvent> ev) {
        const size_t ev_bytes = ev->bgr_data.size();
        std::unique_lock<std::mutex> lk(q_mtx);
        while (!stop_flag.load(std::memory_order_relaxed)) {
            const bool count_ok = event_queue.size() < queue_max_items;
            const bool bytes_ok = (queued_bytes + ev_bytes <= queue_max_bytes) || event_queue.empty();
            bool rss_ok = true;
            if (!event_queue.empty()) {
                uint64_t total_mb = 0;
                uint64_t avail_mb = 0;
                query_system_mem_mb(total_mb, avail_mb);
                const uint64_t rss_mb = query_process_rss_mb();
                const uint64_t soft_limit = (ram_budget_mb * 85ULL) / 100ULL;
                if ((soft_limit > 0 && rss_mb >= soft_limit) || avail_mb < 192ULL) {
                    rss_ok = false;
                }
            }
            if (count_ok && bytes_ok && rss_ok) break;
            q_has_space.wait_for(lk, std::chrono::milliseconds(50));
        }
        if (stop_flag.load(std::memory_order_relaxed)) return false;
        queued_bytes += ev_bytes;
        events_emitted.fetch_add(1, std::memory_order_relaxed);
        event_queue.push_back(std::move(ev));
        q_not_empty.notify_one();
        return true;
    }

    void run_worker(HS_ChunkSpec chunk) {
        const bool try_hw = (use_hwaccel != 0);
        const uint64_t frames_read = run_ffmpeg_pass(chunk, try_hw);
        if (try_hw && frames_read == 0 && !stop_flag.load(std::memory_order_relaxed)) {
            run_ffmpeg_pass(chunk, false);
        }
    }

    uint64_t run_ffmpeg_pass(const HS_ChunkSpec& chunk, bool hw) {
        SECURITY_ATTRIBUTES sa{};
        sa.nLength = sizeof(sa);
        sa.bInheritHandle = TRUE;

        HANDLE stdout_r = nullptr;
        HANDLE stdout_w = nullptr;
        HANDLE stderr_r = nullptr;
        HANDLE stderr_w = nullptr;
        if (!CreatePipe(&stdout_r, &stdout_w, &sa, 4 * 1024 * 1024) ||
            !CreatePipe(&stderr_r, &stderr_w, &sa, 256 * 1024)) {
            if (stdout_r) CloseHandle(stdout_r);
            if (stdout_w) CloseHandle(stdout_w);
            if (stderr_r) CloseHandle(stderr_r);
            if (stderr_w) CloseHandle(stderr_w);
            return 0;
        }
        SetHandleInformation(stdout_r, HANDLE_FLAG_INHERIT, 0);
        SetHandleInformation(stderr_r, HANDLE_FLAG_INHERIT, 0);

        ScopedHandle h_out_r(stdout_r), h_out_w(stdout_w), h_err_r(stderr_r), h_err_w(stderr_w);

        std::wstring cmd = quote_win_arg(ffmpeg_w) + L" -hide_banner -nostats -loglevel info";
        if (!hw) {
            cmd += L" -threads 2";
        }
        if (hw && !hw_flags.empty()) {
            for (const auto& f : hw_flags) {
                cmd += L" " + quote_win_arg(f);
            }
        }
        if (chunk.start_ms > 0) {
            wchar_t buf[64];
            std::swprintf(buf, 64, L"%.3f", static_cast<double>(chunk.start_ms) / 1000.0);
            cmd += L" -accurate_seek -ss ";
            cmd += buf;
        }
        cmd += L" -i " + quote_win_arg(video_w);
        if (chunk.end_ms > chunk.start_ms) {
            wchar_t buf[64];
            std::swprintf(buf, 64, L"%.3f", static_cast<double>(chunk.end_ms - chunk.start_ms) / 1000.0);
            cmd += L" -t ";
            cmd += buf;
        }

        wchar_t vf[512];
        const bool need_hwdownload = hw && (hw_name == L"D3D11VA" || hw_name == L"VA-API");
        if (need_hwdownload) {
            std::swprintf(
                vf, 512,
                L"fps=%.4f,showinfo=checksum=0,hwdownload,format=nv12,crop=%d:%d:%d:%d,scale=%d:%d",
                sample_fps, crop_w, crop_h, crop_x, crop_y, out_w, out_h
            );
        } else {
            std::swprintf(
                vf, 512,
                L"fps=%.4f,showinfo=checksum=0,crop=%d:%d:%d:%d,scale=%d:%d",
                sample_fps, crop_w, crop_h, crop_x, crop_y, out_w, out_h
            );
        }
        cmd += L" -vf " + quote_win_arg(vf) + L" -f rawvideo -pix_fmt bgr24 -";

        STARTUPINFOW si{};
        si.cb = sizeof(si);
        si.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
        si.wShowWindow = SW_HIDE;
        si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
        si.hStdOutput = h_out_w.h;
        si.hStdError = h_err_w.h;

        PROCESS_INFORMATION pi{};
        std::vector<wchar_t> cmd_mut(cmd.begin(), cmd.end());
        cmd_mut.push_back(L'\0');

        const BOOL ok = CreateProcessW(
            nullptr,
            cmd_mut.data(),
            nullptr,
            nullptr,
            TRUE,
            CREATE_NO_WINDOW,
            nullptr,
            nullptr,
            &si,
            &pi
        );
        h_out_w.reset();
        h_err_w.reset();

        if (!ok) {
            return 0;
        }
        ScopedHandle h_proc(pi.hProcess);
        ScopedHandle h_thread(pi.hThread);
        register_child(h_proc.h);

        std::mutex pts_mtx;
        std::deque<std::pair<int64_t, double>> pts_deque;
        std::thread err_thread([&]() {
            char buf[4096];
            std::string acc;
            DWORD nr = 0;
            while (ReadFile(h_err_r.h, buf, sizeof(buf), &nr, nullptr) && nr > 0) {
                acc.append(buf, nr);
                size_t nl = 0;
                while ((nl = acc.find('\n')) != std::string::npos) {
                    const std::string line = acc.substr(0, nl);
                    acc.erase(0, nl + 1);
                    int64_t fn = -1;
                    double psec = 0.0;
                    if (parse_showinfo_pts(line, fn, psec)) {
                        std::lock_guard<std::mutex> lk(pts_mtx);
                        pts_deque.emplace_back(fn, psec);
                    }
                }
            }
            if (!acc.empty()) {
                int64_t fn = -1;
                double psec = 0.0;
                if (parse_showinfo_pts(acc, fn, psec)) {
                    std::lock_guard<std::mutex> lk(pts_mtx);
                    pts_deque.emplace_back(fn, psec);
                }
            }
        });

        const size_t out_stride = static_cast<size_t>(out_w) * 3U;
        const size_t frame_bytes = out_stride * static_cast<size_t>(out_h);
        std::vector<uint8_t> curr_bgr(frame_bytes);
        int sig_w = 0;
        int sig_h = 0;
        hs_subtitle_mask_dims(out_w, out_h, &sig_w, &sig_h);
        std::vector<uint8_t> curr_mask(static_cast<size_t>(sig_w) * static_cast<size_t>(sig_h));

        std::vector<uint8_t> ev_best_bgr;
        std::vector<uint8_t> ev_mask;
        bool has_ev = false;
        double ev_best_sharp = -1.0;
        int64_t ev_start_ms = chunk.start_ms;
        int64_t ev_end_ms = chunk.start_ms;

        bool has_pts_base = false;
        int64_t pts_base_ms = 0;
        bool has_pending_pts = false;
        std::pair<int64_t, double> pending_pts{0, 0.0};

        const double step_ms = 1000.0 / sample_fps;
        uint64_t frame_idx = 0;

        auto flush_ev = [&](int64_t next_ms) {
            if (!has_ev) return;
            int64_t final_end = (next_ms >= 0) ? next_ms : ev_end_ms;
            const int64_t min_dur = std::max<int64_t>(50, static_cast<int64_t>(std::lround(step_ms)));
            if (final_end <= ev_start_ms) final_end = ev_start_ms + min_dur;

            auto ev = std::make_unique<QueuedEvent>();
            ev->chunk_idx = chunk.chunk_idx;
            ev->start_ms = ev_start_ms;
            ev->end_ms = final_end;
            ev->is_blank = 0;
            ev->width = out_w;
            ev->height = out_h;
            ev->bgr_data = std::move(ev_best_bgr);
            push_event(std::move(ev));

            has_ev = false;
            ev_best_sharp = -1.0;
        };

        while (!stop_flag.load(std::memory_order_relaxed)) {
            while (pause_flag.load(std::memory_order_relaxed) &&
                   !stop_flag.load(std::memory_order_relaxed)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(80));
            }
            if (stop_flag.load(std::memory_order_relaxed)) break;

            if (!read_exact_pipe(h_out_r.h, curr_bgr.data(), frame_bytes, stop_flag)) {
                break;
            }
            if (frame_idx == 0 && hw) {
                using_hwaccel.store(1, std::memory_order_relaxed);
            }

            const int64_t fallback_ms =
                chunk.start_ms + static_cast<int64_t>(std::lround(static_cast<double>(frame_idx) * step_ms));
            int64_t ts_ms = fallback_ms;
            {
                std::lock_guard<std::mutex> lk(pts_mtx);
                while (!has_pending_pts && !pts_deque.empty()) {
                    pending_pts = pts_deque.front();
                    pts_deque.pop_front();
                    has_pending_pts = true;
                }
                while (has_pending_pts && pending_pts.first >= 0 &&
                       pending_pts.first < static_cast<int64_t>(frame_idx)) {
                    if (!pts_deque.empty()) {
                        pending_pts = pts_deque.front();
                        pts_deque.pop_front();
                    } else {
                        has_pending_pts = false;
                    }
                }
                if (has_pending_pts) {
                    if (pending_pts.first < 0 || pending_pts.first == static_cast<int64_t>(frame_idx)) {
                        const int64_t raw_ms = static_cast<int64_t>(std::lround(pending_pts.second * 1000.0));
                        if (!has_pts_base) {
                            pts_base_ms = raw_ms;
                            has_pts_base = true;
                        }
                        ts_ms = chunk.start_ms + std::max<int64_t>(0, raw_ms - pts_base_ms);
                        has_pending_pts = false;
                    }
                }
            }

            sampled_frames.fetch_add(1, std::memory_order_relaxed);
            const int64_t prog_rel = std::max<int64_t>(0, ts_ms - chunks.front().start_ms);
            int64_t prev_cur = current_ms.load(std::memory_order_relaxed);
            while (prog_rel > prev_cur &&
                   !current_ms.compare_exchange_weak(prev_cur, prog_rel, std::memory_order_relaxed)) {}

            build_subtitle_mask_core(curr_bgr.data(), out_w, out_h, out_stride, curr_mask.data(), sig_w, sig_h);
            const bool has_text = has_subtitle_like_content_core(curr_mask.data(), sig_w, sig_h, 0.004);

            if (!has_text) {
                if (has_ev) {
                    flush_ev(ts_ms);
                    auto blank_ev = std::make_unique<QueuedEvent>();
                    blank_ev->chunk_idx = chunk.chunk_idx;
                    blank_ev->start_ms = ts_ms;
                    blank_ev->end_ms = ts_ms;
                    blank_ev->is_blank = 1;
                    push_event(std::move(blank_ev));
                }
                skipped_unchanged.fetch_add(1, std::memory_order_relaxed);
            } else if (!has_ev) {
                has_ev = true;
                ev_start_ms = ts_ms;
                ev_end_ms = ts_ms;
                ev_mask = curr_mask;
                ev_best_bgr = curr_bgr;
                ev_best_sharp = compute_sharpness_core(curr_bgr.data(), out_w, out_h, out_stride);
            } else {
                const double chg = measure_mask_change_stable_core(
                    ev_mask.data(), curr_mask.data(), sig_w, sig_h
                );
                if (chg < mask_diff_thr) {
                    skipped_unchanged.fetch_add(1, std::memory_order_relaxed);
                    ev_end_ms = ts_ms;
                    const double sharp = compute_sharpness_core(curr_bgr.data(), out_w, out_h, out_stride);
                    if (sharp > ev_best_sharp) {
                        ev_best_sharp = sharp;
                        ev_best_bgr = curr_bgr;
                    }
                } else {
                    flush_ev(ts_ms);
                    has_ev = true;
                    ev_start_ms = ts_ms;
                    ev_end_ms = ts_ms;
                    ev_mask = curr_mask;
                    ev_best_bgr = curr_bgr;
                    ev_best_sharp = compute_sharpness_core(curr_bgr.data(), out_w, out_h, out_stride);
                }
            }
            ++frame_idx;
        }

        flush_ev(-1);

        h_out_r.reset();
        if (stop_flag.load(std::memory_order_relaxed)) {
            TerminateProcess(h_proc.h, 1);
        }
        WaitForSingleObject(h_proc.h, 5000);
        unregister_child(h_proc.h);
        if (err_thread.joinable()) err_thread.join();
        return frame_idx;
    }
};

}  // namespace

extern "C" {

__declspec(dllexport) void* hs_stream_open(
    const char* ffmpeg_utf8,
    const char* video_utf8,
    const HS_ChunkSpec* chunks,
    int chunk_count,
    int crop_x,
    int crop_y,
    int crop_w,
    int crop_h,
    int out_w,
    int out_h,
    double sample_fps,
    double mask_diff_thr,
    uint64_t ram_budget_mb,
    int use_hwaccel,
    const char* hw_flags_newline_utf8,
    const char* hw_name_utf8
) {
    if (!ffmpeg_utf8 || !video_utf8 || !chunks || chunk_count <= 0) return nullptr;
    auto* sess = new (std::nothrow) StreamSession();
    if (!sess) return nullptr;

    uint64_t total_mb = 0;
    uint64_t avail_mb = 0;
    query_system_mem_mb(total_mb, avail_mb);
    sess->ram_budget_mb = clamp_ram_budget_mb_impl(ram_budget_mb, total_mb);

    const uint64_t q_mb = std::clamp<uint64_t>((sess->ram_budget_mb * 12ULL) / 100ULL, 16ULL, 160ULL);
    sess->queue_max_bytes = q_mb * 1024ULL * 1024ULL;
    sess->queue_max_items = (sess->ram_budget_mb <= 768ULL) ? 48U : 128U;

    sess->ffmpeg_w = utf8_to_wide(ffmpeg_utf8);
    sess->video_w = utf8_to_wide(video_utf8);
    sess->chunks.assign(chunks, chunks + chunk_count);
    sess->crop_x = std::max(0, crop_x);
    sess->crop_y = std::max(0, crop_y);
    sess->crop_w = std::clamp(crop_w, 16, kMaxImageDim);
    sess->crop_h = std::clamp(crop_h, 16, kMaxImageDim);
    sess->out_w = std::clamp(out_w, 16, kMaxImageDim);
    sess->out_h = std::clamp(out_h, 16, kMaxImageDim);
    sess->sample_fps = std::isfinite(sample_fps) ? std::max(0.25, sample_fps) : 2.0;
    sess->mask_diff_thr = std::isfinite(mask_diff_thr) ? std::max(1.0, mask_diff_thr) : 25.0;
    sess->use_hwaccel = use_hwaccel;

    if (hw_name_utf8) sess->hw_name = utf8_to_wide(hw_name_utf8);
    if (hw_flags_newline_utf8 && *hw_flags_newline_utf8) {
        const std::string raw(hw_flags_newline_utf8);
        size_t start = 0;
        while (start < raw.size()) {
            const size_t nl = raw.find('\n', start);
            const std::string tok = (nl == std::string::npos) ? raw.substr(start) : raw.substr(start, nl - start);
            if (!tok.empty()) sess->hw_flags.push_back(utf8_to_wide(tok.c_str()));
            if (nl == std::string::npos) break;
            start = nl + 1U;
        }
    }

    sess->active_workers.store(chunk_count, std::memory_order_relaxed);
    sess->workers.reserve(static_cast<size_t>(chunk_count));
    for (int i = 0; i < chunk_count; ++i) {
        const HS_ChunkSpec c = sess->chunks[static_cast<size_t>(i)];
        sess->workers.emplace_back([sess, c]() {
            sess->run_worker(c);
            if (sess->active_workers.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> lk(sess->q_mtx);
                sess->producers_done.store(true, std::memory_order_release);
                sess->q_not_empty.notify_all();
            }
        });
    }

    return static_cast<void*>(sess);
}

__declspec(dllexport) void hs_stream_request_stop(void* handle) {
    auto* sess = static_cast<StreamSession*>(handle);
    if (!sess) return;
    sess->stop_flag.store(true, std::memory_order_release);
    sess->terminate_all_children();
    sess->q_has_space.notify_all();
    sess->q_not_empty.notify_all();
}

__declspec(dllexport) void hs_stream_set_paused(void* handle, int paused) {
    auto* sess = static_cast<StreamSession*>(handle);
    if (!sess) return;
    sess->pause_flag.store(paused != 0, std::memory_order_release);
}

__declspec(dllexport) int hs_stream_next_event(void* handle, HS_EventItem* out_ev, int timeout_ms) {
    auto* sess = static_cast<StreamSession*>(handle);
    if (!sess || !out_ev) return -1;

    std::unique_lock<std::mutex> lk(sess->q_mtx);
    if (sess->event_queue.empty()) {
        if (sess->producers_done.load(std::memory_order_acquire) ||
            sess->stop_flag.load(std::memory_order_acquire)) {
            return sess->event_queue.empty() ? 2 : 1;
        }
        sess->q_not_empty.wait_for(lk, std::chrono::milliseconds(std::max(1, timeout_ms)), [&]() {
            return !sess->event_queue.empty() ||
                   sess->producers_done.load(std::memory_order_acquire) ||
                   sess->stop_flag.load(std::memory_order_acquire);
        });
    }

    if (sess->event_queue.empty()) {
        return (sess->producers_done.load(std::memory_order_acquire) ||
                sess->stop_flag.load(std::memory_order_acquire)) ? 2 : 0;
    }

    auto ev = std::move(sess->event_queue.front());
    sess->event_queue.pop_front();
    const size_t ev_bytes = ev->bgr_data.size();
    sess->queued_bytes = (sess->queued_bytes >= ev_bytes) ? (sess->queued_bytes - ev_bytes) : 0ULL;
    sess->inflight_released_bytes += ev_bytes;
    sess->q_has_space.notify_all();

    out_ev->chunk_idx = ev->chunk_idx;
    out_ev->start_ms = ev->start_ms;
    out_ev->end_ms = ev->end_ms;
    out_ev->is_blank = ev->is_blank;
    out_ev->width = ev->width;
    out_ev->height = ev->height;
    out_ev->bgr_data = ev->bgr_data.empty() ? nullptr : ev->bgr_data.data();
    out_ev->data_bytes = static_cast<int32_t>(ev->bgr_data.size());
    out_ev->_internal_slot = ev.release();
    return 1;
}

__declspec(dllexport) void hs_stream_release_event(void* handle, HS_EventItem* ev) {
    if (!ev || !ev->_internal_slot) return;
    auto* ptr = static_cast<QueuedEvent*>(ev->_internal_slot);
    if (handle) {
        auto* sess = static_cast<StreamSession*>(handle);
        std::lock_guard<std::mutex> lk(sess->q_mtx);
        const size_t sz = ptr->bgr_data.size();
        sess->inflight_released_bytes =
            (sess->inflight_released_bytes >= sz) ? (sess->inflight_released_bytes - sz) : 0ULL;
    }
    delete ptr;
    ev->_internal_slot = nullptr;
    ev->bgr_data = nullptr;
    ev->data_bytes = 0;
}

__declspec(dllexport) int hs_stream_get_progress(void* handle, HS_StreamProgress* out) {
    auto* sess = static_cast<StreamSession*>(handle);
    if (!sess || !out) return -1;
    out->current_ms = sess->current_ms.load(std::memory_order_relaxed);
    out->sampled_frames = sess->sampled_frames.load(std::memory_order_relaxed);
    out->skipped_unchanged = sess->skipped_unchanged.load(std::memory_order_relaxed);
    out->events_emitted = sess->events_emitted.load(std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(sess->q_mtx);
        out->active_buffer_bytes = sess->queued_bytes + sess->inflight_released_bytes;
        out->queue_depth = static_cast<int32_t>(sess->event_queue.size());
    }
    out->process_rss_mb = query_process_rss_mb();
    out->budget_mb = sess->ram_budget_mb;
    out->active_workers = sess->active_workers.load(std::memory_order_relaxed);
    out->using_hwaccel = sess->using_hwaccel.load(std::memory_order_relaxed);
    out->finished = sess->producers_done.load(std::memory_order_acquire) ? 1 : 0;
    out->has_error = sess->has_error.load(std::memory_order_relaxed);
    return 0;
}

__declspec(dllexport) void hs_stream_close(void* handle) {
    auto* sess = static_cast<StreamSession*>(handle);
    if (!sess) return;
    hs_stream_request_stop(handle);
    for (auto& th : sess->workers) {
        if (th.joinable()) th.join();
    }
    {
        std::lock_guard<std::mutex> lk(sess->q_mtx);
        sess->event_queue.clear();
        sess->queued_bytes = 0ULL;
    }
    delete sess;
}

}  // extern "C"
