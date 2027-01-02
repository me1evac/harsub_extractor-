// Deterministic C++20 fuzzer for hardsub_native.dll public C ABI & vision kernels.
// Compiled and executed automatically by cpp/check_native.ps1 and pytest.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

extern "C" {
struct HS_MemoryStats {
    uint64_t total_phys_mb;
    uint64_t avail_phys_mb;
    uint64_t process_rss_mb;
    uint64_t max_allowed_cap_mb;
    uint64_t budget_mb;
    uint64_t active_buffer_bytes;
};

int hs_get_memory_stats(uint64_t requested_budget_mb, HS_MemoryStats* out);
uint64_t hs_clamp_ram_budget_mb(uint64_t requested_mb);
void hs_subtitle_mask_dims(int roi_w, int roi_h, int* out_w, int* out_h);
int hs_build_subtitle_mask(
    const uint8_t* roi_bgr,
    int width,
    int height,
    int stride,
    uint8_t* out_mask,
    int* out_w,
    int* out_h
);
int hs_has_subtitle_like_content(const uint8_t* mask, int width, int height, double min_ratio);
double hs_measure_mask_change(const uint8_t* prev_mask, const uint8_t* curr_mask, int n_bytes);
double hs_measure_mask_change_stable(
    const uint8_t* prev_mask,
    const uint8_t* curr_mask,
    int width,
    int height
);
double hs_compute_sharpness(const uint8_t* roi_bgr, int width, int height, int stride);
void* hs_stream_open(
    const char* ffmpeg_utf8,
    const char* video_utf8,
    const void* chunks,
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
);
struct HS_MaskDesc {
    float x;
    float y;
    float w;
    float h;
    float blur_sigma;
    float feather;
    float opacity;
    int32_t enabled;
    const char* effect_id;
    float params[4];
};
int hs_composite_masks_bgr(
    const uint8_t* src_bgr,
    int width,
    int height,
    int src_stride,
    uint8_t* dst_bgr,
    int dst_stride,
    const HS_MaskDesc* masks,
    int mask_count
);
int hs_gl_is_ready(void* ctx);
int hs_gl_compile_effect(void* ctx, const char* effect_id, const char* fragment_glsl);
int hs_gl_upload_bgr_frame(void* ctx, const uint8_t* bgr_data, int width, int height, int stride);
int hs_gl_render_composite(
    void* ctx,
    uint32_t target_fbo,
    int vp_x,
    int vp_y,
    int vp_w,
    int vp_h,
    const HS_MaskDesc* masks,
    int mask_count,
    float bg_r,
    float bg_g,
    float bg_b
);
}

namespace {

uint64_t splitmix64(uint64_t& state) {
    state += 0x9e3779b97f4a7c15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31U);
}

int fuzz_assert(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FUZZ FAILURE: %s\n", msg);
        return 1;
    }
    return 0;
}

}  // namespace

int main() {
    uint64_t rng = 0xCAFEBABE12345678ULL;
    constexpr size_t kMaxMask = 240U * 48U;
    std::vector<uint8_t> mask_a(kMaxMask, 0U);
    std::vector<uint8_t> mask_b(kMaxMask, 0U);
    std::vector<uint8_t> bgr_buf(1024U * 256U * 3U, 0U);

    // 1. Poisoned ABI null / invalid bounds / overflow defense checks
    HS_MemoryStats ms{};
    if (fuzz_assert(hs_get_memory_stats(0, nullptr) == -1, "null memory stats must fail")) return 1;
    if (fuzz_assert(hs_get_memory_stats(0, &ms) == 0, "default memory stats must succeed")) return 1;
    if (fuzz_assert(ms.max_allowed_cap_mb == (ms.total_phys_mb / 2ULL > 512ULL ? ms.total_phys_mb / 2ULL : 512ULL),
                    "50% physical cap invariant")) return 1;

    int mw = 0;
    int mh = 0;
    hs_subtitle_mask_dims(-50, 0, &mw, &mh);
    if (fuzz_assert(mw >= 48 && mw <= 240 && mh == 48, "dims clamped on negative inputs")) return 1;

    if (fuzz_assert(hs_build_subtitle_mask(nullptr, 100, 50, 0, mask_a.data(), &mw, &mh) == -1, "null src rejected")) return 1;
    if (fuzz_assert(hs_build_subtitle_mask(bgr_buf.data(), 0, 50, 0, mask_a.data(), &mw, &mh) == -1, "zero width rejected")) return 1;
    if (fuzz_assert(hs_build_subtitle_mask(bgr_buf.data(), 100, 50, 12, mask_a.data(), &mw, &mh) == -1, "short stride rejected")) return 1;
    if (fuzz_assert(hs_build_subtitle_mask(bgr_buf.data(), 99999, 50, 0, mask_a.data(), &mw, &mh) == -1, "oversized dim rejected")) return 1;
    if (fuzz_assert(hs_stream_open(nullptr, "v.mp4", nullptr, 0, 0, 0, 0, 0, 0, 0, 0.0, 0.0, 0, 0, nullptr, nullptr) == nullptr,
                    "null stream rejected")) return 1;

    const double qnan = std::numeric_limits<double>::quiet_NaN();
    (void)hs_has_subtitle_like_content(mask_a.data(), 48, 48, qnan);
    (void)hs_measure_mask_change(nullptr, mask_a.data(), -5);
    (void)hs_measure_mask_change_stable(mask_a.data(), nullptr, 48, 48);
    (void)hs_compute_sharpness(bgr_buf.data(), 2, 2, 6);

    // 2. Randomized fuzz loop (3,000 varied shapes, strides, budgets, pixel patterns)
    for (int iter = 0; iter < 3000; ++iter) {
        const uint64_t r1 = splitmix64(rng);
        const uint64_t r2 = splitmix64(rng);
        const uint64_t r3 = splitmix64(rng);

        const uint64_t budget = hs_clamp_ram_budget_mb(r1);
        if (fuzz_assert(budget >= 512ULL && budget <= ms.max_allowed_cap_mb, "ram budget out of [512, 50%]")) {
            return 1;
        }

        const int w = 1 + static_cast<int>(r1 % 640U);
        const int h = 1 + static_cast<int>(r2 % 180U);
        const int pad = static_cast<int>(r3 % 64U);
        const int stride = (pad == 0) ? 0 : (w * 3 + pad);
        const size_t row_bytes = static_cast<size_t>(stride == 0 ? w * 3 : stride);
        const size_t total_bytes = row_bytes * static_cast<size_t>(h);
        if (bgr_buf.size() < total_bytes) bgr_buf.resize(total_bytes);

        // Fill deterministic pseudo-random bytes (mix sparse text-like stripes and pure noise)
        uint64_t fill_state = r1 ^ r2;
        const bool draw_sub = (iter % 3 == 0);
        for (size_t i = 0; i < total_bytes; ++i) {
            if ((i & 7U) == 0U) fill_state = splitmix64(rng);
            uint8_t val = static_cast<uint8_t>((fill_state >> ((i & 7U) * 8U)) & 0xFFU);
            if (draw_sub && h >= 12 && w >= 40) {
                const size_t py = i / row_bytes;
                if (py >= static_cast<size_t>(h / 3) && py <= static_cast<size_t>((2 * h) / 3)) {
                    val = (iter % 6 == 0) ? 255U : 0U;
                }
            }
            bgr_buf[i] = val;
        }

        const int rc = hs_build_subtitle_mask(bgr_buf.data(), w, h, stride, mask_a.data(), &mw, &mh);
        if (fuzz_assert(rc == 0 && mw >= 48 && mw <= 240 && mh == 48, "valid build_mask bounds")) return 1;

        const double ratio = (iter % 5 == 0) ? qnan : (static_cast<double>(r3 % 1000U) / 10000.0);
        const int has_sub = hs_has_subtitle_like_content(mask_a.data(), mw, mh, ratio);
        if (fuzz_assert(has_sub == 0 || has_sub == 1, "bool result")) return 1;

        const double chg = hs_measure_mask_change(mask_a.data(), mask_b.data(), mw * mh);
        const double chg_s = hs_measure_mask_change_stable(mask_a.data(), mask_b.data(), mw, mh);
        if (fuzz_assert(std::isfinite(chg) && chg >= 0.0 && chg <= 100.0, "mask change in [0, 100]")) return 1;
        if (fuzz_assert(std::isfinite(chg_s) && chg_s >= 0.0 && chg_s <= 100.0, "stable change in [0, 100]")) return 1;

        const double sharp = hs_compute_sharpness(bgr_buf.data(), w, h, stride);
        if (fuzz_assert(std::isfinite(sharp) && sharp >= 0.0, "sharpness non-negative finite")) return 1;

        std::swap(mask_a, mask_b);
    }

    // 3. Stage 4 Compositor & Mask ABI fuzz loop (1,000 iterations)
    if (fuzz_assert(hs_composite_masks_bgr(nullptr, 10, 10, 0, bgr_buf.data(), 0, nullptr, 0) == -1,
                    "null compositor src rejected")) return 1;
    if (fuzz_assert(hs_gl_is_ready(nullptr) == 0, "null gl ctx not ready")) return 1;
    if (fuzz_assert(hs_gl_compile_effect(nullptr, "x", "y") == -1, "null gl compile rejected")) return 1;
    if (fuzz_assert(hs_gl_upload_bgr_frame(nullptr, bgr_buf.data(), 10, 10, 0) == -1, "null gl upload rejected")) return 1;
    if (fuzz_assert(hs_gl_render_composite(nullptr, 0U, 0, 0, 10, 10, nullptr, 0, 0.0f, 0.0f, 0.0f) == -1,
                    "null gl render rejected")) return 1;

    std::vector<uint8_t> comp_out(256U * 160U * 3U, 0U);
    const float qnan_f = std::numeric_limits<float>::quiet_NaN();
    for (int iter = 0; iter < 1000; ++iter) {
        const uint64_t r1 = splitmix64(rng);
        const uint64_t r2 = splitmix64(rng);
        const int w = 1 + static_cast<int>(r1 % 192U);
        const int h = 1 + static_cast<int>(r2 % 128U);
        const int s_pad = static_cast<int>(r1 % 16U);
        const int d_pad = static_cast<int>(r2 % 16U);
        const int ss = (s_pad == 0) ? 0 : (w * 3 + s_pad);
        const int ds = (d_pad == 0) ? 0 : (w * 3 + d_pad);
        const size_t sb = static_cast<size_t>(ss == 0 ? w * 3 : ss) * static_cast<size_t>(h);
        const size_t db = static_cast<size_t>(ds == 0 ? w * 3 : ds) * static_cast<size_t>(h);
        if (bgr_buf.size() < sb) bgr_buf.resize(sb);
        if (comp_out.size() < db) comp_out.resize(db);

        HS_MaskDesc masks[3]{};
        for (int mi = 0; mi < 3; ++mi) {
            const uint64_t rm = splitmix64(rng);
            masks[mi].x = (iter % 17 == 0) ? qnan_f : (static_cast<float>(rm % 120U) / 100.0f - 0.1f);
            masks[mi].y = static_cast<float>((rm >> 8U) % 120U) / 100.0f - 0.1f;
            masks[mi].w = static_cast<float>((rm >> 16U) % 90U) / 100.0f;
            masks[mi].h = static_cast<float>((rm >> 24U) % 90U) / 100.0f;
            masks[mi].blur_sigma = static_cast<float>((rm >> 32U) % 60U);
            masks[mi].feather = static_cast<float>((rm >> 40U) % 40U);
            masks[mi].opacity = static_cast<float>((rm >> 48U) % 150U) / 100.0f;
            masks[mi].enabled = (iter % 4 == 0 && mi == 2) ? 0 : 1;
            masks[mi].effect_id = "gaussian_blur";
        }
        const int rc = hs_composite_masks_bgr(
            bgr_buf.data(), w, h, ss, comp_out.data(), ds, masks, 3
        );
        if (fuzz_assert(rc == 0, "compositor fuzz succeeded")) return 1;
    }

    std::printf("fuzz_native: 4000 randomized + poisoned ABI + compositor checks PASSED\n");
    return 0;
}
