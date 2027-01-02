#pragma once

#include <cstdint>

extern "C" {

typedef struct HS_MaskDesc {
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
} HS_MaskDesc;

// Fast native C++ CPU compositor (in-place or out BGR24, zero Python/NumPy churn).
__declspec(dllexport) int hs_composite_masks_bgr(
    const uint8_t* src_bgr,
    int width,
    int height,
    int src_stride,
    uint8_t* dst_bgr,
    int dst_stride,
    const HS_MaskDesc* masks,
    int mask_count
);

// OpenGL 3.3 Core GLSL GPU Compositor (requires current GL context, e.g. inside QOpenGLWidget).
__declspec(dllexport) void* hs_gl_create(void);
__declspec(dllexport) void hs_gl_destroy(void* ctx);
__declspec(dllexport) int hs_gl_is_ready(void* ctx);
__declspec(dllexport) const char* hs_gl_last_error(void* ctx);

__declspec(dllexport) int hs_gl_compile_effect(
    void* ctx,
    const char* effect_id,
    const char* fragment_glsl
);

__declspec(dllexport) int hs_gl_upload_bgr_frame(
    void* ctx,
    const uint8_t* bgr_data,
    int width,
    int height,
    int stride
);

__declspec(dllexport) int hs_gl_render_composite(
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

}  // extern "C"
