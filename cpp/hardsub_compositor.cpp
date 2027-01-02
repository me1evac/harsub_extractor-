// Native C++20 Stage 4 Video Compositor & OpenGL 3.3 GLSL Shader Engine (Phase 2)
// Compiles cleanly under -std=c++20 -Wall -Wextra -Wpedantic -Werror
// -Wshadow -Wconversion -Wsign-conversion -Wnull-dereference -Wold-style-cast
// -Wcast-qual -Wformat=2 -fanalyzer -D_GLIBCXX_ASSERTIONS.

#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <GL/gl.h>
#include <GL/glext.h>

#include "hardsub_compositor.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr int kMaxDim = 16384;
constexpr int kMaxMasks = 64;

// Win32 GL extension pointer loader without C-style casts (-Wold-style-cast clean).
template <typename Fn>
bool load_gl_proc(Fn& out, const char* name) {
    PROC p = wglGetProcAddress(name);
    if (!p) {
        out = nullptr;
        return false;
    }
    std::memcpy(&out, &p, sizeof(out));
    return out != nullptr;
}

bool valid_bgr_frame(const uint8_t* ptr, int w, int h, int stride, int& out_stride) {
    if (!ptr || w <= 0 || h <= 0 || w > kMaxDim || h > kMaxDim) return false;
    const int min_s = w * 3;
    if (h == 1) {
        out_stride = min_s;
        return true;
    }
    out_stride = (stride == 0) ? min_s : stride;
    return out_stride >= min_s;
}

// Separable 3-pass sliding box blur approximation to Gaussian blur (O(W*H), independent of radius).
void box_blur_h_u8(
    const uint8_t* src,
    uint8_t* dst,
    int w,
    int h,
    int radius
) {
    if (radius <= 0) {
        std::memcpy(dst, src, static_cast<size_t>(w) * static_cast<size_t>(h) * 3U);
        return;
    }
    const int diam = radius * 2 + 1;
    const uint32_t inv_scale = 65536U / static_cast<uint32_t>(diam);
    const size_t stride = static_cast<size_t>(w) * 3U;

    for (int y = 0; y < h; ++y) {
        const uint8_t* srow = src + static_cast<size_t>(y) * stride;
        uint8_t* drow = dst + static_cast<size_t>(y) * stride;

        uint32_t sb = 0U;
        uint32_t sg = 0U;
        uint32_t sr = 0U;
        for (int dx = -radius; dx <= radius; ++dx) {
            const int cx = std::clamp(dx, 0, w - 1);
            const size_t off = static_cast<size_t>(cx) * 3U;
            sb += srow[off + 0U];
            sg += srow[off + 1U];
            sr += srow[off + 2U];
        }
        for (int x = 0; x < w; ++x) {
            const size_t doff = static_cast<size_t>(x) * 3U;
            drow[doff + 0U] = static_cast<uint8_t>(std::min(255U, (sb * inv_scale + 32768U) >> 16U));
            drow[doff + 1U] = static_cast<uint8_t>(std::min(255U, (sg * inv_scale + 32768U) >> 16U));
            drow[doff + 2U] = static_cast<uint8_t>(std::min(255U, (sr * inv_scale + 32768U) >> 16U));

            const int rem_x = std::clamp(x - radius, 0, w - 1);
            const int add_x = std::clamp(x + radius + 1, 0, w - 1);
            const size_t roff = static_cast<size_t>(rem_x) * 3U;
            const size_t aoff = static_cast<size_t>(add_x) * 3U;
            sb = sb - srow[roff + 0U] + srow[aoff + 0U];
            sg = sg - srow[roff + 1U] + srow[aoff + 1U];
            sr = sr - srow[roff + 2U] + srow[aoff + 2U];
        }
    }
}

void box_blur_v_u8(
    const uint8_t* src,
    uint8_t* dst,
    int w,
    int h,
    int radius
) {
    if (radius <= 0) {
        std::memcpy(dst, src, static_cast<size_t>(w) * static_cast<size_t>(h) * 3U);
        return;
    }
    const int diam = radius * 2 + 1;
    const uint32_t inv_scale = 65536U / static_cast<uint32_t>(diam);
    const size_t stride = static_cast<size_t>(w) * 3U;

    for (int x = 0; x < w; ++x) {
        const size_t xoff = static_cast<size_t>(x) * 3U;
        uint32_t sb = 0U;
        uint32_t sg = 0U;
        uint32_t sr = 0U;
        for (int dy = -radius; dy <= radius; ++dy) {
            const int cy = std::clamp(dy, 0, h - 1);
            const uint8_t* srow = src + static_cast<size_t>(cy) * stride;
            sb += srow[xoff + 0U];
            sg += srow[xoff + 1U];
            sr += srow[xoff + 2U];
        }
        for (int y = 0; y < h; ++y) {
            uint8_t* drow = dst + static_cast<size_t>(y) * stride;
            drow[xoff + 0U] = static_cast<uint8_t>(std::min(255U, (sb * inv_scale + 32768U) >> 16U));
            drow[xoff + 1U] = static_cast<uint8_t>(std::min(255U, (sg * inv_scale + 32768U) >> 16U));
            drow[xoff + 2U] = static_cast<uint8_t>(std::min(255U, (sr * inv_scale + 32768U) >> 16U));

            const int rem_y = std::clamp(y - radius, 0, h - 1);
            const int add_y = std::clamp(y + radius + 1, 0, h - 1);
            const uint8_t* rrow = src + static_cast<size_t>(rem_y) * stride;
            const uint8_t* arow = src + static_cast<size_t>(add_y) * stride;
            sb = sb - rrow[xoff + 0U] + arow[xoff + 0U];
            sg = sg - rrow[xoff + 1U] + arow[xoff + 1U];
            sr = sr - rrow[xoff + 2U] + arow[xoff + 2U];
        }
    }
}

void gaussian_approx_roi_u8(std::vector<uint8_t>& roi, std::vector<uint8_t>& tmp, int rw, int rh, float sigma) {
    if (sigma <= 0.25f || rw < 2 || rh < 2) return;
    // Standard 3-box approximation: w = sqrt(12*sigma^2/3 + 1), radius = floor((w-1)/2).
    const double ideal_w = std::sqrt(4.0 * static_cast<double>(sigma) * static_cast<double>(sigma) + 1.0);
    int wl = static_cast<int>(std::floor(ideal_w));
    if (wl % 2 == 0) --wl;
    wl = std::max(3, wl);
    const int r = std::clamp((wl - 1) / 2, 1, 48);

    const size_t nbytes = static_cast<size_t>(rw) * static_cast<size_t>(rh) * 3U;
    tmp.resize(nbytes);
    for (int pass = 0; pass < 3; ++pass) {
        const int pr = (pass == 2) ? std::max(1, r) : r;
        box_blur_h_u8(roi.data(), tmp.data(), rw, rh, pr);
        box_blur_v_u8(tmp.data(), roi.data(), rw, rh, pr);
    }
}

// --------------------------------------------------------------------------- GLSL Built-in Shaders

const char* kQuadVertexFBO = R"GLSL(#version 330 core
layout(location = 0) in vec2 a_pos;
layout(location = 1) in vec2 a_uv;
out vec2 v_uv;
void main() {
    v_uv = a_uv;
    gl_Position = vec4(a_pos, 0.0, 1.0);
}
)GLSL";

const char* kBlitVertexScreen = R"GLSL(#version 330 core
layout(location = 0) in vec2 a_pos;
layout(location = 1) in vec2 a_uv;
out vec2 v_uv;
void main() {
    // Flip Y only when presenting top-down texture to bottom-up OpenGL viewport.
    v_uv = vec2(a_uv.x, 1.0 - a_uv.y);
    gl_Position = vec4(a_pos, 0.0, 1.0);
}
)GLSL";

const char* kCopyFragment = R"GLSL(#version 330 core
in vec2 v_uv;
out vec4 fragColor;
uniform sampler2D u_tex;
void main() {
    fragColor = texture(u_tex, v_uv);
}
)GLSL";

const char* kBlurHFragment = R"GLSL(#version 330 core
in vec2 v_uv;
out vec4 fragColor;
uniform sampler2D u_tex;
uniform vec2 u_texel;
uniform vec4 u_rect;
uniform float u_sigma;

void main() {
    vec2 rmin = u_rect.xy;
    vec2 rmax = u_rect.xy + u_rect.zw;
    if (v_uv.x < rmin.x || v_uv.x > rmax.x || v_uv.y < rmin.y || v_uv.y > rmax.y) {
        fragColor = texture(u_tex, v_uv);
        return;
    }
    float s = max(0.5, u_sigma);
    float step_px = max(0.65, s * 0.145);
    float inv_2s2 = 1.0 / (2.0 * 4.2 * 4.2);
    vec4 acc = vec4(0.0);
    float wsum = 0.0;
    for (int i = -10; i <= 10; ++i) {
        float fi = float(i);
        float w = exp(-(fi * fi) * inv_2s2);
        vec2 suv = vec2(clamp(v_uv.x + fi * step_px * u_texel.x, rmin.x, rmax.x), v_uv.y);
        acc += texture(u_tex, suv) * w;
        wsum += w;
    }
    fragColor = acc / max(1e-5, wsum);
}
)GLSL";

const char* kBlurVCompositeFragment = R"GLSL(#version 330 core
in vec2 v_uv;
out vec4 fragColor;
uniform sampler2D u_base_tex;
uniform sampler2D u_blur_h_tex;
uniform vec2 u_texel;
uniform vec2 u_tex_size;
uniform vec4 u_rect;
uniform float u_sigma;
uniform float u_feather;
uniform float u_opacity;

void main() {
    vec4 base_c = texture(u_base_tex, v_uv);
    vec2 rmin = u_rect.xy;
    vec2 rmax = u_rect.xy + u_rect.zw;
    if (v_uv.x < rmin.x || v_uv.x > rmax.x || v_uv.y < rmin.y || v_uv.y > rmax.y) {
        fragColor = base_c;
        return;
    }
    float s = max(0.5, u_sigma);
    float step_px = max(0.65, s * 0.145);
    float inv_2s2 = 1.0 / (2.0 * 4.2 * 4.2);
    vec4 acc = vec4(0.0);
    float wsum = 0.0;
    for (int i = -10; i <= 10; ++i) {
        float fi = float(i);
        float w = exp(-(fi * fi) * inv_2s2);
        vec2 suv = vec2(v_uv.x, clamp(v_uv.y + fi * step_px * u_texel.y, rmin.y, rmax.y));
        acc += texture(u_blur_h_tex, suv) * w;
        wsum += w;
    }
    vec4 blurred = acc / max(1e-5, wsum);

    float alpha = clamp(u_opacity, 0.0, 1.0);
    if (u_feather > 0.5) {
        vec2 px_pos = (v_uv - rmin) * u_tex_size;
        vec2 box_sz = u_rect.zw * u_tex_size;
        float dx = min(px_pos.x, box_sz.x - px_pos.x);
        float dy = min(px_pos.y, box_sz.y - px_pos.y);
        float fx = clamp(dx / u_feather, 0.0, 1.0);
        float fy = clamp(dy / u_feather, 0.0, 1.0);
        alpha *= fx * fy;
    }
    fragColor = mix(base_c, blurred, alpha);
}
)GLSL";

const char* kCustomCompositeFragment = R"GLSL(#version 330 core
in vec2 v_uv;
out vec4 fragColor;
uniform sampler2D u_base_tex;
uniform sampler2D u_fx_tex;
uniform vec2 u_tex_size;
uniform vec4 u_rect;
uniform float u_feather;
uniform float u_opacity;

void main() {
    vec4 base_c = texture(u_base_tex, v_uv);
    vec2 rmin = u_rect.xy;
    vec2 rmax = u_rect.xy + u_rect.zw;
    if (v_uv.x < rmin.x || v_uv.x > rmax.x || v_uv.y < rmin.y || v_uv.y > rmax.y) {
        fragColor = base_c;
        return;
    }
    vec4 fx_c = texture(u_fx_tex, v_uv);
    float alpha = clamp(u_opacity, 0.0, 1.0);
    if (u_feather > 0.5) {
        vec2 px_pos = (v_uv - rmin) * u_tex_size;
        vec2 box_sz = u_rect.zw * u_tex_size;
        float dx = min(px_pos.x, box_sz.x - px_pos.x);
        float dy = min(px_pos.y, box_sz.y - px_pos.y);
        alpha *= clamp(dx / u_feather, 0.0, 1.0) * clamp(dy / u_feather, 0.0, 1.0);
    }
    fragColor = mix(base_c, fx_c, alpha);
}
)GLSL";

struct GLProcs {
    PFNGLCREATESHADERPROC glCreateShader = nullptr;
    PFNGLSHADERSOURCEPROC glShaderSource = nullptr;
    PFNGLCOMPILESHADERPROC glCompileShader = nullptr;
    PFNGLGETSHADERIVPROC glGetShaderiv = nullptr;
    PFNGLGETSHADERINFOLOGPROC glGetShaderInfoLog = nullptr;
    PFNGLDELETESHADERPROC glDeleteShader = nullptr;
    PFNGLCREATEPROGRAMPROC glCreateProgram = nullptr;
    PFNGLATTACHSHADERPROC glAttachShader = nullptr;
    PFNGLLINKPROGRAMPROC glLinkProgram = nullptr;
    PFNGLGETPROGRAMIVPROC glGetProgramiv = nullptr;
    PFNGLGETPROGRAMINFOLOGPROC glGetProgramInfoLog = nullptr;
    PFNGLDELETEPROGRAMPROC glDeleteProgram = nullptr;
    PFNGLUSEPROGRAMPROC glUseProgram = nullptr;
    PFNGLGETUNIFORMLOCATIONPROC glGetUniformLocation = nullptr;
    PFNGLUNIFORM1IPROC glUniform1i = nullptr;
    PFNGLUNIFORM1FPROC glUniform1f = nullptr;
    PFNGLUNIFORM2FPROC glUniform2f = nullptr;
    PFNGLUNIFORM4FPROC glUniform4f = nullptr;
    PFNGLGENBUFFERSPROC glGenBuffers = nullptr;
    PFNGLDELETEBUFFERSPROC glDeleteBuffers = nullptr;
    PFNGLBINDBUFFERPROC glBindBuffer = nullptr;
    PFNGLBUFFERDATAPROC glBufferData = nullptr;
    PFNGLGENVERTEXARRAYSPROC glGenVertexArrays = nullptr;
    PFNGLDELETEVERTEXARRAYSPROC glDeleteVertexArrays = nullptr;
    PFNGLBINDVERTEXARRAYPROC glBindVertexArray = nullptr;
    PFNGLENABLEVERTEXATTRIBARRAYPROC glEnableVertexAttribArray = nullptr;
    PFNGLVERTEXATTRIBPOINTERPROC glVertexAttribPointer = nullptr;
    PFNGLGENFRAMEBUFFERSPROC glGenFramebuffers = nullptr;
    PFNGLDELETEFRAMEBUFFERSPROC glDeleteFramebuffers = nullptr;
    PFNGLBINDFRAMEBUFFERPROC glBindFramebuffer = nullptr;
    PFNGLFRAMEBUFFERTEXTURE2DPROC glFramebufferTexture2D = nullptr;
    PFNGLCHECKFRAMEBUFFERSTATUSPROC glCheckFramebufferStatus = nullptr;
    PFNGLACTIVETEXTUREPROC glActiveTexture = nullptr;

    bool load_all() {
        return load_gl_proc(glCreateShader, "glCreateShader") &&
               load_gl_proc(glShaderSource, "glShaderSource") &&
               load_gl_proc(glCompileShader, "glCompileShader") &&
               load_gl_proc(glGetShaderiv, "glGetShaderiv") &&
               load_gl_proc(glGetShaderInfoLog, "glGetShaderInfoLog") &&
               load_gl_proc(glDeleteShader, "glDeleteShader") &&
               load_gl_proc(glCreateProgram, "glCreateProgram") &&
               load_gl_proc(glAttachShader, "glAttachShader") &&
               load_gl_proc(glLinkProgram, "glLinkProgram") &&
               load_gl_proc(glGetProgramiv, "glGetProgramiv") &&
               load_gl_proc(glGetProgramInfoLog, "glGetProgramInfoLog") &&
               load_gl_proc(glDeleteProgram, "glDeleteProgram") &&
               load_gl_proc(glUseProgram, "glUseProgram") &&
               load_gl_proc(glGetUniformLocation, "glGetUniformLocation") &&
               load_gl_proc(glUniform1i, "glUniform1i") &&
               load_gl_proc(glUniform1f, "glUniform1f") &&
               load_gl_proc(glUniform2f, "glUniform2f") &&
               load_gl_proc(glUniform4f, "glUniform4f") &&
               load_gl_proc(glGenBuffers, "glGenBuffers") &&
               load_gl_proc(glDeleteBuffers, "glDeleteBuffers") &&
               load_gl_proc(glBindBuffer, "glBindBuffer") &&
               load_gl_proc(glBufferData, "glBufferData") &&
               load_gl_proc(glGenVertexArrays, "glGenVertexArrays") &&
               load_gl_proc(glDeleteVertexArrays, "glDeleteVertexArrays") &&
               load_gl_proc(glBindVertexArray, "glBindVertexArray") &&
               load_gl_proc(glEnableVertexAttribArray, "glEnableVertexAttribArray") &&
               load_gl_proc(glVertexAttribPointer, "glVertexAttribPointer") &&
               load_gl_proc(glGenFramebuffers, "glGenFramebuffers") &&
               load_gl_proc(glDeleteFramebuffers, "glDeleteFramebuffers") &&
               load_gl_proc(glBindFramebuffer, "glBindFramebuffer") &&
               load_gl_proc(glFramebufferTexture2D, "glFramebufferTexture2D") &&
               load_gl_proc(glCheckFramebufferStatus, "glCheckFramebufferStatus") &&
               load_gl_proc(glActiveTexture, "glActiveTexture");
    }
};

struct GLCompositorContext {
    GLProcs gl{};
    bool ready = false;
    std::string last_error;

    GLuint vao = 0;
    GLuint vbo = 0;
    GLuint prog_copy = 0;
    GLuint prog_blit = 0;
    GLuint prog_blur_h = 0;
    GLuint prog_blur_v = 0;
    GLuint prog_fx_comp = 0;

    GLuint tex_src = 0;
    GLuint fbo_ping[2] = {0, 0};
    GLuint tex_ping[2] = {0, 0};
    GLuint fbo_fx = 0;
    GLuint tex_fx = 0;

    int tex_w = 0;
    int tex_h = 0;
    bool has_frame = false;
    std::vector<uint8_t> upload_scratch;
    std::unordered_map<std::string, GLuint> custom_progs;

    GLuint compile_shader(GLenum kind, const char* src) {
        GLuint sh = gl.glCreateShader(kind);
        if (!sh) return 0;
        gl.glShaderSource(sh, 1, &src, nullptr);
        gl.glCompileShader(sh);
        GLint ok = 0;
        gl.glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
        if (!ok) {
            char buf[512];
            GLsizei len = 0;
            gl.glGetShaderInfoLog(sh, 511, &len, buf);
            buf[std::max(0, std::min(511, static_cast<int>(len)))] = '\0';
            last_error = buf;
            gl.glDeleteShader(sh);
            return 0;
        }
        return sh;
    }

    GLuint link_program(const char* vert_src, const char* frag_src) {
        GLuint vs = compile_shader(GL_VERTEX_SHADER, vert_src);
        if (!vs) return 0;
        GLuint fs = compile_shader(GL_FRAGMENT_SHADER, frag_src);
        if (!fs) {
            gl.glDeleteShader(vs);
            return 0;
        }
        GLuint prog = gl.glCreateProgram();
        gl.glAttachShader(prog, vs);
        gl.glAttachShader(prog, fs);
        gl.glLinkProgram(prog);
        gl.glDeleteShader(vs);
        gl.glDeleteShader(fs);
        GLint ok = 0;
        gl.glGetProgramiv(prog, GL_LINK_STATUS, &ok);
        if (!ok) {
            char buf[512];
            GLsizei len = 0;
            gl.glGetProgramInfoLog(prog, 511, &len, buf);
            buf[std::max(0, std::min(511, static_cast<int>(len)))] = '\0';
            last_error = buf;
            gl.glDeleteProgram(prog);
            return 0;
        }
        return prog;
    }

    bool init() {
        if (!gl.load_all()) {
            last_error = "OpenGL 3.3 Core entrypoints unavailable";
            return false;
        }
        prog_copy = link_program(kQuadVertexFBO, kCopyFragment);
        prog_blit = link_program(kBlitVertexScreen, kCopyFragment);
        prog_blur_h = link_program(kQuadVertexFBO, kBlurHFragment);
        prog_blur_v = link_program(kQuadVertexFBO, kBlurVCompositeFragment);
        prog_fx_comp = link_program(kQuadVertexFBO, kCustomCompositeFragment);
        if (!prog_copy || !prog_blit || !prog_blur_h || !prog_blur_v || !prog_fx_comp) {
            return false;
        }

        // Fullscreen quad: (pos_x, pos_y, u, v)
        const float quad[24] = {
            -1.0f, -1.0f, 0.0f, 0.0f,
             1.0f, -1.0f, 1.0f, 0.0f,
            -1.0f,  1.0f, 0.0f, 1.0f,
            -1.0f,  1.0f, 0.0f, 1.0f,
             1.0f, -1.0f, 1.0f, 0.0f,
             1.0f,  1.0f, 1.0f, 1.0f,
        };
        gl.glGenVertexArrays(1, &vao);
        gl.glGenBuffers(1, &vbo);
        gl.glBindVertexArray(vao);
        gl.glBindBuffer(GL_ARRAY_BUFFER, vbo);
        gl.glBufferData(GL_ARRAY_BUFFER, sizeof(quad), quad, GL_STATIC_DRAW);
        gl.glEnableVertexAttribArray(0);
        gl.glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), nullptr);
        gl.glEnableVertexAttribArray(1);
        gl.glVertexAttribPointer(
            1, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float),
            reinterpret_cast<const void*>(2 * sizeof(float))
        );
        gl.glBindVertexArray(0);
        gl.glBindBuffer(GL_ARRAY_BUFFER, 0);

        glGenTextures(1, &tex_src);
        gl.glGenFramebuffers(2, fbo_ping);
        glGenTextures(2, tex_ping);
        gl.glGenFramebuffers(1, &fbo_fx);
        glGenTextures(1, &tex_fx);

        auto setup_tex = [](GLuint t) {
            glBindTexture(GL_TEXTURE_2D, t);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        };
        setup_tex(tex_src);
        setup_tex(tex_ping[0]);
        setup_tex(tex_ping[1]);
        setup_tex(tex_fx);
        glBindTexture(GL_TEXTURE_2D, 0);

        ready = true;
        return true;
    }

    bool ensure_fbo_size(int w, int h) {
        if (w <= 0 || h <= 0) return false;
        if (w == tex_w && h == tex_h) return true;

        auto alloc_fbo_tex = [&](GLuint fbo, GLuint tex) -> bool {
            glBindTexture(GL_TEXTURE_2D, tex);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
            gl.glBindFramebuffer(GL_FRAMEBUFFER, fbo);
            gl.glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
            return gl.glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
        };

        if (!alloc_fbo_tex(fbo_ping[0], tex_ping[0]) ||
            !alloc_fbo_tex(fbo_ping[1], tex_ping[1]) ||
            !alloc_fbo_tex(fbo_fx, tex_fx)) {
            last_error = "FBO attachment incomplete";
            return false;
        }
        glBindTexture(GL_TEXTURE_2D, 0);
        gl.glBindFramebuffer(GL_FRAMEBUFFER, 0);
        tex_w = w;
        tex_h = h;
        return true;
    }

    void destroy() {
        if (gl.glDeleteProgram) {
            if (prog_copy) gl.glDeleteProgram(prog_copy);
            if (prog_blit) gl.glDeleteProgram(prog_blit);
            if (prog_blur_h) gl.glDeleteProgram(prog_blur_h);
            if (prog_blur_v) gl.glDeleteProgram(prog_blur_v);
            if (prog_fx_comp) gl.glDeleteProgram(prog_fx_comp);
            for (const auto& kv : custom_progs) {
                if (kv.second) gl.glDeleteProgram(kv.second);
            }
        }
        custom_progs.clear();
        if (gl.glDeleteFramebuffers) {
            gl.glDeleteFramebuffers(2, fbo_ping);
            if (fbo_fx) gl.glDeleteFramebuffers(1, &fbo_fx);
        }
        if (tex_src) glDeleteTextures(1, &tex_src);
        glDeleteTextures(2, tex_ping);
        if (tex_fx) glDeleteTextures(1, &tex_fx);
        if (gl.glDeleteVertexArrays && vao) gl.glDeleteVertexArrays(1, &vao);
        if (gl.glDeleteBuffers && vbo) gl.glDeleteBuffers(1, &vbo);
        ready = false;
    }
};

}  // namespace

extern "C" {

__declspec(dllexport) int hs_composite_masks_bgr(
    const uint8_t* src_bgr,
    int width,
    int height,
    int src_stride,
    uint8_t* dst_bgr,
    int dst_stride,
    const HS_MaskDesc* masks,
    int mask_count
) {
    int eff_src_s = 0;
    int eff_dst_s = 0;
    if (!valid_bgr_frame(src_bgr, width, height, src_stride, eff_src_s) ||
        !valid_bgr_frame(dst_bgr, width, height, dst_stride, eff_dst_s)) {
        return -1;
    }
    const size_t row_bytes = static_cast<size_t>(width) * 3U;
    if (src_bgr != dst_bgr || eff_src_s != eff_dst_s) {
        for (int y = 0; y < height; ++y) {
            std::memcpy(
                dst_bgr + static_cast<size_t>(y) * static_cast<size_t>(eff_dst_s),
                src_bgr + static_cast<size_t>(y) * static_cast<size_t>(eff_src_s),
                row_bytes
            );
        }
    }
    if (!masks || mask_count <= 0) return 0;

    const int safe_cnt = std::min(mask_count, kMaxMasks);
    std::vector<uint8_t> roi_orig;
    std::vector<uint8_t> roi_fx;
    std::vector<uint8_t> tmp;

    for (int mi = 0; mi < safe_cnt; ++mi) {
        const HS_MaskDesc& m = masks[mi];
        if (!m.enabled || !std::isfinite(m.x) || !std::isfinite(m.y) ||
            !std::isfinite(m.w) || !std::isfinite(m.h)) {
            continue;
        }
        const float mx = std::clamp(m.x, 0.0f, 0.98f);
        const float my = std::clamp(m.y, 0.0f, 0.98f);
        const float mw = std::clamp(m.w, 0.01f, std::max(0.01f, 1.0f - mx));
        const float mh = std::clamp(m.h, 0.01f, std::max(0.01f, 1.0f - my));

        const int x1 = std::clamp(static_cast<int>(std::lround(mx * static_cast<float>(width))), 0, width - 1);
        const int y1 = std::clamp(static_cast<int>(std::lround(my * static_cast<float>(height))), 0, height - 1);
        const int x2 = std::clamp(static_cast<int>(std::lround((mx + mw) * static_cast<float>(width))), x1 + 1, width);
        const int y2 = std::clamp(static_cast<int>(std::lround((my + mh) * static_cast<float>(height))), y1 + 1, height);

        const int rw = x2 - x1;
        const int rh = y2 - y1;
        const size_t rstride = static_cast<size_t>(rw) * 3U;
        const size_t rbytes = rstride * static_cast<size_t>(rh);
        roi_orig.resize(rbytes);
        for (int ry = 0; ry < rh; ++ry) {
            const uint8_t* drow = dst_bgr + static_cast<size_t>(y1 + ry) * static_cast<size_t>(eff_dst_s);
            std::memcpy(roi_orig.data() + static_cast<size_t>(ry) * rstride,
                        drow + static_cast<size_t>(x1) * 3U, rstride);
        }
        roi_fx = roi_orig;

        const float sigma = std::isfinite(m.blur_sigma) ? std::clamp(m.blur_sigma, 0.5f, 40.0f) : 12.0f;
        gaussian_approx_roi_u8(roi_fx, tmp, rw, rh, sigma);

        const float opacity = std::isfinite(m.opacity) ? std::clamp(m.opacity, 0.0f, 1.0f) : 0.95f;
        const int feather = std::isfinite(m.feather)
            ? std::min({std::max(0, static_cast<int>(std::lround(m.feather))), rw / 2, rh / 2})
            : 0;

        for (int ry = 0; ry < rh; ++ry) {
            float wy = 1.0f;
            if (feather > 0) {
                if (ry < feather) wy = static_cast<float>(ry) / static_cast<float>(feather);
                else if (ry >= rh - feather) wy = static_cast<float>(rh - 1 - ry) / static_cast<float>(feather);
            }
            uint8_t* out_row = dst_bgr + static_cast<size_t>(y1 + ry) * static_cast<size_t>(eff_dst_s) +
                               static_cast<size_t>(x1) * 3U;
            const uint8_t* orig_row = roi_orig.data() + static_cast<size_t>(ry) * rstride;
            const uint8_t* fx_row = roi_fx.data() + static_cast<size_t>(ry) * rstride;
            for (int rx = 0; rx < rw; ++rx) {
                float wx = 1.0f;
                if (feather > 0) {
                    if (rx < feather) wx = static_cast<float>(rx) / static_cast<float>(feather);
                    else if (rx >= rw - feather) wx = static_cast<float>(rw - 1 - rx) / static_cast<float>(feather);
                }
                const float a = std::clamp(opacity * wx * wy, 0.0f, 1.0f);
                const float ia = 1.0f - a;
                const size_t px = static_cast<size_t>(rx) * 3U;
                out_row[px + 0U] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(
                    static_cast<float>(fx_row[px + 0U]) * a + static_cast<float>(orig_row[px + 0U]) * ia)), 0, 255));
                out_row[px + 1U] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(
                    static_cast<float>(fx_row[px + 1U]) * a + static_cast<float>(orig_row[px + 1U]) * ia)), 0, 255));
                out_row[px + 2U] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(
                    static_cast<float>(fx_row[px + 2U]) * a + static_cast<float>(orig_row[px + 2U]) * ia)), 0, 255));
            }
        }
    }
    return 0;
}

__declspec(dllexport) void* hs_gl_create(void) {
    auto ctx = std::make_unique<GLCompositorContext>();
    if (!ctx->init()) {
        return nullptr;
    }
    return static_cast<void*>(ctx.release());
}

__declspec(dllexport) void hs_gl_destroy(void* handle) {
    auto* ctx = static_cast<GLCompositorContext*>(handle);
    if (!ctx) return;
    ctx->destroy();
    delete ctx;
}

__declspec(dllexport) int hs_gl_is_ready(void* handle) {
    const auto* ctx = static_cast<const GLCompositorContext*>(handle);
    return (ctx && ctx->ready) ? 1 : 0;
}

__declspec(dllexport) const char* hs_gl_last_error(void* handle) {
    const auto* ctx = static_cast<const GLCompositorContext*>(handle);
    return ctx ? ctx->last_error.c_str() : "null context";
}

__declspec(dllexport) int hs_gl_compile_effect(
    void* handle,
    const char* effect_id,
    const char* fragment_glsl
) {
    auto* ctx = static_cast<GLCompositorContext*>(handle);
    if (!ctx || !ctx->ready || !effect_id || !*effect_id || !fragment_glsl || !*fragment_glsl) {
        return -1;
    }
    const GLuint prog = ctx->link_program(kQuadVertexFBO, fragment_glsl);
    if (!prog) return -1;

    const std::string key(effect_id);
    auto it = ctx->custom_progs.find(key);
    if (it != ctx->custom_progs.end() && it->second) {
        ctx->gl.glDeleteProgram(it->second);
    }
    ctx->custom_progs[key] = prog;
    return 0;
}

__declspec(dllexport) int hs_gl_upload_bgr_frame(
    void* handle,
    const uint8_t* bgr_data,
    int width,
    int height,
    int stride
) {
    auto* ctx = static_cast<GLCompositorContext*>(handle);
    if (!ctx || !ctx->ready) return -1;
    int eff_stride = 0;
    if (!valid_bgr_frame(bgr_data, width, height, stride, eff_stride)) return -1;
    if (!ctx->ensure_fbo_size(width, height)) return -1;

    const int tight_stride = width * 3;
    const uint8_t* upload_ptr = bgr_data;
    if (eff_stride != tight_stride) {
        const size_t row_bytes = static_cast<size_t>(tight_stride);
        ctx->upload_scratch.resize(row_bytes * static_cast<size_t>(height));
        for (int y = 0; y < height; ++y) {
            std::memcpy(
                ctx->upload_scratch.data() + static_cast<size_t>(y) * row_bytes,
                bgr_data + static_cast<size_t>(y) * static_cast<size_t>(eff_stride),
                row_bytes
            );
        }
        upload_ptr = ctx->upload_scratch.data();
    }

    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glBindTexture(GL_TEXTURE_2D, ctx->tex_src);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB8, width, height, 0, GL_BGR, GL_UNSIGNED_BYTE, upload_ptr);
    glBindTexture(GL_TEXTURE_2D, 0);
    ctx->has_frame = true;
    return 0;
}

__declspec(dllexport) int hs_gl_render_composite(
    void* handle,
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
) {
    auto* ctx = static_cast<GLCompositorContext*>(handle);
    if (!ctx || !ctx->ready) return -1;

    const auto& gl = ctx->gl;
    gl.glBindFramebuffer(GL_FRAMEBUFFER, target_fbo);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_SCISSOR_TEST);
    glDisable(GL_BLEND);

    if (!ctx->has_frame || ctx->tex_w <= 0 || ctx->tex_h <= 0) {
        glClearColor(bg_r, bg_g, bg_b, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        gl.glUseProgram(0);
        gl.glBindVertexArray(0);
        return 0;
    }

    gl.glBindVertexArray(ctx->vao);

    // Seed ping-pong[0] with raw frame
    glViewport(0, 0, ctx->tex_w, ctx->tex_h);
    gl.glBindFramebuffer(GL_FRAMEBUFFER, ctx->fbo_ping[0]);
    gl.glUseProgram(ctx->prog_copy);
    gl.glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, ctx->tex_src);
    gl.glUniform1i(gl.glGetUniformLocation(ctx->prog_copy, "u_tex"), 0);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    int cur_idx = 0;
    const int safe_cnt = (masks && mask_count > 0) ? std::min(mask_count, kMaxMasks) : 0;
    const float fw = static_cast<float>(ctx->tex_w);
    const float fh = static_cast<float>(ctx->tex_h);
    const float texel_x = 1.0f / fw;
    const float texel_y = 1.0f / fh;

    for (int mi = 0; mi < safe_cnt; ++mi) {
        const HS_MaskDesc& m = masks[mi];
        if (!m.enabled || !std::isfinite(m.x) || !std::isfinite(m.y) ||
            !std::isfinite(m.w) || !std::isfinite(m.h)) {
            continue;
        }
        const float mx = std::clamp(m.x, 0.0f, 0.98f);
        const float my = std::clamp(m.y, 0.0f, 0.98f);
        const float mw = std::clamp(m.w, 0.01f, std::max(0.01f, 1.0f - mx));
        const float mh = std::clamp(m.h, 0.01f, std::max(0.01f, 1.0f - my));
        const float opacity = std::isfinite(m.opacity) ? std::clamp(m.opacity, 0.0f, 1.0f) : 0.95f;
        const float feather = std::isfinite(m.feather) ? std::clamp(m.feather, 0.0f, 128.0f) : 0.0f;

        const int next_idx = 1 - cur_idx;
        const std::string eff_key = (m.effect_id && *m.effect_id) ? std::string(m.effect_id) : "gaussian_blur";
        auto custom_it = ctx->custom_progs.find(eff_key);

        if (custom_it != ctx->custom_progs.end() && custom_it->second != 0 && eff_key != "gaussian_blur") {
            const GLuint fx_prog = custom_it->second;
            gl.glBindFramebuffer(GL_FRAMEBUFFER, ctx->fbo_fx);
            gl.glUseProgram(fx_prog);
            gl.glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D, ctx->tex_ping[cur_idx]);
            gl.glUniform1i(gl.glGetUniformLocation(fx_prog, "u_tex"), 0);
            gl.glUniform2f(gl.glGetUniformLocation(fx_prog, "u_texel"), texel_x, texel_y);
            gl.glUniform2f(gl.glGetUniformLocation(fx_prog, "u_tex_size"), fw, fh);
            gl.glUniform4f(gl.glGetUniformLocation(fx_prog, "u_rect"), mx, my, mw, mh);
            gl.glUniform1f(gl.glGetUniformLocation(fx_prog, "u_feather"), feather);
            gl.glUniform1f(gl.glGetUniformLocation(fx_prog, "u_opacity"), opacity);
            gl.glUniform1f(gl.glGetUniformLocation(fx_prog, "u_param0"), m.params[0]);
            gl.glUniform1f(gl.glGetUniformLocation(fx_prog, "u_param1"), m.params[1]);
            gl.glUniform1f(gl.glGetUniformLocation(fx_prog, "u_param2"), m.params[2]);
            gl.glUniform1f(gl.glGetUniformLocation(fx_prog, "u_param3"), m.params[3]);
            glDrawArrays(GL_TRIANGLES, 0, 6);

            gl.glBindFramebuffer(GL_FRAMEBUFFER, ctx->fbo_ping[next_idx]);
            gl.glUseProgram(ctx->prog_fx_comp);
            gl.glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D, ctx->tex_ping[cur_idx]);
            gl.glUniform1i(gl.glGetUniformLocation(ctx->prog_fx_comp, "u_base_tex"), 0);
            gl.glActiveTexture(GL_TEXTURE1);
            glBindTexture(GL_TEXTURE_2D, ctx->tex_fx);
            gl.glUniform1i(gl.glGetUniformLocation(ctx->prog_fx_comp, "u_fx_tex"), 1);
            gl.glUniform2f(gl.glGetUniformLocation(ctx->prog_fx_comp, "u_tex_size"), fw, fh);
            gl.glUniform4f(gl.glGetUniformLocation(ctx->prog_fx_comp, "u_rect"), mx, my, mw, mh);
            gl.glUniform1f(gl.glGetUniformLocation(ctx->prog_fx_comp, "u_feather"), feather);
            gl.glUniform1f(gl.glGetUniformLocation(ctx->prog_fx_comp, "u_opacity"), opacity);
            glDrawArrays(GL_TRIANGLES, 0, 6);
        } else {
            const float sigma = std::isfinite(m.blur_sigma) ? std::clamp(m.blur_sigma, 0.5f, 40.0f) : 12.0f;
            // Pass 1: Horizontal separable blur -> fbo_fx
            gl.glBindFramebuffer(GL_FRAMEBUFFER, ctx->fbo_fx);
            gl.glUseProgram(ctx->prog_blur_h);
            gl.glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D, ctx->tex_ping[cur_idx]);
            gl.glUniform1i(gl.glGetUniformLocation(ctx->prog_blur_h, "u_tex"), 0);
            gl.glUniform2f(gl.glGetUniformLocation(ctx->prog_blur_h, "u_texel"), texel_x, texel_y);
            gl.glUniform4f(gl.glGetUniformLocation(ctx->prog_blur_h, "u_rect"), mx, my, mw, mh);
            gl.glUniform1f(gl.glGetUniformLocation(ctx->prog_blur_h, "u_sigma"), sigma);
            glDrawArrays(GL_TRIANGLES, 0, 6);

            // Pass 2: Vertical separable blur + feather/opacity composite -> fbo_ping[next]
            gl.glBindFramebuffer(GL_FRAMEBUFFER, ctx->fbo_ping[next_idx]);
            gl.glUseProgram(ctx->prog_blur_v);
            gl.glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D, ctx->tex_ping[cur_idx]);
            gl.glUniform1i(gl.glGetUniformLocation(ctx->prog_blur_v, "u_base_tex"), 0);
            gl.glActiveTexture(GL_TEXTURE1);
            glBindTexture(GL_TEXTURE_2D, ctx->tex_fx);
            gl.glUniform1i(gl.glGetUniformLocation(ctx->prog_blur_v, "u_blur_h_tex"), 1);
            gl.glUniform2f(gl.glGetUniformLocation(ctx->prog_blur_v, "u_texel"), texel_x, texel_y);
            gl.glUniform2f(gl.glGetUniformLocation(ctx->prog_blur_v, "u_tex_size"), fw, fh);
            gl.glUniform4f(gl.glGetUniformLocation(ctx->prog_blur_v, "u_rect"), mx, my, mw, mh);
            gl.glUniform1f(gl.glGetUniformLocation(ctx->prog_blur_v, "u_sigma"), sigma);
            gl.glUniform1f(gl.glGetUniformLocation(ctx->prog_blur_v, "u_feather"), feather);
            gl.glUniform1f(gl.glGetUniformLocation(ctx->prog_blur_v, "u_opacity"), opacity);
            glDrawArrays(GL_TRIANGLES, 0, 6);
        }
        cur_idx = next_idx;
    }

    // Present composited frame onto Qt target FBO viewport cleanly
    gl.glBindFramebuffer(GL_FRAMEBUFFER, target_fbo);
    glClearColor(bg_r, bg_g, bg_b, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    if (vp_w > 0 && vp_h > 0) {
        glViewport(vp_x, vp_y, vp_w, vp_h);
        gl.glUseProgram(ctx->prog_blit);
        gl.glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, ctx->tex_ping[cur_idx]);
        gl.glUniform1i(gl.glGetUniformLocation(ctx->prog_blit, "u_tex"), 0);
        glDrawArrays(GL_TRIANGLES, 0, 6);
    }

    // Restore default GL state before QPainter resumes
    gl.glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, 0);
    gl.glUseProgram(0);
    gl.glBindVertexArray(0);
    gl.glBindBuffer(GL_ARRAY_BUFFER, 0);
    return 0;
}

}  // extern "C"
