// Copyright (c) the JPEG XL Project Authors.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd

#include "lib/jpegli/sharp_yuv.h"

#include <algorithm>
#include <cstddef>
#include <cstring>

#include "lib/jpegli/common.h"
#include "lib/jpegli/encode_internal.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "lib/jpegli/sharp_yuv.cc"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

HWY_BEFORE_NAMESPACE();
namespace jpegli {
namespace HWY_NAMESPACE {

using hwy::HWY_NAMESPACE::Abs;
using hwy::HWY_NAMESPACE::Add;
using hwy::HWY_NAMESPACE::ApproximateReciprocalSqrt;
using hwy::HWY_NAMESPACE::IfThenElse;
using hwy::HWY_NAMESPACE::Le;
using hwy::HWY_NAMESPACE::Load;
using hwy::HWY_NAMESPACE::LoadInterleaved2;
using hwy::HWY_NAMESPACE::LoadU;
using hwy::HWY_NAMESPACE::Max;
using hwy::HWY_NAMESPACE::Min;
using hwy::HWY_NAMESPACE::Mul;
using hwy::HWY_NAMESPACE::MulAdd;
using hwy::HWY_NAMESPACE::ReduceMax;
using hwy::HWY_NAMESPACE::ReduceSum;
using hwy::HWY_NAMESPACE::Set;
using hwy::HWY_NAMESPACE::Store;
using hwy::HWY_NAMESPACE::StoreInterleaved2;
using hwy::HWY_NAMESPACE::Sub;
using hwy::HWY_NAMESPACE::Vec;
using hwy::HWY_NAMESPACE::Zero;

using D = HWY_CAPPED(float, 8);
constexpr D d;

// Division-free sRGB gamma-to-linear transfer function directly in [0, 255].
// Degree-4 Chebyshev polynomial on [0.04045*255, 255]: max abs error ~1.43e-4.
template <class DF, class V>
HWY_INLINE V GammaToLinear_SIMD(DF df, V v) {
  v = Min(Max(v, Zero(df)), Set(df, 255.0f));
  const auto is_low = Le(v, Set(df, 0.04045f * 255.0f));
  const auto low_val = Mul(v, Set(df, 1.0f / (12.92f * 255.0f)));
  const auto v2 = Mul(v, v);
  const auto lo = MulAdd(v, Set(df, 7.897564512e-05f), Set(df, 1.446347024e-03f));
  const auto hi = MulAdd(
      v2, Set(df, -1.955920133e-11f),
      MulAdd(v, Set(df, 2.776763505e-08f), Set(df, 9.236942629e-06f)));
  const auto high_val = MulAdd(v2, hi, lo);
  return IfThenElse(is_low, low_val, high_val);
}

// Division- and sqrt-free sRGB linear-to-gamma transfer function returning
// [0, 255]. Uses two ApproximateReciprocalSqrt (vrsqrtps) steps to compute
// t = v^(1/4) and a degree-4 Chebyshev polynomial approximating
// (1.055 * t^(5/3) - 0.055) * 255 on [0.0031308, 1.0].
template <class DF, class V>
HWY_INLINE V LinearToGamma_SIMD(DF df, V v) {
  v = Max(v, Zero(df));
  const auto is_low = Le(v, Set(df, 0.0031308f));
  const auto low_val = Mul(v, Set(df, 12.92f * 255.0f));
  const auto v_safe = Max(v, Set(df, 0.0031308f));
  const auto s = Mul(v_safe, ApproximateReciprocalSqrt(v_safe));
  const auto t = Mul(s, ApproximateReciprocalSqrt(s));
  const auto t2 = Mul(t, t);
  const auto lo = MulAdd(t, Set(df, 50.98817332f), Set(df, -16.59573383f));
  const auto hi =
      MulAdd(t2, Set(df, 19.50558685f),
             MulAdd(t, Set(df, -82.47507887f), Set(df, 283.58285173f)));
  const auto high_val = MulAdd(t2, hi, lo);
  return IfThenElse(is_low, low_val, high_val);
}

template <class DF, class V>
HWY_INLINE void YCbCrToRGB_SIMD(DF df, V y, V cb, V cr, V* r, V* g, V* b) {
  const auto v128 = Set(df, 128.0f);
  cb = Sub(cb, v128);
  cr = Sub(cr, v128);
  const auto kCrR = Set(df, 1.402f);
  const auto kCbG = Set(df, -0.114f * 1.772f / 0.587f);
  const auto kCrG = Set(df, -0.299f * 1.402f / 0.587f);
  const auto kCbB = Set(df, 1.772f);
  *r = MulAdd(cr, kCrR, y);
  *g = MulAdd(cb, kCbG, MulAdd(cr, kCrG, y));
  *b = MulAdd(cb, kCbB, y);
}

template <class DF, class V>
HWY_INLINE V TempLuma_SIMD(DF df, V r, V g, V b) {
  // True linear sRGB / BT.709 luminance weights.
  const auto kR = Set(df, 0.2126f);
  const auto kG = Set(df, 0.7152f);
  const auto kB = Set(df, 0.0722f);
  return MulAdd(kR, r, MulAdd(kG, g, Mul(kB, b)));
}

template <class DF, class V>
HWY_INLINE void RGBToCbCr_SIMD(DF df, V r, V g, V b, V* cb, V* cr) {
  const auto kR = Set(df, 0.299f);
  const auto kG = Set(df, 0.587f);
  const auto kB = Set(df, 0.114f);
  const auto kNormR = Set(df, 1.0f / (0.701f + 0.587f + 0.114f));
  const auto kNormB = Set(df, 1.0f / (0.299f + 0.587f + 0.886f));
  const auto v128 = Set(df, 128.0f);

  const auto y_base = MulAdd(kR, r, MulAdd(kG, g, Mul(kB, b)));
  *cb = MulAdd(Sub(b, y_base), kNormB, v128);
  *cr = MulAdd(Sub(r, y_base), kNormR, v128);
}

// Initializes one subpixel of a 2x2 block in the initial pass and accumulates
// its linear RGB into (sum_r, sum_g, sum_b).
template <class DF, class V>
HWY_INLINE void InitSubpixel(DF df, V r, V g, V b, V py,
                             float* JPEGLI_RESTRICT ty_ptr,
                             float* JPEGLI_RESTRICT by_ptr, V* sum_r, V* sum_g,
                             V* sum_b) {
  const auto lr = GammaToLinear_SIMD(df, r);
  const auto lg = GammaToLinear_SIMD(df, g);
  const auto lb = GammaToLinear_SIMD(df, b);
  Store(LinearToGamma_SIMD(df, TempLuma_SIMD(df, lr, lg, lb)), df, ty_ptr);
  Store(py, df, by_ptr);
  *sum_r = Add(*sum_r, lr);
  *sum_g = Add(*sum_g, lg);
  *sum_b = Add(*sum_b, lb);
}

// Updates one subpixel of a 2x2 block during an iteration and accumulates
// its linear RGB into (sum_r, sum_g, sum_b).
template <class DF, class V>
HWY_INLINE void UpdateSubpixel(DF df, float* JPEGLI_RESTRICT best_y_ptr,
                               const float* JPEGLI_RESTRICT target_y_ptr,
                               V ucb, V ucr, V vmin, V vmax, V* acc_y,
                               V* max_ey, V* sum_r, V* sum_g, V* sum_b) {
  const auto py = Load(df, best_y_ptr);
  V r, g, b;
  YCbCrToRGB_SIMD(df, py, ucb, ucr, &r, &g, &b);
  const auto lin_r = GammaToLinear_SIMD(df, r);
  const auto lin_g = GammaToLinear_SIMD(df, g);
  const auto lin_b = GammaToLinear_SIMD(df, b);
  const auto lin_y = TempLuma_SIMD(df, lin_r, lin_g, lin_b);
  const auto dec_y = LinearToGamma_SIMD(df, lin_y);
  const auto ey = Sub(Load(df, target_y_ptr), dec_y);
  const auto abs_ey = Abs(ey);
  *acc_y = Add(*acc_y, abs_ey);
  *max_ey = Max(*max_ey, abs_ey);
  Store(Min(Max(Add(py, ey), vmin), vmax), df, best_y_ptr);
  *sum_r = Add(*sum_r, lin_r);
  *sum_g = Add(*sum_g, lin_g);
  *sum_b = Add(*sum_b, lin_b);
}

// Computes one horizontal pair (left, right) of tent-upsampled chroma values
// for either the top half (neighbor = prev_row) or bottom half (neighbor =
// next_row). Keeping only one half live at a time avoids AVX2 register spills.
template <class DF, class V>
HWY_INLINE void TentUpsamplePair(DF df, const float* cur_row,
                                 const float* nbr_row, size_t x, V* out_l,
                                 V* out_r) {
  const auto k9 = Set(df, 9.0f);
  const auto k3 = Set(df, 3.0f);
  const auto kInv16 = Set(df, 1.0f / 16.0f);

  const auto c9 = Mul(Load(df, cur_row + x), k9);
  const auto vn = Load(df, nbr_row + x);
  const auto vl = LoadU(df, cur_row + x - 1);
  const auto vr = LoadU(df, cur_row + x + 1);
  const auto vnl = LoadU(df, nbr_row + x - 1);
  const auto vnr = LoadU(df, nbr_row + x + 1);

  *out_l = Mul(MulAdd(k3, Add(vn, vl), Add(c9, vnl)), kInv16);
  *out_r = Mul(MulAdd(k3, Add(vn, vr), Add(c9, vnr)), kInv16);
}

void ApplySharpYuvDownsampleImpl(j_compress_ptr cinfo) {
  jpeg_comp_master* m = cinfo->master;
  const size_t iMCU_height = DCTSIZE * cinfo->max_v_samp_factor;
  const size_t y0 = m->next_iMCU_row * iMCU_height;
  const size_t y1 = y0 + iMCU_height;
  const size_t xsize_padded = m->xsize_blocks * DCTSIZE;

  if (cinfo->num_components < 3) return;
  if (m->h_factor[0] != 1 || m->v_factor[0] != 1 || m->h_factor[1] != 2 ||
      m->v_factor[1] != 2 || m->h_factor[2] != 2 || m->v_factor[2] != 2) {
    for (int c = 0; c < cinfo->num_components; ++c) {
      const int hf = m->h_factor[c];
      const int vf = m->v_factor[c];
      if (hf == 1 && vf == 1) continue;
      const size_t y_out0 = y0 / vf;
      float* rows_in[MAX_SAMP_FACTOR];
      auto& input = *m->smooth_input[c];
      auto& output = *m->raw_data[c];
      for (size_t y_in = y0, y_out = y_out0; y_in < y1; y_in += vf, ++y_out) {
        for (int iy = 0; iy < vf; ++iy) {
          rows_in[iy] = input.Row(y_in + iy);
        }
        (*m->downsample_method[c])(rows_in, xsize_padded, output.Row(y_out));
      }
    }
    return;
  }

  const size_t down_width = xsize_padded / 2;
  const size_t down_height = iMCU_height / 2;
  const size_t actual_height =
      (y0 >= cinfo->image_height)
          ? 1
          : std::min(y1, static_cast<size_t>(cinfo->image_height)) - y0;
  const size_t actual_down_height = (actual_height + 1) / 2;
  const size_t high_size = xsize_padded * iMCU_height;

  // Compact 2x2-deinterleaved workspace (all buffers have width down_width).
  jpegli::RowBuffer<float>* ws = m->sharpyuv_workspace;
  auto* target_y_4 = &ws[0];  // 4 rows per chroma row: tl, tr, bl, br
  auto* best_y_4 = &ws[1];    // 4 rows per chroma row: tl, tr, bl, br
  auto* target_cb_ws = &ws[2];
  auto* target_cr_ws = &ws[3];
  auto* cb_cur = &ws[4];
  auto* cb_next = &ws[5];
  auto* cr_cur = &ws[6];
  auto* cr_next = &ws[7];

  const size_t N = hwy::HWY_NAMESPACE::Lanes(d);
  const auto quarter = Set(d, 0.25f);
  const bool have_rgb_input =
      m->input_rgb[0].HasData() && cinfo->smoothing_factor == 0;

  // Fused initial pass: load 2x2 RGB (deinterleaved once), compute target_y,
  // initialize best_y, and box-downsample linear RGB directly to target/best
  // Cb and Cr in registers without intermediate full-res RGB planes.
  for (size_t y = 0; y < actual_down_height; ++y) {
    const size_t yy0 = y0 + y * 2;
    const size_t yy1 = yy0 + 1;
    const float* row_y0 = m->smooth_input[0]->Row(yy0);
    const float* row_y1 = m->smooth_input[0]->Row(yy1);
    const float* row_cb0 =
        have_rgb_input ? nullptr : m->smooth_input[1]->Row(yy0);
    const float* row_cb1 =
        have_rgb_input ? nullptr : m->smooth_input[1]->Row(yy1);
    const float* row_cr0 =
        have_rgb_input ? nullptr : m->smooth_input[2]->Row(yy0);
    const float* row_cr1 =
        have_rgb_input ? nullptr : m->smooth_input[2]->Row(yy1);
    const float* row_r0 = have_rgb_input ? m->input_rgb[0].Row(yy0) : nullptr;
    const float* row_g0 = have_rgb_input ? m->input_rgb[1].Row(yy0) : nullptr;
    const float* row_b0 = have_rgb_input ? m->input_rgb[2].Row(yy0) : nullptr;
    const float* row_r1 = have_rgb_input ? m->input_rgb[0].Row(yy1) : nullptr;
    const float* row_g1 = have_rgb_input ? m->input_rgb[1].Row(yy1) : nullptr;
    const float* row_b1 = have_rgb_input ? m->input_rgb[2].Row(yy1) : nullptr;

    float* ty_tl = target_y_4->Row(4 * y + 0);
    float* ty_tr = target_y_4->Row(4 * y + 1);
    float* ty_bl = target_y_4->Row(4 * y + 2);
    float* ty_br = target_y_4->Row(4 * y + 3);
    float* by_tl = best_y_4->Row(4 * y + 0);
    float* by_tr = best_y_4->Row(4 * y + 1);
    float* by_bl = best_y_4->Row(4 * y + 2);
    float* by_br = best_y_4->Row(4 * y + 3);
    float* tcb = target_cb_ws->Row(y);
    float* tcr = target_cr_ws->Row(y);
    float* bcb = cb_cur->Row(y);
    float* bcr = cr_cur->Row(y);

    for (size_t x = 0; x < down_width; x += N) {
      auto sum_r = Zero(d);
      auto sum_g = Zero(d);
      auto sum_b = Zero(d);

      // Process top row (tl, tr) then bottom row (bl, br) to avoid spills.
      {
        Vec<D> y_l, y_r, r_l, r_r, g_l, g_r, b_l, b_r;
        LoadInterleaved2(d, row_y0 + 2 * x, y_l, y_r);
        if (have_rgb_input) {
          LoadInterleaved2(d, row_r0 + 2 * x, r_l, r_r);
          LoadInterleaved2(d, row_g0 + 2 * x, g_l, g_r);
          LoadInterleaved2(d, row_b0 + 2 * x, b_l, b_r);
        } else {
          Vec<D> cb_l, cb_r, cr_l, cr_r;
          LoadInterleaved2(d, row_cb0 + 2 * x, cb_l, cb_r);
          LoadInterleaved2(d, row_cr0 + 2 * x, cr_l, cr_r);
          YCbCrToRGB_SIMD(d, y_l, cb_l, cr_l, &r_l, &g_l, &b_l);
          YCbCrToRGB_SIMD(d, y_r, cb_r, cr_r, &r_r, &g_r, &b_r);
        }
        InitSubpixel(d, r_l, g_l, b_l, y_l, ty_tl + x, by_tl + x, &sum_r,
                     &sum_g, &sum_b);
        InitSubpixel(d, r_r, g_r, b_r, y_r, ty_tr + x, by_tr + x, &sum_r,
                     &sum_g, &sum_b);
      }
      {
        Vec<D> y_l, y_r, r_l, r_r, g_l, g_r, b_l, b_r;
        LoadInterleaved2(d, row_y1 + 2 * x, y_l, y_r);
        if (have_rgb_input) {
          LoadInterleaved2(d, row_r1 + 2 * x, r_l, r_r);
          LoadInterleaved2(d, row_g1 + 2 * x, g_l, g_r);
          LoadInterleaved2(d, row_b1 + 2 * x, b_l, b_r);
        } else {
          Vec<D> cb_l, cb_r, cr_l, cr_r;
          LoadInterleaved2(d, row_cb1 + 2 * x, cb_l, cb_r);
          LoadInterleaved2(d, row_cr1 + 2 * x, cr_l, cr_r);
          YCbCrToRGB_SIMD(d, y_l, cb_l, cr_l, &r_l, &g_l, &b_l);
          YCbCrToRGB_SIMD(d, y_r, cb_r, cr_r, &r_r, &g_r, &b_r);
        }
        InitSubpixel(d, r_l, g_l, b_l, y_l, ty_bl + x, by_bl + x, &sum_r,
                     &sum_g, &sum_b);
        InitSubpixel(d, r_r, g_r, b_r, y_r, ty_br + x, by_br + x, &sum_r,
                     &sum_g, &sum_b);
      }

      const auto avg_r = LinearToGamma_SIMD(d, Mul(sum_r, quarter));
      const auto avg_g = LinearToGamma_SIMD(d, Mul(sum_g, quarter));
      const auto avg_b = LinearToGamma_SIMD(d, Mul(sum_b, quarter));

      Vec<D> vcb, vcr;
      RGBToCbCr_SIMD(d, avg_r, avg_g, avg_b, &vcb, &vcr);
      Store(vcb, d, tcb + x);
      Store(vcr, d, tcr + x);
      Store(vcb, d, bcb + x);
      Store(vcr, d, bcr + x);
    }
  }

  const auto vmin = Set(d, 0.0f);
  const auto vmax = Set(d, 255.0f);
  float prev_diff_y_sum = 1e30f;
  const float diff_y_threshold = 0.5f * high_size;
  constexpr int kMaxIters = 6;

  // Fused iterative refinement: tent upsample, Y update, 2x2 linear RGB box
  // downsample, and chroma update all execute in one register-resident pass
  // per chroma row with zero interleave/deinterleave shuffles.
  for (int iter = 0; iter < kMaxIters; ++iter) {
    auto acc_y = Zero(d);
    auto max_ey = Zero(d);
    const bool update_chroma = (iter + 1 < kMaxIters);

    for (size_t y = 0; y < actual_down_height; ++y) {
      cb_cur->PadRow(y, down_width, 1);
      cr_cur->PadRow(y, down_width, 1);
    }

    for (size_t y = 0; y < actual_down_height; ++y) {
      const size_t y_prev = (y == 0) ? 0 : y - 1;
      const size_t y_next = (y + 1 == actual_down_height) ? y : y + 1;
      const float* cb_p = cb_cur->Row(y_prev);
      const float* cb_c = cb_cur->Row(y);
      const float* cb_n = cb_cur->Row(y_next);
      const float* cr_p = cr_cur->Row(y_prev);
      const float* cr_c = cr_cur->Row(y);
      const float* cr_n = cr_cur->Row(y_next);

      float* by_tl = best_y_4->Row(4 * y + 0);
      float* by_tr = best_y_4->Row(4 * y + 1);
      float* by_bl = best_y_4->Row(4 * y + 2);
      float* by_br = best_y_4->Row(4 * y + 3);
      const float* ty_tl = target_y_4->Row(4 * y + 0);
      const float* ty_tr = target_y_4->Row(4 * y + 1);
      const float* ty_bl = target_y_4->Row(4 * y + 2);
      const float* ty_br = target_y_4->Row(4 * y + 3);
      const float* tcb = target_cb_ws->Row(y);
      const float* tcr = target_cr_ws->Row(y);
      float* ncb = cb_next->Row(y);
      float* ncr = cr_next->Row(y);

      for (size_t x = 0; x < down_width; x += N) {
        auto sum_r = Zero(d);
        auto sum_g = Zero(d);
        auto sum_b = Zero(d);

        // Top half (tl, tr) then bottom half (bl, br) to minimize live YMMs.
        {
          Vec<D> ucb_l, ucb_r, ucr_l, ucr_r;
          TentUpsamplePair(d, cb_c, cb_p, x, &ucb_l, &ucb_r);
          TentUpsamplePair(d, cr_c, cr_p, x, &ucr_l, &ucr_r);
          UpdateSubpixel(d, by_tl + x, ty_tl + x, ucb_l, ucr_l, vmin, vmax,
                         &acc_y, &max_ey, &sum_r, &sum_g, &sum_b);
          UpdateSubpixel(d, by_tr + x, ty_tr + x, ucb_r, ucr_r, vmin, vmax,
                         &acc_y, &max_ey, &sum_r, &sum_g, &sum_b);
        }
        {
          Vec<D> ucb_l, ucb_r, ucr_l, ucr_r;
          TentUpsamplePair(d, cb_c, cb_n, x, &ucb_l, &ucb_r);
          TentUpsamplePair(d, cr_c, cr_n, x, &ucr_l, &ucr_r);
          UpdateSubpixel(d, by_bl + x, ty_bl + x, ucb_l, ucr_l, vmin, vmax,
                         &acc_y, &max_ey, &sum_r, &sum_g, &sum_b);
          UpdateSubpixel(d, by_br + x, ty_br + x, ucb_r, ucr_r, vmin, vmax,
                         &acc_y, &max_ey, &sum_r, &sum_g, &sum_b);
        }

        if (update_chroma) {
          const auto avg_r = LinearToGamma_SIMD(d, Mul(sum_r, quarter));
          const auto avg_g = LinearToGamma_SIMD(d, Mul(sum_g, quarter));
          const auto avg_b = LinearToGamma_SIMD(d, Mul(sum_b, quarter));

          Vec<D> dcb, dcr;
          RGBToCbCr_SIMD(d, avg_r, avg_g, avg_b, &dcb, &dcr);

          const auto bcb = Load(d, cb_c + x);
          const auto bcr = Load(d, cr_c + x);
          const auto new_cb =
              Min(Max(Add(bcb, Sub(Load(d, tcb + x), dcb)), vmin), vmax);
          const auto new_cr =
              Min(Max(Add(bcr, Sub(Load(d, tcr + x), dcr)), vmin), vmax);
          Store(new_cb, d, ncb + x);
          Store(new_cr, d, ncr + x);
        }
      }
    }

    const float diff_y_sum = ReduceSum(d, acc_y);
    const float max_y_err = ReduceMax(d, max_ey);
    if (!update_chroma || max_y_err < 1.0f ||
        (iter > 0 &&
         (diff_y_sum < diff_y_threshold || diff_y_sum > prev_diff_y_sum))) {
      break;
    }
    std::swap(cb_cur, cb_next);
    std::swap(cr_cur, cr_next);
    prev_diff_y_sum = diff_y_sum;
  }

  // Re-interleave best_y once into raw_data[0] and copy chroma to raw_data[1..2].
  for (size_t y = 0; y < actual_down_height; ++y) {
    const float* by_tl = best_y_4->Row(4 * y + 0);
    const float* by_tr = best_y_4->Row(4 * y + 1);
    const float* by_bl = best_y_4->Row(4 * y + 2);
    const float* by_br = best_y_4->Row(4 * y + 3);
    float* out0 = m->raw_data[0]->Row(y0 + y * 2);
    float* out1 = m->raw_data[0]->Row(y0 + y * 2 + 1);
    for (size_t x = 0; x < down_width; x += N) {
      StoreInterleaved2(Load(d, by_tl + x), Load(d, by_tr + x), d, out0 + 2 * x);
      StoreInterleaved2(Load(d, by_bl + x), Load(d, by_br + x), d, out1 + 2 * x);
    }
  }
  const size_t filled_y = actual_down_height * 2;
  if (filled_y < iMCU_height) {
    const float* last_y = m->raw_data[0]->Row(y0 + filled_y - 1);
    for (size_t y = filled_y; y < iMCU_height; ++y) {
      memcpy(m->raw_data[0]->Row(y0 + y), last_y, xsize_padded * sizeof(float));
    }
  }

  const size_t y_out0 = y0 / 2;
  for (size_t y_out = 0; y_out < down_height; ++y_out) {
    const size_t copy_y = std::min(y_out, actual_down_height - 1);
    float* row_out_cb = m->raw_data[1]->Row(y_out0 + y_out);
    float* row_out_cr = m->raw_data[2]->Row(y_out0 + y_out);
    memcpy(row_out_cb, cb_cur->Row(copy_y), down_width * sizeof(float));
    memcpy(row_out_cr, cr_cur->Row(copy_y), down_width * sizeof(float));
  }
}

// NOLINTNEXTLINE(google-readability-namespace-comments)
}  // namespace HWY_NAMESPACE
}  // namespace jpegli
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace jpegli {

HWY_EXPORT(ApplySharpYuvDownsampleImpl);

void ApplySharpYuvDownsample(j_compress_ptr cinfo) {
  HWY_DYNAMIC_DISPATCH(ApplySharpYuvDownsampleImpl)(cinfo);
}

}  // namespace jpegli
#endif  // HWY_ONCE
