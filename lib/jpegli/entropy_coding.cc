// Copyright (c) the JPEG XL Project Authors.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd

#include "lib/jpegli/entropy_coding.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "lib/base/bits.h"
#include "lib/base/status.h"
#include "lib/base/types.h"
#include "lib/jpegli/bit_writer.h"
#include "lib/jpegli/common.h"
#include "lib/jpegli/common_internal.h"
#include "lib/jpegli/encode_internal.h"
#include "lib/jpegli/error.h"
#include "lib/jpegli/huffman.h"
#include "lib/jpegli/memory_manager.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "lib/jpegli/entropy_coding.cc"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

#include "lib/jpegli/entropy_coding-inl.h"

HWY_BEFORE_NAMESPACE();
namespace jpegli {
namespace HWY_NAMESPACE {

using hwy::HWY_NAMESPACE::Eq;
using hwy::HWY_NAMESPACE::Gt;
using hwy::HWY_NAMESPACE::Lt;
using hwy::HWY_NAMESPACE::MaskFromVec;
using hwy::HWY_NAMESPACE::Ne;
using hwy::HWY_NAMESPACE::Or;
using hwy::HWY_NAMESPACE::OrderedDemote2To;
using hwy::HWY_NAMESPACE::RepartitionToNarrow;
using hwy::HWY_NAMESPACE::StoreMaskBits;
using hwy::HWY_NAMESPACE::VecFromMask;
using hwy::HWY_NAMESPACE::Zero;

void ComputeTokensSequential(const coeff_t* block, int last_dc, int dc_ctx,
                             int ac_ctx, Token** tokens_ptr) {
  ComputeTokensForBlock<coeff_t, true>(block, last_dc, dc_ctx, ac_ctx,
                                       tokens_ptr);
}

// Computes 64-bit bitmask of coefficients in block[0..63] with
// (|block[k]| >> Al) != 0. Specialized by kAlMode:
//   0: Al == 0
//   1: 1 <= Al <= 14
//   2: Al >= 15
template <int kAlMode, bool kNeedNz>
JPEGLI_INLINE uint64_t ComputeBlockSigMaskMode(
    const coeff_t* JPEGLI_RESTRICT block, int Al, uint64_t* nz_mask_out) {
#if HWY_TARGET == HWY_SCALAR
  uint64_t sig_mask = 0;
  uint64_t nz_mask = 0;
  const int lim = Al < 16 ? (1 << Al) : 0x10000;
  for (int k = 0; k < DCTSIZE2; ++k) {
    int v = block[k];
    if (v != 0) {
      if constexpr (kNeedNz) nz_mask |= (uint64_t{1} << k);
      int av = v < 0 ? -v : v;
      if (av >= lim) {
        sig_mask |= (uint64_t{1} << k);
      }
    }
  }
  if constexpr (kNeedNz) *nz_mask_out = nz_mask;
  return sig_mask;
#else
  const HWY_CAPPED(int16_t, 32) di16;
  const RepartitionToNarrow<decltype(di16)> di8;
  const size_t N = Lanes(di16);
  const auto zero = Zero(di16);
  uint8_t sig_bytes[8] = {};
  if constexpr (kAlMode == 0) {
    for (size_t k = 0; k < DCTSIZE2; k += 2 * N) {
      const auto v0 = LoadU(di16, block + k);
      const auto v1 = LoadU(di16, block + k + N);
      const auto m0 = VecFromMask(di16, Ne(v0, zero));
      const auto m1 = VecFromMask(di16, Ne(v1, zero));
      const auto packed = OrderedDemote2To(di8, m0, m1);
      StoreMaskBits(di8, MaskFromVec(packed), sig_bytes + (k >> 3));
    }
    uint64_t sig_mask;
    memcpy(&sig_mask, sig_bytes, sizeof(sig_mask));
    if constexpr (kNeedNz) *nz_mask_out = sig_mask;
    return sig_mask;
  } else if constexpr (kAlMode == 1) {
    const auto pos_lim = Set(di16, static_cast<int16_t>((1 << Al) - 1));
    const auto neg_lim = Set(di16, static_cast<int16_t>(-((1 << Al) - 1)));
    uint8_t nz_bytes[8] = {};
    for (size_t k = 0; k < DCTSIZE2; k += 2 * N) {
      const auto v0 = LoadU(di16, block + k);
      const auto v1 = LoadU(di16, block + k + N);
      const auto sm0 = VecFromMask(di16, Or(Gt(v0, pos_lim), Lt(v0, neg_lim)));
      const auto sm1 = VecFromMask(di16, Or(Gt(v1, pos_lim), Lt(v1, neg_lim)));
      const auto spacked = OrderedDemote2To(di8, sm0, sm1);
      StoreMaskBits(di8, MaskFromVec(spacked), sig_bytes + (k >> 3));
      if constexpr (kNeedNz) {
        const auto nm0 = VecFromMask(di16, Ne(v0, zero));
        const auto nm1 = VecFromMask(di16, Ne(v1, zero));
        const auto npacked = OrderedDemote2To(di8, nm0, nm1);
        StoreMaskBits(di8, MaskFromVec(npacked), nz_bytes + (k >> 3));
      }
    }
    uint64_t sig_mask;
    memcpy(&sig_mask, sig_bytes, sizeof(sig_mask));
    if constexpr (kNeedNz) {
      uint64_t nz_mask;
      memcpy(&nz_mask, nz_bytes, sizeof(nz_mask));
      *nz_mask_out = nz_mask;
    }
    return sig_mask;
  } else {
    if (Al == 15) {
      const auto min_val = Set(di16, static_cast<int16_t>(-32768));
      uint8_t nz_bytes[8] = {};
      for (size_t k = 0; k < DCTSIZE2; k += 2 * N) {
        const auto v0 = LoadU(di16, block + k);
        const auto v1 = LoadU(di16, block + k + N);
        const auto sm0 = VecFromMask(di16, Eq(v0, min_val));
        const auto sm1 = VecFromMask(di16, Eq(v1, min_val));
        const auto spacked = OrderedDemote2To(di8, sm0, sm1);
        StoreMaskBits(di8, MaskFromVec(spacked), sig_bytes + (k >> 3));
        if constexpr (kNeedNz) {
          const auto nm0 = VecFromMask(di16, Ne(v0, zero));
          const auto nm1 = VecFromMask(di16, Ne(v1, zero));
          const auto npacked = OrderedDemote2To(di8, nm0, nm1);
          StoreMaskBits(di8, MaskFromVec(npacked), nz_bytes + (k >> 3));
        }
      }
      uint64_t sig_mask;
      memcpy(&sig_mask, sig_bytes, sizeof(sig_mask));
      if constexpr (kNeedNz) {
        uint64_t nz_mask;
        memcpy(&nz_mask, nz_bytes, sizeof(nz_mask));
        *nz_mask_out = nz_mask;
      }
      return sig_mask;
    }
    if constexpr (kNeedNz) {
      uint8_t nz_bytes[8] = {};
      for (size_t k = 0; k < DCTSIZE2; k += 2 * N) {
        const auto v0 = LoadU(di16, block + k);
        const auto v1 = LoadU(di16, block + k + N);
        const auto nm0 = VecFromMask(di16, Ne(v0, zero));
        const auto nm1 = VecFromMask(di16, Ne(v1, zero));
        const auto npacked = OrderedDemote2To(di8, nm0, nm1);
        StoreMaskBits(di8, MaskFromVec(npacked), nz_bytes + (k >> 3));
      }
      uint64_t nz_mask;
      memcpy(&nz_mask, nz_bytes, sizeof(nz_mask));
      *nz_mask_out = nz_mask;
    }
    return 0;
  }
#endif
}

template <int kAlMode>
void TokenizeACProgressiveScanImpl(j_compress_ptr cinfo, int scan_index,
                                   int context, ScanTokenInfo* sti) {
  jpeg_comp_master* m = cinfo->master;
  const jpeg_scan_info* scan_info = &cinfo->scan_info[scan_index];
  const int comp_idx = scan_info->component_index[0];
  const jpeg_component_info* comp = &cinfo->comp_info[comp_idx];
  const int Al = scan_info->Al;
  const int Ss = scan_info->Ss;
  const int Se = scan_info->Se;
  const size_t restart_interval = sti->restart_interval;
  int restarts_to_go = restart_interval;
  size_t num_blocks =
      static_cast<size_t>(comp->height_in_blocks) * comp->width_in_blocks;
  size_t num_restarts =
      restart_interval > 0 ? DivCeil(num_blocks, restart_interval) : 1;
  size_t restart_idx = 0;
  int eob_run = 0;
  TokenArray* ta = &m->token_arrays[m->cur_token_array];
  sti->token_offset = m->total_num_tokens + ta->num_tokens;
  sti->restarts = Allocate<size_t>(cinfo, num_restarts, JPOOL_IMAGE);
  Token* next_token = m->next_token;
  const auto emit_eob_run = [&]() {
    int nbits = jpegli::FloorLog2Nonzero<uint32_t>(eob_run);
    int symbol = nbits << 4u;
    *next_token++ = Token(context, symbol, eob_run & ((1 << nbits) - 1));
    eob_run = 0;
  };
  const uint64_t range_mask =
      ((~uint64_t{0}) >> (63 - Se)) & ((~uint64_t{0}) << Ss);
  const bool short_band = (Se - Ss < 4);
  size_t total_nzeros = 0;
  size_t total_future_nzeros = 0;
  for (JDIMENSION by = 0; by < comp->height_in_blocks; ++by) {
    JBLOCKARRAY blocks = (*cinfo->mem->access_virt_barray)(
        reinterpret_cast<j_common_ptr>(cinfo), m->coeff_buffers[comp_idx], by,
        1, FALSE);
    // Each coefficient can appear in at most one token, but we have to reserve
    // one extra EOBrun token that was rolled over from the previous block-row
    // and has to be flushed at the end.
    int max_tokens_per_row = 1 + comp->width_in_blocks * (Se - Ss + 1);
    if (ta->num_tokens + max_tokens_per_row > m->num_tokens) {
      if (ta->tokens) {
        m->total_num_tokens += ta->num_tokens;
        ++m->cur_token_array;
        ta = &m->token_arrays[m->cur_token_array];
      }
      const size_t scan_tokens = m->total_num_tokens - sti->token_offset;
      m->num_tokens = EstimateNumTokens(cinfo, by, comp->height_in_blocks,
                                        scan_tokens, max_tokens_per_row);
      ta->tokens = Allocate<Token>(cinfo, m->num_tokens, JPOOL_IMAGE);
      next_token = ta->tokens;
    }
    const JDIMENSION width_in_blocks = comp->width_in_blocks;
    if (short_band) {
      for (JDIMENSION bx = 0; bx < width_in_blocks; ++bx) {
        if (restart_interval > 0 && restarts_to_go == 0) {
          if (eob_run > 0) emit_eob_run();
          ta->num_tokens = next_token - ta->tokens;
          sti->restarts[restart_idx++] = m->total_num_tokens + ta->num_tokens;
          restarts_to_go = restart_interval;
        }
        const coeff_t* block = &blocks[0][bx][0];
        int r = 0;
        for (int k = Ss; k <= Se; ++k) {
          int temp = block[k];
          if (temp == 0) {
            r++;
            continue;
          }
          int temp2;
          if (temp < 0) {
            temp = (-temp) >> Al;
            temp2 = ~temp;
          } else {
            temp >>= Al;
            temp2 = temp;
          }
          if (temp == 0) {
            r++;
            total_future_nzeros++;
            continue;
          }
          if (eob_run > 0) emit_eob_run();
          int nbits = jpegli::FloorLog2Nonzero<uint32_t>(temp) + 1;
          int symbol = (r << 4u) + nbits;
          *next_token++ = Token(context, symbol, temp2 & ((1 << nbits) - 1));
          ++total_nzeros;
          r = 0;
        }
        if (r > 0) {
          ++eob_run;
          if (eob_run == 0x7FFF) emit_eob_run();
        }
        --restarts_to_go;
      }
    } else {
      for (JDIMENSION bx = 0; bx < width_in_blocks; ++bx) {
        if (restart_interval > 0 && restarts_to_go == 0) {
          if (eob_run > 0) emit_eob_run();
          ta->num_tokens = next_token - ta->tokens;
          sti->restarts[restart_idx++] = m->total_num_tokens + ta->num_tokens;
          restarts_to_go = restart_interval;
        }
        const coeff_t* block = &blocks[0][bx][0];
        uint64_t nz_mask = 0;
        uint64_t sig_mask =
            ComputeBlockSigMaskMode<kAlMode, kAlMode != 0>(block, Al, &nz_mask) &
            range_mask;
        if constexpr (kAlMode != 0) {
          nz_mask &= range_mask;
          total_future_nzeros += hwy::PopCount(nz_mask ^ sig_mask);
        }
        if (sig_mask == 0) {
          ++eob_run;
          if (eob_run == 0x7FFF) emit_eob_run();
        } else {
          total_nzeros += hwy::PopCount(sig_mask);
          if (eob_run > 0) emit_eob_run();
          int prev_k = Ss - 1;
          do {
            int k = static_cast<int>(Num0BitsBelowLS1Bit_Nonzero(sig_mask));
            sig_mask &= sig_mask - 1;
            int r = k - prev_k - 1;
            prev_k = k;
            while (r > 15) {
              *next_token++ = Token(context, 0xf0, 0);
              r -= 16;
            }
            int temp = block[k];
            int temp2;
            if (temp < 0) {
              temp = (-temp) >> Al;
              temp2 = ~temp;
            } else {
              temp >>= Al;
              temp2 = temp;
            }
            int nbits = jpegli::FloorLog2Nonzero<uint32_t>(temp) + 1;
            int symbol = (r << 4u) + nbits;
            *next_token++ = Token(context, symbol, temp2 & ((1 << nbits) - 1));
          } while (sig_mask != 0);
          if (prev_k < Se) {
            ++eob_run;
            if (eob_run == 0x7FFF) emit_eob_run();
          }
        }
        --restarts_to_go;
      }
    }
    ta->num_tokens = next_token - ta->tokens;
  }
  if (eob_run > 0) {
    emit_eob_run();
    ++ta->num_tokens;
  }
  m->next_token = next_token;
  sti->num_nonzeros += total_nzeros;
  sti->num_future_nonzeros += total_future_nzeros;
  sti->num_tokens = m->total_num_tokens + ta->num_tokens - sti->token_offset;
  sti->restarts[restart_idx++] = m->total_num_tokens + ta->num_tokens;
}

void TokenizeACProgressiveScanSIMD(j_compress_ptr cinfo, int scan_index,
                                   int context, ScanTokenInfo* sti) {
  const int Al = cinfo->scan_info[scan_index].Al;
  if (Al == 0) {
    TokenizeACProgressiveScanImpl<0>(cinfo, scan_index, context, sti);
  } else if (Al <= 14) {
    TokenizeACProgressiveScanImpl<1>(cinfo, scan_index, context, sti);
  } else {
    TokenizeACProgressiveScanImpl<2>(cinfo, scan_index, context, sti);
  }
}

template <int kAlMode>
void TokenizeACRefinementScanImpl(j_compress_ptr cinfo, int scan_index,
                                  ScanTokenInfo* sti) {
  jpeg_comp_master* m = cinfo->master;
  const jpeg_scan_info* scan_info = &cinfo->scan_info[scan_index];
  const int comp_idx = scan_info->component_index[0];
  const jpeg_component_info* comp = &cinfo->comp_info[comp_idx];
  const int Al = scan_info->Al;
  const int Ss = scan_info->Ss;
  const int Se = scan_info->Se;
  const size_t restart_interval = sti->restart_interval;
  int restarts_to_go = restart_interval;
  RefToken token;
  int eob_run = 0;
  int eob_refbits = 0;
  size_t num_blocks =
      static_cast<size_t>(comp->height_in_blocks) * comp->width_in_blocks;
  size_t num_restarts =
      restart_interval > 0 ? DivCeil(num_blocks, restart_interval) : 1;
  sti->tokens = m->next_refinement_token;
  sti->refbits = m->next_refinement_bit;
  sti->eobruns =
      Allocate<uint16_t>(cinfo, std::max<size_t>(1, num_blocks / 2), JPOOL_IMAGE);
  sti->restarts = Allocate<size_t>(cinfo, num_restarts, JPOOL_IMAGE);
  RefToken* next_token = sti->tokens;
  RefToken* next_eob_token = next_token;
  uint8_t* next_ref_bit = sti->refbits;
  uint16_t* next_eobrun = sti->eobruns;
  size_t restart_idx = 0;
  size_t total_nzeros = 0;
  const uint64_t range_mask =
      ((~uint64_t{0}) >> (63 - Se)) & ((~uint64_t{0}) << Ss);
  for (JDIMENSION by = 0; by < comp->height_in_blocks; ++by) {
    JBLOCKARRAY blocks = (*cinfo->mem->access_virt_barray)(
        reinterpret_cast<j_common_ptr>(cinfo), m->coeff_buffers[comp_idx], by,
        1, FALSE);
    const JDIMENSION width_in_blocks = comp->width_in_blocks;
    for (JDIMENSION bx = 0; bx < width_in_blocks; ++bx) {
      if (restart_interval > 0 && restarts_to_go == 0) {
        sti->restarts[restart_idx++] = next_token - sti->tokens;
        restarts_to_go = restart_interval;
        next_eob_token = next_token;
        eob_run = eob_refbits = 0;
      }
      const coeff_t* block = &blocks[0][bx][0];
      uint64_t sig_mask =
          ComputeBlockSigMaskMode<kAlMode, false>(block, Al, nullptr) &
          range_mask;
      int num_eob_refinement_bits = 0;
      int num_refinement_bits = 0;
      int r = 0;
      if (sig_mask == 0) {
        r = 1;
      } else {
        int prev_k = Ss - 1;
        do {
          int k = static_cast<int>(Num0BitsBelowLS1Bit_Nonzero(sig_mask));
          sig_mask &= sig_mask - 1;
          r += k - prev_k - 1;
          prev_k = k;
          int absval = block[k];
          const int mask = absval >> (8 * sizeof(int) - 1);
          absval += mask;
          absval ^= mask;
          absval >>= Al;
          while (r > 15) {
            token.symbol = 0xf0;
            token.refbits = num_refinement_bits;
            *next_token++ = token;
            r -= 16;
            num_eob_refinement_bits += num_refinement_bits;
            num_refinement_bits = 0;
          }
          if (absval > 1) {
            *next_ref_bit++ = absval & 1u;
            ++num_refinement_bits;
            continue;
          }
          int symbol = (r << 4u) + 1 + ((mask + 1) << 1);
          token.symbol = symbol;
          token.refbits = num_refinement_bits;
          *next_token++ = token;
          ++total_nzeros;
          num_refinement_bits = 0;
          num_eob_refinement_bits = 0;
          r = 0;
          next_eob_token = next_token;
          eob_run = eob_refbits = 0;
        } while (sig_mask != 0);
        r += Se - prev_k;
      }
      if (r > 0 || num_eob_refinement_bits + num_refinement_bits > 0) {
        ++eob_run;
        eob_refbits += num_eob_refinement_bits + num_refinement_bits;
        if (eob_refbits > 255) {
          ++next_eob_token;
          eob_refbits = num_eob_refinement_bits + num_refinement_bits;
          eob_run = 1;
        }
        next_token = next_eob_token;
        next_token->refbits = eob_refbits;
        if (eob_run == 1) {
          next_token->symbol = 0;
        } else if (eob_run == 2) {
          next_token->symbol = 16;
          *next_eobrun++ = 0;
        } else if ((eob_run & (eob_run - 1)) == 0) {
          next_token->symbol += 16;
          next_eobrun[-1] = 0;
        } else {
          ++next_eobrun[-1];
        }
        ++next_token;
        if (eob_run == 0x7fff) {
          next_eob_token = next_token;
          eob_run = eob_refbits = 0;
        }
      }
      --restarts_to_go;
    }
  }
  sti->num_nonzeros += total_nzeros;
  sti->num_tokens = next_token - sti->tokens;
  sti->restarts[restart_idx++] = sti->num_tokens;
  m->next_refinement_token = next_token;
  m->next_refinement_bit = next_ref_bit;
}

void TokenizeACRefinementScanSIMD(j_compress_ptr cinfo, int scan_index,
                                  ScanTokenInfo* sti) {
  const int Al = cinfo->scan_info[scan_index].Al;
  if (Al == 0) {
    TokenizeACRefinementScanImpl<0>(cinfo, scan_index, sti);
  } else if (Al <= 14) {
    TokenizeACRefinementScanImpl<1>(cinfo, scan_index, sti);
  } else {
    TokenizeACRefinementScanImpl<2>(cinfo, scan_index, sti);
  }
}

// ============================================================================
// Direct 2-pass encoding (zero token/refinement/eobrun heap allocations)
// ============================================================================

template <int kAlMode>
void CollectACProgressiveHistParamsImpl(j_compress_ptr cinfo, int comp_idx,
                                        int Ss, int Se, int Al,
                                        size_t restart_interval,
                                        JDIMENSION row_step,
                                        uint64_t* JPEGLI_RESTRICT histo) {
  jpeg_comp_master* m = cinfo->master;
  const jpeg_component_info* comp = &cinfo->comp_info[comp_idx];
  int restarts_to_go = restart_interval;
  int eob_run = 0;
  const auto emit_eob_run = [&]() {
    int nbits = jpegli::FloorLog2Nonzero<uint32_t>(eob_run);
    ++histo[nbits << 4u];
    eob_run = 0;
  };
  const uint64_t range_mask =
      ((~uint64_t{0}) >> (63 - Se)) & ((~uint64_t{0}) << Ss);
  const bool short_band = (Se - Ss < 4);
  for (JDIMENSION by = 0; by < comp->height_in_blocks; by += row_step) {
    JBLOCKARRAY blocks = (*cinfo->mem->access_virt_barray)(
        reinterpret_cast<j_common_ptr>(cinfo), m->coeff_buffers[comp_idx], by,
        1, FALSE);
    const JDIMENSION width_in_blocks = comp->width_in_blocks;
    if (short_band) {
      for (JDIMENSION bx = 0; bx < width_in_blocks; ++bx) {
        if (restart_interval > 0 && restarts_to_go == 0) {
          if (eob_run > 0) emit_eob_run();
          restarts_to_go = restart_interval;
        }
        const coeff_t* block = &blocks[0][bx][0];
        int r = 0;
        for (int k = Ss; k <= Se; ++k) {
          int temp = block[k];
          if (temp == 0) {
            r++;
            continue;
          }
          temp = (temp < 0 ? -temp : temp) >> Al;
          if (temp == 0) {
            r++;
            continue;
          }
          if (eob_run > 0) emit_eob_run();
          int nbits = jpegli::FloorLog2Nonzero<uint32_t>(temp) + 1;
          ++histo[(r << 4u) + nbits];
          r = 0;
        }
        if (r > 0) {
          ++eob_run;
          if (eob_run == 0x7FFF) emit_eob_run();
        }
        --restarts_to_go;
      }
    } else {
      for (JDIMENSION bx = 0; bx < width_in_blocks; ++bx) {
        if (restart_interval > 0 && restarts_to_go == 0) {
          if (eob_run > 0) emit_eob_run();
          restarts_to_go = restart_interval;
        }
        const coeff_t* block = &blocks[0][bx][0];
        uint64_t sig_mask =
            ComputeBlockSigMaskMode<kAlMode, false>(block, Al, nullptr) &
            range_mask;
        if (sig_mask == 0) {
          ++eob_run;
          if (eob_run == 0x7FFF) emit_eob_run();
        } else {
          if (eob_run > 0) emit_eob_run();
          int prev_k = Ss - 1;
          do {
            int k = static_cast<int>(Num0BitsBelowLS1Bit_Nonzero(sig_mask));
            sig_mask &= sig_mask - 1;
            int r = k - prev_k - 1;
            prev_k = k;
            while (r > 15) {
              ++histo[0xf0];
              r -= 16;
            }
            int temp = block[k];
            temp = (temp < 0 ? -temp : temp) >> Al;
            int nbits = jpegli::FloorLog2Nonzero<uint32_t>(temp) + 1;
            ++histo[(r << 4u) + nbits];
          } while (sig_mask != 0);
          if (prev_k < Se) {
            ++eob_run;
            if (eob_run == 0x7FFF) emit_eob_run();
          }
        }
        --restarts_to_go;
      }
    }
  }
  if (eob_run > 0) emit_eob_run();
}

void CollectACProgressiveHistParamsSIMD(j_compress_ptr cinfo, int comp_idx,
                                        int Ss, int Se, int Al,
                                        size_t restart_interval,
                                        JDIMENSION row_step, uint64_t* histo) {
  if (Al == 0) {
    CollectACProgressiveHistParamsImpl<0>(cinfo, comp_idx, Ss, Se, Al,
                                          restart_interval, row_step, histo);
  } else if (Al <= 14) {
    CollectACProgressiveHistParamsImpl<1>(cinfo, comp_idx, Ss, Se, Al,
                                          restart_interval, row_step, histo);
  } else {
    CollectACProgressiveHistParamsImpl<2>(cinfo, comp_idx, Ss, Se, Al,
                                          restart_interval, row_step, histo);
  }
}

void CollectACProgressiveHistSIMD(j_compress_ptr cinfo, int scan_index,
                                  uint64_t* histo) {
  const jpeg_scan_info* si = &cinfo->scan_info[scan_index];
  CollectACProgressiveHistParamsSIMD(
      cinfo, si->component_index[0], si->Ss, si->Se, si->Al,
      cinfo->master->scan_token_info[scan_index].restart_interval, 1, histo);
}

template <int kAlMode>
void CollectACRefinementHistParamsImpl(j_compress_ptr cinfo, int comp_idx,
                                       int Ss, int Se, int Al,
                                       size_t restart_interval,
                                       JDIMENSION row_step,
                                       uint64_t* JPEGLI_RESTRICT histo,
                                       uint64_t* ref_bits_out) {
  jpeg_comp_master* m = cinfo->master;
  const jpeg_component_info* comp = &cinfo->comp_info[comp_idx];
  int restarts_to_go = restart_interval;
  int eob_run = 0;
  int eob_refbits = 0;
  uint64_t total_refbits = 0;
  const auto flush_eob = [&]() {
    int nbits = jpegli::FloorLog2Nonzero<uint32_t>(eob_run);
    ++histo[nbits << 4u];
    eob_run = 0;
    eob_refbits = 0;
  };
  const uint64_t range_mask =
      ((~uint64_t{0}) >> (63 - Se)) & ((~uint64_t{0}) << Ss);
  for (JDIMENSION by = 0; by < comp->height_in_blocks; by += row_step) {
    JBLOCKARRAY blocks = (*cinfo->mem->access_virt_barray)(
        reinterpret_cast<j_common_ptr>(cinfo), m->coeff_buffers[comp_idx], by,
        1, FALSE);
    const JDIMENSION width_in_blocks = comp->width_in_blocks;
    for (JDIMENSION bx = 0; bx < width_in_blocks; ++bx) {
      if (restart_interval > 0 && restarts_to_go == 0) {
        if (eob_run > 0) flush_eob();
        restarts_to_go = restart_interval;
      }
      const coeff_t* block = &blocks[0][bx][0];
      uint64_t sig_mask =
          ComputeBlockSigMaskMode<kAlMode, false>(block, Al, nullptr) &
          range_mask;
      int pending_zrls = 0;
      int block_nref = 0;
      int r = 0;
      if (sig_mask == 0) {
        r = 1;
      } else {
        int prev_k = Ss - 1;
        do {
          int k = static_cast<int>(Num0BitsBelowLS1Bit_Nonzero(sig_mask));
          sig_mask &= sig_mask - 1;
          r += k - prev_k - 1;
          prev_k = k;
          int absval = block[k];
          const int mask = absval >> (8 * sizeof(int) - 1);
          absval += mask;
          absval ^= mask;
          absval >>= Al;
          while (r > 15) {
            ++pending_zrls;
            r -= 16;
          }
          if (absval > 1) {
            ++block_nref;
            ++total_refbits;
            continue;
          }
          if (eob_run > 0) flush_eob();
          if (pending_zrls > 0) {
            histo[0xf0] += pending_zrls;
            pending_zrls = 0;
          }
          ++histo[(r << 4u) + 1];
          block_nref = 0;
          r = 0;
        } while (sig_mask != 0);
        r += Se - prev_k;
      }
      if (r > 0 || block_nref > 0) {
        if (eob_run > 0 && eob_refbits + block_nref > 255) {
          flush_eob();
        }
        ++eob_run;
        eob_refbits += block_nref;
        if (eob_run == 0x7fff) {
          flush_eob();
        }
      }
      --restarts_to_go;
    }
  }
  if (eob_run > 0) flush_eob();
  if (ref_bits_out) *ref_bits_out = total_refbits;
}

void CollectACRefinementHistParamsSIMD(j_compress_ptr cinfo, int comp_idx,
                                       int Ss, int Se, int Al,
                                       size_t restart_interval,
                                       JDIMENSION row_step, uint64_t* histo,
                                       uint64_t* ref_bits_out) {
  if (Al == 0) {
    CollectACRefinementHistParamsImpl<0>(cinfo, comp_idx, Ss, Se, Al,
                                         restart_interval, row_step, histo,
                                         ref_bits_out);
  } else if (Al <= 14) {
    CollectACRefinementHistParamsImpl<1>(cinfo, comp_idx, Ss, Se, Al,
                                         restart_interval, row_step, histo,
                                         ref_bits_out);
  } else {
    CollectACRefinementHistParamsImpl<2>(cinfo, comp_idx, Ss, Se, Al,
                                         restart_interval, row_step, histo,
                                         ref_bits_out);
  }
}

void CollectACRefinementHistSIMD(j_compress_ptr cinfo, int scan_index,
                                 uint64_t* histo) {
  const jpeg_scan_info* si = &cinfo->scan_info[scan_index];
  CollectACRefinementHistParamsSIMD(
      cinfo, si->component_index[0], si->Ss, si->Se, si->Al,
      cinfo->master->scan_token_info[scan_index].restart_interval, 1, histo,
      nullptr);
}

void CollectSequentialBlockHistSIMD(const coeff_t* JPEGLI_RESTRICT block,
                                    int last_dc,
                                    uint64_t* JPEGLI_RESTRICT dc_histo,
                                    uint64_t* JPEGLI_RESTRICT ac_histo) {
  int temp = static_cast<int>(block[0]) - last_dc;
  if (temp == 0) {
    ++dc_histo[0];
  } else {
    if (temp < 0) temp = -temp;
    ++dc_histo[jpegli::FloorLog2Nonzero<uint32_t>(temp) + 1];
  }
  uint64_t sig_mask =
      ComputeBlockSigMaskMode<0, false>(block, 0, nullptr) & ~uint64_t{1};
  if (sig_mask == 0) {
    ++ac_histo[0];
  } else {
    int prev_k = 0;
    do {
      int k = static_cast<int>(Num0BitsBelowLS1Bit_Nonzero(sig_mask));
      sig_mask &= sig_mask - 1;
      int r = k - prev_k - 1;
      prev_k = k;
      while (r > 15) {
        ++ac_histo[0xf0];
        r -= 16;
      }
      temp = block[k];
      if (temp < 0) temp = -temp;
      int ac_nbits = jpegli::FloorLog2Nonzero<uint32_t>(temp) + 1;
      ++ac_histo[(r << 4u) + ac_nbits];
    } while (sig_mask != 0);
    if (prev_k < 63) {
      ++ac_histo[0];
    }
  }
}

template <int kAlMode>
void WriteACProgressiveDirectImpl(j_compress_ptr cinfo, int scan_index) {
  jpeg_comp_master* m = cinfo->master;
  JpegBitWriter* bw = &m->bw;
  const jpeg_scan_info* scan_info = &cinfo->scan_info[scan_index];
  const int comp_idx = scan_info->component_index[0];
  const jpeg_component_info* comp = &cinfo->comp_info[comp_idx];
  const int Al = scan_info->Al;
  const int Ss = scan_info->Ss;
  const int Se = scan_info->Se;
  const size_t restart_interval = m->scan_token_info[scan_index].restart_interval;
  int restarts_to_go = restart_interval;
  int next_restart_marker = 0;
  const HuffmanCodeTable* code =
      &m->coding_tables[m->context_map[m->ac_ctx_offset[scan_index]]];
  const int* depths = code->depth;
  const int* codes = code->code;
  const size_t flush_limit = bw->len > 1024 ? bw->len - 1024 : 0;
  uint64_t put_buffer = bw->put_buffer;
  int free_bits = bw->free_bits;
  size_t pos = bw->pos;
  uint8_t* data = bw->data;
  bool healthy = bw->healthy;
  int eob_run = 0;

  const auto flush_bw = [&]() {
    bw->put_buffer = put_buffer;
    bw->free_bits = free_bits;
    bw->pos = pos;
    bw->healthy = healthy;
    if (!EmptyBitWriterBuffer(bw)) {
      JPEGLI_ERROR("Output suspension is not supported in finish_compress");
    }
    pos = bw->pos;
  };
  const auto emit_eob_run = [&]() {
    int nbits = jpegli::FloorLog2Nonzero<uint32_t>(eob_run);
    int symbol = nbits << 4u;
    int bits = eob_run & ((1 << nbits) - 1);
    WriteBitsLocal(put_buffer, free_bits, data, pos, healthy, depths[symbol],
                   codes[symbol] | bits);
    eob_run = 0;
  };
  const auto emit_restart = [&]() {
    if (eob_run > 0) emit_eob_run();
    bw->put_buffer = put_buffer;
    bw->free_bits = free_bits;
    bw->pos = pos;
    bw->healthy = healthy;
    JumpToByteBoundary(bw);
    bw->data[bw->pos++] = 0xFF;
    bw->data[bw->pos++] = 0xD0 + next_restart_marker;
    next_restart_marker = (next_restart_marker + 1) & 0x7;
    put_buffer = bw->put_buffer;
    free_bits = bw->free_bits;
    pos = bw->pos;
    if (JPEGLI_UNLIKELY(pos >= flush_limit)) flush_bw();
  };

  const uint64_t range_mask =
      ((~uint64_t{0}) >> (63 - Se)) & ((~uint64_t{0}) << Ss);
  const bool short_band = (Se - Ss < 4);
  for (JDIMENSION by = 0; by < comp->height_in_blocks; ++by) {
    JBLOCKARRAY blocks = (*cinfo->mem->access_virt_barray)(
        reinterpret_cast<j_common_ptr>(cinfo), m->coeff_buffers[comp_idx], by,
        1, FALSE);
    const JDIMENSION width_in_blocks = comp->width_in_blocks;
    if (short_band) {
      for (JDIMENSION bx = 0; bx < width_in_blocks; ++bx) {
        if (JPEGLI_UNLIKELY(pos >= flush_limit)) flush_bw();
        if (restart_interval > 0 && restarts_to_go == 0) {
          emit_restart();
          restarts_to_go = restart_interval;
        }
        const coeff_t* block = &blocks[0][bx][0];
        int r = 0;
        for (int k = Ss; k <= Se; ++k) {
          int temp = block[k];
          if (temp == 0) {
            r++;
            continue;
          }
          int temp2;
          if (temp < 0) {
            temp = (-temp) >> Al;
            temp2 = ~temp;
          } else {
            temp >>= Al;
            temp2 = temp;
          }
          if (temp == 0) {
            r++;
            continue;
          }
          if (eob_run > 0) emit_eob_run();
          int nbits = jpegli::FloorLog2Nonzero<uint32_t>(temp) + 1;
          int symbol = (r << 4u) + nbits;
          int bits = temp2 & ((1 << nbits) - 1);
          WriteBitsLocal(put_buffer, free_bits, data, pos, healthy,
                         depths[symbol], codes[symbol] | bits);
          r = 0;
        }
        if (r > 0) {
          ++eob_run;
          if (eob_run == 0x7FFF) emit_eob_run();
        }
        --restarts_to_go;
      }
    } else {
      for (JDIMENSION bx = 0; bx < width_in_blocks; ++bx) {
        if (JPEGLI_UNLIKELY(pos >= flush_limit)) flush_bw();
        if (restart_interval > 0 && restarts_to_go == 0) {
          emit_restart();
          restarts_to_go = restart_interval;
        }
        const coeff_t* block = &blocks[0][bx][0];
        uint64_t sig_mask =
            ComputeBlockSigMaskMode<kAlMode, false>(block, Al, nullptr) &
            range_mask;
        if (sig_mask == 0) {
          ++eob_run;
          if (eob_run == 0x7FFF) emit_eob_run();
        } else {
          if (eob_run > 0) emit_eob_run();
          int prev_k = Ss - 1;
          do {
            int k = static_cast<int>(Num0BitsBelowLS1Bit_Nonzero(sig_mask));
            sig_mask &= sig_mask - 1;
            int r = k - prev_k - 1;
            prev_k = k;
            while (r > 15) {
              WriteBitsLocal(put_buffer, free_bits, data, pos, healthy,
                             depths[0xf0], codes[0xf0]);
              r -= 16;
            }
            int temp = block[k];
            int temp2;
            if (temp < 0) {
              temp = (-temp) >> Al;
              temp2 = ~temp;
            } else {
              temp >>= Al;
              temp2 = temp;
            }
            int nbits = jpegli::FloorLog2Nonzero<uint32_t>(temp) + 1;
            int symbol = (r << 4u) + nbits;
            int bits = temp2 & ((1 << nbits) - 1);
            WriteBitsLocal(put_buffer, free_bits, data, pos, healthy,
                           depths[symbol], codes[symbol] | bits);
          } while (sig_mask != 0);
          if (prev_k < Se) {
            ++eob_run;
            if (eob_run == 0x7FFF) emit_eob_run();
          }
        }
        --restarts_to_go;
      }
    }
  }
  if (eob_run > 0) {
    if (JPEGLI_UNLIKELY(pos >= flush_limit)) flush_bw();
    emit_eob_run();
  }
  bw->put_buffer = put_buffer;
  bw->free_bits = free_bits;
  bw->pos = pos;
  bw->healthy = healthy;
}

void WriteACProgressiveDirectSIMD(j_compress_ptr cinfo, int scan_index) {
  const int Al = cinfo->scan_info[scan_index].Al;
  if (Al == 0) {
    WriteACProgressiveDirectImpl<0>(cinfo, scan_index);
  } else if (Al <= 14) {
    WriteACProgressiveDirectImpl<1>(cinfo, scan_index);
  } else {
    WriteACProgressiveDirectImpl<2>(cinfo, scan_index);
  }
}

template <int kAlMode>
void WriteACRefinementDirectImpl(j_compress_ptr cinfo, int scan_index) {
  jpeg_comp_master* m = cinfo->master;
  JpegBitWriter* bw = &m->bw;
  const jpeg_scan_info* scan_info = &cinfo->scan_info[scan_index];
  const int comp_idx = scan_info->component_index[0];
  const jpeg_component_info* comp = &cinfo->comp_info[comp_idx];
  const int Al = scan_info->Al;
  const int Ss = scan_info->Ss;
  const int Se = scan_info->Se;
  const size_t restart_interval = m->scan_token_info[scan_index].restart_interval;
  int restarts_to_go = restart_interval;
  int next_restart_marker = 0;
  const HuffmanCodeTable* code =
      &m->coding_tables[m->context_map[m->ac_ctx_offset[scan_index]]];
  const int* depths = code->depth;
  const int* codes = code->code;
  const size_t flush_limit = bw->len > 1024 ? bw->len - 1024 : 0;
  uint64_t put_buffer = bw->put_buffer;
  int free_bits = bw->free_bits;
  size_t pos = bw->pos;
  uint8_t* data = bw->data;
  bool healthy = bw->healthy;

  int eob_run = 0;
  int eob_refbits = 0;
  uint8_t eob_refbits_buf[320];

  const auto flush_bw = [&]() {
    bw->put_buffer = put_buffer;
    bw->free_bits = free_bits;
    bw->pos = pos;
    bw->healthy = healthy;
    if (!EmptyBitWriterBuffer(bw)) {
      JPEGLI_ERROR("Output suspension is not supported in finish_compress");
    }
    pos = bw->pos;
  };
  const auto flush_eob = [&]() {
    if (JPEGLI_UNLIKELY(pos >= flush_limit)) flush_bw();
    int nbits = jpegli::FloorLog2Nonzero<uint32_t>(eob_run);
    int symbol = nbits << 4u;
    uint16_t bits = nbits > 0 ? static_cast<uint16_t>(eob_run & ((1 << nbits) - 1)) : 0;
    WriteBitsLocal(put_buffer, free_bits, data, pos, healthy, depths[symbol],
                   codes[symbol] | bits);
    if (eob_refbits > 0) {
      WriteRefBitsLocal(put_buffer, free_bits, data, pos, eob_refbits_buf,
                        eob_refbits);
    }
    eob_run = 0;
    eob_refbits = 0;
  };

  const uint64_t range_mask =
      ((~uint64_t{0}) >> (63 - Se)) & ((~uint64_t{0}) << Ss);
  for (JDIMENSION by = 0; by < comp->height_in_blocks; ++by) {
    JBLOCKARRAY blocks = (*cinfo->mem->access_virt_barray)(
        reinterpret_cast<j_common_ptr>(cinfo), m->coeff_buffers[comp_idx], by,
        1, FALSE);
    const JDIMENSION width_in_blocks = comp->width_in_blocks;
    for (JDIMENSION bx = 0; bx < width_in_blocks; ++bx) {
      if (JPEGLI_UNLIKELY(pos >= flush_limit)) flush_bw();
      if (restart_interval > 0 && restarts_to_go == 0) {
        if (eob_run > 0) flush_eob();
        bw->put_buffer = put_buffer;
        bw->free_bits = free_bits;
        bw->pos = pos;
        bw->healthy = healthy;
        JumpToByteBoundary(bw);
        bw->data[bw->pos++] = 0xFF;
        bw->data[bw->pos++] = 0xD0 + next_restart_marker;
        next_restart_marker = (next_restart_marker + 1) & 0x7;
        put_buffer = bw->put_buffer;
        free_bits = bw->free_bits;
        pos = bw->pos;
        if (JPEGLI_UNLIKELY(pos >= flush_limit)) flush_bw();
        restarts_to_go = restart_interval;
      }
      const coeff_t* block = &blocks[0][bx][0];
      uint64_t sig_mask =
          ComputeBlockSigMaskMode<kAlMode, false>(block, Al, nullptr) &
          range_mask;
      uint8_t block_refbits[64];
      uint8_t zrl_refcounts[4];
      int num_zrls = 0;
      int block_nref = 0;
      int cur_nref = 0;
      int r = 0;
      if (sig_mask == 0) {
        r = 1;
      } else {
        int prev_k = Ss - 1;
        do {
          int k = static_cast<int>(Num0BitsBelowLS1Bit_Nonzero(sig_mask));
          sig_mask &= sig_mask - 1;
          r += k - prev_k - 1;
          prev_k = k;
          int absval = block[k];
          const int mask = absval >> (8 * sizeof(int) - 1);
          absval += mask;
          absval ^= mask;
          absval >>= Al;
          while (r > 15) {
            zrl_refcounts[num_zrls++] = static_cast<uint8_t>(cur_nref);
            cur_nref = 0;
            r -= 16;
          }
          if (absval > 1) {
            block_refbits[block_nref++] = static_cast<uint8_t>(absval & 1u);
            ++cur_nref;
            continue;
          }
          if (eob_run > 0) flush_eob();
          int rb_pos = 0;
          for (int z = 0; z < num_zrls; ++z) {
            WriteBitsLocal(put_buffer, free_bits, data, pos, healthy,
                           depths[0xf0], codes[0xf0]);
            int zref = zrl_refcounts[z];
            if (zref > 0) {
              WriteRefBitsLocal(put_buffer, free_bits, data, pos,
                                block_refbits + rb_pos, zref);
              rb_pos += zref;
            }
          }
          int symbol = (r << 4u) + 1;
          uint16_t sign_bit = static_cast<uint16_t>(mask + 1);
          WriteBitsLocal(put_buffer, free_bits, data, pos, healthy,
                         depths[symbol], codes[symbol] | sign_bit);
          if (cur_nref > 0) {
            WriteRefBitsLocal(put_buffer, free_bits, data, pos,
                              block_refbits + rb_pos, cur_nref);
          }
          num_zrls = 0;
          block_nref = 0;
          cur_nref = 0;
          r = 0;
        } while (sig_mask != 0);
        r += Se - prev_k;
      }
      if (r > 0 || block_nref > 0) {
        if (eob_run > 0 && eob_refbits + block_nref > 255) {
          flush_eob();
        }
        if (block_nref > 0) {
          memcpy(eob_refbits_buf + eob_refbits, block_refbits, block_nref);
          eob_refbits += block_nref;
        }
        ++eob_run;
        if (eob_run == 0x7fff) {
          flush_eob();
        }
      }
      --restarts_to_go;
    }
  }
  if (eob_run > 0) flush_eob();
  bw->put_buffer = put_buffer;
  bw->free_bits = free_bits;
  bw->pos = pos;
  bw->healthy = healthy;
}

void WriteACRefinementDirectSIMD(j_compress_ptr cinfo, int scan_index) {
  const int Al = cinfo->scan_info[scan_index].Al;
  if (Al == 0) {
    WriteACRefinementDirectImpl<0>(cinfo, scan_index);
  } else if (Al <= 14) {
    WriteACRefinementDirectImpl<1>(cinfo, scan_index);
  } else {
    WriteACRefinementDirectImpl<2>(cinfo, scan_index);
  }
}

void WriteSequentialBlockDirectSIMD(const coeff_t* JPEGLI_RESTRICT block,
                                    int last_dc,
                                    const HuffmanCodeTable* dc_code,
                                    const HuffmanCodeTable* ac_code,
                                    uint64_t& put_buffer, int& free_bits,
                                    uint8_t* JPEGLI_RESTRICT data, size_t& pos,
                                    bool& healthy) {
  int temp = static_cast<int>(block[0]) - last_dc;
  if (temp == 0) {
    WriteBitsLocal(put_buffer, free_bits, data, pos, healthy, dc_code->depth[0],
                   dc_code->code[0]);
  } else {
    int temp2 = temp;
    if (temp < 0) {
      temp = -temp;
      temp2--;
    }
    int dc_nbits = jpegli::FloorLog2Nonzero<uint32_t>(temp) + 1;
    int dc_bits = temp2 & ((1 << dc_nbits) - 1);
    WriteBitsLocal(put_buffer, free_bits, data, pos, healthy,
                   dc_code->depth[dc_nbits],
                   dc_code->code[dc_nbits] | dc_bits);
  }
  uint64_t sig_mask =
      ComputeBlockSigMaskMode<0, false>(block, 0, nullptr) & ~uint64_t{1};
  const int* ac_depths = ac_code->depth;
  const int* ac_codes = ac_code->code;
  if (sig_mask == 0) {
    WriteBitsLocal(put_buffer, free_bits, data, pos, healthy, ac_depths[0],
                   ac_codes[0]);
  } else {
    int prev_k = 0;
    do {
      int k = static_cast<int>(Num0BitsBelowLS1Bit_Nonzero(sig_mask));
      sig_mask &= sig_mask - 1;
      int r = k - prev_k - 1;
      prev_k = k;
      while (r > 15) {
        WriteBitsLocal(put_buffer, free_bits, data, pos, healthy,
                       ac_depths[0xf0], ac_codes[0xf0]);
        r -= 16;
      }
      temp = block[k];
      int temp2;
      if (temp < 0) {
        temp = -temp;
        temp2 = ~temp;
      } else {
        temp2 = temp;
      }
      int ac_nbits = jpegli::FloorLog2Nonzero<uint32_t>(temp) + 1;
      int ac_bits = temp2 & ((1 << ac_nbits) - 1);
      int symbol = (r << 4u) + ac_nbits;
      WriteBitsLocal(put_buffer, free_bits, data, pos, healthy,
                     ac_depths[symbol], ac_codes[symbol] | ac_bits);
    } while (sig_mask != 0);
    if (prev_k < 63) {
      WriteBitsLocal(put_buffer, free_bits, data, pos, healthy, ac_depths[0],
                     ac_codes[0]);
    }
  }
}

// NOLINTNEXTLINE(google-readability-namespace-comments)
}  // namespace HWY_NAMESPACE
}  // namespace jpegli
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace jpegli {

size_t MaxNumTokensPerMCURow(j_compress_ptr cinfo) {
  int MCUs_per_row = DivCeil(cinfo->image_width, 8 * cinfo->max_h_samp_factor);
  size_t blocks_per_mcu = 0;
  for (int c = 0; c < cinfo->num_components; ++c) {
    jpeg_component_info* comp = &cinfo->comp_info[c];
    blocks_per_mcu +=
        static_cast<size_t>(comp->h_samp_factor) * comp->v_samp_factor;
  }
  return kDCTBlockSize * blocks_per_mcu * MCUs_per_row;
}

size_t EstimateNumTokens(j_compress_ptr cinfo, size_t mcu_y, size_t ysize_mcus,
                         size_t num_tokens, size_t max_per_row) {
  size_t estimate;
  if (mcu_y == 0) {
    estimate = 4 * max_per_row;
  } else {
    estimate = (4 * ysize_mcus * num_tokens) / (3 * mcu_y);
  }
  size_t mcus_left = ysize_mcus - mcu_y;
  size_t remaining =
      estimate > num_tokens ? estimate - num_tokens : max_per_row;
  return std::min(mcus_left * max_per_row,
                  std::max(max_per_row, remaining));
}

namespace {
HWY_EXPORT(ComputeTokensSequential);
HWY_EXPORT(TokenizeACProgressiveScanSIMD);
HWY_EXPORT(TokenizeACRefinementScanSIMD);
HWY_EXPORT(CollectACProgressiveHistSIMD);
HWY_EXPORT(CollectACRefinementHistSIMD);
HWY_EXPORT(CollectACProgressiveHistParamsSIMD);
HWY_EXPORT(CollectACRefinementHistParamsSIMD);
HWY_EXPORT(CollectSequentialBlockHistSIMD);
HWY_EXPORT(WriteACProgressiveDirectSIMD);
HWY_EXPORT(WriteACRefinementDirectSIMD);
HWY_EXPORT(WriteSequentialBlockDirectSIMD);

void TokenizeProgressiveDC(const coeff_t* coeffs, int context, int Al,
                           coeff_t* last_dc_coeff, Token** next_token) {
  int temp2;
  int temp;
  temp2 = coeffs[0] >> Al;
  temp = temp2 - *last_dc_coeff;
  *last_dc_coeff = temp2;
  temp2 = temp;
  if (temp < 0) {
    temp = -temp;
    temp2--;
  }
  int nbits = (temp == 0) ? 0 : (jpegli::FloorLog2Nonzero<uint32_t>(temp) + 1);
  int bits = temp2 & ((1 << nbits) - 1);
  *(*next_token)++ = Token(context, nbits, bits);
}

void TokenizeScan(j_compress_ptr cinfo, size_t scan_index, int ac_ctx_offset,
                  ScanTokenInfo* sti) {
  const jpeg_scan_info* scan_info = &cinfo->scan_info[scan_index];
  if (scan_info->Ss > 0) {
    if (scan_info->Ah == 0) {
      HWY_DYNAMIC_DISPATCH(TokenizeACProgressiveScanSIMD)
      (cinfo, scan_index, ac_ctx_offset, sti);
    } else {
      HWY_DYNAMIC_DISPATCH(TokenizeACRefinementScanSIMD)
      (cinfo, scan_index, sti);
    }
    return;
  }

  jpeg_comp_master* m = cinfo->master;
  size_t restart_interval = sti->restart_interval;
  int restarts_to_go = restart_interval;
  coeff_t last_dc_coeff[MAX_COMPS_IN_SCAN] = {0};

  // "Non-interleaved" means color data comes in separate scans, in other words
  // each scan can contain only one color component.
  const bool is_interleaved = (scan_info->comps_in_scan > 1);
  const bool is_progressive = FROM_JPEGLI_BOOL(cinfo->progressive_mode);
  const int Ah = scan_info->Ah;
  const int Al = scan_info->Al;
  HWY_ALIGN constexpr coeff_t kSinkBlock[DCTSIZE2] = {0};

  size_t restart_idx = 0;
  TokenArray* ta = &m->token_arrays[m->cur_token_array];
  sti->token_offset = Ah > 0 ? 0 : m->total_num_tokens + ta->num_tokens;

  if (Ah > 0) {
    sti->refbits = Allocate<uint8_t>(cinfo, sti->num_blocks, JPOOL_IMAGE);
  } else if (cinfo->progressive_mode) {
    if (ta->num_tokens + sti->num_blocks > m->num_tokens) {
      if (ta->tokens) {
        m->total_num_tokens += ta->num_tokens;
        ++m->cur_token_array;
        ta = &m->token_arrays[m->cur_token_array];
      }
      m->num_tokens = sti->num_blocks;
      ta->tokens = Allocate<Token>(cinfo, m->num_tokens, JPOOL_IMAGE);
      m->next_token = ta->tokens;
    }
  }

  JBLOCKARRAY blocks[MAX_COMPS_IN_SCAN];
  size_t block_idx = 0;
  for (size_t mcu_y = 0; mcu_y < sti->MCU_rows_in_scan; ++mcu_y) {
    for (int i = 0; i < scan_info->comps_in_scan; ++i) {
      int comp_idx = scan_info->component_index[i];
      jpeg_component_info* comp = &cinfo->comp_info[comp_idx];
      int n_blocks_y = is_interleaved ? comp->v_samp_factor : 1;
      int by0 = mcu_y * n_blocks_y;
      int block_rows_left = comp->height_in_blocks - by0;
      int max_block_rows = std::min(n_blocks_y, block_rows_left);
      blocks[i] = (*cinfo->mem->access_virt_barray)(
          reinterpret_cast<j_common_ptr>(cinfo), m->coeff_buffers[comp_idx],
          by0, max_block_rows, FALSE);
    }
    if (!cinfo->progressive_mode) {
      int max_tokens_per_mcu_row = MaxNumTokensPerMCURow(cinfo);
      if (ta->num_tokens + max_tokens_per_mcu_row > m->num_tokens) {
        if (ta->tokens) {
          m->total_num_tokens += ta->num_tokens;
          ++m->cur_token_array;
          ta = &m->token_arrays[m->cur_token_array];
        }
        m->num_tokens =
            EstimateNumTokens(cinfo, mcu_y, sti->MCU_rows_in_scan,
                              m->total_num_tokens, max_tokens_per_mcu_row);
        ta->tokens = Allocate<Token>(cinfo, m->num_tokens, JPOOL_IMAGE);
        m->next_token = ta->tokens;
      }
    }
    for (size_t mcu_x = 0; mcu_x < sti->MCUs_per_row; ++mcu_x) {
      // Possibly emit a restart marker.
      if (restart_interval > 0 && restarts_to_go == 0) {
        restarts_to_go = restart_interval;
        memset(last_dc_coeff, 0, sizeof(last_dc_coeff));
        ta->num_tokens = m->next_token - ta->tokens;
        sti->restarts[restart_idx++] =
            Ah > 0 ? block_idx : m->total_num_tokens + ta->num_tokens;
      }
      // Encode one MCU
      for (int i = 0; i < scan_info->comps_in_scan; ++i) {
        int comp_idx = scan_info->component_index[i];
        jpeg_component_info* comp = &cinfo->comp_info[comp_idx];
        int n_blocks_y = is_interleaved ? comp->v_samp_factor : 1;
        int n_blocks_x = is_interleaved ? comp->h_samp_factor : 1;
        for (int iy = 0; iy < n_blocks_y; ++iy) {
          for (int ix = 0; ix < n_blocks_x; ++ix) {
            size_t block_y = mcu_y * n_blocks_y + iy;
            size_t block_x = mcu_x * n_blocks_x + ix;
            const coeff_t* block;
            if (block_x >= comp->width_in_blocks ||
                block_y >= comp->height_in_blocks) {
              block = kSinkBlock;
            } else {
              block = &blocks[i][iy][block_x][0];
            }
            if (!is_progressive) {
              HWY_DYNAMIC_DISPATCH(ComputeTokensSequential)
              (block, last_dc_coeff[i], comp_idx, ac_ctx_offset + i,
               &m->next_token);
              last_dc_coeff[i] = block[0];
            } else {
              if (Ah == 0) {
                TokenizeProgressiveDC(block, comp_idx, Al, last_dc_coeff + i,
                                      &m->next_token);
              } else {
                sti->refbits[block_idx] = (block[0] >> Al) & 1;
              }
            }
            ++block_idx;
          }
        }
      }
      --restarts_to_go;
    }
    ta->num_tokens = m->next_token - ta->tokens;
  }
  JPEGLI_DASSERT(block_idx == sti->num_blocks);
  sti->num_tokens =
      Ah > 0 ? sti->num_blocks
             : m->total_num_tokens + ta->num_tokens - sti->token_offset;
  sti->restarts[restart_idx++] =
      Ah > 0 ? sti->num_blocks : m->total_num_tokens + ta->num_tokens;
  if (Ah == 0 && cinfo->progressive_mode) {
    JPEGLI_DASSERT(sti->num_blocks == sti->num_tokens);
  }
}

}  // namespace

void TokenizeJpeg(j_compress_ptr cinfo) {
  jpeg_comp_master* m = cinfo->master;
  std::vector<int> processed(cinfo->num_scans);
  size_t max_refinement_tokens = 0;
  size_t num_refinement_bits = 0;
  int num_refinement_scans[kMaxComponents][DCTSIZE2] = {};
  int max_num_refinement_scans = 0;
  for (int i = 0; i < cinfo->num_scans; ++i) {
    const jpeg_scan_info* si = &cinfo->scan_info[i];
    ScanTokenInfo* sti = &m->scan_token_info[i];
    if (si->Ss > 0 && si->Ah == 0 && si->Al > 0) {
      int offset = m->ac_ctx_offset[i];
      int comp_idx = si->component_index[0];
      TokenizeScan(cinfo, i, offset, sti);
      processed[i] = 1;
      max_refinement_tokens += sti->num_future_nonzeros;
      for (int k = si->Ss; k <= si->Se; ++k) {
        num_refinement_scans[comp_idx][k] = si->Al;
      }
      max_num_refinement_scans = std::max(max_num_refinement_scans, si->Al);
      num_refinement_bits += sti->num_nonzeros;
    }
    if (si->Ss > 0 && si->Ah > 0) {
      int comp_idx = si->component_index[0];
      const jpeg_component_info* comp = &cinfo->comp_info[comp_idx];
      size_t num_blocks =
          static_cast<size_t>(comp->width_in_blocks) * comp->height_in_blocks;
      max_refinement_tokens += (1 + (si->Se - si->Ss) / 16) * num_blocks;
    }
  }
  if (max_refinement_tokens > 0) {
    m->next_refinement_token =
        Allocate<RefToken>(cinfo, max_refinement_tokens, JPOOL_IMAGE);
  }
  // Process AC refinement scans in strictly descending order of Ah so that
  // every Ah=k scan runs after all Ah=k+1 scans (even across merged bands with
  // different initial Al), guaranteeing num_refinement_bits is an upper bound.
  for (int ah = max_num_refinement_scans; ah >= 1; --ah) {
    uint8_t* refinement_bits = Allocate<uint8_t>(
        cinfo, std::max<size_t>(1, num_refinement_bits), JPOOL_IMAGE);
    m->next_refinement_bit = refinement_bits;
    size_t new_refinement_bits = 0;
    for (int i = 0; i < cinfo->num_scans; ++i) {
      const jpeg_scan_info* si = &cinfo->scan_info[i];
      ScanTokenInfo* sti = &m->scan_token_info[i];
      if (si->Ss > 0 && si->Ah == ah) {
        int offset = m->ac_ctx_offset[i];
        TokenizeScan(cinfo, i, offset, sti);
        processed[i] = 1;
        new_refinement_bits += sti->num_nonzeros;
      }
    }
    JPEGLI_DASSERT(m->next_refinement_bit <=
                   refinement_bits + num_refinement_bits);
    num_refinement_bits += new_refinement_bits;
  }
  for (int i = 0; i < cinfo->num_scans; ++i) {
    if (processed[i]) {
      continue;
    }
    int offset = m->ac_ctx_offset[i];
    TokenizeScan(cinfo, i, offset, &m->scan_token_info[i]);
    processed[i] = 1;
  }
}

namespace {

struct Histogram {
  uint64_t count[kJpegHuffmanAlphabetSize];
  Histogram() { memset(count, 0, sizeof(count)); }
};

void BuildHistograms(j_compress_ptr cinfo, Histogram* histograms) {
  jpeg_comp_master* m = cinfo->master;
  size_t num_token_arrays = m->cur_token_array + 1;
  for (size_t i = 0; i < num_token_arrays; ++i) {
    Token* tokens = m->token_arrays[i].tokens;
    size_t num_tokens = m->token_arrays[i].num_tokens;
    for (size_t j = 0; j < num_tokens; ++j) {
      Token t = tokens[j];
      ++histograms[t.context].count[t.symbol];
    }
  }
  for (int i = 0; i < cinfo->num_scans; ++i) {
    const jpeg_scan_info& si = cinfo->scan_info[i];
    const ScanTokenInfo& sti = m->scan_token_info[i];
    if (si.Ss > 0 && si.Ah > 0) {
      int context = m->ac_ctx_offset[i];
      uint64_t* ac_histo = &histograms[context].count[0];
      for (size_t j = 0; j < sti.num_tokens; ++j) {
        ++ac_histo[sti.tokens[j].symbol & 253];
      }
    }
  }
}

struct JpegClusteredHistograms {
  std::vector<Histogram> histograms;
  std::vector<uint32_t> histogram_indexes;
  std::vector<uint32_t> slot_ids;
};

float HistogramCost(const Histogram& histo) {
  uint64_t counts[kJpegHuffmanAlphabetSize + 1];
  uint8_t depths[kJpegHuffmanAlphabetSize + 1] = {};
  for (size_t i = 0; i < kJpegHuffmanAlphabetSize; ++i) {
    counts[i] = histo.count[i];
  }
  counts[kJpegHuffmanAlphabetSize] = 1;
  CreateHuffmanTree(counts, kJpegHuffmanAlphabetSize + 1,
                    kJpegHuffmanMaxBitLength, depths);
  size_t header_bits = (1 + kJpegHuffmanMaxBitLength) * 8;
  uint64_t data_bits = 0;
  for (size_t i = 0; i < kJpegHuffmanAlphabetSize; ++i) {
    if (depths[i] > 0) {
      header_bits += 8;
      data_bits += counts[i] * depths[i];
    }
  }
  return static_cast<float>(header_bits + data_bits);
}

void AddHistograms(const Histogram& a, const Histogram& b, Histogram* c) {
  for (size_t i = 0; i < kJpegHuffmanAlphabetSize; ++i) {
    c->count[i] = a.count[i] + b.count[i];
  }
}

bool IsEmptyHistogram(const Histogram& histo) {
  for (uint64_t count : histo.count) {
    if (count) return false;
  }
  return true;
}

void ClusterJpegHistograms(j_compress_ptr cinfo, const Histogram* histograms,
                           size_t num, JpegClusteredHistograms* clusters) {
  clusters->histogram_indexes.resize(num);
  std::vector<uint32_t> slot_histograms;
  std::vector<float> slot_costs;
  // Since not all jpeg decoders support the extended sequential mode, i.e. the
  // 0xff 0xc1 SOF marker, we will limit the number of clusters to 2 in
  // sequential mode, unless the quantization tables already require the
  // extended sequential mode.
  const bool force_baseline =
      !cinfo->progressive_mode && cinfo->master->force_baseline;
  std::vector<float> single_costs(num, 0.0f);
  std::vector<bool> non_empty(num, false);
  for (size_t i = 0; i < num; ++i) {
    if (!IsEmptyHistogram(histograms[i])) {
      non_empty[i] = true;
      single_costs[i] = HistogramCost(histograms[i]);
    }
  }

  for (size_t i = 0; i < num; ++i) {
    if (!non_empty[i]) {
      continue;
    }
    const Histogram& cur = histograms[i];
    size_t best_slot = slot_histograms.size();
    float best_cost = force_baseline && best_slot > 1
                          ? std::numeric_limits<float>::max()
                          : single_costs[i];
    for (size_t j = 0; j < slot_histograms.size(); ++j) {
      size_t prev_idx = slot_histograms[j];
      const Histogram& prev = clusters->histograms[prev_idx];
      Histogram combined;
      AddHistograms(prev, cur, &combined);
      float combined_cost = HistogramCost(combined);
      float cost = combined_cost - slot_costs[j];
      if (cost < best_cost) {
        best_cost = cost;
        best_slot = j;
      }
    }
    if (best_slot == slot_histograms.size()) {
      // Create new histogram.
      size_t histogram_index = clusters->histograms.size();
      clusters->histograms.push_back(cur);
      clusters->histogram_indexes[i] = histogram_index;
      if (best_slot < 4) {
        // We have a free slot, so we put the new histogram there.
        slot_histograms.push_back(histogram_index);
        slot_costs.push_back(best_cost);
      } else {
        // Look ahead to evict the slot with the smallest future merge benefit.
        size_t evict_slot = (clusters->slot_ids.back() + 1) % 4;
        float min_future_saving = std::numeric_limits<float>::max();
        for (size_t s = 0; s < 4; ++s) {
          const Histogram& sh = clusters->histograms[slot_histograms[s]];
          float scost = slot_costs[s];
          float best_saving = 0.0f;
          for (size_t k = i + 1; k < num; ++k) {
            if (!non_empty[k]) continue;
            Histogram comb;
            AddHistograms(sh, histograms[k], &comb);
            float saving = scost + single_costs[k] - HistogramCost(comb);
            if (saving > best_saving) best_saving = saving;
          }
          if (best_saving < min_future_saving) {
            min_future_saving = best_saving;
            evict_slot = s;
          }
        }
        best_slot = evict_slot;
      }
      slot_histograms[best_slot] = histogram_index;
      slot_costs[best_slot] = best_cost;
      clusters->slot_ids.push_back(best_slot);
    } else {
      // Merge this histogram with a previous one.
      size_t histogram_index = slot_histograms[best_slot];
      const Histogram& prev = clusters->histograms[histogram_index];
      AddHistograms(prev, cur, &clusters->histograms[histogram_index]);
      clusters->histogram_indexes[i] = histogram_index;
      JPEGLI_CHECK(clusters->slot_ids[histogram_index] == best_slot);
      slot_costs[best_slot] += best_cost;
    }
  }
}

void CopyHuffmanTable(j_compress_ptr cinfo, int index, bool is_dc,
                      int* inv_slot_map, uint8_t* slot_id_map,
                      JHUFF_TBL* huffman_tables, size_t* num_huffman_tables) {
  const char* type = is_dc ? "DC" : "AC";
  if (index < 0 || index >= NUM_HUFF_TBLS) {
    JPEGLI_ERROR("Invalid %s Huffman table index %d", type, index);
  }
  // Check if we have already copied this Huffman table.
  int slot_idx = index + (is_dc ? 0 : NUM_HUFF_TBLS);
  if (inv_slot_map[slot_idx] != -1) {
    return;
  }
  inv_slot_map[slot_idx] = *num_huffman_tables;
  // Look up and validate Huffman table.
  JHUFF_TBL* table =
      is_dc ? cinfo->dc_huff_tbl_ptrs[index] : cinfo->ac_huff_tbl_ptrs[index];
  if (table == nullptr) {
    JPEGLI_ERROR("Missing %s Huffman table %d", type, index);
  }
  ValidateHuffmanTable(reinterpret_cast<j_common_ptr>(cinfo), table, is_dc);
  // Copy Huffman table to the end of the list and save slot id.
  slot_id_map[*num_huffman_tables] = index + (is_dc ? 0 : 0x10);
  memcpy(&huffman_tables[*num_huffman_tables], table, sizeof(JHUFF_TBL));
  ++(*num_huffman_tables);
}

void BuildJpegHuffmanTable(const Histogram& histo, JHUFF_TBL* table) {
  uint64_t counts[kJpegHuffmanAlphabetSize + 1];
  uint8_t depths[kJpegHuffmanAlphabetSize + 1] = {};
  for (size_t j = 0; j < kJpegHuffmanAlphabetSize; ++j) {
    counts[j] = histo.count[j];
  }
  counts[kJpegHuffmanAlphabetSize] = 1;
  CreateHuffmanTree(counts, kJpegHuffmanAlphabetSize + 1,
                    kJpegHuffmanMaxBitLength, depths);
  memset(table, 0, sizeof(JHUFF_TBL));
  for (size_t i = 0; i < kJpegHuffmanAlphabetSize; ++i) {
    if (depths[i] > 0) {
      ++table->bits[depths[i]];
    }
  }
  int offset[kJpegHuffmanMaxBitLength + 1] = {0};
  for (size_t i = 1; i <= kJpegHuffmanMaxBitLength; ++i) {
    offset[i] = offset[i - 1] + table->bits[i - 1];
  }
  for (size_t i = 0; i < kJpegHuffmanAlphabetSize; ++i) {
    if (depths[i] > 0) {
      table->huffval[offset[depths[i]]++] = i;
    }
  }
}

}  // namespace

void CopyHuffmanTables(j_compress_ptr cinfo) {
  jpeg_comp_master* m = cinfo->master;
  size_t max_huff_tables = 2 * cinfo->num_components;
  // Copy Huffman tables and save slot ids.
  m->huffman_tables = Allocate<JHUFF_TBL>(cinfo, max_huff_tables, JPOOL_IMAGE);
  m->slot_id_map = Allocate<uint8_t>(cinfo, max_huff_tables, JPOOL_IMAGE);
  m->num_huffman_tables = 0;
  int inv_slot_map[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
  for (int c = 0; c < cinfo->num_components; ++c) {
    jpeg_component_info* comp = &cinfo->comp_info[c];
    CopyHuffmanTable(cinfo, comp->dc_tbl_no, /*is_dc=*/true, &inv_slot_map[0],
                     m->slot_id_map, m->huffman_tables, &m->num_huffman_tables);
    CopyHuffmanTable(cinfo, comp->ac_tbl_no, /*is_dc=*/false, &inv_slot_map[0],
                     m->slot_id_map, m->huffman_tables, &m->num_huffman_tables);
  }
  // Compute context map.
  m->context_map = Allocate<uint8_t>(cinfo, 8, JPOOL_IMAGE);
  memset(m->context_map, 0, 8);
  for (int c = 0; c < cinfo->num_components; ++c) {
    m->context_map[c] = inv_slot_map[cinfo->comp_info[c].dc_tbl_no];
  }
  int ac_ctx = 4;
  for (int i = 0; i < cinfo->num_scans; ++i) {
    const jpeg_scan_info* si = &cinfo->scan_info[i];
    if (si->Se > 0) {
      for (int j = 0; j < si->comps_in_scan; ++j) {
        int c = si->component_index[j];
        jpeg_component_info* comp = &cinfo->comp_info[c];
        m->context_map[ac_ctx++] = inv_slot_map[comp->ac_tbl_no + 4];
      }
    }
  }
}

namespace {

void FinalizeHuffmanCodesFromHistograms(j_compress_ptr cinfo,
                                        const Histogram* histograms) {
  jpeg_comp_master* m = cinfo->master;
  // Cluster DC histograms.
  JpegClusteredHistograms dc_clusters;
  ClusterJpegHistograms(cinfo, histograms, cinfo->num_components, &dc_clusters);

  // Cluster AC histograms.
  JpegClusteredHistograms ac_clusters;
  ClusterJpegHistograms(cinfo, histograms + 4, m->num_contexts - 4,
                        &ac_clusters);

  // Create Huffman tables and slot ids clusters.
  size_t num_dc_huff = dc_clusters.histograms.size();
  m->num_huffman_tables = num_dc_huff + ac_clusters.histograms.size();
  m->huffman_tables =
      Allocate<JHUFF_TBL>(cinfo, m->num_huffman_tables, JPOOL_IMAGE);
  m->slot_id_map = Allocate<uint8_t>(cinfo, m->num_huffman_tables, JPOOL_IMAGE);
  for (size_t i = 0; i < m->num_huffman_tables; ++i) {
    JHUFF_TBL huff_table = {};
    if (i < dc_clusters.histograms.size()) {
      m->slot_id_map[i] = i;
      BuildJpegHuffmanTable(dc_clusters.histograms[i], &huff_table);
    } else {
      m->slot_id_map[i] = 16 + ac_clusters.slot_ids[i - num_dc_huff];
      BuildJpegHuffmanTable(ac_clusters.histograms[i - num_dc_huff],
                            &huff_table);
    }
    memcpy(&m->huffman_tables[i], &huff_table, sizeof(huff_table));
  }

  // Create context map from clustered histogram indexes.
  m->context_map = Allocate<uint8_t>(cinfo, m->num_contexts, JPOOL_IMAGE);
  memset(m->context_map, 0, m->num_contexts);
  for (size_t i = 0; i < m->num_contexts; ++i) {
    if (i < static_cast<size_t>(cinfo->num_components)) {
      m->context_map[i] = dc_clusters.histogram_indexes[i];
    } else if (i >= 4) {
      m->context_map[i] = num_dc_huff + ac_clusters.histogram_indexes[i - 4];
    }
  }
}

void CollectDCOrSequentialScanHist(j_compress_ptr cinfo, int scan_index,
                                   Histogram* histograms) {
  jpeg_comp_master* m = cinfo->master;
  const jpeg_scan_info* scan_info = &cinfo->scan_info[scan_index];
  const ScanTokenInfo& sti = m->scan_token_info[scan_index];
  if (scan_info->Ah > 0) {
    // DC refinement scan uses no Huffman symbols.
    return;
  }
  const int ac_ctx_offset = m->ac_ctx_offset[scan_index];
  const size_t restart_interval = sti.restart_interval;
  int restarts_to_go = restart_interval;
  coeff_t last_dc_coeff[MAX_COMPS_IN_SCAN] = {0};
  const bool is_interleaved = (scan_info->comps_in_scan > 1);
  const bool is_progressive = FROM_JPEGLI_BOOL(cinfo->progressive_mode);
  const int Al = scan_info->Al;
  HWY_ALIGN constexpr coeff_t kSinkBlock[DCTSIZE2] = {0};
  JBLOCKARRAY blocks[MAX_COMPS_IN_SCAN];
  for (size_t mcu_y = 0; mcu_y < sti.MCU_rows_in_scan; ++mcu_y) {
    for (int i = 0; i < scan_info->comps_in_scan; ++i) {
      int comp_idx = scan_info->component_index[i];
      jpeg_component_info* comp = &cinfo->comp_info[comp_idx];
      int n_blocks_y = is_interleaved ? comp->v_samp_factor : 1;
      int by0 = mcu_y * n_blocks_y;
      int max_block_rows =
          std::min<int>(n_blocks_y, comp->height_in_blocks - by0);
      blocks[i] = (*cinfo->mem->access_virt_barray)(
          reinterpret_cast<j_common_ptr>(cinfo), m->coeff_buffers[comp_idx],
          by0, max_block_rows, FALSE);
    }
    for (size_t mcu_x = 0; mcu_x < sti.MCUs_per_row; ++mcu_x) {
      if (restart_interval > 0 && restarts_to_go == 0) {
        restarts_to_go = restart_interval;
        memset(last_dc_coeff, 0, sizeof(last_dc_coeff));
      }
      for (int i = 0; i < scan_info->comps_in_scan; ++i) {
        int comp_idx = scan_info->component_index[i];
        jpeg_component_info* comp = &cinfo->comp_info[comp_idx];
        int n_blocks_y = is_interleaved ? comp->v_samp_factor : 1;
        int n_blocks_x = is_interleaved ? comp->h_samp_factor : 1;
        for (int iy = 0; iy < n_blocks_y; ++iy) {
          for (int ix = 0; ix < n_blocks_x; ++ix) {
            size_t block_y = mcu_y * n_blocks_y + iy;
            size_t block_x = mcu_x * n_blocks_x + ix;
            const coeff_t* block = (block_x >= comp->width_in_blocks ||
                                    block_y >= comp->height_in_blocks)
                                       ? kSinkBlock
                                       : &blocks[i][iy][block_x][0];
            if (!is_progressive) {
              HWY_DYNAMIC_DISPATCH(CollectSequentialBlockHistSIMD)
              (block, last_dc_coeff[i], histograms[comp_idx].count,
               histograms[ac_ctx_offset + i].count);
              last_dc_coeff[i] = block[0];
            } else {
              int temp2 = block[0] >> Al;
              int temp = temp2 - last_dc_coeff[i];
              last_dc_coeff[i] = temp2;
              if (temp < 0) temp = -temp;
              int nbits =
                  temp == 0 ? 0 : (jpegli::FloorLog2Nonzero<uint32_t>(temp) + 1);
              ++histograms[comp_idx].count[nbits];
            }
          }
        }
      }
      --restarts_to_go;
    }
  }
}

void WriteDCOrSequentialScanDirect(j_compress_ptr cinfo, int scan_index) {
  jpeg_comp_master* m = cinfo->master;
  JpegBitWriter* bw = &m->bw;
  const jpeg_scan_info* scan_info = &cinfo->scan_info[scan_index];
  const ScanTokenInfo& sti = m->scan_token_info[scan_index];
  const int ac_ctx_offset = m->ac_ctx_offset[scan_index];
  const size_t restart_interval = sti.restart_interval;
  int restarts_to_go = restart_interval;
  int next_restart_marker = 0;
  coeff_t last_dc_coeff[MAX_COMPS_IN_SCAN] = {0};
  const bool is_interleaved = (scan_info->comps_in_scan > 1);
  const bool is_progressive = FROM_JPEGLI_BOOL(cinfo->progressive_mode);
  const int Ah = scan_info->Ah;
  const int Al = scan_info->Al;
  HWY_ALIGN constexpr coeff_t kSinkBlock[DCTSIZE2] = {0};
  const size_t flush_limit = bw->len > 1024 ? bw->len - 1024 : 0;
  uint64_t put_buffer = bw->put_buffer;
  int free_bits = bw->free_bits;
  size_t pos = bw->pos;
  uint8_t* data = bw->data;
  bool healthy = bw->healthy;
  const auto flush_bw = [&]() {
    bw->put_buffer = put_buffer;
    bw->free_bits = free_bits;
    bw->pos = pos;
    bw->healthy = healthy;
    if (!EmptyBitWriterBuffer(bw)) {
      JPEGLI_ERROR("Output suspension is not supported in finish_compress");
    }
    pos = bw->pos;
  };
  JBLOCKARRAY blocks[MAX_COMPS_IN_SCAN];
  for (size_t mcu_y = 0; mcu_y < sti.MCU_rows_in_scan; ++mcu_y) {
    for (int i = 0; i < scan_info->comps_in_scan; ++i) {
      int comp_idx = scan_info->component_index[i];
      jpeg_component_info* comp = &cinfo->comp_info[comp_idx];
      int n_blocks_y = is_interleaved ? comp->v_samp_factor : 1;
      int by0 = mcu_y * n_blocks_y;
      int max_block_rows =
          std::min<int>(n_blocks_y, comp->height_in_blocks - by0);
      blocks[i] = (*cinfo->mem->access_virt_barray)(
          reinterpret_cast<j_common_ptr>(cinfo), m->coeff_buffers[comp_idx],
          by0, max_block_rows, FALSE);
    }
    for (size_t mcu_x = 0; mcu_x < sti.MCUs_per_row; ++mcu_x) {
      if (JPEGLI_UNLIKELY(pos >= flush_limit)) flush_bw();
      if (restart_interval > 0 && restarts_to_go == 0) {
        restarts_to_go = restart_interval;
        memset(last_dc_coeff, 0, sizeof(last_dc_coeff));
        bw->put_buffer = put_buffer;
        bw->free_bits = free_bits;
        bw->pos = pos;
        bw->healthy = healthy;
        JumpToByteBoundary(bw);
        bw->data[bw->pos++] = 0xFF;
        bw->data[bw->pos++] = 0xD0 + next_restart_marker;
        next_restart_marker = (next_restart_marker + 1) & 0x7;
        put_buffer = bw->put_buffer;
        free_bits = bw->free_bits;
        pos = bw->pos;
        if (JPEGLI_UNLIKELY(pos >= flush_limit)) flush_bw();
      }
      for (int i = 0; i < scan_info->comps_in_scan; ++i) {
        int comp_idx = scan_info->component_index[i];
        jpeg_component_info* comp = &cinfo->comp_info[comp_idx];
        int n_blocks_y = is_interleaved ? comp->v_samp_factor : 1;
        int n_blocks_x = is_interleaved ? comp->h_samp_factor : 1;
        const HuffmanCodeTable* dc_code =
            Ah == 0 ? &m->coding_tables[m->context_map[comp_idx]] : nullptr;
        const HuffmanCodeTable* ac_code =
            !is_progressive
                ? &m->coding_tables[m->context_map[ac_ctx_offset + i]]
                : nullptr;
        for (int iy = 0; iy < n_blocks_y; ++iy) {
          for (int ix = 0; ix < n_blocks_x; ++ix) {
            if (JPEGLI_UNLIKELY(pos >= flush_limit)) flush_bw();
            size_t block_y = mcu_y * n_blocks_y + iy;
            size_t block_x = mcu_x * n_blocks_x + ix;
            const coeff_t* block = (block_x >= comp->width_in_blocks ||
                                    block_y >= comp->height_in_blocks)
                                       ? kSinkBlock
                                       : &blocks[i][iy][block_x][0];
            if (!is_progressive) {
              HWY_DYNAMIC_DISPATCH(WriteSequentialBlockDirectSIMD)
              (block, last_dc_coeff[i], dc_code, ac_code, put_buffer, free_bits,
               data, pos, healthy);
              last_dc_coeff[i] = block[0];
            } else if (Ah == 0) {
              int temp2 = block[0] >> Al;
              int temp = temp2 - last_dc_coeff[i];
              last_dc_coeff[i] = temp2;
              temp2 = temp;
              if (temp < 0) {
                temp = -temp;
                temp2--;
              }
              int nbits =
                  temp == 0 ? 0 : (jpegli::FloorLog2Nonzero<uint32_t>(temp) + 1);
              int bits = temp2 & ((1 << nbits) - 1);
              WriteBitsLocal(put_buffer, free_bits, data, pos, healthy,
                             dc_code->depth[nbits],
                             dc_code->code[nbits] | bits);
            } else {
              WriteBitsNonZeroLocal(put_buffer, free_bits, data, pos, 1,
                                    (block[0] >> Al) & 1);
            }
          }
        }
      }
      --restarts_to_go;
    }
  }
  bw->put_buffer = put_buffer;
  bw->free_bits = free_bits;
  bw->pos = pos;
  bw->healthy = healthy;
}

}  // namespace

void OptimizeHuffmanCodes(j_compress_ptr cinfo) {
  jpeg_comp_master* m = cinfo->master;
  std::vector<Histogram> histograms(m->num_contexts);
  BuildHistograms(cinfo, histograms.data());
  FinalizeHuffmanCodesFromHistograms(cinfo, histograms.data());
}

namespace {

constexpr uint8_t kNumExtraBitsOpt[256] = {
    0,  1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,  //
    1,  1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,  //
    2,  1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,  //
    3,  1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,  //
    4,  1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,  //
    5,  1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,  //
    6,  1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,  //
    7,  1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,  //
    8,  1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,  //
    9,  1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,  //
    10, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,  //
    11, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,  //
    12, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,  //
    13, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,  //
    14, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,  //
    0,  1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,  //
};

JPEGLI_NOINLINE double EstimateACScanBits(j_compress_ptr cinfo, int comp_idx,
                                          int Ss, int Se, int Ah, int Al,
                                          size_t restart_interval,
                                          JDIMENSION row_step) {
  Histogram histo;
  uint64_t ref_bits = 0;
  if (Ah == 0) {
    HWY_DYNAMIC_DISPATCH(CollectACProgressiveHistParamsSIMD)
    (cinfo, comp_idx, Ss, Se, Al, restart_interval, row_step, histo.count);
  } else {
    HWY_DYNAMIC_DISPATCH(CollectACRefinementHistParamsSIMD)
    (cinfo, comp_idx, Ss, Se, Al, restart_interval, row_step, histo.count,
     &ref_bits);
  }
  uint64_t counts[kJpegHuffmanAlphabetSize + 1];
  uint8_t depths[kJpegHuffmanAlphabetSize + 1] = {};
  for (size_t i = 0; i < kJpegHuffmanAlphabetSize; ++i) {
    counts[i] = histo.count[i];
  }
  counts[kJpegHuffmanAlphabetSize] = 1;
  CreateHuffmanTree(counts, kJpegHuffmanAlphabetSize + 1,
                    kJpegHuffmanMaxBitLength, depths);
  double header_bits = 80.0 + (1 + kJpegHuffmanMaxBitLength) * 8.0;
  double data_bits = static_cast<double>(ref_bits);
  for (size_t i = 0; i < kJpegHuffmanAlphabetSize; ++i) {
    if (depths[i] > 0) {
      header_bits += 8.0;
      data_bits += static_cast<double>(counts[i]) *
                   (depths[i] + kNumExtraBitsOpt[i]);
    }
  }
  const double scale =
      row_step > 1
          ? static_cast<double>(cinfo->comp_info[comp_idx].height_in_blocks) /
                static_cast<double>(
                    DivCeil(cinfo->comp_info[comp_idx].height_in_blocks,
                            row_step))
          : 1.0;
  return header_bits + data_bits * scale;
}

struct OptScan {
  int comp;
  int Ss;
  int Se;
  int Ah;
  int Al;
};

}  // namespace

void OptimizeProgressiveScanScript(j_compress_ptr cinfo) {
  jpeg_comp_master* m = cinfo->master;
  if (!cinfo->progressive_mode || !cinfo->optimize_coding ||
      cinfo->scan_info != cinfo->script_space || m->progressive_level < 2) {
    return;
  }

  // Keep existing DC scans verbatim.
  std::vector<jpeg_scan_info> new_scans;
  for (int i = 0; i < cinfo->num_scans; ++i) {
    if (cinfo->scan_info[i].Ss == 0) {
      new_scans.push_back(cinfo->scan_info[i]);
    }
  }

  // Per-component optimal AC scan decomposition via fast coordinate search.
  std::vector<OptScan> all_ac_scans;
  const int splits[4] = {2, 5, 8, 14};
  for (int c = 0; c < cinfo->num_components; ++c) {
    const jpeg_component_info* comp = &cinfo->comp_info[c];
    size_t ri = 0;
    if (cinfo->restart_in_rows <= 0) {
      ri = cinfo->restart_interval;
    } else {
      ri = std::min<size_t>(comp->width_in_blocks * cinfo->restart_in_rows,
                            65535u);
    }
    const JDIMENSION row_step =
        (ri == 0 && comp->height_in_blocks >= 32)
            ? std::max<JDIMENSION>(4, comp->height_in_blocks / 24)
            : 1;

    // Stage 1: probe 1-band [1..63] at Al=0 vs Al=1 to pick probe Al.
    const double c0_1 = EstimateACScanBits(cinfo, c, 1, 63, 0, 0, ri, row_step);
    const double ref10_1 =
        EstimateACScanBits(cinfo, c, 1, 63, 1, 0, ri, row_step);
    const double c1_1 =
        EstimateACScanBits(cinfo, c, 1, 63, 0, 1, ri, row_step) + ref10_1;
    const int probe_al = (c1_1 < c0_1) ? 1 : 0;

    // Compare 1-band vs 2-band splits S in {2, 5, 8, 14} at probe_al.
    int best_si = -1;  // -1 means 1-band [1..63]
    double best_probe_cost = probe_al == 1 ? c1_1 : c0_1;
    double lo_cost[4] = {};
    double hi_probe_cost[4] = {};
    double hi_ref10[4] = {};
    for (int si = 0; si < 4; ++si) {
      const int S = splits[si];
      lo_cost[si] = EstimateACScanBits(cinfo, c, 1, S, 0, 0, ri, row_step);
      if (probe_al == 0) {
        hi_probe_cost[si] =
            EstimateACScanBits(cinfo, c, S + 1, 63, 0, 0, ri, row_step);
      } else {
        hi_ref10[si] =
            EstimateACScanBits(cinfo, c, S + 1, 63, 1, 0, ri, row_step);
        hi_probe_cost[si] =
            EstimateACScanBits(cinfo, c, S + 1, 63, 0, 1, ri, row_step) +
            hi_ref10[si];
      }
      const double total = lo_cost[si] + hi_probe_cost[si];
      if (total < best_probe_cost) {
        best_probe_cost = total;
        best_si = si;
      }
    }

    // Stage 2: refine Al in {0, 1, 2[, 3]} on the winning tail [s_tail..63].
    const int s_tail = best_si < 0 ? 1 : splits[best_si] + 1;
    double best_tail_cost;
    int best_al;
    double ref10_tail;
    if (probe_al == 1) {
      ref10_tail = best_si < 0 ? ref10_1 : hi_ref10[best_si];
      const double c1 = best_si < 0 ? c1_1 : hi_probe_cost[best_si];
      const double c0 =
          best_si < 0
              ? c0_1
              : EstimateACScanBits(cinfo, c, s_tail, 63, 0, 0, ri, row_step);
      best_tail_cost = c0;
      best_al = 0;
      if (c1 < best_tail_cost) {
        best_tail_cost = c1;
        best_al = 1;
        const double ref21 =
            EstimateACScanBits(cinfo, c, s_tail, 63, 2, 1, ri, row_step);
        const double c2 =
            EstimateACScanBits(cinfo, c, s_tail, 63, 0, 2, ri, row_step) +
            ref21 + ref10_tail;
        if (c2 < best_tail_cost) {
          best_tail_cost = c2;
          best_al = 2;
          const double ref32 =
              EstimateACScanBits(cinfo, c, s_tail, 63, 3, 2, ri, row_step);
          const double c3 =
              EstimateACScanBits(cinfo, c, s_tail, 63, 0, 3, ri, row_step) +
              ref32 + ref21 + ref10_tail;
          if (c3 < best_tail_cost) {
            best_tail_cost = c3;
            best_al = 3;
          }
        }
      }
    } else {
      const double c0 = best_si < 0 ? c0_1 : hi_probe_cost[best_si];
      best_tail_cost = c0;
      best_al = 0;
      if (best_si >= 0) {
        ref10_tail =
            EstimateACScanBits(cinfo, c, s_tail, 63, 1, 0, ri, row_step);
        const double c1 =
            EstimateACScanBits(cinfo, c, s_tail, 63, 0, 1, ri, row_step) +
            ref10_tail;
        if (c1 < best_tail_cost) {
          best_tail_cost = c1;
          best_al = 1;
        }
      }
    }

    double best_total =
        (best_si < 0 ? 0.0 : lo_cost[best_si]) + best_tail_cost;
    std::vector<OptScan> best_plan;
    if (best_si < 0) {
      best_plan.push_back({c, 1, 63, 0, best_al});
      for (int a = best_al; a > 0; --a) {
        best_plan.push_back({c, 1, 63, a, a - 1});
      }
    } else {
      const int S = splits[best_si];
      best_plan.push_back({c, 1, S, 0, 0});
      best_plan.push_back({c, S + 1, 63, 0, best_al});
      for (int a = best_al; a > 0; --a) {
        best_plan.push_back({c, S + 1, 63, a, a - 1});
      }
    }

    // Stage 3: check 1 targeted 3-band split if best_si is S=8 or S=14.
    if (best_si == 2 || best_si == 3) {
      const int i_lo = best_si - 2;  // 0 (S=2) for S=8; 1 (S=5) for S=14
      const int s1 = splits[i_lo];
      const int s2 = splits[best_si];
      const double mid_c =
          EstimateACScanBits(cinfo, c, s1 + 1, s2, 0, 0, ri, row_step);
      const double total = lo_cost[i_lo] + mid_c + best_tail_cost;
      if (total < best_total) {
        best_plan.clear();
        best_plan.push_back({c, 1, s1, 0, 0});
        best_plan.push_back({c, s1 + 1, s2, 0, 0});
        best_plan.push_back({c, s2 + 1, 63, 0, best_al});
        for (int a = best_al; a > 0; --a) {
          best_plan.push_back({c, s2 + 1, 63, a, a - 1});
        }
      }
    }

    for (const auto& s : best_plan) {
      all_ac_scans.push_back(s);
    }
  }

  // Order AC scans by stage so similar scans across components sit adjacent
  // and share Huffman tables in ClusterJpegHistograms:
  // 1) low-band first scans (Ah==0, Se<63) ordered by Ss
  // 2) high-band first scans (Ah==0, Se==63) ordered by Al descending
  // 3) refinement scans (Ah>0) ordered by Al descending
  std::stable_sort(all_ac_scans.begin(), all_ac_scans.end(),
                   [](const OptScan& a, const OptScan& b) {
                     auto key = [](const OptScan& s) {
                       if (s.Ah == 0 && s.Se < 63) return s.Ss;
                       if (s.Ah == 0) return 100 - s.Al;
                       return 200 - s.Al;
                     };
                     return key(a) < key(b);
                   });

  for (const auto& s : all_ac_scans) {
    jpeg_scan_info si = {};
    si.comps_in_scan = 1;
    si.component_index[0] = s.comp;
    si.Ss = s.Ss;
    si.Se = s.Se;
    si.Ah = s.Ah;
    si.Al = s.Al;
    new_scans.push_back(si);
  }

  cinfo->script_space_size = static_cast<int>(new_scans.size());
  cinfo->script_space =
      Allocate<jpeg_scan_info>(cinfo, cinfo->script_space_size, JPOOL_IMAGE);
  memcpy(cinfo->script_space, new_scans.data(),
         new_scans.size() * sizeof(jpeg_scan_info));
  cinfo->scan_info = cinfo->script_space;
  cinfo->num_scans = cinfo->script_space_size;

  // Rebuild scan_token_info, ac_ctx_offset, and num_contexts.
  m->scan_token_info =
      Allocate<ScanTokenInfo>(cinfo, cinfo->num_scans, JPOOL_IMAGE);
  memset(m->scan_token_info, 0, cinfo->num_scans * sizeof(ScanTokenInfo));
  m->ac_ctx_offset = Allocate<uint8_t>(cinfo, cinfo->num_scans, JPOOL_IMAGE);
  size_t num_ac_contexts = 0;
  for (int i = 0; i < cinfo->num_scans; ++i) {
    const jpeg_scan_info* si = &cinfo->scan_info[i];
    m->ac_ctx_offset[i] = 4 + num_ac_contexts;
    if (si->Se > 0) {
      num_ac_contexts += si->comps_in_scan;
    }
    ScanTokenInfo* sti = &m->scan_token_info[i];
    if (si->comps_in_scan == 1) {
      const jpeg_component_info* comp = &cinfo->comp_info[si->component_index[0]];
      sti->MCUs_per_row = comp->width_in_blocks;
      sti->MCU_rows_in_scan = comp->height_in_blocks;
      sti->blocks_in_MCU = 1;
    } else {
      sti->MCUs_per_row =
          DivCeil(cinfo->image_width, DCTSIZE * cinfo->max_h_samp_factor);
      sti->MCU_rows_in_scan =
          DivCeil(cinfo->image_height, DCTSIZE * cinfo->max_v_samp_factor);
      sti->blocks_in_MCU = 0;
      for (int j = 0; j < si->comps_in_scan; ++j) {
        const jpeg_component_info* comp =
            &cinfo->comp_info[si->component_index[j]];
        sti->blocks_in_MCU +=
            static_cast<size_t>(comp->h_samp_factor) * comp->v_samp_factor;
      }
    }
    size_t num_MCUs = sti->MCU_rows_in_scan * sti->MCUs_per_row;
    sti->num_blocks = num_MCUs * sti->blocks_in_MCU;
    if (cinfo->restart_in_rows <= 0) {
      sti->restart_interval = cinfo->restart_interval;
    } else {
      sti->restart_interval =
          std::min<size_t>(sti->MCUs_per_row * cinfo->restart_in_rows, 65535u);
    }
    sti->num_restarts = sti->restart_interval > 0
                            ? DivCeil(num_MCUs, sti->restart_interval)
                            : 1;
  }
  m->num_contexts = 4 + num_ac_contexts;
}

void OptimizeHuffmanCodesDirect(j_compress_ptr cinfo) {
  jpeg_comp_master* m = cinfo->master;
  std::vector<Histogram> histograms(m->num_contexts);
  for (int i = 0; i < cinfo->num_scans; ++i) {
    const jpeg_scan_info* si = &cinfo->scan_info[i];
    if (si->Ss > 0) {
      uint64_t* histo = histograms[m->ac_ctx_offset[i]].count;
      if (si->Ah == 0) {
        HWY_DYNAMIC_DISPATCH(CollectACProgressiveHistSIMD)(cinfo, i, histo);
      } else {
        HWY_DYNAMIC_DISPATCH(CollectACRefinementHistSIMD)(cinfo, i, histo);
      }
    } else {
      CollectDCOrSequentialScanHist(cinfo, i, histograms.data());
    }
  }
  FinalizeHuffmanCodesFromHistograms(cinfo, histograms.data());
}

void WriteScanDataDirect(j_compress_ptr cinfo, int scan_index) {
  const jpeg_scan_info* scan_info = &cinfo->scan_info[scan_index];
  JpegBitWriter* bw = &cinfo->master->bw;
  if (scan_info->Ss > 0) {
    if (scan_info->Ah == 0) {
      HWY_DYNAMIC_DISPATCH(WriteACProgressiveDirectSIMD)(cinfo, scan_index);
    } else {
      HWY_DYNAMIC_DISPATCH(WriteACRefinementDirectSIMD)(cinfo, scan_index);
    }
  } else {
    WriteDCOrSequentialScanDirect(cinfo, scan_index);
  }
  if (!bw->healthy) {
    JPEGLI_ERROR("Unknown Huffman coded symbol found in scan %d", scan_index);
  }
  JumpToByteBoundary(bw);
  if (!EmptyBitWriterBuffer(bw)) {
    JPEGLI_ERROR("Output suspension is not supported in finish_compress");
  }
}

namespace {

constexpr uint8_t kNumExtraBits[256] = {
    0,  1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,  //
    1,  1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,  //
    2,  1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,  //
    3,  1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,  //
    4,  1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,  //
    5,  1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,  //
    6,  1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,  //
    7,  1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,  //
    8,  1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,  //
    9,  1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,  //
    10, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,  //
    11, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,  //
    12, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,  //
    13, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,  //
    14, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,  //
    0,  1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,  //
};

void BuildHuffmanCodeTable(const JHUFF_TBL& table, HuffmanCodeTable* code) {
  int huff_code[kJpegHuffmanAlphabetSize];
  // +1 for a sentinel element.
  uint32_t huff_size[kJpegHuffmanAlphabetSize + 1];
  int p = 0;
  for (size_t l = 1; l <= kJpegHuffmanMaxBitLength; ++l) {
    int i = table.bits[l];
    while (i--) huff_size[p++] = l;
  }

  // Reuse sentinel element.
  int last_p = p;
  huff_size[last_p] = 0;

  int next_code = 0;
  uint32_t si = huff_size[0];
  p = 0;
  while (huff_size[p]) {
    while ((huff_size[p]) == si) {
      huff_code[p++] = next_code;
      next_code++;
    }
    next_code <<= 1;
    si++;
  }
  for (p = 0; p < last_p; p++) {
    int i = table.huffval[p];
    int nbits = kNumExtraBits[i];
    code->depth[i] = huff_size[p] + nbits;
    code->code[i] = huff_code[p] << nbits;
  }
}

}  // namespace

void InitEntropyCoder(j_compress_ptr cinfo) {
  jpeg_comp_master* m = cinfo->master;
  m->coding_tables =
      Allocate<HuffmanCodeTable>(cinfo, m->num_huffman_tables, JPOOL_IMAGE);
  for (size_t i = 0; i < m->num_huffman_tables; ++i) {
    HuffmanCodeTable* code = &m->coding_tables[i];
    memset(code, 0, sizeof(HuffmanCodeTable));
    BuildHuffmanCodeTable(m->huffman_tables[i], code);
  }
}

}  // namespace jpegli
#endif  // HWY_ONCE
