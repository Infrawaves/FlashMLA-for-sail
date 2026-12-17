#pragma once

#ifdef __HGGCCC__

#include "ppu/sparse_native_fp8_attention.cuh"

namespace flashmla::sparse_native_fp8::ws_n128 {

using namespace cute;
using ws::Atom;
using ws::F8;
using ws::LogP;
using ws::Neg;
using flashmla_fp8_std::StdPairedVLoad;
namespace trace_detail = ws::trace_detail;

constexpr int D = 576, BN = 128, V = 512, Stages = 3, PStages = 2, G = 256, Threads = 512;
constexpr int InitialKvReady = 2, PReady = 4, PrefetchedKvReady = 6;
constexpr int IndexWords = MaxTopk + MaxTopk / 32 + 64;

template <int BM> using LQ576 = ws::LQ<D, BM>;
template <int BM, int DTail>
using LQTail = decltype(tile_to_shape(Atom{}, Shape<Int<BM>, Int<DTail>>{}));
using LK128 = decltype(tile_to_shape(Atom{}, Shape<_128, Int<D>>{}));
template <int BM> using LP128 = decltype(tile_to_shape(Atom{}, Shape<Int<BM>, _128>{}));

using MQ_N128 = TiledMMA<MMA_Atom<PPU0015_16x16x32_F32E4M3E4M3F32_TN>,
    Layout<Shape<_1, _8, _1>>, Tile<_16, _128, _32>>;
using MP_N128 = TiledMMA<MMA_Atom<PPU0015_16x16x32_F32E4M3E4M3F32_TN>,
    Layout<Shape<_1, _8, _1>>,
    Tile<_16, Layout<Shape<_16, _8, _2>, Stride<_1, _32, _16>>, _32>>;

struct StateN128 {
    F8 *q, *k, *p, *q_tail;
    float *max, *sum, *alpha, *pmax, *psum;
    int *idx;
    int origin;

    __device__ __forceinline__ int kv_slot(int tile) const {
        return (origin + tile + 1) % Stages;
    }
};

template <int BM> constexpr int pmax_stride() { return BM + 4; }

template <int BM, int Prefix> constexpr int smem_bytes() {
    static_assert(BM == 48 && Prefix >= 0 && Prefix <= 18 &&
                  (D - Prefix * 32) % 64 == 0);
    constexpr int DTail = D - Prefix * 32;
    constexpr int Bytes =
        Stages * BN * D + PStages * BM * BN + BM * DTail +
        (12 * BM + PStages * 8 * pmax_stride<BM>()) * 4 + IndexWords * 4;
    static_assert(Bytes <= 262144, "Exceeds 256 KiB PPU TSM limit");
    return Bytes;
}

template <int BM, int Prefix>
__device__ __forceinline__ StateN128 shared_state(char *bytes) {
    StateN128 s;
    s.origin = 0;
    s.q = s.k = reinterpret_cast<F8 *>(bytes);
    s.p = s.k + Stages * BN * D;
    s.q_tail = s.p + PStages * BM * BN;
    s.max = reinterpret_cast<float *>(s.q_tail + BM * (D - Prefix * 32));
    s.sum = s.max + BM;
    s.alpha = s.sum + BM;
    s.pmax = s.alpha + PStages * BM;
    s.psum = s.pmax + PStages * 8 * pmax_stride<BM>();
    s.idx = reinterpret_cast<int *>(s.psum + 8 * BM);
    return s;
}

template <int BM, int Workers>
__device__ __forceinline__ void stage_query(F8 *dst, const F8 *src, int stride, int active, int tid) {
    auto sq = make_tensor(make_smem_ptr(dst), LQ576<BM>{});
    for (int i = tid; i < BM * (D / 16); i += Workers) {
        const int row = i / (D / 16), col = (i % (D / 16)) * 16;
        const bool live = row < active;
        const auto *ptr = src + int64_t(live ? row : 0) * stride + col;
        PPU_CP_ASYNC_CACHEGLOBAL_ZFILL<uint128_t>::copy(
            *reinterpret_cast<const uint128_t *>(ptr),
            *reinterpret_cast<uint128_t *>(&sq(row, col)), live);
    }
}

template <int Workers>
__device__ __forceinline__ void stage_indices(int *dst, const int *src, int width, int tid) {
    for (int i = tid * 2; i < width; i += Workers * 2)
        PPU_CP_ASYNC_CACHEALWAYS_ZFILL<uint64_t>::copy(
            *reinterpret_cast<const uint64_t *>(src + i),
            *reinterpret_cast<uint64_t *>(dst + i), true);
}

template <int Workers>
__device__ __forceinline__ void prepare_indices(int *dst, const int *src, int width,
                                               int length, int kvrows, int tid) {
    for (int i = tid; i < width; i += Workers) {
        const int id = i < length ? src[i] : -1;
        dst[i] = id;
        const unsigned valid = __ballot_sync(0xffffffff, (unsigned)id < (unsigned)kvrows);
        if ((tid & 31) == 0)
            dst[MaxTopk + (i >> 5)] = int(valid);
    }
}

template <int GatherLanes>
struct KvGatherer {
    static_assert(GatherLanes == 4 || GatherLanes == 8);
    static constexpr int Rows = G / GatherLanes;
    static constexpr int Repeats = BN / Rows;
    static constexpr int Width = GatherLanes * 16;
    int row, col;
    int dst_off[Repeats];

    __device__ __forceinline__ explicit KvGatherer(int gt)
        : row(gt / GatherLanes), col((gt % GatherLanes) * 16) {
        CUTE_UNROLL
        for (int r = 0; r < Repeats; ++r)
            dst_off[r] = int(LK128{}(row + r * Rows, col));
    }

    __device__ __forceinline__ void gather(
        StateN128 s, const F8 *kv, int kvrows, int tile, int valid_rows = BN) const {
        auto *base = s.k + s.kv_slot(tile) * BN * D;
        CUTE_UNROLL
        for (int r = 0; r < Repeats; ++r) {
            const int token = s.idx[tile * BN + row + r * Rows];
            const bool valid = (valid_rows == BN || row + r * Rows < valid_rows) &&
                               (unsigned)token < (unsigned)kvrows;
            const auto *src = kv + int64_t(valid ? token : 0) * D + col;
            auto *dst = base + dst_off[r];
            CUTE_UNROLL
            for (int j = 0; j < (D + Width - 1) / Width; ++j)
                if (col + j * Width < D)
                    PPU_CP_ASYNC_CACHEGLOBAL_ZFILL<uint128_t>::copy(
                        *reinterpret_cast<const uint128_t *>(src + j * Width),
                        *reinterpret_cast<uint128_t *>(dst + j * Width * BN), valid);
        }
    }
};

template <int BM, int Prefix, int KSlots, int GatherLanes>
__device__ __forceinline__ void produce(
    StateN128 s, const F8 *kv, int kvrows, int tiles, float scale, int gt, unsigned *tr, bool staged) {
    constexpr int MR = BM / 16, RowGroups = BM / 8, DTail = D - Prefix * 32;
    constexpr int PmaxStride = pmax_stride<BM>();
    constexpr int PrefetchDist = KSlots > 3 ? 3 : KSlots - 1;
    constexpr int KSteps = D / 32;
    constexpr int KOrder[KSteps] = {0, 1, 2, 14, 3, 4, 5, 15, 6,
                                    7, 8, 16, 9, 10, 11, 17, 12, 13};
    static_assert(PrefetchDist >= 0 && PrefetchDist < KSlots);
    const int lane = gt & 31, wn = COOP_UNIF(gt >> 5), mi = lane >> 2;
    unsigned *__restrict__ wbase = trace_detail::warp_base(tr);
    KvGatherer<GatherLanes> gatherer(gt);
    if (!staged) {
        gatherer.gather(s, kv, kvrows, 0);
        cp_async_fence();
    }

    MQ_N128 mq;
    auto tq = mq.get_slice(gt);
    auto rq = tq.partition_fragment_A(make_tensor(make_smem_ptr(s.q),
        Shape<Int<BM>, Int<Prefix ? Prefix * 32 : 32>>{}, GenRowMajor{}));
    auto rk = tq.partition_fragment_B(make_tensor(make_smem_ptr(s.k),
        Shape<_128, Int<KSlots * 32>>{}, GenRowMajor{}));
    const int qt = COOP_UNIF(int(reinterpret_cast<uintptr_t>(s.q) / 16));
    CUTE_UNROLL
    for (int k = 0; k < Prefix; ++k) {
        CUTE_UNROLL
        for (int m = 0; m < MR; ++m)
            COOP_LDM(reinterpret_cast<uint32_t *>(&rq(0, m, k)),
                qt + (k >> 1) * BM * 4 + m * 64 + (k & 1) * 2, 1, 32);
    }
    if constexpr (DTail > 0) {
        auto fullq = make_tensor(make_smem_ptr(s.q), LQ576<BM>{});
        auto tailq = make_tensor(make_smem_ptr(s.q_tail), LQTail<BM, DTail>{});
        for (int i = gt; i < BM * (DTail / 16); i += G) {
            const int r = i / (DTail / 16), c = (i % (DTail / 16)) * 16;
            *reinterpret_cast<uint128_t *>(&tailq(r, c)) =
                *reinterpret_cast<const uint128_t *>(&fullq(r, c + Prefix * 32));
        }
    }
    trace_detail::mark_row<2, 1, trace::PassMacro>(wbase);
    cp_async_wait<0>();
    __ppu_barrier_sync(InitialKvReady, Threads, 15u);
    trace_detail::mark_row<3, 1, trace::PassMacro>(wbase);

    float running_max[RowGroups], normalizer[RowGroups];
    CUTE_UNROLL
    for (int j = 0; j < RowGroups; ++j) {
        running_max[j] = Neg;
        normalizer[j] = 0.f;
    }
    const int first_col = StdPairedVLoad::column(wn * 16 + (lane & 3) * 2);
    const int p_base = LP128<BM>{}(mi, first_col);
    int kv_slot = (s.origin + 1) % Stages;
    constexpr bool ProdTileTrace =
        FLASHMLA_TRACE > 0 && ((FLASHMLA_TRACE_MASK & (trace::PassSync | trace::PassProd)) != 0);
    unsigned *__restrict__ row_ptr = ProdTileTrace && wbase ? (wbase + trace::Events) : nullptr;
    for (int t = 0; t < tiles; ++t) {
        const int slot = t & 1;
        unsigned e0 = 0, e1 = 0, e2 = 0, e3 = 0, e4 = 0, e5 = 0, e6 = 0, e7 = 0;
        if (t >= 2) {
            trace_detail::capture<1, trace::PassSync | trace::PassProd>(e0);
            __ppu_barrier_sync(PrefetchedKvReady + slot, Threads, 15u);
        }
        trace_detail::capture<1, trace::PassSync | trace::PassProd>(e1);
        if (t < 2)
            e0 = e1;
        float *tile_pmax = s.pmax + slot * 8 * PmaxStride;
        auto sp = make_tensor(make_smem_ptr(s.p + slot * BM * BN), LP128<BM>{});
        auto scores = tq.partition_fragment_C(sp);
        clear(scores);
        const int kt = COOP_UNIF(int(reinterpret_cast<uintptr_t>(s.k + kv_slot * BN * D) / 16)
                                 + wn * 64);
        auto load_k = [&](int step) {
            const int block = KOrder[step];
            COOP_LDM(reinterpret_cast<uint32_t *>(&rk(0, 0, step % KSlots)),
                kt + (block >> 1) * BN * 4 + (block & 1) * 2, 32, 1);
        };
        auto rt = tq.partition_fragment_A(make_tensor(make_smem_ptr(s.q_tail),
            Shape<Int<BM>, Int<(DTail > 0 ? 64 : 32)>>{}, GenRowMajor{}));
        const int tailt = COOP_UNIF(int(reinterpret_cast<uintptr_t>(s.q_tail) / 16));
        auto load_qt = [&](int local) {
            CUTE_UNROLL
            for (int m = 0; m < MR; ++m)
                COOP_LDM(reinterpret_cast<uint32_t *>(&rt(0, m, local & 1)),
                    tailt + (local >> 1) * BM * 4 + m * 64 + (local & 1) * 2, 1, 32);
        };
        auto can_prefetch_qt = [&](int step) {
            // Both earlier steps still need their tail fragments when this load issues.
            const int k = KOrder[step];
            const int prev = KOrder[step - 1], prev2 = KOrder[step - 2];
            return (prev < Prefix || ((prev ^ k) & 1)) &&
                   (prev2 < Prefix || ((prev2 ^ k) & 1));
        };
        CUTE_UNROLL
        for (int step = 0; step < PrefetchDist; ++step)
            load_k(step);
        if constexpr (DTail > 0) {
            CUTE_UNROLL
            for (int step = 0; step < 2; ++step) {
                const int k = KOrder[step];
                if (k >= Prefix)
                    load_qt(k - Prefix);
            }
        }
        CUTE_UNROLL
        for (int step = 0; step < KSteps; ++step) {
            const int k = KOrder[step];
            if (step + PrefetchDist < KSteps)
                load_k(step + PrefetchDist);
            if constexpr (DTail > 0) {
                if (step + 2 < KSteps) {
                    const int next_k = KOrder[step + 2];
                    if (next_k >= Prefix && can_prefetch_qt(step + 2))
                        load_qt(next_k - Prefix);
                }
            }
            if (k < Prefix) {
                CUTE_UNROLL
                for (int m = 0; m < MR; ++m)
                    gemm(mq, rq(_, m, k), rk(_, 0, step % KSlots), scores(_, m, 0));
            } else if constexpr (DTail > 0) {
                const int local = k - Prefix;
                if (step >= 2 && !can_prefetch_qt(step))
                    load_qt(local);
                CUTE_UNROLL
                for (int m = 0; m < MR; ++m)
                    gemm(mq, rt(_, m, local & 1), rk(_, 0, step % KSlots), scores(_, m, 0));
            }
        }
        if (++kv_slot == Stages) kv_slot = 0;
        trace_detail::capture<1, trace::PassProd>(e2);
        const unsigned valid = COOP_UNIF(s.idx[MaxTopk + t * (BN / 32) + (wn >> 1)]);
        if (valid != 0xffffffffu) {
            CUTE_UNROLL
            for (int m = 0; m < MR; ++m) {
                CUTE_UNROLL
                for (int v = 0; v < 8; ++v) {
                    const int bit = (wn & 1) * 16 + (lane & 3) * 2 + ((v >> 2) & 1) * 8 + (v & 1);
                    if (!(valid & (1u << bit)))
                        scores(m * 8 + v) = -INFINITY;
                }
            }
        }
        trace_detail::capture<2, trace::PassProd>(e6);
        float lmax[RowGroups];
        CUTE_UNROLL
        for (int j = 0; j < RowGroups; ++j) {
            const int e = (j >> 1) * 8 + (j & 1) * 2;
            lmax[j] = fmaxf(Neg, fmaxf(fmaxf(scores(e), scores(e + 1)),
                                       fmaxf(scores(e + 4), scores(e + 5))));
        }
        CUTE_UNROLL
        for (int j = 0; j < RowGroups; ++j)
            lmax[j] = fmaxf(lmax[j], __shfl_xor_sync(0xffffffff, lmax[j], 1));
        CUTE_UNROLL
        for (int j = 0; j < RowGroups; ++j)
            lmax[j] = fmaxf(lmax[j], __shfl_xor_sync(0xffffffff, lmax[j], 2));
        if ((lane & 3) == 0) {
            CUTE_UNROLL
            for (int j = 0; j < RowGroups; ++j)
                tile_pmax[wn * PmaxStride + j * 8 + mi] = lmax[j];
        }
        trace_detail::capture<2, trace::PassProd>(e3);
        ws::producer_sync<G>();
        trace_detail::capture<1, trace::PassProd>(e4);
        float rmax[RowGroups];
        const int quad_lane = lane & 3;
        CUTE_UNROLL
        for (int j = 0; j < RowGroups; ++j) {
            const float *pmax = tile_pmax + j * 8 + mi;
            rmax[j] = fmaxf(pmax[(quad_lane * 2) * PmaxStride], pmax[(quad_lane * 2 + 1) * PmaxStride]);
        }
        float alpha[RowGroups];
        CUTE_UNROLL
        for (int j = 0; j < RowGroups; ++j)
            rmax[j] = fmaxf(rmax[j], __shfl_xor_sync(0xffffffff, rmax[j], 1));
        CUTE_UNROLL
        for (int j = 0; j < RowGroups; ++j)
            rmax[j] = fmaxf(rmax[j], __shfl_xor_sync(0xffffffff, rmax[j], 2));
        CUTE_UNROLL
        for (int j = 0; j < RowGroups; ++j) {
            const float next = fmaxf(running_max[j], ceilf(rmax[j] * scale));
            // Both running_max and next are integers after tile 0, so delta = next - running_max >= 0
            // is a non-negative integer; 2^(-delta) can be constructed directly in the IEEE754 exponent
            // without hitting the SFU.
            const float delta = fminf(next - running_max[j], 127.f);
            const unsigned exp_bits = (127u - unsigned(int(delta))) << 23;
            alpha[j] = running_max[j] == Neg ? 1.f : __uint_as_float(exp_bits);
            running_max[j] = next;
        }
        if (wn == 0) {
            CUTE_UNROLL
            for (int j = 0; j < RowGroups; ++j) {
                if (quad_lane == 0)
                    s.alpha[slot * BM + j * 8 + mi] = alpha[j];
            }
        }
        trace_detail::capture<3, trace::PassProd>(e7);
        float sums[RowGroups];
        CUTE_UNROLL
        for (int j = 0; j < RowGroups; ++j) {
            const int e = (j >> 1) * 8 + (j & 1) * 2;
            const float bias = LogP - running_max[j];
            const float a0 = exp2f(fmaf(scores(e), scale, bias));
            const float b0 = exp2f(fmaf(scores(e + 1), scale, bias));
            const float a1 = exp2f(fmaf(scores(e + 4), scale, bias));
            const float b1 = exp2f(fmaf(scores(e + 5), scale, bias));
            const uint16_t lo = pack_e4m3_pair(make_float2(a0, b0));
            const uint16_t hi = pack_e4m3_pair(make_float2(a1, b1));
            // A row group advances by one 8x64 atom. The two pairs share a word.
            *reinterpret_cast<uint32_t *>(s.p + slot * BM * BN + p_base + j * 512) =
                uint32_t(lo) | (uint32_t(hi) << 16);
            sums[j] = (a0 + b0) + (a1 + b1);
        }
        __syncwarp();
        __ppu_barrier_arrive(PReady + slot, Threads, 15u);
        trace_detail::capture<1, trace::PassSync | trace::PassProd>(e5);
        CUTE_UNROLL
        for (int j = 0; j < RowGroups; ++j)
            normalizer[j] = normalizer[j] * alpha[j] + sums[j];
        if constexpr (ProdTileTrace) {
            trace_detail::flush_row(row_ptr, e0, e1, e2, e3, e4, e5, e6, e7);
            if (row_ptr)
                row_ptr += trace::Events;
        }
    }

    constexpr int EndRow = trace::MaxTiles + 1;
    unsigned *__restrict__ end_ptr = wbase ? (wbase + EndRow * trace::Events) : nullptr;
    trace_detail::mark_row<0, 1, trace::PassMacro>(end_ptr);
    CUTE_UNROLL
    for (int j = 0; j < RowGroups; ++j) {
        normalizer[j] += __shfl_xor_sync(0xffffffff, normalizer[j], 1);
        normalizer[j] += __shfl_xor_sync(0xffffffff, normalizer[j], 2);
    }
    if ((lane & 3) == 0) {
        CUTE_UNROLL
        for (int j = 0; j < RowGroups; ++j) {
            const int row = j * 8 + mi;
            s.psum[wn * BM + row] = normalizer[j];
            if (wn == 0)
                s.max[row] = running_max[j];
        }
    }
    ws::producer_sync<G>();
    if (gt < BM) {
        float sum = 0.f;
        CUTE_UNROLL
        for (int w = 0; w < 8; ++w)
            sum += s.psum[w * BM + gt];
        s.sum[gt] = sum;
    }
    trace_detail::mark_row<1, 1, trace::PassMacro>(end_ptr);
}

struct NextTask {
    const F8 *q;
    const int *ids;
    int stride, length, origin;
};

template <int BM, int GatherLanes>
__device__ __forceinline__ void consume(StateN128 s, cutlass::bfloat16_t *out, const float *sink,
    const F8 *kv, int kvrows, int tiles, float outscale, int active, int gt, unsigned *tr,
    NextTask next) {
    constexpr int MR = BM / 16, RowGroups = BM / 8, VFragments = 4;
    constexpr int VSlots = 2;
    const int lane = gt & 31, warp = COOP_UNIF(gt >> 5), mi = lane >> 2;
    unsigned *__restrict__ wbase = trace_detail::warp_base(tr);
    KvGatherer<GatherLanes> gatherer(gt);
    if (tiles > 1) {
        gatherer.gather(s, kv, kvrows, 1);
        cp_async_fence();
        cp_async_wait<0>();
    }
    __ppu_barrier_sync(InitialKvReady, Threads, 15u);
    trace_detail::mark_row<3, 1, trace::PassMacro>(wbase);

    MP_N128 mp;
    auto tp = mp.get_slice(gt);
    auto acc = tp.partition_fragment_C(make_tensor(make_smem_ptr(s.k),
        Shape<Int<BM>, _512>{}, GenRowMajor{}));
    clear(acc);
    auto rp = tp.partition_fragment_A(make_tensor(make_smem_ptr(s.p),
        Shape<Int<BM>, _64>{}, GenRowMajor{}));
    auto rv = tp.partition_fragment_B(make_tensor(make_smem_ptr(s.k),
        Layout<Shape<_512, _32>, Stride<_1, _512>>{}));
    uint32_t raw_v[VSlots][VFragments][4];
    static_assert(size(rv) * sizeof(F8) == sizeof(raw_v[0]));
    auto row_group = [](int e) { return ((e >> 3) % MR) * 2 + ((e >> 1) & 1); };

    constexpr bool ConsTileTrace =
        FLASHMLA_TRACE > 0 && ((FLASHMLA_TRACE_MASK & (trace::PassSync | trace::PassCons)) != 0);
    unsigned *__restrict__ row_ptr = ConsTileTrace && wbase ? (wbase + trace::Events) : nullptr;
    unsigned prev_end_clk = 0;
    trace_detail::capture<1, trace::PassSync | trace::PassCons>(prev_end_clk);
    for (int t = 0; t < tiles; ++t) {
        const int slot = t & 1;
        unsigned e0 = prev_end_clk, e1 = 0, e2 = 0, e3 = 0, e4 = 0, e5 = 0, e6 = 0, e7 = 0;
        // InitialKvReady covers KV(0) and KV(1). For later tiles, PReady(t-1)
        // follows every consumer warp's async wait for KV(t) in tile t-2.
        auto *kv_base = s.k + s.kv_slot(t) * BN * D;
        auto load_v_raw = [&](int k) {
            const int v_slot = k & 1;
            CUTE_UNROLL
            for (int n = 0; n < VFragments; n += 2)
                StdPairedVLoad::load<BN, true>(raw_v[v_slot][n], raw_v[v_slot][n + 1],
                    kv_base, warp * 32 + (n / 2) * G, k);
        };
        auto unpack_v = [&](int v_slot) {
            CUTE_UNROLL
            for (int n = 0; n < VFragments; n += 2) {
                StdPairedVLoad::unpack<0>(reinterpret_cast<uint32_t *>(&rv(0, n, 0)),
                    raw_v[v_slot][n], raw_v[v_slot][n + 1]);
                StdPairedVLoad::unpack<1>(reinterpret_cast<uint32_t *>(&rv(0, n + 1, 0)),
                    raw_v[v_slot][n], raw_v[v_slot][n + 1]);
            }
        };
        const int pt = COOP_UNIF(int(reinterpret_cast<uintptr_t>(s.p + slot * BM * BN) / 16));
        auto load_p = [&](int k) {
            CUTE_UNROLL
            for (int m = 0; m < MR; ++m)
                COOP_LDM(reinterpret_cast<uint32_t *>(&rp(0, m, k & 1)),
                    pt + (k >> 1) * BM * 4 + m * 64 + (k & 1) * 2, 1, 32);
        };
        __ppu_barrier_sync(PReady + slot, Threads, 15u);
        trace_detail::capture<1, trace::PassSync | trace::PassCons>(e1);
        if (t + 2 < tiles) {
            // Every consumer warp has finished PV(t-1) after passing PReady(t),
            // so this gather can reuse its KV slot while QK(t+1) runs.
            e4 = e1;
            gatherer.gather(s, kv, kvrows, t + 2);
            cp_async_fence();
            trace_detail::capture<1, trace::PassCons>(e5);
        } else if (next.q) {
            e4 = e1;
            if (t + 2 == tiles) {
                stage_query<BM, G>(s.k + next.origin * BN * D, next.q, next.stride, BM, gt);
                stage_indices<G>(s.idx, next.ids, MaxTopk, gt);
            } else {
                auto target = s;
                target.origin = next.origin;
                gatherer.gather(target, kv, kvrows, 0, next.length);
            }
            cp_async_fence();
            trace_detail::capture<1, trace::PassCons>(e5);
        }
        float factors[RowGroups];
        if (t > 0) {
            CUTE_UNROLL
            for (int j = 0; j < RowGroups; ++j)
                factors[j] = s.alpha[slot * BM + j * 8 + mi];
        }
        CUTE_UNROLL
        for (int k = 0; k < 2; ++k) {
            load_p(k);
            load_v_raw(k);
        }
        if (t > 0) {
            CUTE_UNROLL
            for (int e = 0; e < size(acc); ++e)
                acc(e) *= factors[row_group(e)];
        }
        __ppu_sched_bound();
        trace_detail::capture<1, trace::PassCons>(e2);
        CUTE_UNROLL
        for (int k = 0; k < BN / 32; ++k) {
            unpack_v(k & 1);
            if (k + 2 < BN / 32)
                load_v_raw(k + 2);
            gemm(mp, rp(_, _, k & 1), rv(_, _, 0), acc);
            if (k + 2 < BN / 32)
                load_p(k + 2);
        }
        trace_detail::capture<1, trace::PassSync | trace::PassCons>(e6);
        if (t + 2 < tiles) {
            cp_async_wait<0>();
            // Publish KV(t+2) and release the P slot shared by t and t+2.
            __ppu_barrier_arrive(PrefetchedKvReady + ((t + 2) & 1), Threads, 15u);
            trace_detail::capture<1, trace::PassSync | trace::PassCons>(e7);
            prev_end_clk = e7;
        } else if (next.q) {
            cp_async_wait<0>();
            trace_detail::capture<1, trace::PassSync | trace::PassCons>(e7);
            prev_end_clk = e7;
        } else {
            prev_end_clk = e6;
        }
        if constexpr (ConsTileTrace) {
            trace_detail::flush_row(row_ptr, e0, e1, e2, e3, e4, e5, e6, e7);
            if (row_ptr)
                row_ptr += trace::Events;
        }
    }

    constexpr int EndRow = trace::MaxTiles + 1;
    unsigned *__restrict__ end_ptr = wbase ? (wbase + EndRow * trace::Events) : nullptr;
    trace_detail::mark_row<0, 1, trace::PassMacro>(end_ptr);
    __ppu_barrier_sync(0, Threads, 15u);
    trace_detail::mark_row<1, 1, trace::PassMacro>(end_ptr);
    float inv[RowGroups];
    CUTE_UNROLL
    for (int j = 0; j < RowGroups; ++j) {
        const int row = j * 8 + mi;
        float sum = s.sum[row];
        if (sink && row < active)
            sum += exp2f(sink[row] * 1.4426950408889634f - s.max[row] + LogP);
        inv[j] = (sum > 0 && sum == sum) ? outscale / sum : 0.f;
    }
    StdPairedVLoad::restore_output(acc);
    if ((reinterpret_cast<uintptr_t>(out) & 7u) == 0 && active == BM) {
        auto *lane_output = out + mi * V + warp * 32 + (lane & 3) * 4;
        CUTE_UNROLL
        for (int base = 0; base < size(acc); base += 8) {
            CUTE_UNROLL
            for (int pair = 0; pair < 2; ++pair) {
                const int e = base + 2 * pair, group = row_group(e);
                const float f = inv[group];
                const cutlass::bfloat16_t a(acc(e) * f), b(acc(e + 1) * f);
                const cutlass::bfloat16_t c(acc(e + 4) * f), d(acc(e + 5) * f);
                const uint2 packed = make_uint2(
                    uint32_t(a.raw()) | (uint32_t(b.raw()) << 16),
                    uint32_t(c.raw()) | (uint32_t(d.raw()) << 16));
                const int n = (e >> 3) / MR;
                const int col = (n & 1) * 16 + (n >> 1) * G;
                *reinterpret_cast<uint2 *>(lane_output + group * 8 * V + col) = packed;
            }
        }
    } else {
        auto xy = tp.partition_C(make_identity_tensor(Shape<Int<BM>, _512>{}));
        CUTE_UNROLL
        for (int e = 0; e < size(acc); e += 2) {
            const int row = int(get<0>(xy(e)));
            if (row >= active)
                continue;
            const float f = inv[row_group(e)];
            const cutlass::bfloat16_t a(acc(e) * f), b(acc(e + 1) * f);
            const int col = StdPairedVLoad::column(int(get<1>(xy(e))));
            *reinterpret_cast<uint32_t *>(out + row * V + col) =
                uint32_t(a.raw()) | (uint32_t(b.raw()) << 16);
        }
    }
    trace_detail::mark_row<2, 1, trace::PassMacro>(end_ptr);
}

template <int BM, int Prefix, int KSlots, int GatherLanes>
__device__ __forceinline__ void run_task(const F8 *q, const F8 *kv,
    const int *ids, cutlass::bfloat16_t *out, float *maxima, float *lse, const float *sink,
    float scale, float outscale, int width, int kvrows, int heads, int qstride_t, int qstride_h,
    int lse_queries, int query, int head, int length, int tiles, StateN128 s, bool staged,
    NextTask next, unsigned *tr) {
    static_assert(smem_bytes<BM, Prefix>() <= 262144, "Exceeds 256 KiB PPU TSM limit");
    static_assert(KSlots >= 1 && KSlots <= D / 32);
    const int tid = threadIdx.x, gt = tid & (G - 1);
    const int active = min(BM, heads - head);
    const int64_t output_row = int64_t(query) * heads + head;
    ids += int64_t(query) * width;
    out += output_row * V;
    if (sink)
        sink += head;
    if (maxima)
        maxima += output_row;

#if FLASHMLA_TRACE
    unsigned *__restrict__ wbase = trace_detail::warp_base(tr);
    trace_detail::mark_row<0, 1, trace::PassMacro>(wbase);
    if (tid == 0) {
        if (unsigned *h = tr) {
            h[0] = blockIdx.x + 1;
            h[1] = unsigned(query);
            h[2] = unsigned(head);
            h[3] = unsigned(length);
            h[4] = __ppu_read_clock();
            h[5] = unsigned(tiles);
            h[6] = unsigned(Threads / 32);
            h[7] = unsigned(staged) | (unsigned(next.q != nullptr) << 1) |
                   (unsigned(FLASHMLA_TRACE_MASK & 0xff) << 8) |
                   (unsigned(FLASHMLA_TRACE & 0xf) << 16);
        }
    }
#endif

    const bool async_ids = (reinterpret_cast<uintptr_t>(ids) & 7u) == 0;
    if (!staged) {
        stage_query<BM, Threads>(s.q, q + int64_t(query) * qstride_t + int64_t(head) * qstride_h,
                                 qstride_h, active, tid);
        if (async_ids)
            stage_indices<Threads>(s.idx, ids, width, tid);
        cp_async_fence();
        cp_async_wait<0>();
        __ppu_barrier_sync(0, Threads, 15u);
    }
    prepare_indices<Threads>(s.idx, async_ids ? s.idx : ids, width, length, kvrows, tid);
    __ppu_barrier_sync(0, Threads, 15u);
#if FLASHMLA_TRACE
    trace_detail::mark_row<1, 1, trace::PassMacro>(wbase);
#endif
    if (COOP_UNIF(tid < G)) {
        produce<BM, Prefix, KSlots, GatherLanes>(s, kv, kvrows, tiles, scale, gt, tr, staged);
        __ppu_barrier_sync(0, Threads, 15u);
        if (gt < active) {
            if (maxima)
                maxima[gt] = s.max[gt];
            if (lse)
                store_lse(lse, query, head + gt, heads, lse_queries,
                    s.sum[gt] > 0 ? s.max[gt] + log2f(s.sum[gt] / 448.f) : -INFINITY);
        }
    } else {
        consume<BM, GatherLanes>(s, out, sink, kv, kvrows, tiles, outscale, active, gt, tr, next);
    }
}

template <int BM, int Prefix, int KSlots, int GatherLanes>
__global__ __launch_bounds__(512, 1) void attention_kernel(const F8 *q, const F8 *kv,
    const int *ids, cutlass::bfloat16_t *out, float *maxima, float *lse, const float *sink,
    const int *lengths, float scale, float outscale, int width, int kvrows, int heads,
    int qstride_t, int qstride_h, int lse_queries, int queries) {
    extern __shared__ __align__(4096) char n128_bytes[];
    auto state = shared_state<BM, Prefix>(n128_bytes);
    const int groups = (heads + BM - 1) / BM;
    const int tasks = queries * groups;
    auto query_for = [&](int task) {
        const int ordinal = task / groups;
        return FLASHMLA_REVERSE_QUERIES ? queries - 1 - ordinal : ordinal;
    };
    auto length_for = [&](int query) {
        return COOP_UNIF(max(0, min(width, lengths ? lengths[query] : width)));
    };
    int task = int(blockIdx.x);
    int stride = 2 * (int(gridDim.x) - int(blockIdx.x)) - 1;
    bool staged = false;
    while (true) {
        const int query = query_for(task), group = task % groups;
        const int length = length_for(query);
        const int tiles = max(1, (length + BN - 1) / BN);
        const int successor = task + stride;
        const unsigned wave = unsigned(task / gridDim.x);
        unsigned *tr = trace_detail::cta_base(wave);
#if FLASHMLA_TRACE
        unsigned *__restrict__ wbase = trace_detail::warp_base(tr);
        if (wave == 0)
            trace_detail::write_anchor(wbase);
#endif
        NextTask next{};
        if (successor < tasks && tiles >= 2 && !(reinterpret_cast<uintptr_t>(ids) & 7u)) {
            const int next_query = query_for(successor);
            next.q = q + int64_t(next_query) * qstride_t + int64_t(successor % groups) * BM * qstride_h;
            next.ids = ids + int64_t(next_query) * width;
            next.stride = qstride_h;
            next.length = length_for(next_query);
            next.origin = state.kv_slot(tiles - 3);
        }
        run_task<BM, Prefix, KSlots, GatherLanes>(q, kv, ids, out, maxima, lse, sink,
            scale, outscale, width, kvrows, heads, qstride_t, qstride_h, lse_queries, query, group * BM,
            length, tiles, state, staged, next, tr);
#if FLASHMLA_TRACE
        unsigned *__restrict__ end_ptr =
            wbase ? (wbase + (trace::MaxTiles + 1) * trace::Events) : nullptr;
        trace_detail::mark_row<3, 1, trace::PassMacro>(end_ptr);
        if (successor >= tasks)
            trace_detail::write_anchor(end_ptr);
#endif
        if (successor >= tasks)
            break;
        __ppu_barrier_sync(0, Threads, 15u);
        task = successor;
        stride = 2 * int(gridDim.x) - stride;
        staged = next.q != nullptr;
        state.origin = next.origin;
        state.q = state.k + state.origin * BN * D;
    }
}

template <int BM, int Prefix, int KSlots, int GatherLanes>
void launch_ws_n128(const AttentionParams &params) {
    constexpr int Smem = smem_bytes<BM, Prefix>();
    auto kernel = attention_kernel<BM, Prefix, KSlots, GatherLanes>;
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Smem);
    const int blocks = std::max(1, params.compute_units);
    kernel<<<dim3(blocks), Threads, Smem, params.stream>>>(
        static_cast<const F8 *>(params.q), static_cast<const F8 *>(params.kv), params.idx,
        static_cast<cutlass::bfloat16_t *>(params.out), params.maxima, params.lse, params.sink,
        params.lengths, params.scale, params.os, params.width, params.kvrows, params.heads,
        params.qst, params.qsh, params.lse_queries, params.queries);
}

} // namespace flashmla::sparse_native_fp8::ws_n128

#endif // __HGGCCC__
