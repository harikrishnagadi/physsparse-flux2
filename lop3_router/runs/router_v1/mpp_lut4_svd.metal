
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
#include <metal_tensor>
using namespace metal;
using namespace mpp::tensor_ops;

// Fused 4-bit Codebook-LUT (per-layer trained 16-entry half LUT) + Rank-R FP16 SVD GEMM
// Tile: 64x64x64, 4 SIMD groups (128 threads), 8 KiB threadgroup B tile (high M2 occupancy!)
kernel void mpp_lut4_svd_64x64x64(
    device half *Y               [[buffer(0)]],
    device half *X               [[buffer(1)]], // [M_pad, K], M_pad multiple of 64
    device const uchar *QW       [[buffer(2)]], // [N, K/2] packed nibbles
    device const half *Scales    [[buffer(3)]], // [N, K/gs]
    device const half *LUT       [[buffer(4)]], // [16] trained per-layer codebook
    device half *Z               [[buffer(5)]], // [M_pad, R]
    device half *L1              [[buffer(6)]], // [N, R]
    constant uint *dims          [[buffer(7)]], // [M_pad, N, K, R, gshift]
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]) {
    constexpr uint BM = 64, BN = 64, BK = 64;
    threadgroup half Bs[BN * BK];
    threadgroup half sLUT[16];
    if (tid < 16) sLUT[tid] = LUT[tid];

    uint M = dims[0], N = dims[1], K = dims[2], R = dims[3], gshift = dims[4];
    uint tg_m = tgid.x * BM;
    uint tg_n = tgid.y * BN;
    uint r0 = tid >> 3;
    uint c8 = (tid & 7u) * 8u;
    uint c_byte = (tid & 7u) * 4u;
    uint Kh = K >> 1, ng = K >> gshift;

    auto a_full = tensor<device half, dextents<int, 2>, tensor_inline>(X, dextents<int, 2>(K, M));
    auto b_tile = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(Bs, extents<int, BK, BN>());

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto l0 = a_full.slice<BK, BM>(0, tg_m);
    auto acc = mm.get_destination_cooperative_tensor<decltype(l0), decltype(b_tile), float>();
    #pragma unroll
    for (uint i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kb = 0; kb < K; kb += BK) {
        uint g_idx = kb >> gshift;
        uint k_byte = (kb >> 1) + c_byte;
        #pragma unroll
        for (uint step = 0; step < 4; ++step) {
            uint row = r0 + step * 16;
            uint gn = tg_n + row;
            threadgroup half4 *bd = (threadgroup half4 *)(Bs + row * BK + c8);
            if (gn < N) {
                half s = Scales[(ulong)gn * ng + g_idx];
                uchar4 b = *(device const uchar4 *)(QW + (ulong)gn * Kh + k_byte);
                bd[0] = half4(sLUT[b.x & 0xFu], sLUT[b.x >> 4], sLUT[b.y & 0xFu], sLUT[b.y >> 4]) * s;
                bd[1] = half4(sLUT[b.z & 0xFu], sLUT[b.z >> 4], sLUT[b.w & 0xFu], sLUT[b.w >> 4]) * s;
            } else {
                bd[0] = half4(0); bd[1] = half4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto left = a_full.slice<BK, BM>(kb, tg_m);
        mm.run(left, b_tile, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (R > 0) {
        constexpr auto desc_lr = matmul2d_descriptor(BM, BN, 32, false, true, false,
                                                     matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc_lr, execution_simdgroups<4>> mm_lr;
        auto z_full  = tensor<device half, dextents<int, 2>, tensor_inline>(Z, dextents<int, 2>(R, M));
        auto l1_full = tensor<device half, dextents<int, 2>, tensor_inline>(L1, dextents<int, 2>(R, N));
        for (uint rb = 0; rb < R; rb += 32) {
            auto zl  = z_full.slice<32, BM>(rb, tg_m);
            auto l1r = l1_full.slice<32, BN>(rb, tg_n);
            mm_lr.run(zl, l1r, acc);
        }
    }

    auto acc_h = mm.get_destination_cooperative_tensor<decltype(l0), decltype(b_tile), half>();
    #pragma unroll
    for (uint i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc_h[i] = half(acc[i]);

    auto y_full = tensor<device half, dextents<int, 2>, tensor_inline>(Y, dextents<int, 2>(N, M));
    auto y_tile = y_full.slice(tg_n, tg_m);
    acc_h.store(y_tile);
}
