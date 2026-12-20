// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Peer-to-peer pipeline-parallel stage handoff over IPC-mapped peer memory.
//
// The pipeline stage boundary is a one-way producer -> consumer transfer, not a
// collective: stage 0 publishes its intermediate hidden states, stage 1 pulls
// them directly into the persistent buffer its forward graph reads, and the
// last stage publishes sampled/draft tokens that stage 0 pulls before the next
// decode step. Keeping the payload in a small pre-registered ping-pong ring
// avoids the gloo metadata round-trip, the RCCL point-to-point setup and the
// receiver-side TP all-gather that the generic tensor-dict path pays every step
// on gfx906.
//
// Fabric rules (same ones the pull all-reduce learned on this PCIe mesh):
//   * a peer only ever writes its own memory; consumers read it across the link;
//   * both the payload ring and the polled sequence words are allocated
//     uncached (a cached peer allocation read back zeros across this link on
//     8xMI50, even after a system-scope release);
//   * the producer publishes after __threadfence_system() with a system-scope
//     release store, and the consumer acquire-polls the peer's sequence word.
// See docs/gfx906/glm53-flash.md and csrc/custom_all_reduce.cuh.

#include "torch_utils.h"

#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/device.h>
#include <torch/csrc/stable/macros.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>

#include <cstdint>

#include "custom_collective_common.cuh"

using fptr_t = int64_t;

namespace {

__device__ __forceinline__ bool pp_seq_reached(uint32_t got, uint32_t want) {
  return static_cast<int32_t>(got - want) >= 0;
}

__device__ __forceinline__ void pp_wait_seq(const uint32_t* peer_seq,
                                            uint32_t want) {
  while (!pp_seq_reached(vllm::pull_poll(peer_seq), want)) {
  }
}

__device__ __forceinline__ void pp_publish_seq(uint32_t* seq_ptr,
                                               uint32_t seq) {
  __threadfence_system();
  vllm::pull_publish(seq_ptr, seq);
}

// Copy nbytes between two local device buffers with a strided block.
// Uses 16-byte transfers when both addresses and the length allow it.
__device__ __forceinline__ void pp_copy_local(const char* __restrict__ src,
                                              char* __restrict__ dst,
                                              uint64_t nbytes) {
  const uint64_t tid = threadIdx.x;
  const uint64_t nt = blockDim.x;
  if (nbytes == 0) {
    return;
  }
  if ((((reinterpret_cast<uintptr_t>(src)) |
        (reinterpret_cast<uintptr_t>(dst)) |
        nbytes) &
       15) == 0) {
    const uint4* __restrict__ s16 = reinterpret_cast<const uint4*>(src);
    uint4* __restrict__ d16 = reinterpret_cast<uint4*>(dst);
    const uint64_t n16 = nbytes >> 4;
    for (uint64_t i = tid; i < n16; i += nt) {
      d16[i] = s16[i];
    }
    return;
  }
  for (uint64_t i = tid; i < nbytes; i += nt) {
    dst[i] = src[i];
  }
}

// Copy a region from a (possibly remote) peer buffer into a local buffer.
// Four-byte granularity is enough for the token/draft payloads (int64/int32
// tensors); handles any trailing bytes exactly.
__device__ __forceinline__ void pp_copy_region(const char* __restrict__ src,
                                               char* __restrict__ dst,
                                               uint64_t nbytes) {
  const uint64_t tid = threadIdx.x;
  const uint64_t nt = blockDim.x;
  const uint64_t n4 = nbytes >> 2;
  const uint32_t* __restrict__ s32 = reinterpret_cast<const uint32_t*>(src);
  uint32_t* __restrict__ d32 = reinterpret_cast<uint32_t*>(dst);
  for (uint64_t i = tid; i < n4; i += nt) {
    d32[i] = s32[i];
  }
  for (uint64_t i = (n4 << 2) + tid; i < nbytes; i += nt) {
    dst[i] = src[i];
  }
}

// ---------- forward: stage 0 -> stage 1 hidden states ----------

__global__ void __launch_bounds__(512) pp_publish_forward_kernel(
    const char* __restrict__ src, char* __restrict__ dst,
    uint32_t* __restrict__ seq_ptr, uint64_t nbytes, uint32_t seq) {
  pp_copy_local(src, dst, nbytes);
  __syncthreads();
  if (threadIdx.x == 0) {
    pp_publish_seq(seq_ptr, seq);
  }
}

__global__ void __launch_bounds__(512) pp_pull_forward_kernel(
    const char* __restrict__ src, char* __restrict__ dst,
    const uint32_t* __restrict__ peer_seq, uint64_t nbytes, uint32_t want) {
  if (threadIdx.x == 0) {
    pp_wait_seq(peer_seq, want);
  }
  __syncthreads();
  const uint64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t nt = static_cast<uint64_t>(gridDim.x) * blockDim.x;
  if (nbytes == 0) {
    return;
  }
  if ((((reinterpret_cast<uintptr_t>(src)) |
        (reinterpret_cast<uintptr_t>(dst)) |
        nbytes) &
       15) == 0) {
    const uint4* __restrict__ s16 = reinterpret_cast<const uint4*>(src);
    uint4* __restrict__ d16 = reinterpret_cast<uint4*>(dst);
    const uint64_t n16 = nbytes >> 4;
    for (uint64_t i = tid; i < n16; i += nt) {
      d16[i] = s16[i];
    }
    return;
  }
  for (uint64_t i = tid; i < nbytes; i += nt) {
    dst[i] = src[i];
  }
}

// ---------- reverse: last stage -> first stage sampled/draft tokens ----------

__global__ void __launch_bounds__(256) pp_publish_reverse_kernel(
    const char* __restrict__ s0, uint64_t n0, const char* __restrict__ s1,
    uint64_t n1, const char* __restrict__ s2, uint64_t n2,
    const char* __restrict__ s3, uint64_t n3, char* __restrict__ dst,
    uint32_t* __restrict__ seq_ptr, uint32_t seq) {
  const uint64_t tid = threadIdx.x;
  const uint64_t nt = blockDim.x;
  // Every region is copied with the same thread mapping; the 4-byte region
  // copy is tiny (at most a few hundred bytes).
  auto copy_at = [&](const char* src, uint64_t nbytes, uint64_t off) {
    const uint64_t n4 = nbytes >> 2;
    const uint32_t* __restrict__ s32 =
        reinterpret_cast<const uint32_t*>(src);
    uint32_t* __restrict__ d32 =
        reinterpret_cast<uint32_t*>(dst + off);
    for (uint64_t i = tid; i < n4; i += nt) {
      d32[i] = s32[i];
    }
    for (uint64_t i = (n4 << 2) + tid; i < nbytes; i += nt) {
      dst[off + i] = src[i];
    }
  };
  copy_at(s0, n0, 0);
  copy_at(s1, n1, n0);
  copy_at(s2, n2, n0 + n1);
  copy_at(s3, n3, n0 + n1 + n2);
  __syncthreads();
  if (threadIdx.x == 0) {
    pp_publish_seq(seq_ptr, seq);
  }
}

__global__ void __launch_bounds__(256) pp_pull_reverse_kernel(
    const char* __restrict__ src, const uint32_t* __restrict__ peer_seq,
    uint64_t n0, uint64_t n1, uint64_t n2, uint64_t n3, char* __restrict__ d0,
    char* __restrict__ d1, char* __restrict__ d2, char* __restrict__ d3,
    uint32_t want) {
  if (threadIdx.x == 0) {
    pp_wait_seq(peer_seq, want);
  }
  __syncthreads();
  const uint64_t tid = threadIdx.x;
  const uint64_t nt = blockDim.x;
  auto copy_to = [&](char* dst, uint64_t nbytes, uint64_t off) {
    const uint64_t n4 = nbytes >> 2;
    const uint32_t* __restrict__ s32 =
        reinterpret_cast<const uint32_t*>(src + off);
    uint32_t* __restrict__ d32 = reinterpret_cast<uint32_t*>(dst);
    for (uint64_t i = tid; i < n4; i += nt) {
      d32[i] = s32[i];
    }
    for (uint64_t i = (n4 << 2) + tid; i < nbytes; i += nt) {
      dst[i] = src[off + i];
    }
  };
  copy_to(d0, n0, 0);
  copy_to(d1, n1, n0);
  copy_to(d2, n2, n0 + n1);
  copy_to(d3, n3, n0 + n1 + n2);
}

inline uint64_t tensor_nbytes(const torch::stable::Tensor& t) {
  return static_cast<uint64_t>(t.numel()) *
         static_cast<uint64_t>(t.element_size());
}

void check_contiguous_cuda(const torch::stable::Tensor& t, const char* name) {
  STD_TORCH_CHECK(t.device().is_cuda(), name, " must be a CUDA tensor");
  STD_TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

}  // namespace

void pp_handoff_publish_forward(fptr_t dst_ptr, fptr_t sig_ptr, int64_t seq,
                                torch::stable::Tensor& src) {
  check_contiguous_cuda(src, "src");
  const int device_index = src.get_device_index();
  const torch::stable::accelerator::DeviceGuard device_guard(device_index);
  const cudaStream_t stream = get_current_cuda_stream(device_index);
  const uint64_t nbytes = tensor_nbytes(src);
  STD_TORCH_CHECK(nbytes < (1ULL << 32), "payload too large");
  pp_publish_forward_kernel<<<1, 512, 0, stream>>>(
      reinterpret_cast<const char*>(src.const_data_ptr()),
      reinterpret_cast<char*>(dst_ptr), reinterpret_cast<uint32_t*>(sig_ptr),
      nbytes, static_cast<uint32_t>(seq));
  STD_CUDA_KERNEL_LAUNCH_CHECK();
}

void pp_handoff_pull_forward(fptr_t src_ptr, fptr_t sig_ptr, int64_t seq,
                             torch::stable::Tensor& dst) {
  check_contiguous_cuda(dst, "dst");
  const int device_index = dst.get_device_index();
  const torch::stable::accelerator::DeviceGuard device_guard(device_index);
  const cudaStream_t stream = get_current_cuda_stream(device_index);
  const uint64_t nbytes = tensor_nbytes(dst);
  STD_TORCH_CHECK(nbytes < (1ULL << 32), "payload too large");
  const int raw_blocks = static_cast<int>((nbytes + 32767) / 32768);
  const int nblocks = raw_blocks < 1 ? 1 : (raw_blocks > 8 ? 8 : raw_blocks);
  pp_pull_forward_kernel<<<nblocks, 512, 0, stream>>>(
      reinterpret_cast<const char*>(src_ptr),
      reinterpret_cast<char*>(dst.mutable_data_ptr()),
      reinterpret_cast<const uint32_t*>(sig_ptr), nbytes,
      static_cast<uint32_t>(seq));
  STD_CUDA_KERNEL_LAUNCH_CHECK();
}

void pp_handoff_publish_reverse(fptr_t dst_ptr, fptr_t sig_ptr, int64_t seq,
                                torch::stable::Tensor& sampled,
                                torch::stable::Tensor& num_sampled,
                                torch::stable::Tensor& num_rejected,
                                torch::stable::Tensor& draft) {
  check_contiguous_cuda(sampled, "sampled");
  check_contiguous_cuda(num_sampled, "num_sampled");
  check_contiguous_cuda(num_rejected, "num_rejected");
  check_contiguous_cuda(draft, "draft");
  const int device_index = sampled.get_device_index();
  const torch::stable::accelerator::DeviceGuard device_guard(device_index);
  const cudaStream_t stream = get_current_cuda_stream(device_index);
  pp_publish_reverse_kernel<<<1, 256, 0, stream>>>(
      reinterpret_cast<const char*>(sampled.const_data_ptr()),
      tensor_nbytes(sampled),
      reinterpret_cast<const char*>(num_sampled.const_data_ptr()),
      tensor_nbytes(num_sampled),
      reinterpret_cast<const char*>(num_rejected.const_data_ptr()),
      tensor_nbytes(num_rejected),
      reinterpret_cast<const char*>(draft.const_data_ptr()), tensor_nbytes(draft),
      reinterpret_cast<char*>(dst_ptr), reinterpret_cast<uint32_t*>(sig_ptr),
      static_cast<uint32_t>(seq));
  STD_CUDA_KERNEL_LAUNCH_CHECK();
}

void pp_handoff_pull_reverse(fptr_t src_ptr, fptr_t sig_ptr, int64_t seq,
                             torch::stable::Tensor& sampled,
                             torch::stable::Tensor& num_sampled,
                             torch::stable::Tensor& num_rejected,
                             torch::stable::Tensor& draft) {
  check_contiguous_cuda(sampled, "sampled");
  check_contiguous_cuda(num_sampled, "num_sampled");
  check_contiguous_cuda(num_rejected, "num_rejected");
  check_contiguous_cuda(draft, "draft");
  const int device_index = sampled.get_device_index();
  const torch::stable::accelerator::DeviceGuard device_guard(device_index);
  const cudaStream_t stream = get_current_cuda_stream(device_index);
  pp_pull_reverse_kernel<<<1, 256, 0, stream>>>(
      reinterpret_cast<const char*>(src_ptr),
      reinterpret_cast<const uint32_t*>(sig_ptr), tensor_nbytes(sampled),
      tensor_nbytes(num_sampled), tensor_nbytes(num_rejected),
      tensor_nbytes(draft),
      reinterpret_cast<char*>(sampled.mutable_data_ptr()),
      reinterpret_cast<char*>(num_sampled.mutable_data_ptr()),
      reinterpret_cast<char*>(num_rejected.mutable_data_ptr()),
      reinterpret_cast<char*>(draft.mutable_data_ptr()),
      static_cast<uint32_t>(seq));
  STD_CUDA_KERNEL_LAUNCH_CHECK();
}
