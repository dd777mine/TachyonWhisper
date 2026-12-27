// RDNA1-specific overrides on top of the RDNA2 MMQ config table.
// Rationale: RDNA1 has no native dp4a; the Q5_0 MMQ kernel is instruction-bound.
// Changing threads/occupancy/I changes accumulator count and register pressure.
static constexpr __host__ __device__ ggml_cuda_mmq_config ggml_cuda_mmq_get_config_rdna1(ggml_type type, int J, bool fallback) {
    if (type == GGML_TYPE_Q5_0 && J == 64) {
        return ggml_cuda_mmq_config(GGML_TYPE_Q5_0, 256, 3, 64, J,
            GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0, MMQ_ITER_K, false, fallback);
    }
    return ggml_cuda_mmq_get_config_rdna2(type, J, fallback);
}
