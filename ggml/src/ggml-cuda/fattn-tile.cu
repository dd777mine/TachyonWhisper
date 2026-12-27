#include "common.cuh"
#include "fattn-tile.cuh"

void ggml_cuda_flash_attn_ext_tile(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    switch (K->ne[0]) {
#ifndef GGML_CUDA_WHISPER_SLIM
        case  40: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case< 40,  40>(ctx, dst);
        } break;
#endif // GGML_CUDA_WHISPER_SLIM
        case  64: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case< 64,  64>(ctx, dst);
        } break;
#ifndef GGML_CUDA_WHISPER_SLIM
        case  72: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case< 72,  72>(ctx, dst);
        } break;
#endif // GGML_CUDA_WHISPER_SLIM
#ifndef GGML_CUDA_WHISPER_SLIM
        case  80: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case< 80,  80>(ctx, dst);
        } break;
#endif // GGML_CUDA_WHISPER_SLIM
#ifndef GGML_CUDA_WHISPER_SLIM
        case  96: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case< 96,  96>(ctx, dst);
        } break;
#endif // GGML_CUDA_WHISPER_SLIM
#ifndef GGML_CUDA_WHISPER_SLIM
        case 112: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case<112, 112>(ctx, dst);
        } break;
#endif // GGML_CUDA_WHISPER_SLIM
        case 128: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case<128, 128>(ctx, dst);
        } break;
#ifndef GGML_CUDA_WHISPER_SLIM
        case 192: {
            GGML_ASSERT(V->ne[0] == 128);
            ggml_cuda_flash_attn_ext_tile_case<192, 128>(ctx, dst);
        } break;
#endif // GGML_CUDA_WHISPER_SLIM
#ifndef GGML_CUDA_WHISPER_SLIM
        case 256: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case<256, 256>(ctx, dst);
        } break;
#endif // GGML_CUDA_WHISPER_SLIM
#ifndef GGML_CUDA_WHISPER_SLIM
        case 320: {
            GGML_ASSERT(V->ne[0] == 256);
            ggml_cuda_flash_attn_ext_tile_case<320, 256>(ctx, dst);
        } break;
#endif // GGML_CUDA_WHISPER_SLIM
#ifndef GGML_CUDA_WHISPER_SLIM
        case 512: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case<512, 512>(ctx, dst);
        } break;
#endif // GGML_CUDA_WHISPER_SLIM
#ifndef GGML_CUDA_WHISPER_SLIM
        case 576: {
            GGML_ASSERT(V->ne[0] == 512);
            ggml_cuda_flash_attn_ext_tile_case<576, 512>(ctx, dst);
        } break;
#endif // GGML_CUDA_WHISPER_SLIM
        default: {
            GGML_ABORT("Unsupported head size");
        } break;
    }
}
