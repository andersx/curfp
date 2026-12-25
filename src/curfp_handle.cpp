#include <stdlib.h>
#include "curfp_internal.h"

curfpStatus_t curfpCreate(curfpHandle_t *handle)
{
    if (!handle) return CURFP_STATUS_INVALID_VALUE;

    curfpContext *ctx = (curfpContext *)malloc(sizeof(curfpContext));
    if (!ctx) return CURFP_STATUS_ALLOC_FAILED;

    cublasStatus_t cs = cublasCreate(&ctx->cublas);
    if (cs != CUBLAS_STATUS_SUCCESS) {
        free(ctx);
        return from_cublas_status(cs);
    }

    cusolverStatus_t ss = cusolverDnCreate(&ctx->cusolver);
    if (ss != CUSOLVER_STATUS_SUCCESS) {
        cublasDestroy(ctx->cublas);
        free(ctx);
        return from_cusolver_status(ss);
    }

    ctx->oz_cache = NULL;
    ctx->oz_mantissa_bits = 0;
    *handle = ctx;
    return CURFP_STATUS_SUCCESS;
}

curfpStatus_t curfpDestroy(curfpHandle_t handle)
{
    CURFP_CHECK_HANDLE(handle);
    curfp_oz_cache_free(handle->oz_cache);
    cublasDestroy(handle->cublas);
    cusolverDnDestroy(handle->cusolver);
    free(handle);
    return CURFP_STATUS_SUCCESS;
}

curfpStatus_t curfpSetStream(curfpHandle_t handle, cudaStream_t stream)
{
    CURFP_CHECK_HANDLE(handle);
    CURFP_CHECK_CUBLAS(cublasSetStream(handle->cublas, stream));
    CURFP_CHECK_CUSOLVER(cusolverDnSetStream(handle->cusolver, stream));
    return CURFP_STATUS_SUCCESS;
}

curfpStatus_t curfpGetStream(curfpHandle_t handle, cudaStream_t *stream)
{
    CURFP_CHECK_HANDLE(handle);
    if (!stream) return CURFP_STATUS_INVALID_VALUE;
    CURFP_CHECK_CUBLAS(cublasGetStream(handle->cublas, stream));
    return CURFP_STATUS_SUCCESS;
}

curfpStatus_t curfpSetEmulationMode(curfpHandle_t handle, int enable, int eager, int mantissa_bits)
{
    CURFP_CHECK_HANDLE(handle);
    if (enable) {
        CURFP_CHECK_CUBLAS(cublasSetMathMode(handle->cublas, CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH));
        CURFP_CHECK_CUBLAS(cublasSetEmulationStrategy(
            handle->cublas, eager ? CUBLAS_EMULATION_STRATEGY_EAGER : CUBLAS_EMULATION_STRATEGY_PERFORMANT));
        CURFP_CHECK_CUSOLVER(cusolverDnSetMathMode(handle->cusolver, CUSOLVER_FP64_EMULATED_FIXEDPOINT_MATH));
        CURFP_CHECK_CUSOLVER(cusolverDnSetEmulationStrategy(
            handle->cusolver, eager ? CUDA_EMULATION_STRATEGY_EAGER : CUDA_EMULATION_STRATEGY_PERFORMANT));
        if (mantissa_bits > 0) {
            CURFP_CHECK_CUBLAS(cublasSetFixedPointEmulationMantissaControl(
                handle->cublas, CUDA_EMULATION_MANTISSA_CONTROL_FIXED));
            CURFP_CHECK_CUBLAS(cublasSetFixedPointEmulationMaxMantissaBitCount(handle->cublas, mantissa_bits));
            CURFP_CHECK_CUSOLVER(cusolverDnSetFixedPointEmulationMantissaControl(
                handle->cusolver, CUDA_EMULATION_MANTISSA_CONTROL_FIXED));
            CURFP_CHECK_CUSOLVER(cusolverDnSetFixedPointEmulationMaxMantissaBitCount(handle->cusolver, mantissa_bits));
        } else {
            CURFP_CHECK_CUBLAS(cublasSetFixedPointEmulationMantissaControl(
                handle->cublas, CUDA_EMULATION_MANTISSA_CONTROL_DYNAMIC));
            CURFP_CHECK_CUSOLVER(cusolverDnSetFixedPointEmulationMantissaControl(
                handle->cusolver, CUDA_EMULATION_MANTISSA_CONTROL_DYNAMIC));
        }
    } else {
        CURFP_CHECK_CUBLAS(cublasSetMathMode(handle->cublas, CUBLAS_DEFAULT_MATH));
        CURFP_CHECK_CUSOLVER(cusolverDnSetMathMode(handle->cusolver, CUSOLVER_DEFAULT_MATH));
    }
    return CURFP_STATUS_SUCCESS;
}
