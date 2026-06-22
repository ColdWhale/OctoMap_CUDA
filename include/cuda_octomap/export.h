#pragma once

#if defined(_WIN32)
#if defined(CUDA_OCTOMAP_BUILD_SHARED)
#define CUDA_OCTOMAP_API __declspec(dllexport)
#else
#define CUDA_OCTOMAP_API __declspec(dllimport)
#endif
#else
#define CUDA_OCTOMAP_API __attribute__((visibility("default")))
#endif
