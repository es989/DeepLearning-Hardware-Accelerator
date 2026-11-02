#ifndef DLHA_COMMON_H
#define DLHA_COMMON_H

/* Return codes and the DLL export macro shared by all modules. */

#define DLHA_OK          0
#define DLHA_ERR_ARG    (-1)
#define DLHA_ERR_NUMERIC (-2)

#if defined(_WIN32) && defined(DLHA_BUILD_DLL)
#define DLHA_API __declspec(dllexport)
#else
#define DLHA_API
#endif

#endif /* DLHA_COMMON_H */
