#include "runtime/public/gpu_helper.h"
int gpu_helper_child(int argc, char *const argv[]) {
    return runtime_gpu_helper_child(argc, argv);
}
