#pragma once
/* Independently negotiated dense operations. */
enum { GPU_OP_ATTENTION=1, GPU_OP_CONV=2, GPU_OP_FFN=4, GPU_OP_FP16=8, GPU_OP_ALL=15 };
