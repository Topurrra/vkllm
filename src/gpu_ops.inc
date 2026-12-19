/* Shared, synchronous operation context. One owner, one command buffer.
   Inputs and results in a submission can stay resident across operations.
   Only the named host ranges are transferred. No aliases to the model graph. */
#include "gpu_projection_args.h"
static Buf *op_work(Gpu *g) { return g->uma ? &g->op_io : &g->op_work_buf; }

static int op_reserve(Gpu *g, GpuMemoryRole role, Buf *b, VkDeviceSize size, int host) {
    if (size <= b->size) return 0;
    buf_free(g,b);
    return buf_create(g,role,b,size,host);
}

static VkDeviceSize op_peak(const Buf *b,VkDeviceSize bytes) {
    return b->size>bytes ? b->size : bytes;
}

static int op_finite(const float *p,size_t n) {
    if (!p) return 0;
    for (size_t i=0;i<n;++i) if (!isfinite(p[i])) return 0;
    return 1;
}

/* Optional raw packed half is legal only for the half-arithmetic pipeline.
   The model map outlives this context. Mutable callers invalidate the key. */
static int op_prepare(Gpu *g,int pl,VkDeviceSize io_bytes,const void *weights,size_t elements,
                      int half,int immutable,GpuOpCancel cancel,void *ctx,char *err,int errn) {
    if (!g || !g->op_private || g->nl_rows || g->op_failed || g->op_in_flight ||
        pl<0 || pl>=PL_COUNT || !io_bytes || (io_bytes&3) || !!weights!=!!elements)
        return op_error(err,errn,-1,"invalid or unavailable operation context");
    if (!g->pipe[pl] || io_bytes>(512ull<<20) || elements>(64u<<20))
        return op_error(err,errn,1,"operation unavailable or outside workspace bounds");
    int packed=pl==PL_HALF_MM;
    if (packed && (!half || (elements&1))) return 1;
    int format=packed ? 2 : !!half;
    VkDeviceSize wb=(VkDeviceSize)elements*(packed ? 2 : 4);
    VkDeviceSize stage=wb<(8u<<20) ? wb : (8u<<20);
    VkDeviceSize peak=op_peak(&g->op_weights,wb)+op_peak(&g->op_io,io_bytes);
    if (!g->uma) peak+=op_peak(&g->op_work_buf,io_bytes)+op_peak(&g->op_upload,stage);
    if (peak>gpu_usable_bytes(g)) return op_error(err,errn,1,"operation exceeds GPU budget");
    if (wb>g->op_weights.size) g->op_weight_key=NULL;
    if (op_reserve(g,GPU_MEM_OP_WEIGHTS,&g->op_weights,wb,g->uma ? 1 : 0) ||
        op_reserve(g,GPU_MEM_IO,&g->op_io,io_bytes,2) ||
        (!g->uma && (op_reserve(g,GPU_MEM_WORKSPACE,&g->op_work_buf,io_bytes,0) ||
                     op_reserve(g,GPU_MEM_STAGING,&g->op_upload,stage,1))))
        return op_error(err,errn,gpu_failed(g)?-1:1,"operation buffer allocation failed");
    if (!wb || (immutable && weights==g->op_weight_key && elements==g->op_weight_count &&
                format==g->op_weight_format)) return 0;
    g->op_weight_key=NULL;
    if (half) {
        const uint16_t *src=(const uint16_t *)weights;
        for (size_t i=0;i<elements;++i)
            if ((src[i]&0x7c00u)==0x7c00u) return op_error(err,errn,-1,"non-finite half weight");
    } else if (!op_finite((const float *)weights,elements))
        return op_error(err,errn,-1,"non-finite operation weight");
    if (g->traffic) g->upload_requested+=wb;
    for (VkDeviceSize offset=0;offset<wb;offset+=stage) {
        if (cancel && cancel(ctx)) return op_error(err,errn,-1,"weight upload cancelled");
        VkDeviceSize bytes=wb-offset<stage ? wb-offset : stage;
        uint8_t *dst=g->uma ? g->op_weights.map+offset : g->op_upload.map;
        if (half && !packed) {
            const uint16_t *src=(const uint16_t *)weights+offset/4;
            for (size_t j=0;j<bytes/4;++j) ((float *)dst)[j]=f16_to_f32(src[j]);
        } else memcpy(dst,(const uint8_t *)weights+offset,(size_t)bytes);
        if (!g->uma) {
            VkResult vr=probe_begin(g);
            if (vr==VK_SUCCESS) {
                VkBufferCopy copy={0,offset,bytes};
                record_buffer_copy(g,&g->evidence.staged_recorded,g->op_upload.buf,g->op_weights.buf,1,&copy);
                vr=op_finish(g);
            }
            if (vr!=VK_SUCCESS) {
                op_submit_error(g,"weight upload",vr,err,errn);
                return -1;
            }
        }
    }
    g->op_weight_count=elements;
    g->op_weight_format=format;
    if (immutable) g->op_weight_key=weights;
    return 0;
}

static int op_begin(Gpu *g,VkDeviceSize upload,char *err,int errn) {
    if (upload>g->op_io.size || upload>op_work(g)->size || (upload&3) || g->op_failed)
        return op_error(err,errn,-1,"invalid operation upload");
    VkResult vr=probe_begin(g);
    if (vr!=VK_SUCCESS) {
        op_submit_error(g,"operation begin",vr,err,errn);
        return -1;
    }
    if (!g->uma && upload) {
        VkBufferCopy copy={0,0,upload};
        record_io_copy(g,1,g->op_io.buf,g->op_work_buf.buf,1,&copy);
    }
    barrier(g);
    return 0;
}

static int op_end(Gpu *g,VkDeviceSize offset,VkDeviceSize bytes,char *err,int errn) {
    if (offset>g->op_io.size || offset>op_work(g)->size || bytes>g->op_io.size-offset ||
        bytes>op_work(g)->size-offset || ((offset|bytes)&3)) {
        g->op_failed=1;
        return op_error(err,errn,-1,"invalid operation readback");
    }
    if (bytes) {
        if (!g->uma) {
            VkBufferCopy copy={offset,offset,bytes};
            record_io_copy(g,0,g->op_work_buf.buf,g->op_io.buf,1,&copy);
        }
        VkMemoryBarrier mb={VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT|VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(g->cmd,VK_PIPELINE_STAGE_TRANSFER_BIT|VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT,0,1,&mb,0,NULL,0,NULL);
    }
    VkResult vr=op_finish(g);
    if (vr==VK_SUCCESS) return 0;
    op_submit_error(g,"operation submit",vr,err,errn);
    return -1;
}

static void op_mm(Gpu *g,Addr x,Addr y,int rows,int in,int out) {
    PcMM p={g->op_weights.addr,0,x,y,0,0,WT_F32,out,in,rows,in,out,1,0};
    dispatch(g,PL_MM,&p,sizeof p,(out+7)/8,(rows+7)/8);
}

int gpu_project(Gpu *g,const void *w,int half,int immutable,const float *x,float *y,
                int rows,int in,int out,int packed,GpuOpCancel cancel,void *ctx,char *err,int errn) {
    if (projection_arguments(w,half,immutable,x,y,rows,in,out,packed,cancel,ctx,err,errn)) return -1;
    if (!g || gpu_failed(g)) return op_error(err,errn,-1,"unavailable projection context");
    if (in%4 || in>131072 || out>49152 || rows>131072 || (uint64_t)out*in>(64u<<20))
        return op_error(err,errn,1,"unsupported projection layout");
    const VkPhysicalDeviceLimits *lim=&g->props.limits;
    int tile=(int)((UINT64_C(1)<<29)/((uint64_t)in*out));
    if (tile>2048) tile=2048;
    if (tile>rows) tile=rows;
    VkDeviceSize yo=ALIGN((VkDeviceSize)tile*in*4);
    VkDeviceSize io=yo+(VkDeviceSize)tile*out*4;
    if (lim->maxComputeWorkGroupSize[0]<128 || lim->maxComputeWorkGroupInvocations<128 ||
        lim->maxComputeSharedMemorySize<8192 || (uint32_t)(out+7)/8>lim->maxComputeWorkGroupCount[0] ||
        (uint32_t)(tile+7)/8>lim->maxComputeWorkGroupCount[1])
        return op_error(err,errn,1,"projection exceeds device limits");
    int rc=op_prepare(g,packed?PL_HALF_MM:PL_MM,io,w,(size_t)out*in,half,immutable,cancel,ctx,err,errn);
    if (rc) return rc;
    Buf *work=op_work(g);
    for (int r=0;r<rows;r+=tile) {
        if (cancel && cancel(ctx)) return op_error(err,errn,-1,"projection cancelled");
        int n=rows-r<tile ? rows-r : tile;
        VkDeviceSize xb=(VkDeviceSize)n*in*4,yb=(VkDeviceSize)n*out*4;
        const float *xin=x+(size_t)r*in;
        if (!op_finite(xin,(size_t)n*in)) return op_error(err,errn,-1,"non-finite projection input");
        memcpy(g->op_io.map,xin,(size_t)xb);
        if (op_begin(g,xb,err,errn)) return -1;
        vkCmdFillBuffer(g->cmd,work->buf,yo,yb,UINT32_C(0x7fc00000));
        barrier(g);
        if (packed) {
            struct {Addr w,x,y; int32_t rows,in,out;} p={g->op_weights.addr,work->addr,work->addr+yo,n,in,out};
            dispatch(g,PL_HALF_MM,&p,sizeof p,(out+15)/16,(n+15)/16);
        } else op_mm(g,work->addr,work->addr+yo,n,in,out);
        if (op_end(g,yo,yb,err,errn)) return -1;
        if (cancel && cancel(ctx)) return op_error(err,errn,-1,"projection cancelled");
        if (projection_f32_result((const float *)(g->op_io.map+yo),n,out,NULL)!=PROJECTION_OK)
            return op_error(err,errn,-1,"non-finite projection output");
        memcpy(y+(size_t)r*out,g->op_io.map+yo,(size_t)yb);
    }
    ++g->evidence.projections;
    return 0;
}

/* Compatibility entry point for the original checked projection path. */
int gpu_fh_gemm(Gpu *g,const void *w,int half,int immutable,const float *x,float *y,
                int rows,int in,int out,char *err,int errn) {
    return gpu_project(g,w,half,immutable,x,y,rows,in,out,0,NULL,NULL,err,errn);
}
