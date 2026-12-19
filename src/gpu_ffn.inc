/* Dense feed-forward block with tanh GELU. The intermediate [rows,hidden]
   remains in the work buffer while the second matrix replaces the first.
   Reuse the checked F32 projection kernel. Only a validation row comes back
   with the final output. Each submission is independently bounded. */
static double ffn_sample(const float *x,const void *w,int half,int cols,int row) {
    double s=0;
    for (int i=0;i<cols;i++) {
        size_t pos=(size_t)row*cols+i;
        float a=half ? f16_to_f32(((const uint16_t *)w)[pos]) : ((const float *)w)[pos];
        s+=(double)x[i]*a;
    }
    return s;
}

int gpu_gelu_ffn(Gpu *g,const float *x,float *y,int rows,int width,int hidden,
                 const void *up,int up_half,const float *ub,const void *down,int down_half,const float *db,
                 GpuOpCancel cancel,void *cancel_ctx,char *err,int errn) {
    if (!g || !x || !y || x==y || !up || !down || !ub || !db ||
        rows<=0 || width<=0 || hidden<=0 || (unsigned)up_half>1 || (unsigned)down_half>1)
        return op_error(err,errn,-1,"invalid feed-forward operands");
    if (width%4 || hidden%4 || width>49152 || hidden>49152 || rows>131072 ||
        (uint64_t)width*hidden>(64u<<20) ||
        (uint64_t)rows*(2*width+hidden)>(64u<<20)) return 1;
    if (cancel && cancel(cancel_ctx)) return op_error(err,errn,-1,"feed-forward cancelled");
    const size_t count=(size_t)width*hidden;
    const VkDeviceSize xb=(VkDeviceSize)rows*width*sizeof(float);
    const VkDeviceSize bias=xb, mid=ALIGN(bias+hidden*sizeof(float));
    const VkDeviceSize out=mid+(VkDeviceSize)rows*hidden*sizeof(float);
    const VkDeviceSize bytes=out+xb;
    const VkPhysicalDeviceLimits *lim=&g->props.limits;
    int tile=(int)((256ull<<20)/count);
    if (tile>256) tile=256;
    if (tile>rows) tile=rows;
    if (!tile || (uint32_t)(tile*hidden+127)/128>lim->maxComputeWorkGroupCount[0] ||
        (uint32_t)(hidden+7)/8>lim->maxComputeWorkGroupCount[0] ||
        (uint32_t)(width+7)/8>lim->maxComputeWorkGroupCount[0] ||
        (uint32_t)(tile+7)/8>lim->maxComputeWorkGroupCount[1]) return 1;

    int rc=op_prepare(g,PL_BIAS_GELU,bytes,up,count,up_half,1,cancel,cancel_ctx,err,errn);
    if (rc) return rc;
    uint8_t *host=g->op_io.map;
    Addr dev=op_work(g)->addr;
    memcpy(host,x,(size_t)xb);
    memcpy(host+bias,ub,hidden*sizeof(float));
    for (int pass=0;pass<2;pass++) {
        if (pass) {
            /* Identical sizes preserve both work and IO allocations. */
            rc=op_prepare(g,PL_BIAS_GELU,bytes,down,count,down_half,1,cancel,cancel_ctx,err,errn);
            if (rc) return rc;
        }
        for (int r=0;r<rows;r+=tile) {
            if (cancel && cancel(cancel_ctx))
                return op_error(err,errn,-1,"feed-forward cancelled");
            int n=rows-r<tile ? rows-r : tile;
            VkDeviceSize small=(VkDeviceSize)r*width*sizeof(float);
            VkDeviceSize large=(VkDeviceSize)r*hidden*sizeof(float);
            VkDeviceSize upload=!r && !pass ? bias+hidden*sizeof(float) : 0;
            if (op_begin(g,upload,err,errn)) return -1;
            if (!pass) {
                op_mm(g,dev+small,dev+mid+large,n,width,hidden);
                struct { Addr data,bias; int32_t count,width; } p={dev+mid+large,dev+bias,n*hidden,hidden};
                dispatch(g,PL_BIAS_GELU,&p,sizeof p,(n*hidden+127)/128,1);
            } else {
                op_mm(g,dev+mid+large,dev+out+small,n,hidden,width);
            }
            int final=pass && r+n==rows;
            VkDeviceSize check=hidden*sizeof(float);
            if (op_end(g,final ? out-check : 0,final ? xb+check : 0,err,errn)) return -1;
        }
    }
    const float *result=(const float *)(host+out), *tail=result-hidden;
    const float *last=x+(size_t)(rows-1)*width;
    for (int i=0;i<3;i++) {
        int h=i*(hidden-1)/2, d=i*(width-1)/2;
        double a=ffn_sample(last,up,up_half,width,h)+ub[h];
        double act=0.5*a*(1+tanh(0.7978845608*(a+0.044715*a*a*a)));
        double ref=ffn_sample(tail,down,down_half,hidden,d);
        double got=result[(size_t)(rows-1)*width+d];
        if (!isfinite(act) || !isfinite(tail[h]) || fabs(act-tail[h])>0.002*(1+fabs(act)) ||
            !isfinite(ref) || !isfinite(got) || fabs(ref-got)>0.002*(1+fabs(ref)))
            return op_error(err,errn,-1,"feed-forward validation failed");
    }
    if (cancel && cancel(cancel_ctx)) return op_error(err,errn,-1,"feed-forward cancelled");
    for (int r=0;r<rows;r++) for (int c=0;c<width;c++) {
        size_t i=(size_t)r*width+c;
        float v=result[i]+db[c];
        if (!isfinite(v)) return op_error(err,errn,-1,"nonfinite feed-forward result");
        y[i]=v;
    }
    ++g->evidence.feed_forwards;
    return 0;
}
