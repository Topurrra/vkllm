/* Offline CPU-only planning. Inspect one candidate at a time, retain no
   pointers into its directory, tokenizer or mapping after the estimate. */
#include "advisor.h"
#include "setup.h"
#include "package_identity.h"
#include "model_meta.h"
#include "text_pack.h"
#include "text_plan.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { MAX_MODELS = 128, CONTEXT_LIMIT = 1048576 };
typedef struct {
    const char *path;
    char reason[192];
    uint64_t peak, kv;
    int fits, priced, max_context, cap, format, is_gguf;
} Candidate;
typedef struct {
    const char *path;
    char reason[192];
    TextPlanInfo plan;
    int recognized, native, family, planned;
} TextCandidate;

static double gib(uint64_t n) { return n/1073741824.0; }
static int usage(void) {
    fputs("usage: vkllm --doctor | --recommend [--use-case chat|coding|long] [--context N] MODEL...\n",stderr);
    return 2;
}
static int estimate(const ModelMeta *meta, int threads, int context, ModelMemory *m) {
    ModelOptions o={0};
    o.gpu_device=-1; o.ctx_len=context; o.batch=64; o.preload=1; o.kv_type=KV_Q8;
    return !model_memory_estimate(meta,&o,threads,0,1,0,0,m) && !m->unknown && m->host_peak;
}
static void price(Candidate *c,int threads,int requested,int known,uint64_t budget) {
    ModelMeta *meta=NULL;
    if (model_meta_open_local(c->path,&meta,c->reason,sizeof c->reason)!=MODEL_META_OK) return;
    const ModelGgufInfo *gg=model_meta_gguf_info(meta);
    const ModelFileInfo *info=model_meta_info(meta);
    c->is_gguf=gg!=NULL;
    c->cap=gg && gg->context<CONTEXT_LIMIT ? (int)gg->context : CONTEXT_LIMIT;
    ModelMemory m;
    c->reason[0]=0;
    if (!info || info->has_jev || info->family<FAMILY_QWEN4 || info->family>FAMILY_LLAMA)
        strcpy(c->reason,"unsupported text model");
    else if (requested>c->cap)
        strcpy(c->reason,"requested context above GGUF header limit");
    else if (!estimate(meta,threads,requested,&m))
        strcpy(c->reason,"unsupported layout or incomplete memory estimate");
    else {
        c->priced=1; c->peak=m.host_peak; c->kv=m.kv; c->format=m.kv_format;
        c->fits=known && c->peak<=budget;
    }
    if (known && (c->priced || (gg && requested>c->cap))) {
        int lo=0,hi=c->cap;
        while (lo<hi) {
            int mid=lo+(hi-lo+1)/2;
            if (estimate(meta,threads,mid,&m) && m.host_peak<=budget) lo=mid;
            else hi=mid-1;
        }
        c->max_context=lo;
    }
    model_meta_free(meta);
}
static const char *text_family_name(int family) {
    return family==TP_LIGHTNING ? "Nemotron Lightning" :
           family==TP_DIFFUSION_GEMMA ? "DiffusionGemma" : "unknown native text family";
}
static void price_text(TextCandidate *c,int requested,PackageIdentity id,PackageDecision gate) {
    c->recognized=id.status==PKG_RECOGNIZED && id.kind==PKG_TEXT;
    c->native=!id.legacy;
    c->family=id.text_family;
    if (id.kind!=PKG_TEXT) return;
    if (gate.disposition==PKG_DECISION_REJECT) {
        snprintf(c->reason,sizeof c->reason,"%s",gate.route?gate.route:"unsupported package");
        return;
    }
    if (text_plan_info(c->path,requested,&c->plan,c->reason,sizeof c->reason)==0)
        c->planned=1;
    else if (!c->reason[0]) strcpy(c->reason,"text memory plan unavailable");
}
static int better(const Candidate *a,const Candidate *b,int longest) {
    if (a->fits!=b->fits) return a->fits>b->fits;
    if (a->priced!=b->priced) return a->priced>b->priced;
    if (longest && a->fits && a->max_context!=b->max_context) return a->max_context>b->max_context;
    return a->peak<b->peak;
}
int advisor_cli(int argc,char **argv) {
    if (argc<2) return usage();
    int doctor=!strcmp(argv[1],"--doctor");
    if (doctor && argc!=2) return usage();
    const char *use="chat", *root=NULL;
    char resolved[MAX_MODELS][1024];
    int ctx=0,n=0;
    Candidate models[MAX_MODELS]={0};
    TextCandidate text_models[MAX_MODELS]={0};
    for (int i=2;i<argc;++i) {
        if (!strcmp(argv[i],"--use-case") && i+1<argc) use=argv[++i];
        else if (!strcmp(argv[i],"--models-dir") && i+1<argc) root=argv[++i];
        else if (!strcmp(argv[i],"--context") && i+1<argc) {
            const char *v=argv[++i];
            if (!*v || strspn(v,"0123456789")!=strlen(v)) return usage();
            unsigned long k=strtoul(v,NULL,10);
            if (!k || k>CONTEXT_LIMIT) return usage();
            ctx=(int)k;
        } else if (!argv[i][0] || argv[i][0]=='-' || n>=MAX_MODELS) return usage();
        else { models[n].path=argv[i]; text_models[n].path=argv[i]; ++n; }
    }
    int longest=!strcmp(use,"long"),code=!strcmp(use,"coding");
    if (!doctor && (!n || (!code && !longest && strcmp(use,"chat")))) return usage();
    for (int i=0;i<n;i++) {
        if (library_file(root,&models[i].path,resolved[i],sizeof resolved[i])) return 1;
        text_models[i].path=models[i].path;
    }
    if (!ctx) ctx=longest?65536:code?16384:4096;
    SysMemorySnapshot ram={0};
    sys_memory_snapshot(&ram);
    int threads=cpu_count();
    if (threads<1) threads=1;
    if (threads>256) threads=256;
    int known=!!(ram.valid&SYS_MEM_HOST_AVAILABLE);
    uint64_t avail=ram.host_available_bytes;
    if ((ram.valid&SYS_MEM_HOST_TOTAL) && avail>ram.host_total_bytes) avail=ram.host_total_bytes;
    uint64_t budget=avail/4*3;
    char brand[192]={0};
    cpu_brand(brand,sizeof brand);
    printf("CPU: %s | %s | %d suggested workers, %d logical threads\n",
           *brand?brand:"unknown",cpu_isa_name(),threads,cpu_threads());
    const char *err=kernels_cpu_check();
    if (err) fprintf(stderr,"CPU backend unavailable: %s\n",err);
    if (ram.valid&SYS_MEM_HOST_TOTAL) printf("Total RAM %.2f GiB\n",gib(ram.host_total_bytes));
    if (known) printf("Available RAM %.2f GiB, planning budget %.2f GiB (75%%)\n",gib(avail),gib(budget));
    else puts("Host availability unknown. No fit recommendation.");
    puts("CPU-only, no GPU discovery. Use --list-gpus separately for device information.");
    if (doctor || err) return err?1:0;
    printf("Use case %s, %d tokens. Estimated full preload, batch 64, one slot, no repack or draft.\n",use,ctx);
    puts("Memory estimates only. Context ceilings do not establish trained context, quality or speed.");
    int ranked_n=0,has_text=0;
    for (int i=0;i<n;++i) {
        PackageIdentity identity=package_identify(text_models[i].path);
        PackageDecision gate=package_decide(identity,PKG_INTENT_ADVISE);
        price_text(&text_models[i],ctx,identity,gate);
        if (text_models[i].recognized) { has_text=1; continue; }
        Candidate item={.path=text_models[i].path};
        if (gate.disposition==PKG_DECISION_REJECT)
            snprintf(item.reason,sizeof item.reason,"%s",gate.route);
        else price(&item,threads,ctx,known,budget);
        int j=ranked_n++;
        while (j>0 && better(&item,&models[j-1],longest)) { models[j]=models[j-1]; --j; }
        models[j]=item;
    }
    int rank=0;
    for (int i=0;i<ranked_n;++i) {
        const Candidate *c=&models[i];
        if (c->fits) printf("#%d ",++rank);
        printf("%s | ",c->path);
        if (!c->priced) printf("excluded: %s",*c->reason?c->reason:"cannot inspect file");
        else printf("%s | %s | peak %.2f GiB | KV %s %.2f GiB",c->is_gguf?"raw GGUF":"native",
                    !known?"fit unknown":c->fits?"within budget":"over budget",gib(c->peak),
                    c->format==KV_Q8?"q8":"f16",gib(c->kv));
        if (known && (c->priced || (c->is_gguf && ctx>c->cap)))
            printf(" | memory ceiling %d%s",c->max_context,c->max_context==c->cap?" (search limit)":"");
        putchar('\n');
    }
    if (has_text) puts("Native text plans are informational. Peak fit and speed remain unknown.");
    for (int i=0;i<n;++i) {
        const TextCandidate *t=&text_models[i];
        if (t->planned) {
            printf("%s | %s | context %d | mapped %.2f GiB | workspace lower bound %.2f GiB (includes KV; excludes OS, threads and tokenizer transient allocations)\n",
                   t->path,text_family_name(t->family),ctx,gib(t->plan.mapped),gib(t->plan.workspace));
        } else if (t->recognized || t->reason[0]) {
            printf("%s | native text excluded: %s\n",t->path,*t->reason?t->reason:"cannot plan native text package");
        }
    }
    if (rank) printf("Preferred: %s (%s). Verify the final settings with --auto --dry-run.\n",
                     models[0].path,longest?"highest context ceiling, then lowest peak":"lowest estimated peak at requested context");
    else puts("No candidate with known fit under this budget.");
    return rank?0:1;
}
