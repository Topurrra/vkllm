#include "auto_tune.h"
#include "auto_rank.h"
#include "platform.h"
#include "core/public/chat_end.h"
#include <math.h>
#include <stddef.h>
#include <inttypes.h>
#include <string.h>

static int comparable(const TuneReply *r,const TuneReply *reference,int prompt,int limit) {
    const TuneSample *s=&r->sample;
    if (s->valid!=1 || s->prompt_tokens!=prompt || s->output_tokens<=0 ||
        s->output_tokens>limit || (s->end!=CHAT_END_EOS &&
        (s->end!=CHAT_END_BUDGET || s->output_tokens!=limit))) return 0;
    if (!reference) return 1;
    return s->kv==reference->sample.kv && s->mtp==reference->sample.mtp &&
           s->end==reference->sample.end && s->output_tokens==reference->sample.output_tokens &&
           r->stop_id==reference->stop_id &&
           !memcmp(r->tokens,reference->tokens,sizeof(int)*(size_t)s->output_tokens);
}

static TuneChoice realized(const TuneSample *s) {
    TuneChoice c={s->actual,s->kv,s->gpu_head,s->mtp,s->repack_active,s->batch_rows,s->cache_slots,0};
    return c;
}

/* One unscored stock warm-up. Rotate order across complete rounds so one
   candidate does not always inherit the warmest machine. Every measurement
   pays for a fresh process, load and teardown. No mutable state is reused. */
int auto_tune_compare(const TuneSet *set, AutoProfile profile, int prompt_tokens,
                      int limit, TuneRun run, void *ctx, TuneChoice *choice,
                      TuneScore *winning, FILE *out) {
    if (!set || set->count<2 || set->count>TUNE_MAX || !run || !choice || !out ||
        !winning || limit<1 || limit>TUNE_TOKEN_LIMIT || prompt_tokens<1) return -1;
    if (profile==CAL_BATTERY) {
        fputs("tune: energy unmeasured, retaining stock\n",out);
        return 0;
    }
    double start=now_sec(), deadline=start+300.0;
    TuneSeries series[TUNE_MAX]={0};
    TuneScore scores[TUNE_MAX]={0};
    TuneReply reference={0};
    int excluded[TUNE_MAX]={0};
    fprintf(out,"tune: %d candidates, stock warm-up, %d rounds, cap %d output tokens, 300 s total\n",
            set->count,TUNE_REPEATS,limit);
    for (int step=-1;step<set->count*TUNE_REPEATS;step++) {
        int round=step<0?0:step/set->count;
        int i=step<0?0:(step+round)%set->count;
        if (excluded[i]) continue;
        const TuneCandidate *c=&set->items[i];
        SysMemorySnapshot ram;
        sys_memory_snapshot(&ram);
        if (!(ram.valid&SYS_MEM_HOST_AVAILABLE) ||
            c->cost.shared_peak>ram.host_available_bytes-ram.host_available_bytes/10) {
            fputs("tune: host headroom changed, no update\n",out);
            return -1;
        }
        double before=now_sec();
        int ms=(int)((deadline-before)*1000);
        if (ctrlc_pressed()) return TUNE_CHILD_CANCELLED;
        if (ms<1) return TUNE_CHILD_TIMEOUT;
        TuneReply reply={0};
        int rc=run(ctx,c,before,ms<90000?ms:90000,&reply);
        double end=now_sec();
        if (rc==TUNE_CHILD_CHANGED) {
            fputs("tune: power evidence changed, discarding the comparison\n",out);
            return -1;
        }
        if (ctrlc_pressed() || rc==TUNE_CHILD_CANCELLED) return TUNE_CHILD_CANCELLED;
        if (rc==TUNE_CHILD_TIMEOUT || end>deadline || end-before>90) return TUNE_CHILD_TIMEOUT;
        TuneSample *v=&reply.sample;
        v->elapsed=end-before;
        if (rc || !comparable(&reply,step<0?NULL:&reference,prompt_tokens,limit) ||
            !auto_tune_equal(c->plan,v->actual) || !isfinite(v->first) || v->first<=0 ||
            v->first>v->elapsed || v->kv<0 || v->kv>2 || v->cache_slots<0 || v->batch_rows<=0 ||
            (v->actual.cache_mb>0)!=(v->cache_slots>0) ||
            v->batch_rows!=c->cost.bytes.batch_rows-1 ||
            (!c->cost.bytes.kv_auto_bound && v->kv!=c->cost.bytes.kv_format) ||
            (step>=0 && !i && (v->gpu_head!=reference.sample.gpu_head ||
                               v->cache_slots!=reference.sample.cache_slots)) ||
            v->repack_active!=!!c->cost.bytes.kernel_repack) {
            fprintf(out,"tune: #%d excluded (transport=%d, incomplete, divergent, no visible answer or path changed)\n",i,rc);
            if (!i) return -1;
            excluded[i]=1;
            continue;
        }
        v->output_hash=auto_latency_hash(0,reply.tokens,(size_t)v->output_tokens*sizeof(int));
        fprintf(out,"tune: #%d round=%d first=%.3fs total=%.3fs prefill=%.3fs decode=%.3fs "
                "committed=%d end=%s layers=%d head=%d experts=%d slots=%d kv=%d mtp=%d "
                "threads=%d batch_rows=%d repacked=%d peak_RSS_bytes=%" PRIu64 " (0 unknown)\n",
                i,step<0?0:round+1,v->first,v->elapsed,v->prefill,v->decode,v->output_tokens,
                v->end==CHAT_END_EOS?"EOS":"budget",v->actual.layers,v->gpu_head,v->actual.experts,
                v->cache_slots,v->kv,v->mtp,v->actual.threads,v->batch_rows,v->repack_active,reply.peak_rss);
        if (step<0) reference=reply;
        else series[i].sample[round]=*v;
    }
    int best=auto_tune_rank(set,series,profile,scores);
    fprintf(out,"tune: objective=%s search=%.3fs including warm-up and reloads\n",
            auto_tune_objective(profile,prompt_tokens,reference.sample.output_tokens),now_sec()-start);
    for(int i=0;i<set->count;i++)
        fprintf(out,"tune: #%d %s median=%.3fs range=%.3fs\n",i,scores[i].reason,scores[i].median,scores[i].spread);
    if (best<=0) return best;
    *choice=realized(&series[best].sample[0]);
    *winning=scores[best];
    return 1;
}

/* Same-build local cache. One bounded file, no path strings or content.
   The checksum detects damage; all decisions are re-priced from trusted
   runtime options. Reset, calibration and updates share the history lock. */
#include <time.h>
enum { TUNE_RECORDS=24 };
typedef struct {
    uint64_t key, utc, cooldown;
    TuneChoice choice;
    double median, spread;
} Preference;
typedef struct {
    uint64_t version;
    Preference item[TUNE_RECORDS];
    uint64_t checksum;
} Preferences;

static int pref_path(const char *dir,char *path,size_t cap) {
    int n=snprintf(path,cap,"%s/" TUNE_HISTORY_FILE,dir);
    return n<0 || (size_t)n>=cap;
}

static uint64_t checksum(const Preferences *p) {
    return auto_latency_hash(0,p,offsetof(Preferences,checksum));
}

static int read_preferences(const char *path,Preferences *p) {
    char raw[sizeof *p+1];
    size_t n=0;
    int rc=history_read_bytes(path,raw,sizeof raw,&n);
    if (rc==1) { memset(p,0,sizeof *p); p->version=1; return 1; }
    if (rc || n!=sizeof *p) return -1;
    memcpy(p,raw,n);
    if (p->version!=1 || p->checksum!=checksum(p)) return -1;
    for (int i=0;i<TUNE_RECORDS;i++) {
        const Preference *r=&p->item[i];
        const TuneChoice *c=&r->choice;
        if (!r->key) continue;
        if (!c->generation || !r->utc || !isfinite(r->median) || !isfinite(r->spread) || r->median<=0 ||
            r->median>90 || r->spread<0 || r->spread>0.10*r->median ||
            (unsigned)c->kv>2 || (unsigned)c->mtp>1 || (unsigned)c->gpu_head>1 ||
            (unsigned)c->repack_active>1 || c->batch_rows<1 || c->cache_slots<0)
            return -1;
        for(int j=0;j<i;j++) if (p->item[j].key==r->key) return -1;
    }
    return 0;
}

static Preference *pref_slot(Preferences *p,uint64_t key) {
    Preference *old=p->item;
    for (int i=0;i<TUNE_RECORDS;i++) {
        if (p->item[i].key==key) return &p->item[i];
        if (p->item[i].utc<old->utc) old=&p->item[i];
    }
    return old;
}

static int store(const char *path,Preferences *p) {
    p->checksum=checksum(p);
    return atomic_write_utf8(path,p,sizeof *p);
}

int auto_tune_learn(uint64_t key,const TuneSet *set,AutoProfile profile,
                    int prompt_tokens,int limit,TuneRun run,void *ctx,FILE *out) {
    char dir[4096],path[4352];
    HistoryLock lock;
    if (!key || history_dir(dir,sizeof dir,1) || pref_path(dir,path,sizeof path) ||
        history_lock(dir,&lock)) {
        fputs("tune: history unavailable or busy\n",out);
        return 1;
    }
    Preferences p;
    int status=1;
    if (read_preferences(path,&p)<0) {
        fputs("tune: unreadable or invalid history, preserving it. Inspect or use --auto-reset.\n",out);
        goto done;
    }
    TuneChoice choice;
    TuneScore score;
    int rc=auto_tune_compare(set,profile,prompt_tokens,limit,run,ctx,&choice,&score,out);
    time_t now=time(NULL);
    if (ctrlc_pressed() || rc==TUNE_CHILD_CANCELLED) { status=130; goto done; }
    if (rc<0 || now<=0) {
        fputs(rc==TUNE_CHILD_TIMEOUT?"tune: deadline exceeded\n":"tune: invalid reference or interrupted comparison\n",out);
        goto done;
    }
    if (rc==0) {
        fputs("tune: no repeatable win, no change to saved preferences\n",out);
        status=0;
        goto done;
    }
    Preference *r=pref_slot(&p,key);
    double tick=now_sec();
    choice.generation=auto_latency_hash(key,&tick,sizeof tick);
    if (!choice.generation) goto done;
    *r=(Preference){key,(uint64_t)now,0,choice,score.median,score.spread};
    if (!ctrlc_pressed() && !store(path,&p)) {
        fputs("tune: saved local preference. Reuse requires --auto --auto-use-tuning\n",out);
        status=0;
    } else fputs("tune: no preference written\n",out);
done:
    history_unlock(&lock);
    return status;
}

int auto_tune_lookup(uint64_t key,const TuneSet *set,TuneChoice *choice,FILE *out) {
    char dir[4096],path[4352];
    Preferences p;
    time_t now=time(NULL);
    const char *why="unavailable";
    int state=history_dir(dir,sizeof dir,0);
    if (state==1) why="missing";
    if (key && now>0 && !state && !pref_path(dir,path,sizeof path)) {
        int rc=read_preferences(path,&p);
        why=rc<0?"invalid":rc?"missing":"found, no matching hardware/model/workload key";
        if (!rc) {
            Preference *r=pref_slot(&p,key);
            if (r->key==key) {
                why="matched but stale";
                if (r->utc<=(uint64_t)now && (uint64_t)now-r->utc<=14u*86400u) {
                    why="matched but in cooldown";
                    if (r->cooldown<=(uint64_t)now) {
                        why="matched but no longer feasible under current pins or budgets";
                        for (int i=0;i<set->count;i++) {
                            const TuneCandidate *c=&set->items[i];
                            if (!auto_tune_equal(c->plan,r->choice.plan) ||
                                c->cost.bytes.batch_rows-1!=r->choice.batch_rows ||
                                !!c->cost.bytes.kernel_repack!=r->choice.repack_active ||
                                (!c->cost.bytes.kv_auto_bound && c->cost.bytes.kv_format!=r->choice.kv))
                                continue;
                            *choice=r->choice;
                            fprintf(out,"tune: matched #%d, median %.3fs range %.3fs. Live route unverified.\n",
                                    i,r->median,r->spread);
                            return i;
                        }
                    }
                }
            }
        }
    }
    fprintf(out,"tune: %s, using stock Auto\n",why);
    return -1;
}

void auto_tune_cooldown(uint64_t key,const TuneChoice *choice) {
    char dir[4096],path[4352];
    Preferences p;
    HistoryLock lock;
    time_t now=time(NULL);
    if (!key || now<=0 || history_dir(dir,sizeof dir,0) ||
        pref_path(dir,path,sizeof path) || history_lock(dir,&lock)) {
        fputs("tune: cooldown unavailable (busy or missing history)\n",stderr);
        return;
    }
    if (!read_preferences(path,&p)) {
        Preference *r=pref_slot(&p,key);
        if (r->key==key && choice->generation==r->choice.generation && auto_tune_equal(choice->plan,r->choice.plan)) {
            r->cooldown=(uint64_t)now+3600;
            if (store(path,&p)) fputs("tune: failed to persist cooldown\n",stderr);
        }
    }
    history_unlock(&lock);
}
