#include "package_identity.h"
#include "formats/public/vklm_format.h"
#include "formats/public/tinyasr_io.h"
#include "text_pack.h"
#include "platform.h"
#include <errno.h>
#include <stdio.h>
#include <string.h>

PackageDecision package_decide(PackageIdentity id, PackageIntent intent) {
    PackageDecision d = { PKG_DECISION_REJECT, PKG_REASON_UNKNOWN, 0, "unsupported package" };
    if (id.status != PKG_RECOGNIZED) {
        d.reason = id.status == PKG_UNSUPPORTED ? PKG_REASON_UNSUPPORTED :
                   id.status == PKG_INVALID ? PKG_REASON_INVALID :
                   id.status == PKG_ABSENT ? PKG_REASON_MISSING :
                   id.status == PKG_IO ? PKG_REASON_IO : PKG_REASON_UNKNOWN;
        d.route = id.hint ? id.hint : "inspect package";
        return d;
    }
    if (intent<PKG_INTENT_ADVISE || intent>PKG_INTENT_EXECUTE) return d;
    switch (id.kind) {
    case PKG_CLASSIC:
        if (intent == PKG_INTENT_PULL) {
            d.disposition=PKG_DECISION_ALLOW; d.reason=PKG_REASON_NONE;
            d.allowed_modes=PKG_MODE_PULL; d.route="classic package requires full directory validation";
        } else if (intent == PKG_INTENT_EXECUTE) {
            d.disposition=PKG_DECISION_ROUTE; d.reason=PKG_REASON_VALIDATION_REQUIRED;
            d.allowed_modes=PKG_MODE_CPU|PKG_MODE_VULKAN|PKG_MODE_TEXT;
            d.route="classic package: route through the validated model loader";
        } else {
            d.disposition=PKG_DECISION_ALLOW; d.reason=PKG_REASON_NONE;
            d.allowed_modes=PKG_MODE_CPU|PKG_MODE_VULKAN|PKG_MODE_TEXT;
            d.route="classic text candidate: validate the model directory before planning";
        }
        if (intent!=PKG_INTENT_PULL)
            d.allowed_modes|=PKG_MODE_DRAFT|PKG_MODE_SOLOSPEC|PKG_MODE_CONTROL;
        break;
    case PKG_DENSE_PILOT:
        if (intent == PKG_INTENT_EXECUTE) {
            d.disposition=PKG_DECISION_ROUTE; d.reason=PKG_REASON_MANUAL_ONLY;
            d.allowed_modes=PKG_MODE_CPU|PKG_MODE_TEXT|PKG_MODE_CONTROL;
            d.route="Dense pilot: use the manual text path";
        } else { d.reason=PKG_REASON_CAPABILITY; d.route="Dense pilot supports manual text only"; }
        break;
    case PKG_TEXT:
        if (id.legacy && intent==PKG_INTENT_ADVISE) {
            d.route="legacy text package: re-export to native .vklm for recommendations";
            d.reason=PKG_REASON_CAPABILITY;
        } else if (id.text_family == TP_LIGHTNING) {
            d.route="Lightning text model: CPU path; optional vocabulary head is package-specific";
            if (intent == PKG_INTENT_PULL) d.reason=PKG_REASON_CAPABILITY;
            else if (intent == PKG_INTENT_EXECUTE) { d.disposition=PKG_DECISION_ROUTE; d.reason=PKG_REASON_VALIDATION_REQUIRED; d.allowed_modes=PKG_MODE_CPU|PKG_MODE_TEXT; }
            else { d.disposition=PKG_DECISION_ALLOW; d.reason=PKG_REASON_NONE; d.allowed_modes=PKG_MODE_CPU|PKG_MODE_TEXT; }
        } else if (id.text_family == TP_DIFFUSION_GEMMA) {
            d.route="DiffusionGemma text model: CPU text path";
            if (intent == PKG_INTENT_PULL) d.reason=PKG_REASON_CAPABILITY;
            else if (intent == PKG_INTENT_EXECUTE) { d.disposition=PKG_DECISION_ROUTE; d.reason=PKG_REASON_VALIDATION_REQUIRED; d.allowed_modes=PKG_MODE_CPU|PKG_MODE_TEXT; }
            else { d.disposition=PKG_DECISION_ALLOW; d.reason=PKG_REASON_NONE; d.allowed_modes=PKG_MODE_CPU|PKG_MODE_TEXT; }
        } else { d.reason=PKG_REASON_CAPABILITY; d.route="unsupported native text family"; }
        if (id.text_family==TP_LIGHTNING && d.disposition!=PKG_DECISION_REJECT) {
            d.allowed_modes|=PKG_MODE_VULKAN|PKG_MODE_VOCAB_HEAD|PKG_MODE_CONTROL;
            if (!id.legacy) d.allowed_modes|=PKG_MODE_SOLOSPEC;
        }
        break;
    case PKG_GGUF:
        d.route="GGUF: validate architecture and tokenizer before execution";
        if (intent == PKG_INTENT_PULL || intent == PKG_INTENT_PROFILE) d.reason=PKG_REASON_CAPABILITY;
        else if (intent == PKG_INTENT_EXECUTE) {
            d.disposition=PKG_DECISION_ROUTE; d.reason=PKG_REASON_VALIDATION_REQUIRED;
            d.allowed_modes=PKG_MODE_CPU|PKG_MODE_VULKAN|PKG_MODE_RAW|PKG_MODE_TEXT;
        } else {
            d.disposition=PKG_DECISION_ALLOW; d.reason=PKG_REASON_NONE;
            d.allowed_modes=PKG_MODE_CPU|PKG_MODE_VULKAN|PKG_MODE_RAW|PKG_MODE_TEXT;
        }
        break;
    case PKG_ANIMATION: case PKG_TRANSCRIPTION: case PKG_SYNTHESIS:
        d.reason=PKG_REASON_CAPABILITY;
        d.route=id.hint ? id.hint : "media package: unsupported by text workflows";
        break;
    case PKG_LOOPRES:
        if (id.version == 6 && intent == PKG_INTENT_EXECUTE) {
            d.disposition=PKG_DECISION_ROUTE; d.reason=PKG_REASON_MANUAL_ONLY;
            d.allowed_modes=PKG_MODE_CPU|PKG_MODE_RAW;
            d.route="LoopRes: use --loopres -m FILE --raw -p TEXT --gpu 0";
        } else { d.reason=PKG_REASON_CAPABILITY; d.route="LoopRes LR01: use --loopres -m FILE --raw -p TEXT --gpu 0"; }
        break;
    default:
        d.reason=PKG_REASON_UNKNOWN; d.route=id.hint ? id.hint : "unknown package kind";
        break;
    }
    return d;
}

static uint32_t read_le32(const unsigned char *p) {
    return (uint32_t)p[0] | (uint32_t)p[1]<<8 | (uint32_t)p[2]<<16 | (uint32_t)p[3]<<24;
}
const char *package_status_name(PackageStatus s) {
    switch (s) {
    case PKG_RECOGNIZED: return "recognized";
    case PKG_UNSUPPORTED: return "unsupported";
    case PKG_INVALID: return "invalid";
    case PKG_ABSENT: return "absent";
    default: return "io-error";
    }
}

typedef struct {
    const char *tag;
    PackageKind kind;
    const char *hint;
} V5Route;

static const V5Route media[] = {
    {"FH01", PKG_ANIMATION, "FlashHead Lite: use --animate -m FILE"},
    {"FH02", PKG_ANIMATION, "FlashHead Pro: use --animate -m FILE"},
    {"AS01", PKG_TRANSCRIPTION, "FastConformer: use --transcribe -m FILE"},
    {"AS02", PKG_TRANSCRIPTION, "FastConformer: use --transcribe -m FILE"},
    {"GA01", PKG_TRANSCRIPTION, "GigaAM: use --transcribe -m FILE"},
    {"OV01", PKG_SYNTHESIS, "OmniVoice: use --synthesize -m FILE"}
};

PackageIdentity package_header(const void *data, size_t n) {
    const unsigned char *h=data;
    PackageIdentity id={PKG_INVALID,PKG_UNKNOWN,"unknown","unknown","truncated model signature",0,0,0};
    if (!h || n<4) return id;
    if (!memcmp(h,"GGUF",4)) {
        id.format="GGUF"; id.kind=PKG_GGUF;
        if (n<8) { id.hint="truncated GGUF version"; return id; }
        id.version=read_le32(h+4);
        id.status=id.version==3 ? PKG_RECOGNIZED : PKG_UNSUPPORTED;
        id.hint=id.version==3 ? "direct GGUF: validate architecture and tokenizer before execution" :
                               "unsupported GGUF version (direct reader requires v3)";
        return id;
    }
    if (!memcmp(h,"TZF",3) && h[3]>='1' && h[3]<='7') {
        id.status=PKG_RECOGNIZED; id.kind=PKG_TRANSCRIPTION;
        id.format="TZF"; id.family="tinyasr";
        id.version=(uint32_t)(h[3]-'0');
        id.hint="TinyASR: use --transcribe -m FILE";
        return id;
    }
    if (n<8) return id;
    if (!memcmp(h,VKLLM_MAGIC,8)) id.format=VKLLM_MAGIC;
    else if (!memcmp(h,Q4PC_MAGIC,8)) { id.format=Q4PC_MAGIC; id.legacy=1; }
    else if (!memcmp(h,"VKTXT001",8)) { id.format="VKTXT001"; id.legacy=1; id.kind=PKG_TEXT; }
    else { id.status=PKG_UNSUPPORTED; id.hint="unrecognized model signature"; return id; }
    if (n>=12) id.version=read_le32(h+8);
    if (n<PACKAGE_PREFIX) { id.hint="truncated model identity"; return id; }
    const uint32_t field=read_le32(h+12);
    if (id.kind==PKG_TEXT ? id.version==1 : !id.legacy && id.version==TP_NATIVE_VERSION) {
        id.kind=PKG_TEXT;
        if (field!=TP_LIGHTNING && field!=TP_DIFFUSION_GEMMA) {
            id.status=PKG_UNSUPPORTED; id.hint="unsupported text package family"; return id;
        }
        id.text_family=(int)field;
        id.family=field==TP_LIGHTNING ? "Lightning" : "DiffusionGemma";
        id.status=PKG_RECOGNIZED;
        id.hint=id.legacy ? "legacy text package: use -m FILE for generation" :
                            "native text package: use -m FILE for generation or --setup -m FILE";
        return id;
    }
    if (id.kind!=PKG_TEXT && ((id.version>=1 && id.version<=VKLLM_VERSION) ||
        (!id.legacy && id.version==VKLLM_DENSE_PILOT_VERSION))) {
        const int pilot=id.version==VKLLM_DENSE_PILOT_VERSION;
        id.kind=pilot ? PKG_DENSE_PILOT : PKG_CLASSIC;
        if (!field) { id.hint="empty tensor directory"; return id; }
        id.family=pilot ? "dense-pilot" : "classic";
        id.status=PKG_RECOGNIZED;
        id.hint=pilot ? "dense layout pilot: manual CPU only, use -m FILE --gpu 0 --gpu-prefill-only off --draft-gpu-layers 0" :
                        "classic text: use -m FILE or --setup -m FILE";
        return id;
    }
    id.status=PKG_UNSUPPORTED;
    id.hint="unsupported model version";
    if (!id.legacy && id.version==5) {
        id.hint="unsupported v5 graph tag";
        for (size_t i=0;i<sizeof media/sizeof media[0];++i) {
            if (memcmp(h+12,media[i].tag,4)) continue;
            id.status=PKG_RECOGNIZED; id.family=media[i].tag;
            id.kind=media[i].kind; id.hint=media[i].hint;
            break;
        }
    } else if (!id.legacy && id.version==6 && !memcmp(h+12,"LR01",4)) {
        id.status=PKG_RECOGNIZED; id.kind=PKG_LOOPRES; id.family="LR01";
        id.hint="LoopRes: use --loopres -m FILE --raw -p TEXT --gpu 0";
    }
    return id;
}

PackageIdentity package_identify(const char *path) {
    unsigned char prefix[PACKAGE_PREFIX];
    PackageIdentity error={PKG_IO,PKG_UNKNOWN,"unknown","unknown","cannot read model identity",0,0,0};
    if (!path || !*path) { error.status=PKG_ABSENT; error.hint="missing model path"; return error; }
    errno=0;
    FILE *f=fopen_utf8(path,"rb");
    if (!f) {
        if (errno==ENOENT || errno==ENOTDIR) { error.status=PKG_ABSENT; error.hint="model file not found"; }
        return error;
    }
    if (setvbuf(f,NULL,_IONBF,0)) { fclose(f); return error; }
    size_t n=fread(prefix,1,sizeof prefix,f);
    int bad=ferror(f);
    if (fclose(f) || bad) return error;
    if (n>=2 && prefix[0]==0x1f && prefix[1]==0x8b && tasr_peek_tzf_file(path)) {
        PackageIdentity gz={PKG_RECOGNIZED,PKG_TRANSCRIPTION,"TZF.GZ","tinyasr",
                            "TinyASR (gzip): use --transcribe -m FILE",7,0,0};
        return gz;
    }
    return package_header(prefix,n);
}
