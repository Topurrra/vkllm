/* Included by server.c to use its private cross-platform socket and lock
   primitives. The binary endpoints require a single Host, finite body and
   pre-body admission. Chat also supports chunked and legacy request forms. */
#include "http_service.h"
#include <signal.h>
static const HttpService *service;
static volatile sig_atomic_t http_stop;
static int http_occupied, http_cancel;
static char http_id[97];
static void http_interrupt(int sig) { (void)sig; http_stop=1; }

struct HttpExchange {
    sock_t socket;
    int started, head, admitted, disconnected;
};

int http_cancelled(HttpExchange *x) {
    if (http_stop || x->disconnected) return 1;
    eng_lock();
    int aborting=x->admitted && http_cancel;
    eng_unlock();
    if (peer_failed(x->socket)) x->disconnected=1;
    return aborting || x->disconnected;
}
int http_started(const HttpExchange *x) { return x->started; }

int http_write(HttpExchange *x,const void *data,size_t size,double deadline) {
    if (x->disconnected || send_until(x->socket,(const char *)data,size,deadline)) {
        x->disconnected=1;
        return -1;
    }
    return 0;
}
int http_begin(HttpExchange *x,int status,const char *type,uint64_t size,
               const char *extra,double deadline) {
    if (x->started || x->disconnected) return -1;
    char header[1024], length[64]="";
    if (size!=UINT64_MAX) snprintf(length,sizeof length,"Content-Length: %llu\r\n",(unsigned long long)size);
    int n=snprintf(header,sizeof header,
        "HTTP/1.1 %d %s\r\nContent-Type: %s\r\n%s%s"
        "Cache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n\r\n",
        status,status_text(status),type,length,extra ? extra : "");
    if (n<0 || (size_t)n>=sizeof header) return -1;
    x->started=1;
    return http_write(x,header,(size_t)n,deadline);
}
void http_json(HttpExchange *x,int status,const char *json) {
    double end=now_sec()+FIFO_SEND_S;
    size_t n=strlen(json);
    if (!http_begin(x,status,"application/json",n,NULL,end) && !x->head) http_write(x,json,n,end);
}
void http_error(HttpExchange *x,int status,const char *message) {
    if (x->started || x->disconnected) return;
    cJSON *o=cJSON_CreateObject();
    char *json=o && cJSON_AddStringToObject(o,"error",message) ? cJSON_PrintUnformatted(o) : NULL;
    http_json(x,status,json ? json : "{\"error\":\"request failed\"}");
    cJSON_free(json);
    cJSON_Delete(o);
}
static int local_bind(const char *host) {
    return ci_eq(host,"localhost") || !strcmp(host,"127.0.0.1") || !strcmp(host,"::1");
}
static int host_matches(const char *actual,const char *name) {
    char h[320];
    int n=snprintf(h,sizeof h,strchr(name,':') ? "[%s]" : "%s",name);
    if (n<=0 || n>=(int)sizeof h-8) return 0;
    if (ci_eq(actual,h)) return 1;
    snprintf(h+n,sizeof(h)-n,":%d",service->port);
    return ci_eq(actual,h);
}
static int valid_authority(sock_t socket,const char *actual) {
    const char *bind_host=service->host;
    if (!actual || !*actual) return 0;
    if (host_matches(actual,bind_host)) return 1;
    if (local_bind(bind_host))
        return host_matches(actual,"localhost") || host_matches(actual,"127.0.0.1") ||
               host_matches(actual,"::1");
    /* With a wildcard bind the client uses the destination address.
       Do not accept arbitrary domain names, forwarded hosts or ports. */
    if (strcmp(bind_host,"0.0.0.0") && strcmp(bind_host,"::")) return 0;
    struct sockaddr_storage addr;
#ifdef _WIN32
    int n=sizeof addr;
#else
    socklen_t n=sizeof addr;
#endif
    char local[128];
    return !getsockname(socket,(struct sockaddr *)&addr,&n) &&
           !getnameinfo((struct sockaddr *)&addr,n,local,sizeof local,NULL,0,NI_NUMERICHOST) &&
           (host_matches(actual,local) || (local_bind(local) && host_matches(actual,"localhost")));
}
static int http_authorized(const char *auth) {
    if (!service->token || !*service->token) return 1;
    if (!auth || strncmp(auth,"Bearer ",7)) return 0;
    size_t n=strlen(service->token);
    if (strlen(auth+7)!=n) return 0;
    volatile unsigned diff=0;
    for (size_t i=0;i<n;i++) diff|=(unsigned char)auth[7+i]^(unsigned char)service->token[i];
    return diff==0;
}
static int http_admit(HttpExchange *x,const char *id) {
    eng_lock();
    if (!http_occupied && !http_stop) {
        x->admitted=http_occupied=1;
        http_cancel=0;
        strcpy(http_id,id ? id : "");
    }
    eng_unlock();
    return x->admitted;
}
static int http_parse(HttpExchange *x,char *buf) {
    double deadline=now_sec()+FIFO_INTAKE_S;
    size_t used=0;
    char *split=NULL;
    while (!split) {
        if (used>=MAX_HEADER) return 431;
        size_t start=used>3 ? used-3 : 0;
        int k=recv_request(x->socket,buf+used,MAX_HEADER-(int)used,0,deadline);
        if (k<=0) return k<0 ? 408 : 400;
        used+=(size_t)k;
        buf[used]=0;
        split=strstr(buf+start,"\r\n\r\n");
        if (memchr(buf,0,split ? (size_t)(split-buf) : used)) return 400;
    }
    size_t prefix=(size_t)(split+4-buf);
    split[2]=0;
    char *line_end=strstr(buf,"\r\n");
    *line_end=0;
    char *path=strchr(buf,' ');
    if (!path) return 400;
    *path++=0;
    char *version=strchr(path,' ');
    if (!version || version==path || version-path>2048) return 400;
    *version++=0;
    if (strcmp(version,"HTTP/1.1") && strcmp(version,"HTTP/1.0")) return 400;
    for (char *p=path;*p;p++) if ((unsigned char)*p<33 || (unsigned char)*p>126) return 400;
    x->head=!strcmp(buf,"HEAD");
    const char *names[]={"Host","Authorization","Content-Length","Content-Type","Expect","X-Request-ID","Prefer"};
    const char *fields[sizeof names/sizeof names[0]]={0};
    for (char *p=line_end+2;*p;) {
        char *end=strstr(p,"\r\n");
        if (!end) return 400;
        *end=0;
        char *colon=strchr(p,':');
        if (!colon || colon==p) return 400;
        *colon=0;
        for (char *c=p;*c;c++)
            if (!isalnum((unsigned char)*c) && !strchr("!#$%&'*+-.^_|~" "\x60",*c)) return 400;
        char *v=colon+1;
        while (*v==' ' || *v=='\t') ++v;
        for (char *c=v;*c;c++) if (((unsigned char)*c<32 && *c!='\t') || *c==127) return 400;
        char *tail=end;
        while (tail>v && (tail[-1]==' ' || tail[-1]=='\t')) *--tail=0;
        if (ci_eq(p,"Transfer-Encoding")) return 400;
        for (size_t i=0;i<sizeof fields/sizeof fields[0];i++) if (ci_eq(p,names[i])) {
            if (fields[i]) return i==1 ? 401 : i==3 ? 415 : i==4 ? 417 : 400;
            fields[i]=v;
        }
        p=end+2;
    }
    const char *host=fields[0],*length=fields[2],*type=fields[3],*expect=fields[4],*id=fields[5];
    if (!valid_authority(x->socket,host)) return 400;
    if (!http_authorized(fields[1])) return 401;
    if (x->head || !strcmp(buf,"GET")) {
        if (strcmp(path,"/healthz") && strcmp(path,"/readyz")) return 404;
        eng_lock();
        int available=!http_occupied && !http_stop;
        eng_unlock();
        int ready=!strcmp(path,"/healthz") || (available && (!service->ready || service->ready(service->state)));
        http_json(x,ready ? 200 : 503,ready ? "{\"status\":\"ok\"}" : "{\"status\":\"unavailable\"}");
        return 0;
    }
    if (strcmp(buf,"POST")) return 405;
    if (fields[6] && ci_eq(fields[6],"respond-async")) return 501;
    if (id && (!*id || strlen(id)>=sizeof http_id ||
               strspn(id,"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-")!=strlen(id))) return 400;
    if (service->cancel_path && !strcmp(path,service->cancel_path)) {
        if (!id || (length && strcmp(length,"0")) || expect || used!=prefix) return 400;
        eng_lock();
        int match=http_occupied && !strcmp(http_id,id);
        if (match) http_cancel=1;
        eng_unlock();
        if (!match) return 404;
        http_json(x,200,"{\"status\":\"cancelling\"}");
        return 0;
    }
    int status=service->accepts(path,type);
    if (status) return status;
    if (!length || !*length) return 411;
    size_t n=0;
    for (const char *p=length;*p;p++) {
        if (*p<'0' || *p>'9') return 411;
        if (n>(service->body_limit-(size_t)(*p-'0'))/10) return 413;
        n=n*10+(size_t)(*p-'0');
    }
    if (!n) return 413;
    if (expect && !ci_eq(expect,"100-continue")) return 417;
    if (used-prefix>n) return 400;
    if (!http_admit(x,id)) return 503;
    char *body=(char *)malloc(n+1);
    if (!body) return 500;
    size_t have=used-prefix;
    memcpy(body,buf+prefix,have);
    if (expect && send_until(x->socket,"HTTP/1.1 100 Continue\r\n\r\n",25,deadline)) status=408;
    while (!status && have<n) {
        if (http_cancelled(x)) { status=499; break; }
        double wait=fmin(deadline,now_sec()+0.25);
        int k=recv_request(x->socket,body+have,(int)(n-have),0,wait);
        if (k<0 && now_sec()>=wait && now_sec()<deadline) continue;
        if (k<=0) { status=k<0 ? 408 : 400; break; }
        have+=(size_t)k;
    }
    body[n]=0;
    if (!status && http_cancelled(x)) status=499;
    if (!status) service->infer(service->state,x,path,type,body,n);
    free(body);
    return status;
}
static void http_handle(sock_t socket) {
    HttpExchange x={.socket=socket};
    char *buf=(char *)malloc(MAX_HEADER+1);
    int status=buf ? http_parse(&x,buf) : 500;
    if (x.admitted) {
        eng_lock();
        http_id[0]=0;
        http_occupied=http_cancel=0;
        eng_unlock();
    }
    free(buf);
    if (status) http_error(&x,status,status==401 ? "unauthorized" : status==503 ? "generation service busy" :
                          status==499 ? "request cancelled" : status_text(status));
}
int http_service_run(const HttpService *s) {
    if (!s || !s->host || !*s->host || s->port<1 || s->port>65535 || !s->accepts ||
        !s->infer || s->body_limit<10 || s->body_limit>MAX_BODY) return 1;
    if (!local_bind(s->host) && (!s->token || !*s->token)) {
        fputs("error: set a service bearer token for a non-loopback bind\n",stderr);
        return 1;
    }
    ServerEngine transport={0};
    transport.server_queue=3; /* bounded transport, eight handlers including control routes */
    http_stop=0;
    signal(SIGINT,http_interrupt);
    signal(SIGTERM,http_interrupt);
    service=s;
    int rc=server_run(s->host,s->port,&transport);
    service=NULL;
    return rc;
}
