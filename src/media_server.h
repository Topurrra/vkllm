#pragma once
typedef struct {
    const char *model,*host,*ffmpeg;
    int port,persistent;
    double timeout,first_clip;
    const char *forward[96];
    int count;
} MediaServerConfig;
int media_server_run(const MediaServerConfig *config);
