#pragma once
#include <stddef.h>
#include <stdio.h>

enum { MODEL_PROFILE_STAMP_CAP = 128 };

/* A generated profile sits beside the resolved local model. */
int model_profile_path(const char *model, char *path, size_t cap);
/* Write the versioned first line without a newline. Both writers return 0 on success. */
int model_profile_stamp(const char *model, char *stamp, size_t cap);
/* 1 exact match, 0 absent, -1 stale, invalid or unreadable. */
int model_profile_match(const char *path, const char *stamp);
/* 1 recognized generated header, 0 absent, -1 unrelated or unreadable. */
int model_profile_owned(const char *path);
FILE *model_profile_open(const char *path);  /* read-only regular file, no final symlink */
