#ifndef VKLLM_SETUP_H
#define VKLLM_SETUP_H

#include <stddef.h>

/* 0 selected, 1 cancelled, -1 error. */
int setup_select(char *model, size_t cap);
int setup_terminal(void);

#endif
