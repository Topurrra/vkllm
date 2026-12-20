#pragma once
#include "runtime/public/text_runtime.h"

/* Command-line adapter around the shared runtime. */
int text_cli_run(const char *path, const TextRuntimeOptions *opts,
                 const TextRequest *request, int interactive, int legacy);
int text_cli(int argc, char **argv);
