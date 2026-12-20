#pragma once

/* Candidate rows cross the host/device boundary. Keep the order and capacity
   independent of the sampler and the executable graph. */
#define PICK_MAX 64     /* most words kept per row by FWD_PICK */
typedef struct { int n; int id[PICK_MAX]; float v[PICK_MAX]; } Pick;   /* largest first; v: logit after soft cap, penalty and bans */
