#pragma once

/* Shared completion evidence. Preserve the existing values for tuning records.
   The request owner decides when to stop and how to represent it on the wire. */
typedef enum {
    CHAT_END_UNSET, CHAT_END_EOS, CHAT_END_STOP_SEQUENCE, CHAT_END_BUDGET, CHAT_END_CONTEXT,
    CHAT_END_CANCELLED, CHAT_END_ERROR
} ChatEnd;
