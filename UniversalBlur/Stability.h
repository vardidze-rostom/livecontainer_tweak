#pragma once
#include <math.h>

typedef struct {
    int confirmed, candidate, count, doubts;
} UBVote;

// Count independent predictions only. Body attributes need stronger evidence.
static inline UBVote UBObserve(UBVote state, double score, int face) {
    double margin = face ? .30 : .43;
    int vote = score >= .5 + margin ? 1 : score <= .5 - margin ? -1 : 0;
    if (vote && vote == state.candidate) {
        if (state.count < 4) state.count++;
    } else if (vote) {
        state.candidate = vote;
        state.count = 1;
    } else if (face) {
        state.candidate = 0;
        state.count = 0;
    }
    if (vote && state.count >= (face ? 2 : 3)) {
        state.confirmed = vote;
        state.doubts = 0;
    } else if (vote == state.confirmed) {
        state.doubts = 0;
    } else if (state.confirmed && ++state.doubts >= 3) {
        state.confirmed = 0;
    }
    return state;
}
static inline int UBTooLarge(double w, double h) {
    return w*h > .64 || (w > .92 && h > .60);
}
