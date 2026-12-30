// Included after twin.cu. Every branch is kept or discarded before pairing.
D int spatial_score(u tag, const b *slot, const short *bias, const short *pair,
                    const b *q, u shape) {
    u group = tag / 48;
    const b *map = slot + 24 * (tag % 48);
    const short *w = pair + 576 * group;
    int score = bias[group * 77 + shape];
#pragma unroll
    for (int j = 0; j < 12; j++)
        score += w[24 * map[q[j]] + map[q[j + 12]]];
    return score;
}

K spatial(u n, const b *pairs, const u *center, const u *classes, const b *bins,
          const ul *seed, const b *ranks, const u *codemap, const b *slot,
          const short *bias, const short *pair, const int *threshold, u cutoff,
          u coarse, u *count, u *rows, b *q, u *c) {
    u i = ID;
    if (i >= n)
        return;
    const b *source = pairs + 32 * i;
    u shape = bins[(cycles(source) * seed[0]) >> 52];
    u id = center[i];
    if (shape >= 77 || ranks[classes[id] * 77 + shape] >= coarse)
        return;
    if (spatial_score(codemap[id], slot, bias, pair, source, shape) < threshold[cutoff])
        return;
    u mask = __activemask(), lane = threadIdx.x & 31;
    u first = __ffs(mask) - 1, base = 0;
    if (lane == first)
        base = atomicAdd(count, __popc(mask));
    u at = __shfl_sync(mask, base, first) + __popc(mask & ((1u << lane) - 1));
    rows[at] = i;
    c[at] = id;
    ((uint4 *)q)[2 * at] = ((const uint4 *)pairs)[2 * i];
    ((uint4 *)q)[2 * at + 1] = ((const uint4 *)pairs)[2 * i + 1];
}
