// Generate canonical 11–13 move suffixes. Position k of a solved wing
// originated at path[k]. The matching and the centre class are invariant
// under rotations of the final solved cube.
D u rng_next(u &x) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return x;
}
D u draw_matching(u i, u seed, u length, const float *cdf, const b *wing,
                  const u *back, b *q) {
    ul init = (((ul)seed) << 32) + i;
    init = (init ^ (init >> 30)) * 0xbf58476d1ce4e5b9ull;
    init = (init ^ (init >> 27)) * 0x94d049bb133111ebull;
    u x = (u)(init ^ (init >> 31)) | 1u;
    u last = 21;
    b path[13];
    for (u j = 0; j < length; j++) {
        float f = (rng_next(x) >> 8) * 0x1p-24f;
        const float *row = cdf + ((length - 1 - j) * 22 + last) * 21;
        u k = 0;
#pragma unroll
        for (u t = 0; t < 20; t++)
            k += f >= row[t];
        last = k;
        path[j] = (b)k;
    }
    u c = 0;
#pragma unroll
    for (int t = 0; t < 24; t++)
        q[t] = t;
    for (int k = length - 1; k >= 0; k--) {
        u m = path[k];
        c = back[c * 21 + m];
#pragma unroll
        for (int t = 0; t < 24; t++)
            q[t] = wing[24 * m + q[t]];
    }
    return c;
}
K simulate(u n, u seed, u length, const float *cdf, const b *wing, const u *back,
           const u *classes, const b *bins, const ul *multiplier, u *hist) {
    u i = ID;
    if (i >= n)
        return;
    b q[24];
    u c = draw_matching(i, seed, length, cdf, wing, back, q);
    u code = bins[(cycles(q) * multiplier[0]) >> 52];
    if (code < 77)
        atomicAdd(hist + classes[c] * 77 + code, 1);
}
