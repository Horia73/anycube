// Included after twin.cu and train_rank.cu. Emit locations, not just class counts.
K examples(u n, u seed, u length, const float *cdf, const b *wing, const u *back,
           b *pairs, u *centers) {
    u i = ID;
    if (i >= n)
        return;
    b q[24];
    centers[i] = draw_matching(i, seed, length, cdf, wing, back, q);
#pragma unroll
    for (int j = 0; j < 24; j++)
        pairs[24 * i + j] = q[j];
}
K shapes(u n, const b *pairs, const b *bins, const ul *multiplier, b *out) {
    u i = ID;
    if (i < n)
        out[i] = bins[(cycles(pairs + 24 * i) * multiplier[0]) >> 52];
}
