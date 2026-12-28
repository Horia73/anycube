// A Bloom test for 10-move reduction suffixes with a final wide move.
// This file shares the key and permutation operations in reduce.cu.
K build10(u n, u m, const ulonglong2 *sigma, const u *ct, const ulonglong2 *base,
          const unsigned char *first, ull *filter) {
    u i = ID;
    if (i >= n * m)
        return;
    u j = i / n, k = i % n;
    ulonglong2 p = sigma[k], x = base[j];
    u a = p.x >> 48, b = first[j];
    if (a % 3 == b % 3 && a >= b)
        return;
    ull h = key(permute(x.x, p.x, p.y), centers(ct + k * 768, x.y));
    atomicOr(filter + (h >> 32), bitset(h));
}
K shortlist(u n, u start, u span, const ulonglong2 *roots, const ulonglong2 *sigma,
            const u *ct, const ull *filter, u *count, uint4 *list, u cap) {
    u i = ID;
    if (i >= span)
        return;
    u k = i % n + start;
    ulonglong2 p = sigma[k], x = roots[i / n];
    ull s = permute(x.x, p.x, p.y);
    u c = centers(ct + k * 768, x.y);
    ull h = key(s, c);
    ull bits = bitset(h);
    if ((filter[h >> 32] & bits) == bits) {
        u slot = atomicAdd(count, 1);
        if (slot < cap)
            list[slot] = make_uint4(i, c, (u)s, s >> 32);
    }
}
K link10(u n, u width, u start, const uint4 *list, const ulonglong2 *sigma, const u *ct,
         const ull *filter, const ull *table, const ull *chain, const u *idx, u *count,
         uint4 *out) {
    u i = ID;
    if (i >= n * 17)
        return;
    uint4 x = list[i / 17];
    u m = i % 17 + 1;
    ulonglong2 z = sigma[m];
    ull s = permute(x.z | ((ull)x.w << 32), z.x, z.y);
    u c = centers(ct + m * 768, x.y);
    ull h = key(s, c);
    ull bits = bitset(h);
    if ((filter[(h >> 32) & FILTER] & bits) != bits)
        return;
    for (u q = 1; q <= 17; q++) {
        u path = idx[m * 18 + q];
        if (!path)
            continue;
        z = sigma[q];
        ull b = key(permute(s, z.x, z.y), centers(ct + q * 768, c));
        ull row = table[b & MASK];
        while (row) {
            if (!((row ^ b) >> 32)) {
                u slot = atomicAdd(count, 1);
                if (slot < LIMIT)
                    out[slot] =
                        make_uint4(x.x / width, start + x.x % width, path, (u)row - 1);
            }
            row = chain[(u)row - 1];
        }
    }
}
