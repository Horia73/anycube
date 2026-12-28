using u = unsigned;
using ull = unsigned long long;
#define D __device__ __forceinline__
#define K extern "C" __global__ void
#define ID (blockIdx.x * blockDim.x + threadIdx.x)
#define MASK ((1u << 29) - 1u)
#define LIMIT (1u << 20)
// A reduced position has sigma equal to identity, centres solved
// in any of four orientations and matching edge and corner parity.
D ull key(ull s, u c) {
    c ^= (0xff00ff * (c & 1)) ^ (0xffff00 * ((c >> 8) & 1));
    ull h = (s ^ (s >> 19)) * 0x9e3779b97f4a7c15ull ^ (c * 0xc2b2ae3d27d4eb4full);
    return h ^ (h >> 31);
}
D ull permute(ull s, ull a, ull b) {
    ull z = 0;
#pragma unroll
    for (u i = 0; i < 12; i++) {
        u j = (a >> (4 * i)) & 15;
        u k = (s >> (4 * j)) & 15;
        z |= ((b >> (4 * k)) & 15) << (4 * i);
    }
    return z;
}
D u centers(const u *t, u c) {
    return (t[c & 255] | t[256 + ((c >> 8) & 255)] | t[512 + ((c >> 16) & 255)]) ^
           (c & (1u << 24));
}
// Nine-move lookahead. A membership test can only trigger more searches.
D ull bitset(ull h) {
    return 1ull << (h & 63) | 1ull << ((h >> 6) & 63) | 1ull << ((h >> 12) & 63) |
           1ull << ((h >> 18) & 63);
}
#define FILTER ((1u << 28) - 1)
K build(u left, u right, const ulonglong2 *sigma, const u *ct, const ulonglong2 *base,
        const u *last, ull *chain, ull *table, ull *filter, const ulonglong2 *one,
        const u *single) {
    u id = ID;
    if (id >= left * right)
        return;
    u j = id / left, k = id % left;
    if (k && ((last[j] >> 16) < 4 || ((last[j] & 15) % 3 == ((sigma[k].x >> 48) & 15) % 3 &&
                                      ((sigma[k].x >> 48) & 15) >= (last[j] & 15))))
        return;
    ulonglong2 p = sigma[k], x = base[j];
    ull s = permute(x.x, p.x, p.y);
    u c = centers(ct + k * 768, x.y);
    ull h = key(s, c);
    u idx = h & MASK;
    ull payload = (h & 0xffffffff00000000ull) | (id + 1);
    chain[id] = atomicExch(table + idx, payload);
    if (k >= 2924) { // all length-4 left halves
        for (u m = 0; m < 17; m++) {
            ulonglong2 y = one[m];
            ull q = key(permute(s, y.x, y.y), centers(single + m * 768, c));
            atomicOr(filter + ((q >> 32) & FILTER), bitset(q));
        }
    }
}
K find(u n, u start, u span, const ulonglong2 *roots, const ulonglong2 *sigma, const u *ct,
       const ull *table, const ull *chain, const ull *filter, u *count, uint4 *out) {
    u i = ID;
    if (i >= span)
        return;
    u k = i % n + start, j = i / n;
    ulonglong2 p = sigma[k], x = roots[j];
    ull s = permute(x.x, p.x, p.y);
    u c = centers(ct + k * 768, x.y);
    ull h = key(s, c);
    ull required = bitset(h);
    bool next = (filter[(h >> 32) & FILTER] & required) == required;
    for (int m = (k == 0 ? 0 : 1); m <= (next ? 17 : 0); m++) {
        ull b = h;
        if (m) {
            ulonglong2 z = sigma[m];
            b = key(permute(s, z.x, z.y), centers(ct + m * 768, c));
        }
        ull row = table[b & MASK];
        while (row) {
            if (!((row ^ b) >> 32)) {
                u slot = atomicAdd(count, 1);
                if (slot < LIMIT)
                    out[slot] = make_uint4(j, k, m, (u)row - 1);
            }
            row = chain[(u)row - 1];
        }
    }
}
