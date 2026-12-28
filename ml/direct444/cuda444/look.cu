using u = unsigned;
using ull = unsigned long long;
#define D __device__ __forceinline__
#define K extern "C" __global__ void
#define ID (blockIdx.x * blockDim.x + threadIdx.x)
#define MASK ((1u << 28) - 1u)
D ull mix(ull k) { return (k ^ (k >> 27)) * 0x9e3779b97f4a7c15ull; }
D ull bits(ull x) {
    return 1ull << (x & 63) | 1ull << ((x >> 6) & 63) | 1ull << ((x >> 12) & 63) |
           1ull << ((x >> 18) & 63);
}
D ull hash(const unsigned char *a, const ull *b) {
    ull h = 0;
#pragma unroll
    for (int i = 0; i < 96; i++)
        h += a[i] * b[i];
    return mix(h);
}
K insert7(u n, const ull *keys, const u *labels, ull *table) {
    u i = ID;
    if (i >= n)
        return;
    ull z = mix(keys[i]);
    u idx = (z >> 32) & MASK;
    ull v = (z << 32) | (labels[i] + 1);
    while (atomicCAS(table + idx, 0ull, v))
        idx = (idx + 1) & MASK;
}
K filter8(u n, const unsigned char *states, const ull *weights, ull *filter) {
    u i = ID;
    if (i >= n * n)
        return;
    ull h = hash(states + 96 * (i / n), weights + 96 * (i % n));
    atomicOr(filter + ((h >> 32) & MASK), bits(h));
}
K probe(u n, u steps, const unsigned char *x, const ull *weights, const unsigned char *perm,
        const ull *table, const ull *filter, u *count, uint4 *out) {
    u i = ID;
    if (i >= steps * n)
        return;
    u j = i / steps, m = i % steps;
    auto a = x + 96 * j;
    ull h = hash(a, weights + 96 * m);
    ull bits8 = bits(h);
    if ((filter[(h >> 32) & MASK] & bits8) != bits8)
        return;
    for (u k = 0; k < 19; k++) {
        if (k) {
            ull v = 0;
#pragma unroll
            for (int r = 0; r < 96; r++)
                v += a[perm[96 * m + r]] * weights[96 * k + r];
            h = mix(v);
        }
        u pos = (h >> 32) & MASK;
        while (ull v = table[pos]) {
            if ((u)(v >> 32) == (u)h) {
                u slot = atomicAdd(count, 1);
                if (slot < 4096)
                    out[slot] = make_uint4(j, m, k, (u)v - 1);
            }
            pos = (pos + 1) & MASK;
        }
    }
}
