// The same meet kernels support both full and outer-only paths.
using u = unsigned;
using ul = unsigned long long;
#define K extern "C" __global__ void
#define D __device__ __forceinline__
#define IX (blockIdx.x * blockDim.x + threadIdx.x)
#ifdef FULL_CUBE
#define WIDTH 96
#define SLOTS 28
#define TABLE_BITS 28
#define FILTER_BITS 30
#else
#define WIDTH 48
#define SLOTS 19
#define TABLE_BITS 31
#define FILTER_BITS 32
#endif
#define MASK ((1u << TABLE_BITS) - 1)
D u bucket(ul h) { return h >> (64 - FILTER_BITS); }
D ul mix(ul z) { return (z ^ (z >> 31)) * 0x9e3779b97f4a7c15ull; }
D ul hash(const unsigned char *a, const u *b, u step) {
    u x = 0, y = 0;
#pragma unroll
    for (int i = 0; i < WIDTH; i++) {
        x += a[i] * b[step * i];
        y += a[i] * b[step * (i + WIDTH)];
    }
    return mix(((ul)y << 32) + x);
}
D ul mask(ul x) {
    return 1ull << (x & 63) | 1ull << ((x >> 6) & 63) | 1ull << ((x >> 12) & 63) |
           1ull << ((x >> 18) & 63);
}
K make8(u n, const unsigned char *x, const u *w, const unsigned char *first,
        const unsigned char *last, ul *table) {
    u i = IX;
    if (i >= n * n)
        return;
    u j = i / n, k = i % n;
    u p = last[j], q = first[k];
    if (k && (p == 255 || (p % 3 == q % 3 && p >= q)))
        return;
    ul h = hash(x + WIDTH * j, w + k, n);
    u at = h & MASK;
    ul v = (h & 0xffffffff00000000ull) | (i + 1);
    while (atomicCAS(table + at, 0ull, v))
        at = (at + 1) & MASK;
}
// Build a filter one turn beyond the path index (4+5 or 3+4).
K make9(u n, u m, const unsigned char *x, const u *w, ul *filter) {
    u i = IX;
    if (i >= n * m)
        return;
    u j = i / m, k = i % m;
    ul h = hash(x + j * WIDTH, w + k, m);
    atomicOr(filter + bucket(h), mask(h));
}
K screen(u n, u m, u depth, const unsigned char *x, const u *w, const ul *filter, u *count,
         uint2 *list, u cap) {
    u i = IX;
    if (i >= n * m)
        return;
    u j = i / m, k = i % m;
    ul h = hash(x + j * WIDTH, w + k, m);
    ul bits = mask(h);
    if ((filter[bucket(h)] & bits) == bits) {
        u slot = atomicAdd(count, 1);
        if (slot < cap)
            list[slot] = make_uint2(j, k);
    }
}
K verify9(u n, int d, const uint2 *list, const unsigned char *x, const unsigned char *p,
          const u *w, const ul *table, u *count, uint4 *out
#ifdef PAIR_GOALS
          , const unsigned char *goals, const unsigned char *short_paths,
          const unsigned char *inverse, const unsigned char *centres, u side
#endif
          ) {
    u i = IX;
    if (i >= n * SLOTS)
        return;
    u j = i / SLOTS, k = i % SLOTS;
    auto q = list[j];
    auto a = x + q.x * WIDTH;
    ul h;
    if (!d)
        h = hash(a, w + k, SLOTS);
    else {
        const unsigned char *perm = p + q.y * WIDTH;
        unsigned char r[WIDTH];
#pragma unroll
        for (int t = 0; t < WIDTH; t++)
            r[t] = a[perm[t]];
        h = hash(r, w + k, SLOTS);
    }
    u at = h & MASK;
    while (ul v = table[at]) {
        if (!((v ^ h) >> 32)) {
#ifdef PAIR_GOALS
            // Projected matches can flood the output when only centres differ.
            // Test the centre action of prefix, single, right^-1, left^-1.
            u label = (u)v - 1;
            const auto left = inverse + (label / side) * WIDTH;
            const auto right = inverse + (label % side) * WIDTH;
            const auto single = short_paths + k * WIDTH;
            const auto prefix = p + q.y * WIDTH;
            const auto goal = goals + q.x * WIDTH;
            bool ok = true;
            for (u t = 0; t < 24; ++t) {
                u site = centres[t];
                if (a[prefix[single[right[left[site]]]]] != goal[site]) {
                    ok = false;
                    break;
                }
            }
            if (!ok) {
                at = (at + 1) & MASK;
                continue;
            }
#endif
            u slot = atomicAdd(count, 1);
            if (slot < 8192)
                out[slot] = make_uint4(q.x, q.y, k, (u)v - 1);
        }
        at = (at + 1) & MASK;
    }
}
