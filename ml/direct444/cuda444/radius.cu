// Outer paths. Each state has 48 independent facelets after reduction.
using u = unsigned;
using ul = unsigned long long;
#define K extern "C" __global__ void
#define D __device__ __forceinline__
#define IX (blockIdx.x * blockDim.x + threadIdx.x)
#define MASK ((1u << 31) - 1)
#define WIDTH 48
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
// All states reached in at most nine turns (4 plus 5).
K make9(u n, u m, const unsigned char *x, const u *w, ul *filter) {
    u i = IX;
    if (i >= n * m)
        return;
    u j = i / m, k = i % m;
    ul h = hash(x + j * WIDTH, w + k, m);
    atomicOr(filter + (h >> 32), mask(h));
}
K screen(u n, u m, u depth, const unsigned char *x, const u *w, const ul *filter, u *count,
         uint2 *list, u cap) {
    u i = IX;
    if (i >= n * m)
        return;
    u j = i / m, k = i % m;
    ul h = hash(x + j * WIDTH, w + k, m);
    ul bits = mask(h);
    if ((filter[h >> 32] & bits) == bits) {
        u slot = atomicAdd(count, 1);
        if (slot < cap)
            list[slot] = make_uint2(j, k);
    }
}
K verify9(u n, int d, const uint2 *list, const unsigned char *x, const unsigned char *p,
          const u *w, const ul *table, u *count, uint4 *out) {
    u i = IX;
    if (i >= n * 19)
        return;
    u j = i / 19, k = i % 19;
    auto q = list[j];
    auto a = x + q.x * WIDTH;
    ul h;
    if (!d)
        h = hash(a, w + k, 19);
    else {
        const unsigned char *perm = p + q.y * WIDTH;
        unsigned char r[WIDTH];
#pragma unroll
        for (int t = 0; t < WIDTH; t++)
            r[t] = a[perm[t]];
        h = hash(r, w + k, 19);
    }
    u at = h & MASK;
    while (ul v = table[at]) {
        if (!((v ^ h) >> 32)) {
            u slot = atomicAdd(count, 1);
            if (slot < 8192)
                out[slot] = make_uint4(q.x, q.y, k, (u)v - 1);
        }
        at = (at + 1) & MASK;
    }
}
