using u = unsigned;
using ull = unsigned long long;
#define D __device__ __forceinline__
#define K extern "C" __global__ void
#define ID (blockIdx.x * blockDim.x + threadIdx.x)
#define SIZE (1u << STAGE_BITS)
#define FULL ((1u << 27) - 1)
#define MASK 0xffffffu
#define BLOCK 19683
#define MAX_HITS 1048576u

D u apply(const u *t, u x) {
    return t[x & 255] | t[256 + ((x >> 8) & 255)] | t[512 + (x >> 16)];
}
// Two of the three axis masks. Opposite colours can go to either face,
// and any permutation of the three axes is a valid goal.
D ull norm(u x, u y) {
    u z = MASK ^ x ^ y;
    return (ull)min(x, min(y, z)) | ((ull)max(x, max(y, z)) << 24);
}
D u addr(ull key) {
    return ((key ^ (key >> 19)) * 0x9e3779b97f4a7c15ull) >> (64 - STAGE_BITS);
}
D u lookup(ull key, const ull *table) {
    u i = addr(key);
    for (;;) {
        ull x = table[i];
        if ((x & 0xffffffffffffull) == key)
            return i;
        if (!x)
            return SIZE;
        i = (i + 1) & (SIZE - 1);
    }
}
D u inverse(u m) { return (m / 3) * 3 + 2 - m % 3; }
K expand(u n, const u *front, u *next, u *count, const u *perm, ull *table, u *down, u *same,
         u d, u *par) {
    u i = ID;
    if (i >= n * 27)
        return;
    u m = i % 27;
    ull x = table[front[i / 27]];
    // Reversing a quarter-wide move swaps the two parity classes.
    u bits = par[front[i / 27]];
    if (m >= 18 && m % 3 != 1)
        bits = ((bits & 1) << 1) | (bits >> 1);
    auto p = perm + m * 768;
    ull key = norm(apply(p, x & MASK), apply(p, (x >> 24) & MASK));
    u j = addr(key);
    for (;;) {
        ull val = atomicCAS(table + j, 0ull, key | ((ull)d << 48));
        if (!val) {
            u newidx = atomicAdd(count, 1);
            if (d < 8)
                next[newidx] = j;
            atomicOr(par + j, bits);
            atomicOr(down + j, 1u << inverse(m));
            return;
        }
        if ((val & 0xffffffffffffull) == key) {
            if ((val >> 48) == d) {
                atomicOr(par + j, bits);
                atomicOr(down + j, 1u << inverse(m));
            }
            if ((val >> 48) == d - 1)
                atomicOr(same + j, 1u << inverse(m));
            return;
        }
        j = (j + 1) & (SIZE - 1);
    }
}
D bool odd(u m) { return m >= 18 && m % 3 != 1; }
// A word has six, six and up to four base-27 digits, then metadata.
D uint4 add(uint4 w, u depth, u m) {
    if (depth == 15) {
        w.z = ((w.z & 32767) * 27 + m) | (m << 20);
        return w;
    }
    if (depth < 6)
        w.x = 27 * w.x + m;
    else if (depth < 12)
        w.y = 27 * w.y + m;
    else
        w.z = (w.z & 1023) * 27 + m;
    w.z = depth == 14 ? w.z | (m << 15) : (w.z & 1023) | (m << 10);
    return w;
}
D u reserve(u *cnt, bool valid) {
    u mask = __ballot_sync(__activemask(), valid);
    if (!valid)
        return ~0u;
    u lane = threadIdx.x & 31;
    u first = __ffs(mask) - 1, base = 0;
    if (lane == first)
        base = atomicAdd(cnt, __popc(mask));
    base = __shfl_sync(mask, base, first);
    return base + __popc(mask & ((1u << lane) - 1));
}
K init(u n, const uint4 *in, const u *perm, const ull *table, u *cnt, uint4 *out, u cap,
       u depth, u rem, u offline, const u *par) {
    u i = ID;
    if (i >= n * 27)
        return;
    uint4 a = in[i / 27];
    u m = i % 27, last = (a.z >> 10) & 31;
    if (last != 31 && m / 3 % 3 == last / 3 % 3 && m / 3 <= last / 3)
        return;
    uint4 w = add(a, depth, m);
    w.z |= (a.z ^ (odd(m) << 15)) & 32768;
    auto p = perm + m * 768;
    u x = apply(p, a.w & MASK), y = apply(p, ((a.w >> 24) | (a.z >> 16 << 8)));
    bool ok = true;
    if (!offline) {
        u s = lookup(norm(x, y), table);
        ok = s != SIZE && ((table[s] >> 48) < rem ||
                           ((table[s] >> 48) == rem && (par[s] & (1u << ((w.z >> 15) & 1)))));
        w.w = s;
    } else {
        w.w = x | (y << 24);
        w.z |= y >> 8 << 16;
    }
    u j = reserve(cnt, ok);
    if (j < cap)
        out[j] = w;
}
// Expand all centre-compatible paths. Once staged, emit each legal
// wing-parity candidate without storing a whole extra level of paths.
K advance(u n, const uint4 *in, const u *perm, const ull *table, const u *down, const u *same,
          const u *allowed, u *cnt, uint4 *out, u cap, u depth, u rem, u *nh, uint4 *hits,
          u lim, const u *par, u split) {
    u i = ID;
    if (i >= n)
        return;
    uint4 w = in[i];
    ull v = table[w.w];
    u d = v >> 48, shift = depth == 15 ? 15 : 10, last = (w.z >> shift) & 31,
      parity = (w.z >> (shift + 5)) & 1;
    u mask = down[w.w];
    if (d < rem)
        mask |= same[w.w];
    if (d + 1 < rem)
        mask = FULL;
    mask &= allowed[last];
    while (mask) {
        u m = __ffs(mask) - 1;
        mask &= mask - 1;
        u q = parity ^ odd(m);
        if (rem == 1 && (q || (split ? !odd(m) : m % 3 == 1)))
            continue;
        uint4 z = add(w, depth, m);
        z.z |= q << (depth == 14 ? 20 : 15);
        if (rem > 1) {
            auto p = perm + m * 768;
            u s = lookup(norm(apply(p, v & MASK), apply(p, (v >> 24) & MASK)), table);
            if (s == SIZE || (table[s] >> 48) >= rem)
                continue;
            if ((table[s] >> 48) == rem - 1 && !(par[s] & (1u << q)))
                continue;
            if (rem == 2 && (table[s] >> 48) == 0 && q)
                continue;
            // When the centres are already staged, keep the parent and
            // let the matching lookup cover all 21 preserving moves.
            if (split && rem == 2 && (table[s] >> 48) == 0) {
                u id = reserve(nh, true);
                if (id < lim)
                    hits[id] = z;
                continue;
            }
            z.w = s;
            u j = reserve(cnt, true);
            if (j < cap)
                out[j] = z;
            if ((table[s] >> 48) != 0 || q || m % 3 == 1)
                continue;
        }
        u j = reserve(nh, true);
        if (j < lim)
            hits[j] = z;
    }
}
// Precompute the 3- and 4-turn images of the three low-wing sets.
// The same tail occurs on many paths even within a single request.
K low_images(const u *wp, const u *lows, u *images) {
    u i = ID;
    if (i >= 3 * BLOCK * 28)
        return;
    u x = lows[i % 3];
    u k = i / 3;
    if (k >= BLOCK) {
        k -= BLOCK;
        x = apply(wp + (BLOCK + k % 27) * 768, x);
        k /= 27;
    }
    images[i] = apply(wp + k * 768, x);
}
// Map each low wing mask backwards through up to 16 moves. A pairable
// edge contributes exactly one low wing with an even number flipped.
K pairable(u n, const uint4 *in, const u *wp, const u *start, const u *lows, u *cnt,
           uint4 *out, u depth, u off, u radix, const u *images) {
    u i = ID;
    if (i >= n)
        return;
    uint4 w = in[i];
    u m = (w.z >> (depth == 16 ? 20 : depth == 15 ? 15 : 10)) & 31;
    u lo = m < 18 ? m / 3 % 3 : 0;
    u hi = m < 18 ? lo + 1 : 3;
    for (u f = lo; f < hi; f++) {
        u x = lows[f];
        if (depth == 16)
            x = images[(BLOCK + (w.z & 0xfffff)) * 3 + f];
        else if (depth == 15)
            x = images[(w.z & 32767) * 3 + f];
        else if (depth > 12)
            x = apply(wp + (off + (w.z & 1023)) * 768, x);
        if (depth > 9)
            x = apply(wp + ((depth >= 12 ? 0 : off) + w.y % radix) * 768, x);
        if (depth >= 9)
            x = apply(wp + (w.y / radix) * 768, x);
        else if (depth > 6)
            x = apply(wp + (off + w.y) * 768, x);
        x = apply(wp + (w.x % BLOCK) * 768, x);
        x = apply(wp + (w.x / BLOCK) * 768, x);
        x = apply(start, x);
        if (((x ^ (x >> 12)) & 4095) == 4095 && (__popc(x >> 12) & 1) == 0) {
            u j = atomicAdd(cnt, 1);
            w.w = f;
            if (j < MAX_HITS)
                out[j] = w;
        }
    }
}

// At depth twelve the first two base-27 words are complete. Look up
// the last four turns together and emit only new late quarter turns.
K late(u n, const uint4 *parents, const ull *table, const u *allowed,
       const ulonglong2 *index, const u *ends, u bits, u *count, uint4 *hits, u lim) {
    u i = ID;
    if (i >= n)
        return;
    uint4 w = parents[i];
    ull key = (table[w.w] & 0xffffffffffffull) | ((ull)((w.z >> 15) & 1) << 48);
    u slot = (key * 0x9e3779b97f4a7c15ull) >> (64 - bits);
    ulonglong2 v = index[slot];
    while (v.x && v.x != key) {
        slot = (slot + 1) & ((1u << bits) - 1);
        v = index[slot];
    }
    u mask = allowed[(w.z >> 10) & 31];
    for (u k = (u)v.y; k < (v.y >> 32); k++) {
        u code = ends[k];
        u id = reserve(count, mask & (1u << (code >> 20)));
        if (id < lim)
            hits[id] = make_uint4(w.x, w.y, code & 0xfffff, 0);
    }
}
