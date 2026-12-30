using u = unsigned;
using ul = unsigned long long;
using b = unsigned char;
#define D __device__ __forceinline__
#define K extern "C" __global__ void
#define ID (blockIdx.x * blockDim.x + threadIdx.x)
#define MASK ((1u << 30) - 1)
#define SHORT_MASK ((1u << 26) - 1)
#define LABEL ((1ull << 35) - 1)
#define CAP (1u << 22)
D u coord(u a, u c, u d) {
    if (a >= 35) {
        a = 69 - a;
        d = 69 - d;
    }
    if (c >= 35) {
        c = 69 - c;
        d = 69 - d;
    }
    return a + 35 * c + 1225 * d;
}
K centers(u n, const b *perm, const b *value, const b *rank, b *steps) {
    u i = ID;
    if (i >= 210 * n)
        return;
    u k = i % n, j = i / n;
    const b *p = perm + 24 * k + 8 * (j / 70);
    u bits = value[j % 70], out = 0;
#pragma unroll
    for (u v = 0; v < 8; v++)
        out |= ((bits >> v) & 1) << (p[v] % 8);
    steps[i] = rank[out];
}
D ul mix(ul h, u c) {
    h ^= c * 0x9e3779b97f4a7c15ull;
    return (h ^ (h >> 30)) * 0xc2b2ae3d27d4eb4full;
}
D ul bits(ul h) {
    return 1ull << (h & 63) | 1ull << ((h >> 6) & 63) | 1ull << ((h >> 12) & 63) |
           1ull << ((h >> 18) & 63);
}
D ul hash(const b *p, const b *q, const ul *r, u c) {
    ul v = 0;
#pragma unroll
    for (int j = 0; j < 12; j++)
        v ^= r[24 * p[q[j]] + p[q[j + 12]]];
    return mix(v, c);
}
D bool ordered(u a, u c) { return a / 3 % 3 != c / 3 % 3 || a / 3 < c / 3; }
// A returning path may use any turns between the two staging boundaries.
// There is room for 2^29 additional labels above the ordinary 4+5 codes.
#define RETURN_BASE ((1ull << 35) - (1ull << 29))
K returns(u n, u m, const u *ends, const u *lo, const b *left, const b *right,
          const b *lc, const b *rc, const b *lw, const b *rw, const b *rank,
          const u *core, const ul *r, u *heads, u *shorter, ul *data, u *chain,
          u *count, u base, u limit, b *labels, b *layers) {
    u i = ID;
    if (i >= n)
        return;
    u low = 0, high = m;
    while (low < high) {
        u k = (low + high) / 2;
        if (ends[k] <= i)
            low = k + 1;
        else
            high = k;
    }
    u j = low, a = lo[j] + i - (j ? ends[j - 1] : 0);
    if (!ordered(left[5 * a + 3], right[5 * j]))
        return;
    u mask = 0;
#pragma unroll
    for (int k = 0; k < 3; k++) {
#pragma unroll
        for (int t = 0; t < 4; t++)
            mask |= 1u << lc[24 * a + rc[24 * j + k * 8 + t]];
    }
    u c = coord(rank[mask & 255], rank[(mask >> 8) & 255], rank[mask >> 16]);
    if (core[c] / 48 != c)
        return;
    const b *p = lw + 24 * a, *q = rw + 24 * j;
    ul h = hash(p, q, r, c);
    bool nine = right[5 * j + 4] != 27;
    u id = atomicAdd(count, 1);
    if (id >= limit)
        return;
    u tag = id - base;
    data[id] = (h & ~LABEL) | (RETURN_BASE + tag);
    u *slot = nine ? heads + ((u)h & MASK) : shorter + ((u)h & SHORT_MASK);
    chain[id] = atomicExch(slot, id);
#pragma unroll
    for (int k = 0; k < 9; k++) {
        b turn = k < 4 ? left[5 * a + k] : right[5 * j + k - 4];
        labels[9 * tag + k] = turn == 27 ? 36 : turn;
    }
    if (nine) {
        u row = atomicAdd(count + 1, 1);
        if (row >= (1u << 26))
            return;
        b *dst = layers + row * 32;
#pragma unroll
        for (int k = 0; k < 24; k++)
            dst[k] = p[q[k]];
        ((u *)dst)[6] = c;
    }
}

// Mark both filters, so a new nine-turn path can also be found behind
// one or two of the ordinary preserving turns. No intermediate queue.
K extend_returns(u n, const b *layers, const u *offset, const b *moves, const u *centers,
                 const ul *r, ul *ten, ul *eleven) {
    u i = ID;
    if (i >= n * 32)
        return;
    const b *p = layers + (i / 32) * 32;
    u c = ((const u *)p)[6];
    for (u j = offset[c] + i % 32; j < offset[c + 1]; j += 32) {
        const b *s = moves + 32 * j;
        u v = centers[j];
        ul h = hash(s, p, r, v);
        atomicOr(ten + ((h >> 32) & MASK), bits(h));
        b q[24];
#pragma unroll
        for (int k = 0; k < 24; k++)
            q[k] = s[p[k]];
        for (u k = offset[v]; k < offset[v + 1]; k++) {
            ul a = hash(moves + 32 * k, q, r, centers[k]);
            atomicOr(eleven + (a >> 32), bits(a));
        }
    }
}

K build(u n, u m, u first, u depth, const b *steps, const b *pw, const b *end, const u *info,
        const b *rw, const u *core, const ul *r, u *heads, u *shorter, u five, ul *data, u *chain, ul *filter,
        u *count, u *seen, b *layers) {
    u i = ID;
    if (i >= n * m)
        return;
    u a = i % n, j = i / n + first;
    u x = info[j], last = end[a];
    if (j && ((last & 32) || !ordered(last, (x >> 24) & 31)))
        return;
    u c = coord(steps[(x & 255) * n + a], steps[(70 + ((x >> 8) & 255)) * n + a],
                steps[(140 + ((x >> 16) & 255)) * n + a]);
    if (core[c] / 48 != c)
        return;
    ul h = hash(pw + a * 32, rw + j * 32, r, c);
    if (depth == 10) {
        atomicOr(filter + ((h >> 32) & MASK), bits(h));
        if (atomicExch(seen + ((u)h & ((1u << 29) - 1)), (u)(h >> 32)) == (u)(h >> 32))
            return;
        u ix = atomicAdd(count + 1, 1);
        if (ix >= (1u << 26))
            return;
        b *row = layers + ix * 32;
#pragma unroll
        for (int l = 0; l < 24; l++)
            row[l] = pw[a * 32 + rw[j * 32 + l]];
        ((u *)row)[6] = c;
    } else {
        u idx = atomicAdd(count, 1);
        if (idx >= 830000000u)
            return;
        data[idx] = (h & ~LABEL) | ((ul)j * n + a);
        u *slot = j < five ? shorter + ((u)h & SHORT_MASK) : heads + ((u)h & MASK);
        chain[idx] = atomicExch(slot, idx);
    }
}
K grow(u n, const b *layers, const u *offset, const b *moves, const u *centers, const ul *r,
       ul *filter) {
    u i = ID;
    if (i >= n * 8)
        return;
    const b *p = layers + (i / 8) * 32;
    u c = ((const u *)p)[6];
    for (u j = offset[c] + i % 8; j < offset[c + 1]; j += 8) {
        ul h = hash(moves + 32 * j, p, r, centers[j]);
        atomicOr(filter + (h >> 32), bits(h));
    }
}
// Store the matching as the two locations of each of the 12 edge types.
// Proper colour relabelling before the coordinate projection fixes handedness.
K prepare(u n, const b *full, const b *site, const b *edge, const b *ep, const b *axis,
          const b *colors, const b *rank, b *pairs, u *center) {
    u i = ID;
    if (i >= n)
        return;
    const b *s = full + 96 * i;
    u h = axis[9 * (s[site[0]] % 3) + 3 * (s[site[8]] % 3) + s[site[16]] % 3];
    u x = 0;
#pragma unroll
    for (int k = 0; k < 24; k++) {
        x |= (colors[h * 6 + s[site[k]]] < 3) << k;
        u v = ep[6 * s[edge[2 * k]] + s[edge[2 * k + 1]]];
        pairs[i * 32 + v] = k;
    }
    center[i] = coord(rank[x & 255], rank[(x >> 8) & 255], rank[x >> 16]);
}
D void answer(u id, u k, u meta, ul h, const u *heads, const ul *data, const u *chain,
              u *count, uint4 *out, u exact, u mask = MASK) {
    u slot = heads[h & mask];
    for (u probes = 0; slot != ~0u && probes < 64; probes++) {
        ul v = data[slot];
        u next = chain[slot];
        if (!((v ^ h) >> 35) && (v & LABEL) >= exact) {
            u j = atomicAdd(count, 1);
            if (j < CAP)
                out[j] = make_uint4(id, k, (u)v, ((v >> 32) & 7) | (meta << 3));
        }
        slot = next;
    }
}
K probe(u n, u m, u start, u width, const b *pairs, const u *center, const u *routes,
        const b *sites, const ul *r, const ul *ten, const ul *filter, const u *heads, const u *shorter,
        const ul *data, const u *chain, u *count, uint4 *out, uint2 *need) {
    u i = ID;
    if (i >= n * m)
        return;
    u j = i / m, k = i % m + start;
    u route = routes[center[j] * width + k];
    ul h = hash(sites + (k * 48 + route % 48) * 32, pairs + j * 32, r, route / 48);
    if (k == 0) {
        answer(j, k, route % 48, h, shorter, data, chain, count, out, 0, SHORT_MASK);
        answer(j, k, route % 48, h, heads, data, chain, count, out, 0);
    }
    ul mask = bits(h);
    if (!k && (ten[(h >> 32) & MASK] & mask) == mask) {
        u z = atomicAdd(count + 1, 1);
        if (z < CAP)
            need[z] = make_uint2(i, route | 0x80000000u);
    }
    if ((filter[h >> 32] & mask) == mask) {
        u z = atomicAdd(count + 1, 1);
        if (z < CAP)
            need[z] = make_uint2(i, route);
    }
}
K step(u n, u m, u start, u width, const uint2 *need, const b *pairs, const u *routes,
       const b *sites, const ul *r, const ul *ten, u *count, uint4 *out) {
    u i = ID;
    if (i >= n * 21)
        return;
    uint2 v = need[i / 21];
    u j = v.x / m, k = v.x % m + start;
    u move = i % 21 + 1;
    if (v.y >> 31) {
        if (move == 1) {
            u w = atomicAdd(count + 1, 1);
            if (w < CAP)
                out[w] = make_uint4(v.x, v.y & 0x7fffffffu, 0, 0);
        }
        return;
    }
    u route = routes[(v.y / 48) * width + move];
    const b *q = pairs + j * 32;
    const b *p = sites + (k * 48 + v.y % 48) * 32;
    const b *s = sites + (move * 48 + route % 48) * 32;
    ul z = 0;
#pragma unroll
    for (int t = 0; t < 12; t++)
        z ^= r[24 * s[p[q[t]]] + s[p[q[t + 12]]]];
    ul h = mix(z, route / 48);
    if ((ten[(h >> 32) & MASK] & bits(h)) == bits(h)) {
        u w = atomicAdd(count + 1, 1);
        if (w < CAP)
            out[w] = make_uint4(v.x, route, v.y % 48, move);
    }
}
K verify(u n, u m, u start, u width, const uint4 *need, const b *pairs, const u *routes,
         const b *sites, const ul *r, const u *heads, const ul *data, const u *chain,
         u *count, uint4 *out, u exact) {
    u i = ID;
    if (i >= n * 21)
        return;
    uint4 v = need[i / 21];
    u j = v.x / m, k = v.x % m + start;
    u move = i % 21 + 1;
    u route = routes[(v.y / 48) * width + move];
    const b *q = pairs + j * 32;
    const b *p = sites + (k * 48 + v.z) * 32;
    const b *s = sites + (v.w * 48 + v.y % 48) * 32;
    const b *t = sites + (move * 48 + route % 48) * 32;
    ul z = 0;
#pragma unroll
    for (int l = 0; l < 12; l++)
        z ^= r[24 * t[s[p[q[l]]]] + t[s[p[q[l + 12]]]]];
    ul h = mix(z, route / 48);
    u meta = v.z + 48 * (v.w + 22 * (v.y % 48 + 48 * (move + 22 * (route % 48))));
    answer(j, k, meta, h, heads, data, chain, count, out, exact);
}
K decode(u n, u nl, const uint4 *hits, const b *front, const b *left, const b *right,
         const b *sym, const b *returns_table, b *word, u *rows, u *count) {
    u i = ID;
    if (i >= n)
        return;
    auto h = hits[i];
    ul code = h.z | ((ul)(h.w & 7) << 32);
    u meta = h.w >> 3, rot = meta % 48, step = (meta / 48) % 22, rot2 = meta / (48 * 22);
    u extra = (rot2 / 48) % 22, rot3 = rot2 / (48 * 22);
    rot2 %= 48;
    u a = code % nl, j = code / nl;
    b seq[15];
    u d = 0;
#pragma unroll
    for (u k = 0; k < 5; k++)
        if (front[5 * h.y + k] < 36)
            seq[d++] = front[5 * h.y + k];
    if (step)
        seq[d++] = sym[rot * 37 + front[step * 5]];
    if (extra)
        seq[d++] = sym[rot * 37 + sym[rot2 * 37 + front[extra * 5]]];
    u split = d;
#pragma unroll
    for (u k = 0; k < 10; k++) {
        u x;
        if (code >= RETURN_BASE)
            x = k < 9 ? returns_table[9 * (u)(code - RETURN_BASE) + k] : 36;
        else
            x = k < 5 ? left[a * 5 + k] : right[j * 5 + k - 5];
        if (x < 36)
            seq[d++] = sym[rot * 37 + sym[rot2 * 37 + sym[rot3 * 37 + x]]];
    }
    if (extra && d - split != 9)
        return;
    if (d && seq[d - 1] < 18)
        return;
    for (u k = 1; k < d; k++)
        if (seq[k - 1] / 3 == seq[k] / 3)
            return;
    u id = atomicAdd(count, 1);
    rows[id] = h.x;
    for (int k = 0; k < 15; k++)
        word[id * 15 + k] = k < d ? seq[k] : 36;
}
// Apply the returned tail on all corners and wings. Besides centre
// orientation, retain a flag for whether pairing can finish using turns
// of the outer faces only.
K finish(u n, const b *states, const u *rows, const b *paths, const b *perm, const b *sites,
         b *buf) {
    u i = ID;
    if (i >= n * 52)
        return;
    const b *q = paths + 15 * (i / 52);
    u k = sites[i % 52];
#pragma unroll
    for (int r = 4; r >= 0; r--) {
        const b *m = q + 3 * r;
        k = perm[((m[0] * 37 + m[1]) * 37 + m[2]) * 96 + k];
    }
    buf[i] = states[rows[i / 52] * 96 + k];
}
D u digit(uint4 a, u len, u i) {
    u code = i < 6 ? a.x : i < 12 ? a.y : a.z;
    for (int k = min(i / 6 * 6 + 5, len - 1); k > i; k--)
        code /= 27;
    return code % 27;
}
K reduce_root(u n, u d, const b *buf, const b *home, const b *colors, const b *corners,
              const b *ep, const u *rows, const b *paths, const uint4 *parents, b *data,
              ul *keys, b *words, u *lengths, u *count) {
    u i = ID;
    if (i >= n)
        return;
    const b *s = buf + i * 52;
    u h = home[36 * s[48] + 6 * s[49] + s[50]];
    if (h == 255)
        return;
    const b *p = colors + h * 6;
    u parity = 0;
#pragma unroll
    for (int j = 0; j < 2; j++) {
        u seen = 0;
        for (int k = 0; k < (j ? 12 : 8); k++) {
            const b *v = s + (j ? 24 + 2 * k : 3 * k);
            u label = j ? (ep[6 * p[v[0]] + p[v[1]]] % 12)
                        : corners[36 * p[v[0]] + 6 * p[v[1]] + p[v[2]]];
            parity += __popc(seen >> label);
            seen |= 1u << label;
        }
    }
    if (parity & 1)
        return;
    auto a = parents[rows[i]];
    const b *q = paths + i * 15;
    if (q[0] != 36 && digit(a, d, d - 1) / 3 == q[0] / 3)
        return;
    u slot = atomicAdd(count, 1);
    ul hash = 0;
#pragma unroll
    for (int j = 0; j < 48; j++) {
        unsigned char c = p[s[j]];
        data[48 * slot + j] = c;
        hash = 7 * hash + c;
    }
    keys[slot] = hash;
    for (int j = 0; j < d; j++)
        words[32 * slot + j] = digit(a, d, j);
    u len = d;
    while (len < d + 15 && q[len - d] < 36) {
        words[32 * slot + len] = q[len - d];
        len++;
    }
    lengths[slot] = len;
}
// Overlay the current and solved edge matchings. The resulting 2-regular
// multigraph has twelve vertices. Each connected component is a cycle,
// including loops and parallel edges. A base-13 digit counts each size.
D ul cycles(const b *q) {
    ul lo = 0, hi = 0;
#pragma unroll
    for (int j = 0; j < 12; j++) {
        u x = q[j], y = q[j + 12];
        ul a = (ul)(y % 12) << (4 * (x % 12));
        ul b1 = (ul)(x % 12) << (4 * (y % 12));
        lo |= (x < 12 ? a : 0) | (y < 12 ? b1 : 0);
        hi |= (x >= 12 ? a : 0) | (y >= 12 ? b1 : 0);
    }
    u left = 4095;
    ul z = 0;
    while (left) {
        u root = __ffs(left) - 1, at = root, prev = 12;
        ul power = 1;
        for (int step = 0; step < 12; step++) {
            left &= ~(1u << at);
            u x = (lo >> (at * 4)) & 15, y = (hi >> (at * 4)) & 15;
            u next = x == prev ? y : x;
            if (next == root)
                break;
            prev = at;
            at = next;
            power *= 13;
        }
        z += power;
    }
    return z;
}
K prioritize(u n, const b *pairs, const u *center, const u *classes, const b *bins,
             const ul *seed, const b *ranks, u cutoff, u *count, u *rows, b *q, u *c) {
    u i = ID;
    if (i >= n)
        return;
    ul h = cycles(pairs + 32 * i);
    u shape = bins[(h * seed[0]) >> 52];
    u rank = shape < 77 ? ranks[classes[center[i]] * 77 + shape] : 255;
    if (rank >= cutoff)
        return;
    u mask = __activemask(), lane = threadIdx.x & 31;
    u first = __ffs(mask) - 1, base = 0;
    if (lane == first)
        base = atomicAdd(count, __popc(mask));
    u slot = __shfl_sync(mask, base, first) + __popc(mask & ((1u << lane) - 1));
    rows[slot] = i;
    c[slot] = center[i];
    ((uint4 *)q)[2 * slot] = ((const uint4 *)pairs)[2 * i];
    ((uint4 *)q)[2 * slot + 1] = ((const uint4 *)pairs)[2 * i + 1];
}

// Each warp computes the 24 wing locations and 24 centre colours directly
// from a packed 15- or 16-move path. Delay full sticker replay until after scoring.
K compact16(u n, const uint4 *parents, const b *start, const b *maps, const b *axis,
            const b *colors, const b *rank, b *pairs, u *center, u depth) {
    u i = ID / 32, k = ID % 32;
    if (i >= n)
        return;
    uint4 w = parents[i];
    // The final three-turn permutations immediately follow the four-turn ones.
    u tail = depth == 15 ? 531441 + (w.z & 32767) : (w.z & 0xfffff);
    u mid = w.y % 531441;
    u mid2 = (w.x % 729) * 729 + w.y / 531441;
    u head = w.x / 729;
    u a = k, e = k;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const b *p = maps + 64 * (j == 0 ? tail : j == 1 ? mid : j == 2 ? mid2 : head);
        a = p[a];
        e = p[32 + e];
    }
    u c = start[a];
    if (k < 24)
        pairs[i * 32 + start[24 + e]] = k;
    u first = __shfl_sync(~0u, c, 0) % 3, second = __shfl_sync(~0u, c, 8) % 3;
    u third = __shfl_sync(~0u, c, 16) % 3;
    u h = axis[first * 9 + second * 3 + third];
    u x = __ballot_sync(~0u, k < 24 && colors[h * 6 + c] < 3);
    if (!k)
        center[i] = coord(rank[x & 255], rank[(x >> 8) & 255], rank[x >> 16]);
}
