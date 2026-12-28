// Kernels to produce C3 positions without host copies.
using u = unsigned;
using ul = unsigned long long;
using b = unsigned char;
#define D __device__ __forceinline__
#define K extern "C" __global__ void
#define ID (blockIdx.x * blockDim.x + threadIdx.x)
#define M3 19683
#define TAIL 0x7fff
D u prefix(uint4 a, int len, int i) {
    u code = i < 6 ? a.x : (i < 12 ? a.y : a.z & (len == 16 ? 1048575 : TAIL));
    for (int j = min(i / 6 * 6 + 5, len - 1); j > i; j--)
        code /= 27;
    return code % 27;
}
D u remap(uint4 a, int len, u i, const b *p) {
    u y = a.y, z = a.z & (len == 16 ? 1048575 : TAIL);
    if (len == 16) {
        i = p[96 * (M3 + z % 27) + i];
        i = p[96 * (z / 27) + i];
    } else if (len > 12)
        i = p[96 * ((len == 15 ? 0 : len == 14 ? M3 + 27 : M3) + z) + i];
    if (len > 9) {
        u k = len >= 12 ? M3 : len == 11 ? 729 : 27;
        i = p[96 * ((len >= 12 ? 0 : len == 11 ? M3 + 27 : M3) + y % k) + i];
        y /= k;
    }
    if (len > 6)
        i = p[96 * ((len >= 9 ? 0 : len == 8 ? M3 + 27 : M3) + y) + i];
    i = p[96 * (a.x % M3) + i];
    return p[96 * (a.x / M3) + i];
}
// Decode each phase-two path once. Retain all sticker colors of the
// position reached, in the physical frame of the initial scramble.
K replay(u n, int len, const uint4 *records, const b *state, const b *p, b *all) {
    u i = ID;
    if (i >= 96 * n)
        return;
    all[i] = state[remap(records[i / 96], len, i % 96, p)];
}
K prepare(u n, const b *all, const uint4 *pairs, const b *frames, const b *centers,
          const b *axis, const b *colors, const b *ok, const b *wings, const b *ep,
          const b *corners, const b *cp, ulonglong2 *out, u *sel, u *number) {
    u row = ID;
    if (row >= n)
        return;
    const b *x = all + row * 96;
    const b *fr = frames + pairs[row].w * 96;
#define S(i) x[fr[i]]
    u h = axis[S(centers[0]) % 3 * 9 + S(centers[8]) % 3 * 3 + S(centers[16]) % 3];
    const b *color = colors + h * 6;
    u mask = 0;
#pragma unroll
    for (int i = 0; i < 24; i++)
        mask |= (color[S(centers[i])] < 3) << i;
    if (!ok[mask >> 16])
        return;
    // The parity of the permutation of the high wings against the corners.
    u par = 0, seen = 0;
    ul hi = 0;
#pragma unroll
    for (int i = 0; i < 12; i++) {
        u k = ep[color[S(wings[24 + 2 * i])] * 6 + color[S(wings[25 + 2 * i])]] % 12;
        hi |= (ul)i << (k * 4);
        par += __popc(seen >> k);
        seen |= 1u << k;
    }
    ul sg = 0;
#pragma unroll
    for (int i = 0; i < 12; i++) {
        u k = ep[color[S(wings[2 * i])] * 6 + color[S(wings[2 * i + 1])]] % 12;
        sg |= ((hi >> (4 * k)) & 15ull) << (4 * i);
    }
    seen = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        u a = color[S(corners[3 * i])], c = color[S(corners[3 * i + 1])],
          e = color[S(corners[3 * i + 2])];
        u k = cp[a * 36 + c * 6 + e];
        par += __popc(seen >> k);
        seen |= 1u << k;
    }
    u id = atomicAdd(number, 1);
    sel[id] = row;
    out[id] = make_ulonglong2(sg, mask | ((par & 1) << 24));
}
D bool ordered(u a, u c) { return a / 3 % 3 != c / 3 % 3 || a / 3 < c / 3; }
K tails(u n, int d, u first, u left, const uint4 *v, const u *sel, const uint4 *pairs,
        const b *actions, const b *front, const b *back, const b *lengths, const b *blen,
        u *count, b *paths, u *rows, u maxlen, u cap) {
    u idx = ID;
    if (idx >= n)
        return;
    uint4 hit = v[idx];
    u l = hit.w % left, r = hit.w / left;
    u end = lengths[l] + blen[r];
    if (hit.z && end != 8)
        return;
    u row = sel[first + hit.x];
    auto a = pairs[row];
    u k = lengths[hit.y], len = k + lengths[hit.z] + end;
    if (d + len > maxlen)
        return;
    b m[16];
    u q = 0;
    for (int j = 0; j < k; j++)
        m[q++] = front[5 * hit.y + j];
    for (int j = 0; j < lengths[hit.z]; j++)
        m[q++] = front[5 * hit.z + j];
    for (int j = 0; j < lengths[l]; j++)
        m[q++] = front[5 * l + j];
    for (int j = 0; j < blen[r]; j++)
        m[q++] = back[5 * r + j];
    for (int j = k; j <= k + lengths[hit.z] && j < len; j++)
        if (j && !ordered(m[j - 1], m[j]))
            return;
    const b *rel = actions + a.w * 28;
    if (len && prefix(a, d, d - 1) / 3 == rel[m[0]] / 3)
        return;
    u id = atomicAdd(count, 1);
    if (id >= cap)
        return;
    rows[id] = row;
    for (int j = 0; j < 16; j++)
        paths[id * 16 + j] = j < len ? rel[m[j]] : 27;
}
// Store paths in triples including padding, with 27 meaning no turn.
// Suffix lengths through 15 fit five triples.
K triple(u n, const b *paths, u *codes, u *lens, int d) {
    u i = ID;
    if (i >= n)
        return;
    const b *p = paths + 16 * i;
    u len = 0;
    for (int k = 0; k < 5; k++) {
        u v = 0;
#pragma unroll
        for (int j = 0; j < 3; j++) {
            u m = p[3 * k + j];
            v = v * 28 + m;
            len += m < 27;
        }
        codes[i * 5 + k] = v;
    }
    lens[i] = d + len;
}
K ending(u n, const u *rows, const b *all, const u *codes, const b *perm, const b *sites,
         const b *home, const b *colors, b *data) {
    u i = ID;
    if (i >= n * 52)
        return;
    u j = i / 52, k = i % 52;
    u z = sites[k];
#pragma unroll
    for (int t = 4; t >= 0; t--)
        z = perm[codes[5 * j + t] * 96 + z];
    data[i] = all[rows[j] * 96 + z];
}
K align(u n, const b *data, const b *home, const b *colors, b *x, ul *keys) {
    u i = ID;
    if (i >= n)
        return;
    auto s = data + 52 * i;
    u h = home[36 * s[48] + 6 * s[49] + s[50]];
    if (h == 255) {
        keys[i] = 0;
        return;
    }
    const b *p = colors + h * 6;
    ul k = 0;
#pragma unroll
    for (int j = 0; j < 48; j++) {
        u c = p[s[j]];
        x[i * 48 + j] = c;
        k = 7 * k + c;
    }
    keys[i] = k;
}
K word(u n, int d, const u *sel, const u *rows, const uint4 *pairs, const b *paths, b *out) {
    u i = ID;
    if (i >= n * 32)
        return;
    u j = sel[i / 32], k = i % 32;
    uint4 a = pairs[rows[j]];
    out[i] = k < d ? prefix(a, d, k) : k < d + 16 ? paths[j * 16 + k - d] : 27;
}
