// Exhaustive middle search. Hashes only nominate words for full replay.
// One entry per canonical suffix, including duplicates of a matching.
using u = unsigned;
using ul = unsigned long long;
using b = unsigned char;
#define D __device__ __forceinline__
#define K extern "C" __global__ void
#define ID (blockIdx.x * blockDim.x + threadIdx.x)
#define MASK ((1u << POWER) - 1)

D ul hash_state(ul h, u m) {
    // At fixed opposing axes, a legal relabelling may exchange the two
    // colours on any two axes. Fold to a unique handed representative.
    m ^= (0xff00ff * (m & 1)) ^ (0xffff00 * ((m >> 8) & 1));
    h ^= m * 0x9e3779b97f4a7c15ull;
    return (h ^ (h >> 32)) * 0xc2b2ae3d27d4eb4full;
}

D bool allowed(u a, u b2) {
    return a / 3 % 3 != b2 / 3 % 3 || a / 3 < b2 / 3;
}

K suffix(u nl, u nr, const b *left, const b *right,
         const b *last, const b *first, const ul *rnd, u *heads, uint2 *nodes, u *counts) {
    u i=ID;
    if (i>=nl*nr) return;
    u j=i/nl, k=i%nl;
    // The last full block of moves are placed on the right, with shorter
    // suffixes represented once using an empty left part.
    if (k && (first[j]>=27 || !allowed(last[k],first[j]))) return;
    const b *a=left+48*k, *z=right+48*j;
    u m=0;
#pragma unroll
    for(int ax=0; ax<3; ax++) {
#pragma unroll
        for(int p=0; p<4; p++)
            m |= 1u << a[z[8*ax+p]];
    }
    ul h=0;
#pragma unroll
    for(int p=0; p<12; p++) {
        u x=a[24+z[24+p]], y=a[24+z[36+p]];
        h ^= rnd[24*x+y];
    }
    h=hash_state(h,m);
    nodes[i]=make_uint2(atomicExch(heads+(h&MASK),i), (u)(h>>32));
    atomicAdd(counts+(i & 4095u),1u);
}

// A forward transform maps the starting matching by the inverse of
// the sticker permutation. Precompute byte masks for centre permutations.
K masks(u n, const b *inv, u *tab) {
    u i=ID;
    if(i>=n*768) return;
    u row=i/768, group=(i/256)%3, m=0;
#pragma unroll
    for(int j=0; j<8; j++)
        m |= ((i>>j)&1u)<<inv[row*48+group*8+j];
    tab[i]=m;
}

D u centers(const u *tab, u mask) {
    return tab[mask&255] | tab[256+((mask>>8)&255)] | tab[512+(mask>>16)];
}

K search(u n, u nl, u nr, u l0, u r0, const b *last, const b *first,
         const b *inv, const u *tab, const ul *rnd, const b *pairs, const u *centres,
         const u *heads, const uint2 *nodes, ul *count, u cap, uint4 *hits) {
    u i=ID;
    if(i>=n*nl*nr) return;
    u j=i/(nl*nr), l=i/nr%nl+l0, r=i%nr+r0;
    if(l && r && !allowed(last[l],first[r])) return;
    u m=centers(tab+768*r,centers(tab+768*l,centres[j]));
    const b *a=inv+48*l+24, *z=inv+48*r+24, *pair=pairs+24*j;
    ul h=0;
#pragma unroll
    for(int p=0; p<12; p++) {
        u x=z[a[pair[p]]], y=z[a[pair[12+p]]];
        h ^= rnd[24*x+y];
    }
    h=hash_state(h,m);
    // No probe limit, full chain. The host rejects a truncated batch.
    u entry=heads[h & MASK];
    while (entry != ~0u) {
        uint2 v=nodes[entry];
        if(v.y==(u)(h>>32)) {
            ul slot=atomicAdd(count,1ull);
            if(slot<cap) hits[slot]=make_uint4(j,l,r,entry);
        }
        entry=v.x;
    }
}
