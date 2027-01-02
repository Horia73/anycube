// The network on a graphics card of any make; net.rs says what the matrices are.
//
// N states go through it together. Between the layers their numbers lie as
// [entry of the representations][channel][state], so that a work item reads
// and writes whole registers of neighbouring states. They are kept in half
// precision and worked on in single precision, which every card can do; with
// SINGLE they are kept as they are worked on.
//
// Set from outside: N, G entries, and for each program what is named there.

#define JOIN_(a, b) a##b
#define JOIN(a, b) JOIN_(a, b)
// Registers of n numbers, which always lie at multiples of their size: so they come in one piece.
#define WHOLE(n, p) (*(__global const JOIN(float, n) *)(p))
#ifdef SINGLE
typedef float T;
#define TAKE(n, p) WHOLE(n, p)
#define PUT(n, x, p) *(__global JOIN(float, n) *)(p) = x
#else
typedef half T;
#define TAKE(n, p) JOIN(take, n)(p)
#define PUT(n, x, p) JOIN(put, n)(x, p)
// Halves come and go as one packed register: left to itself the compiler of NVIDIA fetches them one by one.
#define PACKED(n) \
  static float##n take##n(__global const half *p) { const ushort##n all = *(__global const ushort##n *)p; return vloada_half##n(0, (const half *)&all); } \
  static void put##n(const float##n x, __global half *p) { ushort##n all; vstorea_half##n(x, 0, (half *)&all); *(__global ushort##n *)p = all; }
PACKED(2)
PACKED(4)
PACKED(8)
PACKED(16)
#endif

#ifdef LAYER
// One layer, c = a b, or c += a b with ADD: IN channels in, OUT channels out. A work item makes R states of C channels of one entry.
// FIRST and DIM: by entry, the first entry of its representation and the dimension. The weights of the representations come one after
// the other, IN x OUT numbers for every entry.
typedef JOIN(float, R) Rows;
typedef JOIN(float, C) Columns;
#define EACH4(DO) DO(0) DO(1) DO(2) DO(3)
#define EACH8(DO) EACH4(DO) DO(4) DO(5) DO(6) DO(7)
#define EACH16(DO) EACH8(DO) DO(8) DO(9) DO(a) DO(b) DO(c) DO(d) DO(e) DO(f)
#define EACH JOIN(EACH, C)
#define ZERO(i) Rows sum##i = 0;
#define MORE(i) sum##i = mad(x, (Rows)(w.s##i), sum##i);
#ifdef PARTS
// The parts of the answers stay in single precision.
typedef float Out;
#define KEEP(i) *(__global Rows *)(c + 0x##i * N) = sum##i;
#else
typedef T Out;
#ifdef ADD
#define KEEP(i) PUT(R, sum##i + TAKE(R, c + 0x##i * N), c + 0x##i * N);
#else
#define KEEP(i) PUT(R, sum##i, c + 0x##i * N);
#endif
#endif
#define STEP { Rows x = TAKE(R, a); Columns w = WHOLE(C, b); a += N; b += wide; EACH(MORE) }

__constant int first_of[] = {FIRST}, dim_of[] = {DIM};

__kernel __attribute__((reqd_work_group_size(GROUP_STATES, GROUP_TILES, 1)))
void layer(__global const T *from, __global const float *weights, __global Out *to) {
  const int state = get_global_id(0) * R, tile = get_global_id(1), e = tile / (OUT / C), channel = tile % (OUT / C) * C;
  const int first = first_of[e], d = dim_of[e], row = (e - first) / d, column = (e - first) % d, wide = d * OUT;
  __global const T *a = from + (first + row * d) * IN * N + state;
  __global const float *b = weights + first * IN * OUT + column * OUT + channel;
  __global Out *c = to + (e * OUT + channel) * N + state;
  EACH(ZERO)
  for (int k = 0; k < d * IN; k += 4) { STEP STEP STEP STEP }
  EACH(KEEP)
}

#else
// The rest works on V neighbouring states of one channel. K, S, H: channels of the input, of the stream and of the inner layers, M answers,
// which come from the last layer as WIDE ones. GROUP_SPREAD and GROUP_CLOSE: work items side by side in the groups that add something up.
typedef JOIN(float, V) Real;
#define HALF_ROOT_3 0.8660254f

// Sum and differences of four numbers; done twice it gives them back, four times as large.
#define FOUR(a, b, c, d) { Real p = a + b, q = c + d, r = a - b, s = c - d; a = p + q; b = p - q; c = r + s; d = r - s; }

// From 24 views, which come in four by four, to the entries of the representations, but for the factors of F: those are in the weights.
// Four views that a half turn exchanges give their sum and three differences; the sums give the first six entries, the differences
// the two representations of dimension 3, two and two.
static void entries(Real t[6][4], Real *e) {
  for (int i = 0; i < 6; i++) FOUR(t[i][0], t[i][1], t[i][2], t[i][3])
  Real p = t[0][0] + t[2][0], q = t[0][0] - t[2][0], u = t[1][0] + t[5][0], v = t[1][0] - t[5][0], x = t[3][0] + t[4][0], y = t[3][0] - t[4][0];
  e[0] = p + (u + x);
  e[1] = q - (u - x);
  e[2] = q + 0.5f * (u - x);
  e[3] = HALF_ROOT_3 * (v + y);
  e[4] = HALF_ROOT_3 * (v - y);
  e[5] = p - 0.5f * (u + x);
  e[6] = t[0][1] + t[1][1];   e[15] = t[0][1] - t[1][1];
  e[7] = t[2][1] + t[3][1];   e[16] = t[3][1] - t[2][1];
  e[8] = t[4][1] + t[5][1];   e[17] = t[4][1] - t[5][1];
  e[9] = t[2][2] + t[4][2];   e[18] = t[4][2] - t[2][2];
  e[10] = t[0][2] + t[5][2];  e[19] = t[0][2] - t[5][2];
  e[11] = t[1][2] + t[3][2];  e[20] = t[3][2] - t[1][2];
  e[12] = t[3][3] - t[5][3];  e[21] = t[3][3] + t[5][3];
  e[13] = t[4][3] - t[1][3];  e[22] = t[1][3] + t[4][3];
  e[14] = t[0][3] - t[2][3];  e[23] = t[0][3] + t[2][3];
}

// The way back, turned over.
static void views(const Real *e, Real t[6][4]) {
  Real p = e[0] + e[1], q = e[0] - e[1], r = e[5] + e[2], s = e[5] - e[2];
  Real near = p - 0.5f * r, far = q - 0.5f * s, v = HALF_ROOT_3 * (e[3] + e[4]), y = HALF_ROOT_3 * (e[3] - e[4]);
  t[0][0] = p + r;     t[0][1] = e[6] + e[15];  t[0][2] = e[10] + e[19];  t[0][3] = e[14] + e[23];
  t[1][0] = far + v;   t[1][1] = e[6] - e[15];  t[1][2] = e[11] - e[20];  t[1][3] = e[22] - e[13];
  t[2][0] = q + s;     t[2][1] = e[7] - e[16];  t[2][2] = e[9] - e[18];   t[2][3] = e[23] - e[14];
  t[3][0] = near + y;  t[3][1] = e[7] + e[16];  t[3][2] = e[11] + e[20];  t[3][3] = e[12] + e[21];
  t[4][0] = near - y;  t[4][1] = e[8] + e[17];  t[4][2] = e[9] + e[18];   t[4][3] = e[13] + e[22];
  t[5][0] = far - v;   t[5][1] = e[8] - e[17];  t[5][2] = e[10] - e[19];  t[5][3] = e[21] - e[12];
  for (int i = 0; i < 6; i++) FOUR(t[i][0], t[i][1], t[i][2], t[i][3])
}

// The entries of the one or two halves of the views to their places. Of 48 views the second 24 are the first ones with the inversion, and
// the representations come as even and odd ones: both are sums and differences of two halves.
static void keep(Real e[G / 24][24], __global T *to, const int channels) {
  for (int i = 0; i < 24; i++) {
#if G == 48
    PUT(V, e[0][i] + e[1][i], to + i * channels * N);
    PUT(V, e[0][i] - e[1][i], to + (i + 24) * channels * N);
#else
    PUT(V, e[0][i], to + i * channels * N);
#endif
  }
}

// The bits that the views see, 24 to a word, less their usual value, to the representations.
__kernel void enter(__global const uint *bits, __global const float *means, __global T *to, const int states) {
  const int state = get_global_id(0) * V, k = get_global_id(1);
  Real e[G / 24][24];
  for (int side = 0; side < G / 24; side++) {
    uint word[V];
    for (int i = 0; i < V; i++) word[i] = bits[((states + state + i) * K + k) * (G / 24) + side];
    Real t[6][4];
    for (int i = 0; i < 24; i++) {
      float seen[V];
      for (int j = 0; j < V; j++) seen[j] = (float)(word[j] >> i & 1);
      t[i / 4][i % 4] = JOIN(vload, V)(0, seen);
    }
    entries(t, e[side]);
    // Every view less the mean: only the sum of the views feels it.
    e[side][0] -= 24 * means[k];
  }
  keep(e, to + k * N + state, K);
}

// Mean and 1 / deviation of all the numbers of a state as the views hold them, read off the representations. `usual` is added to every view,
// which only the first entry feels. Every item of a group takes an entry; then the first one adds them up.
__kernel __attribute__((reqd_work_group_size(GROUP_SPREAD, G, 1)))
void spread(__global const T *z, __global const float *usual, __global float *out) {
  __local Real parts[G][GROUP_SPREAD];
  const int state = get_global_id(0) * V, e = get_local_id(1), at = get_local_id(0);
  const float root = sqrt((float)G);
  Real sum = 0, squares = 0;
  z += e * S * N + state;
  for (int c = 0; c < S; c++, z += N) {
    const Real v = TAKE(V, z) + (e == 0 ? usual[c] * root : 0.0f);
    sum += v;
    squares = mad(v, v, squares);
  }
  parts[e][at] = squares;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (e == 0) {
    for (int i = 1; i < G; i++) squares += parts[i][at];
    sum *= root / (G * S);
    *(__global Real *)(out + state) = sum;
    *(__global Real *)(out + N + state) = rsqrt(squares / (G * S) - sum * sum + 1e-5f);
  }
}

// One channel of an inner layer, in place: to the views, the constants, max(0, x), and back; the usual value of what comes out is taken off
// the sum of the views.
__kernel void act(__global T *x, __global const float *spreads, __global const float *consts) {
  const int state = get_global_id(0) * V, c = get_global_id(1);
  const Real mean = WHOLE(V, spreads + state), scale = WHOLE(V, spreads + N + state);
  const Real add = consts[c] * scale + consts[H + c] * mean * scale + consts[2 * H + c];
  __global T *p = x + c * N + state;
  Real e[G / 24][24], t[6][4];
  for (int i = 0; i < 24; i++) {
    Real a = TAKE(V, p + i * H * N);
#if G == 48
    Real b = TAKE(V, p + (i + 24) * H * N);
    e[1][i] = a - b;
    a += b;
#endif
    e[0][i] = a;
  }
  for (int side = 0; side < G / 24; side++) {
    views(e[side], t);
    for (int i = 0; i < 24; i++) t[i / 4][i % 4] = fmax(mad(t[i / 4][i % 4], scale, add), 0.0f);
    entries(t, e[side]);
    e[side][0] -= 24 * consts[3 * H + c];
  }
  keep(e, p, H);
}

// The parts of the answers together, the norm and the constants, then the logarithms of their probabilities. Every item of a group takes an
// answer; the first one makes what all of them need.
__kernel __attribute__((reqd_work_group_size(GROUP_CLOSE, M, 1)))
void close(__global const float *x, __global const float *spreads, __global const float *consts, __global float *to, const int states) {
  __local Real all[M][GROUP_CLOSE], whole[GROUP_CLOSE];
  const int state = get_global_id(0) * V, i = get_local_id(1), at = get_local_id(0);
  const Real mean = WHOLE(V, spreads + state), scale = WHOLE(V, spreads + N + state);
  Real o = consts[2 * M + i];
  for (int e = 0; e < G; e++) o += WHOLE(V, x + (e * WIDE + i) * N + state);
  o = (o + consts[i] * mean) * scale + consts[M + i];
  all[i][at] = o;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (i == 0) {
    Real top = o, sum = 0;
    for (int j = 1; j < M; j++) top = fmax(top, all[j][at]);
    for (int j = 0; j < M; j++) sum += exp(all[j][at] - top);
    whole[at] = log(sum) + top;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  float one[V];
  JOIN(vstore, V)(o - whole[at], 0, one);
  for (int j = 0; j < V; j++) to[(states + state + j) * M + i] = one[j];
}
#endif
