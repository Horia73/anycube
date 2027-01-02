#include <metal_stdlib>
using namespace metal;

// A state of a layer is G x C numbers: the G entries of the representations of
// the rotation group (1, 1, 2x2, 3x3, 3x3), C channels each, the rows of a
// representation one after the other. See net.rs for what the matrices are.
//
// The products are done on tiles of 8 x 8 numbers in half precision, which the
// GPU multiplies itself. A thread group is one group of 32 threads that work
// as one. Between the products a thread takes two neighbouring channels
// through all their entries, which fit into its registers.
typedef half T;
typedef simdgroup_matrix<T, 8, 8> M8;

// C = A B, or C += A B, for one row of the representations of dimension DIM.
// Groups: x = 8 R states, y = a part of the columns, z = row and representation.
template <uint G, uint DIM, uint CIN, uint COUT, uint R, uint J, bool ADD>
kernel void layer(device const T* A_ [[buffer(0)]], device const T* B_ [[buffer(1)]], device T* C_ [[buffer(2)]],
                  constant uint* first [[buffer(3)]], uint3 g [[threadgroup_position_in_grid]]) {
  constexpr uint DIN = DIM * CIN, DOUT = DIM * COUT, K = DIN / 8, W = DOUT / 8 / J, SA = G * CIN, SC = G * COUT;
  uint n = g.x * 8 * R, e = first[g.z / DIM] + (g.z % DIM) * DIM;
  device const T* A = A_ + n * SA + e * CIN;
  device const T* B = B_ + (g.z / DIM) * DIN * DOUT + g.y * 8 * W;
  device T* C = C_ + n * SC + e * COUT + g.y * 8 * W;
  M8 acc[R][W];
  for (uint r = 0; r < R; r++) for (uint j = 0; j < W; j++) {
    if (ADD) simdgroup_load(acc[r][j], C + r * 8 * SC + j * 8, SC); else acc[r][j] = M8(T(0));
  }
  for (uint k = 0; k < K; k++) {
    M8 x[R];
    for (uint r = 0; r < R; r++) simdgroup_load(x[r], A + r * 8 * SA + k * 8, SA);
    for (uint j = 0; j < W; j++) {
      M8 b;
      simdgroup_load(b, B + k * 8 * DOUT + j * 8, DOUT);
      for (uint r = 0; r < R; r++) simdgroup_multiply_accumulate(acc[r][j], x[r], b, acc[r][j]);
    }
  }
  for (uint r = 0; r < R; r++) for (uint j = 0; j < W; j++) simdgroup_store(acc[r][j], C + r * 8 * SC + j * 8, SC);
}

// Mean and 1 / deviation of all the numbers of a state as the views hold them, read off the representations. P is added to every view.
template <uint G, uint C>
static inline float2 spread(device const T* z, device const float* p, uint id) {
  float s = 0, q = 0, w = sqrt(float(G));
  for (uint i = id; i < G * C; i += 32) {
    float v = z[i];
    if (i < C) { v += p[i] * w; s += v; }
    q += v * v;
  }
  s = simd_sum(s) * w / (G * C);
  q = simd_sum(q) / (G * C);
  return float2(s, rsqrt(q - s * s + 1e-5f));
}

// Half the square root of 3.
constant T HIGH = 0.8660254;

// Four views that a half turn exchanges: their sum and three differences. Done twice it gives four times the views.
static inline void four(thread half2 (&x)[4]) {
  half2 p = x[0] + x[1], q = x[2] + x[3], r = x[0] - x[1], s = x[2] - x[3];
  x[0] = p + q;
  x[1] = p - q;
  x[2] = r + s;
  x[3] = r - s;
}

// From the 24 views of a half, which come in four by four, to the entries of the representations: the sums of four give the first six, the
// differences the two representations of dimension 3. It is F without its factors, which are in the weights.
static inline void entries(thread half2 (&t)[6][4], thread half2 (&e)[24]) {
  for (uint i = 0; i < 6; i++) four(t[i]);
  half2 p = t[0][0] + t[2][0], q = t[0][0] - t[2][0], u = t[1][0] + t[5][0], v = t[1][0] - t[5][0], x = t[3][0] + t[4][0], y = t[3][0] - t[4][0];
  e[0] = p + (u + x);
  e[1] = q - (u - x);
  e[2] = q + 0.5h * (u - x);
  e[3] = HIGH * (v + y);
  e[4] = HIGH * (v - y);
  e[5] = p - 0.5h * (u + x);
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

// The way back.
static inline void views(thread const half2 (&e)[24], thread half2 (&t)[6][4]) {
  half2 p = e[0] + e[1], q = e[0] - e[1], r = e[5] + e[2], s = e[5] - e[2];
  half2 near = p - 0.5h * r, far = q - 0.5h * s, v = HIGH * (e[3] + e[4]), y = HIGH * (e[3] - e[4]);
  t[0][0] = p + r;     t[0][1] = e[6] + e[15];  t[0][2] = e[10] + e[19];  t[0][3] = e[14] + e[23];
  t[1][0] = far + v;   t[1][1] = e[6] - e[15];  t[1][2] = e[11] - e[20];  t[1][3] = e[22] - e[13];
  t[2][0] = q + s;     t[2][1] = e[7] - e[16];  t[2][2] = e[9] - e[18];   t[2][3] = e[23] - e[14];
  t[3][0] = near + y;  t[3][1] = e[7] + e[16];  t[3][2] = e[11] + e[20];  t[3][3] = e[12] + e[21];
  t[4][0] = near - y;  t[4][1] = e[8] + e[17];  t[4][2] = e[9] + e[18];   t[4][3] = e[13] + e[22];
  t[5][0] = far - v;   t[5][1] = e[8] - e[17];  t[5][2] = e[10] - e[19];  t[5][3] = e[21] - e[12];
  for (uint i = 0; i < 6; i++) four(t[i]);
}

// Two channels of a state, C numbers from an entry to the next. Of 48 views the second 24 are the first ones with the inversion, and the
// representations come as even and odd ones: both are the sums and differences of two halves, U and V.
template <uint G, uint C>
static inline void take(device const T* x, thread half2 (&u)[24], thread half2 (&v)[24]) {
  for (uint i = 0; i < 24; i++) {
    u[i] = *(device const half2*)(x + i * C);
    if (G == 48) {
      half2 b = *(device const half2*)(x + (i + 24) * C);
      v[i] = u[i] - b;
      u[i] += b;
    }
  }
}

template <uint G, uint C>
static inline void put(device T* x, thread const half2 (&u)[24], thread const half2 (&v)[24]) {
  for (uint i = 0; i < 24; i++) {
    if (G == 48) {
      *(device half2*)(x + i * C) = u[i] + v[i];
      *(device half2*)(x + (i + 24) * C) = u[i] - v[i];
    } else {
      *(device half2*)(x + i * C) = u[i];
    }
  }
}

// One half of two channels: to the views, max(0, k x + add), and back, less the usual value, `mean` for all 24 views.
static inline void rectify(thread half2 (&e)[24], half2 k, half2 add, half2 mean) {
  half2 t[6][4];
  views(e, t);
  for (uint i = 0; i < 6; i++) for (uint j = 0; j < 4; j++) t[i][j] = max(fma(t[i][j], k, add), half2(0));
  entries(t, e);
  e[0] -= mean;
}

// The norm of one state of the stream, for the layer that is made from it: 1 / deviation, and the mean times that. A step of its own,
// because `act` takes nearly twice as long when it reads the stream as well.
template <uint G, uint S>
kernel void norm(device const T* Z [[buffer(0)]], device const float* P [[buffer(1)]], device half2* N [[buffer(2)]],
                 uint n [[threadgroup_position_in_grid]], uint id [[thread_index_in_simdgroup]]) {
  float2 a = spread<G, S>(Z + n * G * S, P, id);
  if (id == 0) N[n] = half2(a.y, a.x * a.y);
}

// One state of an inner layer, in place: the views, the constants, max(0, x) less its usual value, and back.
template <uint G, uint C>
kernel void act(device T* X [[buffer(0)]], device const half2* N [[buffer(1)]], device const T* V [[buffer(2)]],
                uint n [[threadgroup_position_in_grid]], uint id [[thread_index_in_simdgroup]]) {
  half k = N[n].x, ks = N[n].y;
  for (uint c = 2 * id; c < C; c += 64) {
    device T* x = X + n * G * C + c;
    device const T* w = V + c;
    half2 add = *(device const half2*)w * k + *(device const half2*)(w + C) * ks + *(device const half2*)(w + 2 * C);
    half2 mean = 24 * *(device const half2*)(w + 3 * C), u[24], v[24];
    take<G, C>(x, u, v);
    rectify(u, k, add, mean);
    if (G == 48) rectify(v, k, add, mean);
    put<G, C>(x, u, v);
  }
}

// The bits that the views of one half see in two channels, less their usual value, to the representations.
static inline void spell(uint2 bits, half2 mean, thread half2 (&e)[24]) {
  half2 t[6][4];
  for (uint i = 0; i < 6; i++) for (uint j = 0; j < 4; j++) t[i][j] = half2(bits >> (4 * i + j) & 1);
  entries(t, e);
  e[0] -= mean;
}

// Four states: the bits that every view sees, 24 to a word, less their usual value A, to the representations.
template <uint G, uint K>
kernel void enter(device const uint* B [[buffer(0)]], device T* Y [[buffer(1)]], device const T* A [[buffer(2)]],
                  uint n [[threadgroup_position_in_grid]], uint id [[thread_index_in_simdgroup]]) {
  constexpr uint PARTS = G / 24;
  for (uint j = id; j < 2 * K; j += 32) {
    uint state = n * 4 + j / (K / 2), c = j % (K / 2) * 2;
    device const uint* b = B + (state * K + c) * PARTS;
    half2 mean = 24 * *(device const half2*)(A + c), u[24], v[24];
    spell(uint2(b[0], b[PARTS]), mean, u);
    if (G == 48) spell(uint2(b[1], b[PARTS + 1]), mean, v);
    put<G, K>(Y + state * G * K + c, u, v);
  }
}

// The answers but for the norm and the constants, 16 states at a time.
template <uint G, uint C, uint M>
kernel void leave(device const T* Z [[buffer(0)]], device const T* W [[buffer(1)]], device T* Y [[buffer(2)]], uint n [[threadgroup_position_in_grid]]) {
  constexpr uint R = 2, L = (M + 7) / 8;
  M8 acc[R][L];
  for (uint r = 0; r < R; r++) for (uint j = 0; j < L; j++) acc[r][j] = M8(T(0));
  device const T* z = Z + n * 8 * R * G * C;
  for (uint k = 0; k < G * C / 8; k++) {
    M8 x[R];
    for (uint r = 0; r < R; r++) simdgroup_load(x[r], z + r * 8 * G * C + k * 8, G * C);
    for (uint j = 0; j < L; j++) {
      M8 w;
      simdgroup_load(w, W + k * 64 * L + j * 8, 8 * L);
      for (uint r = 0; r < R; r++) simdgroup_multiply_accumulate(acc[r][j], x[r], w, acc[r][j]);
    }
  }
  for (uint r = 0; r < R; r++) for (uint j = 0; j < L; j++) simdgroup_store(acc[r][j], Y + n * 8 * R * 8 * L + r * 64 * L + j * 8, 8 * L);
}

// The norm and the constants of the answers, then the logarithms of their probabilities.
template <uint G, uint C, uint M>
kernel void close(device const T* Z [[buffer(0)]], device const T* X [[buffer(1)]], device const float* P [[buffer(2)]],
                  device const float* Q [[buffer(3)]], device float* Y [[buffer(4)]],
                  uint n [[threadgroup_position_in_grid]], uint id [[thread_index_in_simdgroup]]) {
  float2 a = spread<G, C>(Z + n * G * C, P, id);
  device const T* x = X + n * ((M + 7) / 8 * 8);
  float top = -1e30, s = 0, o[(M + 31) / 32];
  for (uint i = id, h = 0; i < M; i += 32, h++) {
    o[h] = (float(x[i]) + Q[2 * M + i]) * a.y + Q[i] * a.x * a.y + Q[M + i];
    top = max(top, o[h]);
  }
  top = simd_max(top);
  for (uint i = id, h = 0; i < M; i += 32, h++) s += exp(o[h] - top);
  s = log(simd_sum(s)) + top;
  for (uint i = id, h = 0; i < M; i += 32, h++) Y[n * M + i] = o[h] - s;
}
