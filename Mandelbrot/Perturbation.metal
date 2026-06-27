//
//  Perturbation.metal
//  Mandelbrot
//
//  GPU perturbation-theory + series-approximation kernel.
//
//  This is the per-pixel translation of the C++ FrameCalculator::calculatePoint,
//  with the modern "Zhuoran" rebasing glitch handler (from the Perturbation
//  Theory blog post / PDF) instead of the original Pauldelbrot multi-reference
//  loop. Rebasing needs only ONE reference orbit for the whole image, which
//  makes the work embarrassingly parallel and ideal for multiple GPUs.
//
//  Metal has no `double`, so the per-pixel delta math uses a 32-bit-float
//  "FloatExp" type (MEComplex = mantissa * 2^exp). This is the GPU twin of the
//  host MantExpComplex and the C++ mantexpComplex, and it is what lets us keep
//  iterating at zoom levels where ordinary float/double would underflow to 0.
//
//  Works on any Metal GPU (Intel integrated, AMD/Intel discrete, etc.); it uses
//  only core float math plus frexp/ldexp and contains no Apple-Silicon-only code.
//

#include <metal_stdlib>
using namespace metal;

// MARK: - Structures (must match PerturbationModel.swift byte-for-byte)

struct MEComplex {      // (mr + mi·i) * 2^e
    int   e;
    float mr;
    float mi;
};

struct MEScalar {       // m * 2^e   (used for squared magnitudes)
    float m;
    int   e;
};

struct PerturbParams {
    uint  width;
    uint  height;
    uint  maxIter;
    uint  maxRefIter;
    uint  refLength;
    uint  skippedIter;
    uint  numCoeffs;
    uint  rowOffset;
    uint  rowCount;
    uint  useSeries;
    float bailoutSq;
    float psMantissa;   // pixel spacing = psMantissa * 2^psExp
    int   psExp;
    float halfW;
    float halfH;
};

// MARK: - FloatExp helpers (float-safe: always align to the LARGER exponent)

// Renormalise so the dominant component's mantissa lands in [0.5, 1). Scaling
// the SMALLER component DOWN can only underflow (harmless) — never overflow.
static inline MEComplex meReduce(MEComplex a) {
    int er; float fr = frexp(a.mr, er);
    int ei; float fi = frexp(a.mi, ei);
    int realE = er + a.e;
    int imagE = ei + a.e;
    MEComplex o;
    if (realE == imagE)      { o.e = realE; o.mr = fr;                       o.mi = fi; }
    else if (realE > imagE)  { o.e = realE; o.mr = fr;                       o.mi = ldexp(fi, imagE - realE); }
    else                     { o.e = imagE; o.mr = ldexp(fr, realE - imagE); o.mi = fi; }
    return o;
}

static inline MEComplex meZero() { MEComplex z; z.e = 0; z.mr = 0.0f; z.mi = 0.0f; return z; }

static inline MEComplex meFromFloat2(float2 v) {
    MEComplex o; o.e = 0; o.mr = v.x; o.mi = v.y; return meReduce(o);
}

// (a + bi)(c + di) = (ac - bd) + (ad + bc)i ; exponents add.
static inline MEComplex meMul(MEComplex a, MEComplex b) {
    MEComplex o;
    o.mr = a.mr * b.mr - a.mi * b.mi;
    o.mi = a.mr * b.mi + a.mi * b.mr;
    o.e  = a.e + b.e;
    return meReduce(o);
}

// Addition aligned to the larger exponent (scale the smaller operand down).
static inline MEComplex meAdd(MEComplex a, MEComplex b) {
    if (a.mr == 0.0f && a.mi == 0.0f) return meReduce(b);
    if (b.mr == 0.0f && b.mi == 0.0f) return meReduce(a);
    MEComplex o;
    if (a.e > b.e) {
        int d = a.e - b.e;
        o.e = a.e; o.mr = a.mr + ldexp(b.mr, -d); o.mi = a.mi + ldexp(b.mi, -d);
    } else if (a.e < b.e) {
        int d = b.e - a.e;
        o.e = b.e; o.mr = ldexp(a.mr, -d) + b.mr; o.mi = ldexp(a.mi, -d) + b.mi;
    } else {
        o.e = a.e; o.mr = a.mr + b.mr; o.mi = a.mi + b.mi;
    }
    return meReduce(o);
}

static inline MEComplex meAddFloat2(MEComplex a, float2 v) { return meAdd(a, meFromFloat2(v)); }

// Squared magnitude |z|^2 as a range-safe scalar.
static inline MEScalar meNorm(MEComplex a) {
    float m = a.mr * a.mr + a.mi * a.mi;     // in (0, 2)
    int fe; float fm = frexp(m, fe);
    MEScalar s; s.m = fm; s.e = a.e * 2 + fe;
    return s;
}

static inline bool meScalarLess(MEScalar a, MEScalar b) {
    if (a.m == 0.0f) return (b.m != 0.0f);   // 0 < positive ; 0 < 0 is false
    if (b.m == 0.0f) return false;
    if (a.e != b.e) return a.e < b.e;
    return a.m < b.m;
}

static inline bool meScalarGreaterThanFloat(MEScalar s, float v) {
    if (s.m == 0.0f) return false;
    int ve; float vm = frexp(v, ve);
    if (s.e != ve) return s.e > ve;
    return s.m > vm;
}

static inline float2 meToFloat2(MEComplex a) {
    return float2(ldexp(a.mr, a.e), ldexp(a.mi, a.e));
}

// MARK: - Colour (LCH → Lab → sRGB). Renamed (…p) so it cannot clash with the
//         identical static helpers in Mandelbrot.metal when both are linked.

static float3 labToRGBp(float L, float a, float b) {
    float fy = (L + 16.0f) / 116.0f;
    float fx = a / 500.0f + fy;
    float fz = fy - b / 200.0f;
    const float delta  = 6.0f / 29.0f;
    const float delta3 = 3.0f * delta * delta;
    const float shift  = 4.0f / 29.0f;
    float X = fx > delta ? fx*fx*fx : delta3 * (fx - shift);
    float Y = fy > delta ? fy*fy*fy : delta3 * (fy - shift);
    float Z = fz > delta ? fz*fz*fz : delta3 * (fz - shift);
    X *= 0.95047f; Y *= 1.0f; Z *= 1.08883f;
    float3 lin;
    lin.x = X *  3.2404542f + Y * -1.5371385f + Z * -0.4985314f;
    lin.y = X * -0.9692660f + Y *  1.8760108f + Z *  0.0415560f;
    lin.z = X *  0.0556434f + Y * -0.2040259f + Z *  1.0572252f;
    lin = clamp(lin, 0.0f, 1.0f);
    float3 g;
    g.x = lin.x <= 0.0031308f ? 12.92f*lin.x : 1.055f*pow(lin.x, 1.0f/2.4f) - 0.055f;
    g.y = lin.y <= 0.0031308f ? 12.92f*lin.y : 1.055f*pow(lin.y, 1.0f/2.4f) - 0.055f;
    g.z = lin.z <= 0.0031308f ? 12.92f*lin.z : 1.055f*pow(lin.z, 1.0f/2.4f) - 0.055f;
    return g;
}

static float3 lchToRGBp(float L, float C, float H) {
    float hRad = H * (M_PI_F / 180.0f);
    return labToRGBp(L, cos(hRad) * C, sin(hRad) * C);
}

// MARK: - The kernel
//
// One thread = one pixel. Every pixel follows the SAME reference orbit, applying
// the cheap perturbation recurrence in FloatExp and rebasing when its own delta
// orbit drifts past the reference. Series approximation lets us start the loop
// thousands of iterations in.

kernel void mandelbrotPerturbation(
    device   uchar4*          output  [[buffer(0)]],
    constant PerturbParams&   p       [[buffer(1)]],
    device   const float2*    xSubN   [[buffer(2)]],   // reference orbit, X[0]=0
    device   const MEComplex* saCoeff [[buffer(3)]],   // SA coefficients at `skip`
    uint2                     gid     [[thread_position_in_grid]])
{
    if (gid.x >= p.width || gid.y >= p.rowCount) return;
    uint absY = gid.y + p.rowOffset;                   // absolute row (multi-GPU strip)

    // ---- delta: this pixel's offset from the reference centre (FloatExp) ----
    // matches the CPU/GPU mapping  c = center + (x - W/2)·spacing ,
    //                              c = center - (y - H/2)·spacing
    float offR =  (float(gid.x) - p.halfW);
    float offI = -(float(absY)  - p.halfH);
    MEComplex delta;
    delta.e  = p.psExp;
    delta.mr = p.psMantissa * offR;
    delta.mi = p.psMantissa * offI;
    delta    = meReduce(delta);

    // ---- jump-start with the series:  dz = A·δ + B·δ² + C·δ³ + ... ----
    MEComplex dz;
    uint iteration, refIter;
    if (p.useSeries != 0u && p.skippedIter > 0u) {
        dz = meZero();
        MEComplex dpow = delta;                        // δ¹
        for (uint t = 0u; t < p.numCoeffs; ++t) {
            dz   = meAdd(dz, meMul(saCoeff[t], dpow));  // dz += coeff_t · δ^(t+1)
            dpow = meMul(dpow, delta);                  // next power of δ
        }
        iteration = p.skippedIter;
        refIter   = p.skippedIter;
    } else {
        dz = delta;                                    // no series: start at δ
        iteration = 0u;
        refIter   = 0u;
    }

    // ---- Zhuoran perturbation loop with rebasing ----
    bool   escaped = false;
    float2 zEscape = float2(0.0f);
    uint   i = iteration;
    for (; i < p.maxIter; ++i) {
        float2    X       = xSubN[refIter];
        MEComplex bracket = meAddFloat2(dz, 2.0f * X);  // (2·X + dz)
        dz = meMul(dz, bracket);                        // dz · (2·X + dz)
        dz = meAdd(dz, delta);                          // + δ   == 2·X·dz + dz² + δ
        refIter += 1u;

        MEComplex z  = meAddFloat2(dz, xSubN[refIter]); // z = X[refIter] + dz
        MEScalar  zn = meNorm(z);
        if (meScalarGreaterThanFloat(zn, p.bailoutSq)) { escaped = true; zEscape = meToFloat2(z); break; }

        // Rebase: if the delta orbit outgrew the reference, or we ran off the end
        // of the reference orbit, restart from reference index 0 with z as the
        // new delta. This both prevents glitches and extends short references.
        MEScalar dzn = meNorm(dz);
        if (meScalarLess(zn, dzn) || refIter == p.maxRefIter) {
            dz = z;
            refIter = 0u;
        }
    }

    // ---- colour (matches the app's LCH smooth-iteration palette) ----
    uchar4 color;
    if (!escaped) {
        color = uchar4(0, 0, 0, 255);                  // interior of the set
    } else {
        float zMag2   = max(dot(zEscape, zEscape), 1e-30f);
        float logZmag = 0.5f * log(zMag2);
        float smooth  = float(i) + 1.0f - log2(logZmag);
        float t       = 1.0f - exp(-smooth * 0.045f);
        float hue     = fmod(t * 3.0f * 360.0f, 360.0f);
        if (hue < 0.0f) hue += 360.0f;
        float shade   = t;
        float L = 12.0f + 72.0f * shade;
        float C = 28.0f + 55.0f * shade;
        float3 rgb = lchToRGBp(L, C, hue);
        color = uchar4((uchar)clamp(rgb.x * 255.0f, 0.0f, 255.0f),
                       (uchar)clamp(rgb.y * 255.0f, 0.0f, 255.0f),
                       (uchar)clamp(rgb.z * 255.0f, 0.0f, 255.0f), 255);
    }
    output[gid.y * p.width + gid.x] = color;
}
