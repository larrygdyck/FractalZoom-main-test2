//
//  Mandelbrot.metal
//  Mandelbrot
//
//  Created by Larry on 2026-05-06.
//

#include <metal_stdlib>
using namespace metal;

struct Params {
    float2 center;
    float  span;
    uint   width;
    uint   height;
    uint   maxIter;
    uint   rowOffset;
    uint   rowCount;
};

static float3 labToRGB(float L, float a, float b) {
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

static float3 lchToRGB(float L, float C, float H) {
    float hRad = H * (M_PI_F / 180.0f);
    return labToRGB(L, cos(hRad) * C, sin(hRad) * C);
}

kernel void mandelbrotDEM(
    device   uchar4* output  [[buffer(0)]],
    constant Params& params  [[buffer(1)]],
    uint2            gid     [[thread_position_in_grid]])
{
    if (gid.x >= params.width || gid.y >= params.rowCount) return;

    uint  absY         = gid.y + params.rowOffset;
    float pixelSpacing = params.span / float(params.width);
    float cr = params.center.x + (float(gid.x) - float(params.width)  * 0.5f) * pixelSpacing;
    float ci = params.center.y - (float(absY)  - float(params.height) * 0.5f) * pixelSpacing;

    float2 z  = float2(0.0f);
    float2 dz = float2(0.0f);
    const float bailoutSq  = 1e8f;
    const float dzSwitchSq = 1e30f;

    uint  iter      = 0;
    bool  escaped   = false;
    bool  dzInLog   = false;
    float logDzMag  = 0.0f;

    for (uint i = 0; i < params.maxIter; ++i) {
        if (!dzInLog) {
            float2 ndz;
            ndz.x = 2.0f * (z.x * dz.x - z.y * dz.y) + 1.0f;
            ndz.y = 2.0f * (z.x * dz.y + z.y * dz.x);
            dz = ndz;
            if (dot(dz, dz) > dzSwitchSq) {
                logDzMag = 0.5f * log(dot(dz, dz));
                dzInLog  = true;
            }
        } else {
            logDzMag += 0.69314718f + 0.5f * log(dot(z, z) + 1e-30f);
        }

        float nzx = z.x * z.x - z.y * z.y + cr;
        float nzy = 2.0f * z.x * z.y + ci;
        z = float2(nzx, nzy);
        iter = i + 1;
        if (dot(z, z) > bailoutSq) { escaped = true; break; }
    }

    uchar4 color;
    if (!escaped) {
        color = uchar4(0, 0, 0, 255);
    } else {
        float zMag    = length(z);
        float logZmag = log(zMag);
        float logDz   = dzInLog ? logDzMag : log(length(dz) + 1e-30f);

        float logDist = 0.69314718f + logZmag + log(logZmag) - logDz;
        float d       = exp(logDist) / pixelSpacing;
        float shade   = 1.0f - exp(-2.0f * d);

        float smooth  = float(iter) + 1.0f - log2(logZmag);
        float t       = 1.0f - exp(-smooth * 0.045f);
        float hue     = fmod(t * 3.0f * 360.0f, 360.0f);
        if (hue < 0.0f) hue += 360.0f;

        float L = 12.0f + 72.0f * shade;
        float C = 28.0f + 55.0f * shade;
        float3 rgb = lchToRGB(L, C, hue);

        color = uchar4(
            (uchar)clamp(rgb.x * 255.0f, 0.0f, 255.0f),
            (uchar)clamp(rgb.y * 255.0f, 0.0f, 255.0f),
            (uchar)clamp(rgb.z * 255.0f, 0.0f, 255.0f),
            255);
    }

    output[gid.y * params.width + gid.x] = color;
}
