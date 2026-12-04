// Kerr black hole ray marcher, units: Schwarzschild radius rs = 1
// horizon at r = 1, photon sphere at 1.5, ISCO at 3 (spin 0)
// entry points: CSMain (trace), CSBloom* (bloom chain), CSTonemap, CSFluid* (the Navier-Stokes turbulence of the disk)

cbuffer Scene : register(b0)
{
    float3 camPos;     float time;
    float3 camRight;   float tanHalfFov;
    float3 camUp;      float aspect;
    float3 camForward; float exposure;
    uint2  resolution; float diskInner; float diskOuter;
    float  bloomThreshold; float bloomIntensity; float bloomScatter; float spin;   // spin = a / M, from -0.998 to 0.998
};

// set per pass by the renderer
cbuffer PassInfo : register(b1)
{
    uint2 dstSize;    // size of the texture this pass writes
    uint2 srcSize;    // size of the main input texture (gSrc0 for down passes, gSrc1 for the up pass)
    float fluidDt;    // fluid time step in seconds
    float fluidTime;  // seconds the fluid has been running
    float2 passPad;
};

// every pass uses the same slots, the renderer binds different textures to them
RWTexture2D<float4> gDst    : register(u0);
Texture2D<float4>   gSrc0   : register(t0);
Texture2D<float4>   gSrc1   : register(t1);
Texture2D<float4>   gSrc2   : register(t2);
SamplerState        gLinear : register(s0);   // linear + clamp
SamplerState        gWrap   : register(s1);   // linear, wraps in x (the angle), clamps in y

static const int MAX_STEPS = 600;

float hash13(float3 p3)
{
    p3 = frac(p3 * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return frac((p3.x + p3.y) * p3.z);
}

float hash21(float2 p)
{
    p = frac(p * float2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return frac(p.x * p.y);
}

float vnoise(float2 p)
{
    float2 i = floor(p), f = frac(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + float2(1, 0));
    float c = hash21(i + float2(0, 1));
    float d = hash21(i + float2(1, 1));
    return lerp(lerp(a, b, f.x), lerp(c, d, f.x), f.y);
}

float fbm(float2 p)
{
    float v = 0.0, a = 0.5;
    [unroll] for (int i = 0; i < 4; i++) { v += a * vnoise(p); p = p * 2.03 + 17.1; a *= 0.5; }
    return v / 0.9375;
}

// approximate blackbody color (Tanner Helland fit), 1000K - 40000K
float3 Blackbody(float kelvin)
{
    float t = clamp(kelvin, 1000.0, 40000.0) / 100.0;
    float3 c;
    c.r = (t <= 66.0) ? 1.0 : 1.292936186 * pow(t - 60.0, -0.1332047592);
    c.g = (t <= 66.0) ? 0.390081579 * log(t) - 0.631841444
                      : 1.129890861 * pow(t - 60.0, -0.0755148492);
    c.b = (t >= 66.0) ? 1.0 : ((t <= 19.0) ? 0.0 : 0.543206789 * log(t - 10.0) - 1.196254089);
    return saturate(c);
}

float3 Stars(float3 d)
{
    float3 col = 0;
    [unroll] for (int i = 0; i < 3; i++)
    {
        float3 p = d * (40.0 + 55.0 * i);
        float3 cell = floor(p);
        float3 f = frac(p);
        float h = hash13(cell + i * 13.0);
        if (h > 0.93)
        {
            float3 center = 0.25 + 0.5 * float3(hash13(cell + 1.7), hash13(cell + 5.3), hash13(cell + 9.1));
            float sz = 0.12 + 0.10 * hash13(cell + 3.3);
            float s = smoothstep(sz, 0.0, length(f - center));
            float temp = lerp(3500.0, 12000.0, hash13(cell + 7.7));
            float b = (h - 0.93) / 0.07;
            col += Blackbody(temp) * s * s * (0.5 + 3.0 * b * b);
        }
    }
    return col;
}

float3 Sky(float3 d)
{
    float band = exp(-12.0 * d.y * d.y);
    float n = vnoise(d.xz * 5.0 + d.y * 3.0);
    float3 nebula = float3(0.015, 0.012, 0.020) * band * (0.4 + n);
    return nebula + Stars(d) + 0.002;
}

// the black hole has mass M = 0.5, so the Schwarzschild radius is 1.
// the spin axis is the z axis of the "K" coordinates. the world has y up, so we turn the
// world by 90 degrees: K = (x, z, -y). after this turn the disk, which moves along
// (-z, 0, x) in the world, moves in the +phi direction around the spin axis.
static const float BH_M = 0.5;

float3 ToK(float3 w) { return float3(w.x, w.z, -w.y); }
float3 ToW(float3 k) { return float3(k.x, -k.z, k.y); }

// this is the Navier-Stokes turbulence: a 2d fluid on a grid in (u, phi), with u = ln(r)
// x of the texture = phi (wraps around), y = u. cell (i, j) is centered at
//   phi = (i + 0.5) * F_H,   u = ln(F_RMIN) + (j + 0.5) * F_H
// cells are square (same step in u and phi), and also square in the real disk because this map keeps angles
// FNP and FNU must match kFluidPhi and kFluidU in Renderer.h
static const uint  FNP = 512;
static const uint  FNU = 288;
static const uint  FNK = 257;                          // FNP / 2 + 1 frequencies
static const int   FNPI = 512;
static const int   FNUI = 288;
static const float F_H = 6.28318530718 / 512.0;
static const float F_RMIN = 0.5;
static const float F_LOG_RMIN = -0.69314718056;        // ln(0.5)
static const float TWO_PI = 6.28318530718;

// strength of the random stirring, friction, viscosity and how fast the dye returns to its base pattern
static const float FLUID_FORCE   = 2.0;
static const float FLUID_MU0     = 0.15;
static const float FLUID_MU_OUT  = 4.0;
static const float FLUID_VISC    = 3e-4;
static const float FLUID_DYE_AMP = 0.3;
static const float FLUID_TAU     = 6.0;

float FluidU(uint j)   { return F_LOG_RMIN + (j + 0.5) * F_H; }
float FluidPhi(uint i) { return (i + 0.5) * F_H; }

float2 FluidUV(float u, float phi)
{
    return float2(phi / TWO_PI, (u - F_LOG_RMIN) / (F_H * FNU));
}

// the orbiting gas without any stirring: x = angular speed, y = vorticity, z = how fast the vorticity changes with u.
// inside the innermost stable orbit there is no stable orbit, so the radius is kept at diskInner
float3 FluidBackground(float r)
{
    float rc = max(r, diskInner);
    float sM = sqrt(BH_M);
    float A = spin * BH_M * sM;                         // a * sqrt(M)
    float r15 = rc * sqrt(rc);
    float D = r15 + A;
    float omega = sM / D;
    float w0 = sM * (0.5 * r15 + 2.0 * A) / (D * D);
    float dw0 = -sM * r15 * (0.75 * r15 + 5.25 * A) / (D * D * D);
    return float3(omega, w0, dw0);
}

// 1 inside the disk, 0 outside, with soft edges
float FluidWindow(float r)
{
    float a = smoothstep(diskInner, diskInner + 0.5, r);
    float b = 1.0 - smoothstep(diskOuter - 2.0, diskOuter, r);
    return a * b;
}

// a smooth random field made from 14 waves with random direction, speed and phase.
// it only depends on (u, phi, t), so no memory is needed. the average is 0 and the spread is about 1.
// the wave number along phi is a whole number, so the field fits around the circle
float FluidFeatures(float u, float phi, float t, float seed, float kmin, float kmax, float numax)
{
    float sum = 0.0;
    [unroll] for (int m = 0; m < 14; m++)
    {
        float2 s = float2(m + 1.0, seed);
        float kphi = round(lerp(kmin, kmax, hash21(s)));
        float ku = lerp(-kmax, kmax, hash21(s + 0.37));
        float nu = ((hash21(s + 0.71) < 0.5) ? -1.0 : 1.0) * lerp(0.3, 1.0, hash21(s + 0.13)) * numax;
        float th = TWO_PI * hash21(s + 0.91);
        sum += cos(kphi * phi + ku * u + nu * t + th);
    }
    return sum * 0.37796447;    // sqrt(2 / 14)
}

// the dye pattern the fluid slowly returns to (it keeps the dye from fading out)
float FluidDyeSource(float u, float phi, float t)
{
    return saturate(0.5 + FLUID_DYE_AMP * FluidFeatures(u, phi, t, 100.0, 8.0, 40.0, 0.6));
}

// hitK = where the ray crossed the disk plane (K coordinates), p = the photon momentum there
float3 DiskEmission(float3 hitK, float3 p)
{
    float spinA = spin * BH_M;                                          // the spin as a length: a = chi * M
    float r = sqrt(max(dot(hitK.xy, hitK.xy) - spinA * spinA, 1e-4));   // radius in the disk plane
    float x = diskInner / r;

    // ad hoc temperature and brightness profile, not Novikov-Thorne
    float temp = 9000.0 * pow(x, 0.75);
    float innerFade = smoothstep(diskInner, diskInner + 0.4, r);
    float outerFade = 1.0 - smoothstep(diskOuter - 3.0, diskOuter, r);
    float intensity = 5.0 * pow(x, 2.5) * innerFade * outerFade;

    // color shift of gas on a circular orbit: g = 1 / (ut * (1 - Omega * L))
    // Omega = how fast the gas goes around, ut = time dilation of the gas,
    // L = angular momentum of the photon (it flips sign here since we trace in the time reversed spacetime)
    float sM = sqrt(BH_M);
    float sr = sqrt(r);
    float r15 = r * sr;                                                  // r to the power 1.5
    float Omega = sM / (r15 + spinA * sM);
    float ut = (r15 + spinA * sM) / (sqrt(r15) * sqrt(max(r15 - 3.0 * BH_M * sr + 2.0 * spinA * sM, 1e-4)));
    float L = -(hitK.x * p.y - hitK.y * p.x);
    float g = 1.0 / max(ut * (1.0 - Omega * L), 0.05);

    // turbulence from the fluid simulation. the dye was carried around by the gas (inner parts faster
    // than outer parts, plus the random stirring), so it already turns with the disk.
    // gSrc0 is the fluid state here, x = vorticity, y = dye
    float dye = gSrc0.SampleLevel(gWrap, FluidUV(log(r), atan2(hitK.y, hitK.x)), 0).y;
    float tex = clamp(1.0 + 4.0 * (dye - 0.5), 0.15, 2.5);
    tex *= 0.85 + 0.15 * sin(r * 9.0);

    float beam = clamp(pow(g, 4.0), 0.0, 8.0);
    return Blackbody(temp * g) * intensity * beam * tex * 1.5;
}

// light rays in the Kerr spacetime, written in Kerr-Schild coordinates. these are plain x, y, z
// coordinates that keep working all the way through the horizon (and at the poles).
//   metric:      g = eta + f * l * l            (f and l depend on the position)
//   hamiltonian: H = 0.5 * (|p|^2 - 1) - 0.5 * f * (1 + l.p)^2       (photon with energy 1)
//   equations:   dx/dt = dH/dp,   dp/dt = -dH/dx
// the derivatives of f and l are worked out by hand in KerrDeriv. a = spin as a length (a = chi * M).
// with a = 0 this is exactly the Schwarzschild black hole from before.

// f and l at a position (used once at the start of a ray)
void KerrFL(float3 x, float a, out float f, out float3 l)
{
    float a2 = a * a;
    float tt = dot(x, x) - a2;
    float r2 = 0.5 * (tt + sqrt(tt * tt + 4.0 * a2 * x.z * x.z));
    float r = sqrt(r2);
    float ra2 = r2 + a2;
    f = 2.0 * BH_M * r2 * r / (r2 * r2 + a2 * x.z * x.z);
    l = float3((r * x.x + a * x.y) / ra2, (r * x.y - a * x.x) / ra2, x.z / r);
}

// how a photon moves: gives dx and dp for the position x and momentum p. also gives r,
// the radius of the black hole coordinates (the horizon is at r = M + sqrt(M^2 - a^2)).
void KerrDeriv(float3 x, float3 p, float a, out float3 dx, out float3 dp, out float r)
{
    float a2 = a * a;
    float zz = x.z * x.z;
    float tt = dot(x, x) - a2;
    float r2 = 0.5 * (tt + sqrt(tt * tt + 4.0 * a2 * zz));
    r = sqrt(r2);
    float ra2 = r2 + a2;
    float rho2 = x.x * x.x + x.y * x.y;

    // gradient of r
    float Q = r * (rho2 / (ra2 * ra2) + zz / (r2 * r2));
    float3 dr = float3(x.x / ra2, x.y / ra2, x.z / r2) / Q;

    // f and its gradient
    float den = r2 * r2 + a2 * zz;
    float r3 = r2 * r;
    float f = 2.0 * BH_M * r3 / den;
    float3 dden = 4.0 * r3 * dr + float3(0.0, 0.0, 2.0 * a2 * x.z);
    float3 df = 2.0 * BH_M * (3.0 * r2 * dr * den - r3 * dden) / (den * den);

    // l and the gradient of each of its three parts
    float inv = 1.0 / ra2;
    float3 dinv = -2.0 * r * dr * inv * inv;
    float nx = r * x.x + a * x.y;
    float3 dnx = dr * x.x + r * float3(1.0, 0.0, 0.0) + a * float3(0.0, 1.0, 0.0);
    float ny = r * x.y - a * x.x;
    float3 dny = dr * x.y + r * float3(0.0, 1.0, 0.0) - a * float3(1.0, 0.0, 0.0);
    float3 l = float3(nx * inv, ny * inv, x.z / r);
    float3 dlx = dnx * inv + nx * dinv;
    float3 dly = dny * inv + ny * dinv;
    float3 dlz = float3(0.0, 0.0, 1.0) / r - x.z * dr / r2;

    float w = 1.0 + dot(l, p);
    float3 lp = p.x * dlx + p.y * dly + p.z * dlz;
    dx = p - f * w * l;
    dp = 0.5 * w * w * df + f * w * lp;
}

float3 Trace(float3 posW, float3 dirW)
{
    // the ray is traced backwards from the camera. for a spinning hole that is the same as
    // tracing forwards in a hole that spins the other way, so the spin flips sign here
    float a = -spin * BH_M;
    float rHorizon = BH_M + sqrt(max(BH_M * BH_M - a * a, 0.0));

    float3 x = ToK(posW);
    float3 n = ToK(dirW);

    // start momentum: p = c * n, where c is picked so that H = 0
    float f0;
    float3 l0;
    KerrFL(x, a, f0, l0);
    float s0 = dot(l0, n);
    float qa = 1.0 - f0 * s0 * s0;
    float qb = -2.0 * f0 * s0;
    float qc = -(1.0 + f0);
    float3 p = n * ((-qb + sqrt(qb * qb - 4.0 * qa * qc)) / (2.0 * qa));

    float rEscape = max(60.0, length(x) * 1.5);

    float3 color = 0;
    float trans = 1.0;

    [loop] for (int i = 0; i < MAX_STEPS; i++)
    {
        float3 k1x, k1p;
        float r;
        KerrDeriv(x, p, a, k1x, k1p, r);

        if (r < rHorizon) return color;                      // fell into the horizon

        float R = length(x);
        if (R > rEscape && dot(x, k1x) > 0.0)                // escaped to the sky
            return color + trans * Sky(normalize(ToW(k1x)));

        // smaller steps close to the hole, and when the ray moves fast
        float h = clamp(0.06 * R / max(length(k1x), 1.0), 0.002, 0.8);

        float3 k2x, k2p, k3x, k3p, k4x, k4p;
        float rt;
        KerrDeriv(x + 0.5 * h * k1x, p + 0.5 * h * k1p, a, k2x, k2p, rt);
        KerrDeriv(x + 0.5 * h * k2x, p + 0.5 * h * k2p, a, k3x, k3p, rt);
        KerrDeriv(x + h * k3x,       p + h * k3p,       a, k4x, k4p, rt);

        float3 x0 = x, p0 = p;
        x = x0 + (h / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x);
        p = p0 + (h / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p);

        // did the ray cross the disk plane (z = 0 in K coordinates)?
        if (x0.z * x.z < 0.0)
        {
            float t = x0.z / (x0.z - x.z);
            float3 hitK = lerp(x0, x, t);
            float3 pHit = lerp(p0, p, t);
            // in the disk plane the radius r follows from rho^2 = r^2 + a^2
            float rr = sqrt(max(dot(hitK.xy, hitK.xy) - a * a, 0.0));
            if (rr > diskInner && rr < diskOuter)
            {
                color += trans * DiskEmission(hitK, pHit);
                trans *= 0.2;
            }
        }
    }
    return color;
}

[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= resolution.x || id.y >= resolution.y) return;

    float2 ndc = (float2(id.xy) + 0.5) / float2(resolution) * 2.0 - 1.0;
    ndc.y = -ndc.y;
    float3 dir = normalize(camForward
                         + camRight * (ndc.x * aspect * tanHalfFov)
                         + camUp    * (ndc.y * tanHalfFov));

    gDst[id.xy] = float4(Trace(camPos, dir), 1.0);
}

// 2d incompressible flow (Navier-Stokes) in the disk plane, vorticity form (stable fluids):
//   d(omega)/dt + w . grad(omega) = stirring - friction + viscosity
// omega is the vorticity of the stirring flow only. the orbiting gas (keplerian, differential rotation)
// is a known steady background, so we only solve for what is added on top of it.
// on this grid the poisson equation for the stream function psi is  psi_uu + psi_phi,phi = -r^2 * omega,
// with the same step in u and phi. the velocity is  w_u = dpsi/dphi / r^2,  w_phi = -dpsi/du / r^2
// (these are per radian / per ln r, the real speeds are r times that).
// per step: 1 solve psi (3 passes), 2 velocity, 3 advect the vorticity and the dye (2 passes).
// gSrc0 of the advect passes = state (x = vorticity, y = dye), gSrc1 = velocity.

// the starting state: no stirring, dye at its base pattern
[numthreads(8, 8, 1)]
void CSFluidInit(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= dstSize)) return;
    float dye = FluidDyeSource(FluidU(id.y), FluidPhi(id.x), 0.0);
    gDst[id.xy] = float4(0.0, dye, 0.0, 0.0);
}

// poisson solve, part 1: dft along phi for every row. output x = frequency k, y = row.
// the right hand side is  -h^2 r^2 omega,  stored as (real, imaginary)
[numthreads(8, 8, 1)]
void CSFluidDftFwd(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= dstSize)) return;
    uint k = id.x, j = id.y;
    float r = exp(FluidU(j));
    float scale = -(F_H * F_H) * r * r;

    float re = 0.0, im = 0.0;
    [loop] for (uint i = 0; i < FNP; i++)
    {
        float b = gSrc0.Load(int3((int)i, (int)j, 0)).x;
        float ang = TWO_PI * float((k * i) % FNP) / float(FNP);
        float sn, cs;
        sincos(ang, sn, cs);
        re += b * cs;
        im -= b * sn;
    }
    gDst[id.xy] = float4(re * scale, im * scale, 0.0, 0.0);
}

// poisson solve, part 2: for every frequency k the rows are linked by a tridiagonal system
//   psi[j+1] + psi[j-1] - (2 + lambda_k) * psi[j] = rhs[j],   lambda_k = 2 - 2 cos(2 pi k / FNP)
// with psi = 0 outside the first and last row. solved with the thomas algorithm, one thread per frequency.
// the dispatch is (FNK, 1) wide, only the threads with id.y = 0 do anything
[numthreads(8, 8, 1)]
void CSFluidTridiag(uint3 id : SV_DispatchThreadID)
{
    if (id.y != 0 || id.x >= FNK) return;
    uint k = id.x;

    float lambdaK = 2.0 - 2.0 * cos(TWO_PI * float(k) / float(FNP));
    float D = -(2.0 + lambdaK);

    float cp[FNU];      // modified upper diagonal
    float rr[FNU];      // modified right hand side, real part
    float ri[FNU];      // and imaginary part

    float inv = 1.0 / D;
    float2 b0 = gSrc0.Load(int3((int)k, 0, 0)).xy;
    cp[0] = inv;
    rr[0] = b0.x * inv;
    ri[0] = b0.y * inv;

    [loop] for (uint j = 1; j < FNU; j++)
    {
        float m = 1.0 / (D - cp[j - 1]);
        float2 bj = gSrc0.Load(int3((int)k, (int)j, 0)).xy;
        cp[j] = m;
        rr[j] = (bj.x - rr[j - 1]) * m;
        ri[j] = (bj.y - ri[j - 1]) * m;
    }

    float xr = rr[FNU - 1];
    float xi = ri[FNU - 1];
    gDst[uint2(k, FNU - 1)] = float4(xr, xi, 0.0, 0.0);
    [loop] for (int jj = (int)FNU - 2; jj >= 0; jj--)
    {
        xr = rr[jj] - cp[jj] * xr;
        xi = ri[jj] - cp[jj] * xi;
        gDst[uint2(k, (uint)jj)] = float4(xr, xi, 0.0, 0.0);
    }
}

// poisson solve, part 3: dft back to psi (real values, so only half of the frequencies are stored)
[numthreads(8, 8, 1)]
void CSFluidDftInv(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= dstSize)) return;
    uint i = id.x, j = id.y;

    float sum = gSrc0.Load(int3(0, (int)j, 0)).x;                       // frequency 0
    [loop] for (uint k = 1; k < FNP / 2; k++)
    {
        float2 X = gSrc0.Load(int3((int)k, (int)j, 0)).xy;
        float ang = TWO_PI * float((k * i) % FNP) / float(FNP);
        float sn, cs;
        sincos(ang, sn, cs);
        sum += 2.0 * (X.x * cs - X.y * sn);
    }
    float xn = gSrc0.Load(int3((int)(FNP / 2), (int)j, 0)).x;           // the highest frequency
    sum += xn * (((i & 1) != 0) ? -1.0 : 1.0);

    gDst[id.xy] = float4(sum / float(FNP), 0.0, 0.0, 0.0);
}

// velocity of the stirring flow from the stream function (central differences)
[numthreads(8, 8, 1)]
void CSFluidVel(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= dstSize)) return;
    int i = (int)id.x, j = (int)id.y;

    float psiE = gSrc0.Load(int3((i + 1) & (FNPI - 1), j, 0)).x;        // next angle (wraps)
    float psiW = gSrc0.Load(int3((i - 1) & (FNPI - 1), j, 0)).x;        // previous angle
    float psiN = (j + 1 < FNUI) ? gSrc0.Load(int3(i, j + 1, 0)).x : 0.0;   // outer row (psi is 0 outside the grid)
    float psiS = (j > 0)        ? gSrc0.Load(int3(i, j - 1, 0)).x : 0.0;   // inner row

    float r = exp(FluidU(id.y));
    float k = 0.5 / (F_H * r * r);
    gDst[id.xy] = float4((psiE - psiW) * k, -(psiN - psiS) * k, 0.0, 0.0);
}

// follows the flow from (u0, phi0) backwards (sgn = 1) or forwards (sgn = -1) over dt, with the midpoint rule.
// wp = stirring velocity at the start point. returns the end point as (u, phi). gSrc1 = velocity texture
float2 FluidTrace(float u0, float phi0, float2 wp, float sgn)
{
    float u1 = u0 - sgn * 0.5 * fluidDt * wp.x;
    float p1 = phi0 - sgn * 0.5 * fluidDt * (wp.y + FluidBackground(exp(u0)).x);

    float2 wm = gSrc1.SampleLevel(gWrap, FluidUV(u1, p1), 0).xy;
    float om = FluidBackground(exp(u1)).x;
    return float2(u0 - sgn * fluidDt * wm.x, phi0 - sgn * fluidDt * (wm.y + om));
}

// advection, part 1: a first guess. look where the gas in this cell came from and take its values.
// this smears things out a bit, the next pass fixes most of that
[numthreads(8, 8, 1)]
void CSFluidAdvect(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= dstSize)) return;
    float u = FluidU(id.y), phi = FluidPhi(id.x);
    float2 w = gSrc1.Load(int3((int)id.x, (int)id.y, 0)).xy;

    float2 back = FluidTrace(u, phi, w, 1.0);
    gDst[id.xy] = gSrc0.SampleLevel(gWrap, FluidUV(back.x, back.y), 0);
}

// advection, part 2 (macCormack): move the first guess forwards again, the difference to the start
// shows how much was smeared, and half of it is added back. the result is limited to the values around
// the place it came from, so it can not make new peaks. after that the stirring, friction and viscosity
// are added to the vorticity, and the dye is pulled slowly towards its base pattern.
// gSrc0 = old state, gSrc1 = velocity, gSrc2 = the first guess
[numthreads(8, 8, 1)]
void CSFluidCorrect(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= dstSize)) return;
    int i = (int)id.x, j = (int)id.y;
    float u = FluidU(id.y), phi = FluidPhi(id.x);

    float2 w = gSrc1.Load(int3(i, j, 0)).xy;
    float4 q = gSrc0.Load(int3(i, j, 0));
    float4 guess = gSrc2.Load(int3(i, j, 0));

    float2 back = FluidTrace(u, phi, w, 1.0);
    float2 fwd = FluidTrace(u, phi, w, -1.0);
    float4 guessBack = gSrc2.SampleLevel(gWrap, FluidUV(fwd.x, fwd.y), 0);
    float4 result = guess + 0.5 * (q - guessBack);

    // limit to the 4 old cells around the place it came from
    float2 tp = FluidUV(back.x, back.y) * float2(FNP, FNU) - 0.5;
    int2 t0 = (int2)floor(tp);
    float4 lo = 1e30;
    float4 hi = -1e30;
    [unroll] for (int dy = 0; dy < 2; dy++)
    {
        [unroll] for (int dx = 0; dx < 2; dx++)
        {
            int2 tc = int2((t0.x + dx) & (FNPI - 1), clamp(t0.y + dy, 0, FNUI - 1));
            float4 v = gSrc0.Load(int3(tc, 0));
            lo = min(lo, v);
            hi = max(hi, v);
        }
    }
    result = clamp(result, lo, hi);

    // vorticity of the first guess at the 4 neighbours, for the viscosity. the viscosity works on the moved
    // vorticity so that the result stays a weighted average of its neighbours and can not make things grow
    float gE = gSrc2.Load(int3((i + 1) & (FNPI - 1), j, 0)).x;
    float gW = gSrc2.Load(int3((i - 1) & (FNPI - 1), j, 0)).x;
    float gN = gSrc2.Load(int3(i, min(j + 1, FNUI - 1), 0)).x;
    float gS = gSrc2.Load(int3(i, max(j - 1, 0), 0)).x;
    float lap = (gE + gW + gN + gS - 4.0 * guess.x) / (F_H * F_H);

    float r = exp(u);
    float3 bg = FluidBackground(r);
    float win = FluidWindow(r);
    float stir = FLUID_FORCE * FluidBackground(max(r, 3.0)).x * FluidFeatures(u, phi, fluidTime, 1.0, 5.0, 22.0, 3.0) * win;
    float friction = FLUID_MU0 + FLUID_MU_OUT * (1.0 - win);      // strong friction outside the disk

    // the last term of the vorticity: stirring that moves gas across radii meets a different background vorticity.
    // friction is applied as a division (implicit), that is safe for any time step. an explicit version
    // blew up where the shear is strong, because the old value at this cell has nothing to do with the moved one
    result.x = (result.x + fluidDt * (stir + FLUID_VISC * lap - w.x * bg.z)) / (1.0 + fluidDt * friction);
    // the dye moves a little towards its base pattern
    result.y = lerp(result.y, FluidDyeSource(u, phi, fluidTime), saturate(fluidDt / FLUID_TAU));

    gDst[id.xy] = float4(result.xy, 0.0, 0.0);
}

// idea: keep only the bright parts, shrink them step by step (each step blurs a bit more),
// then grow them back up and mix the levels together. the result is added on top of the image.

float Luma(float3 c) { return dot(c, float3(0.2126, 0.7152, 0.0722)); }

// keeps colors above the threshold, with a soft edge so it does not pop
float3 Prefilter(float3 c)
{
    if (any(isnan(c)) || any(isinf(c))) return 0;     // never let a bad pixel spread

    float knee = 0.5 * bloomThreshold + 1e-4;
    float br = max(c.r, max(c.g, c.b));
    float soft = clamp(br - bloomThreshold + knee, 0.0, 2.0 * knee);
    soft = soft * soft / (4.0 * knee);
    float keep = max(soft, br - bloomThreshold) / max(br, 1e-4);
    return c * keep;
}

// 13 taps around the pixel, offsets are in texels of the source. gSrc0 is the source.
float3 Tap(float2 uv, float2 texel, float2 offset)
{
    return gSrc0.SampleLevel(gLinear, uv + offset * texel, 0).rgb;
}

// first shrink: prefilter + weight each group by 1 / (1 + brightness) so single super bright
// pixels do not make flickering sparkles
[numthreads(8, 8, 1)]
void CSBloomDownFirst(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= dstSize)) return;

    float2 uv = (float2(id.xy) + 0.5) / float2(dstSize);
    float2 t = 1.0 / float2(srcSize);

    float3 a = Prefilter(Tap(uv, t, float2(-2, -2)));
    float3 b = Prefilter(Tap(uv, t, float2( 0, -2)));
    float3 c = Prefilter(Tap(uv, t, float2( 2, -2)));
    float3 d = Prefilter(Tap(uv, t, float2(-2,  0)));
    float3 e = Prefilter(Tap(uv, t, float2( 0,  0)));
    float3 f = Prefilter(Tap(uv, t, float2( 2,  0)));
    float3 g = Prefilter(Tap(uv, t, float2(-2,  2)));
    float3 h = Prefilter(Tap(uv, t, float2( 0,  2)));
    float3 i = Prefilter(Tap(uv, t, float2( 2,  2)));
    float3 j = Prefilter(Tap(uv, t, float2(-1, -1)));
    float3 k = Prefilter(Tap(uv, t, float2( 1, -1)));
    float3 l = Prefilter(Tap(uv, t, float2(-1,  1)));
    float3 m = Prefilter(Tap(uv, t, float2( 1,  1)));

    // one center group and four corner groups
    float3 g0 = (j + k + l + m) * 0.25;
    float3 g1 = (a + b + d + e) * 0.25;
    float3 g2 = (b + c + e + f) * 0.25;
    float3 g3 = (d + e + g + h) * 0.25;
    float3 g4 = (e + f + h + i) * 0.25;

    float w0 = 0.5   / (1.0 + Luma(g0));
    float w1 = 0.125 / (1.0 + Luma(g1));
    float w2 = 0.125 / (1.0 + Luma(g2));
    float w3 = 0.125 / (1.0 + Luma(g3));
    float w4 = 0.125 / (1.0 + Luma(g4));

    float3 result = (g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4) / (w0 + w1 + w2 + w3 + w4);
    gDst[id.xy] = float4(result, 1.0);
}

// the other shrinks: same 13 taps, plain weights
[numthreads(8, 8, 1)]
void CSBloomDown(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= dstSize)) return;

    float2 uv = (float2(id.xy) + 0.5) / float2(dstSize);
    float2 t = 1.0 / float2(srcSize);

    float3 a = Tap(uv, t, float2(-2, -2));
    float3 b = Tap(uv, t, float2( 0, -2));
    float3 c = Tap(uv, t, float2( 2, -2));
    float3 d = Tap(uv, t, float2(-2,  0));
    float3 e = Tap(uv, t, float2( 0,  0));
    float3 f = Tap(uv, t, float2( 2,  0));
    float3 g = Tap(uv, t, float2(-2,  2));
    float3 h = Tap(uv, t, float2( 0,  2));
    float3 i = Tap(uv, t, float2( 2,  2));
    float3 j = Tap(uv, t, float2(-1, -1));
    float3 k = Tap(uv, t, float2( 1, -1));
    float3 l = Tap(uv, t, float2(-1,  1));
    float3 m = Tap(uv, t, float2( 1,  1));

    float3 result = e * 0.125
                  + (a + c + g + i) * 0.03125
                  + (b + d + f + h) * 0.0625
                  + (j + k + l + m) * 0.125;
    gDst[id.xy] = float4(result, 1.0);
}

// grow back up: gSrc0 = the shrunk level with the same size as the output,
// gSrc1 = the smaller level that is already done. blur the small one with a tent filter
// and mix it in. bloomScatter says how much of the wider blur to use.
[numthreads(8, 8, 1)]
void CSBloomUp(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= dstSize)) return;

    float2 uv = (float2(id.xy) + 0.5) / float2(dstSize);
    float2 t = 1.0 / float2(srcSize);

    float3 up = 4.0 * gSrc1.SampleLevel(gLinear, uv, 0).rgb;
    up += 2.0 * gSrc1.SampleLevel(gLinear, uv + float2(-1,  0) * t, 0).rgb;
    up += 2.0 * gSrc1.SampleLevel(gLinear, uv + float2( 1,  0) * t, 0).rgb;
    up += 2.0 * gSrc1.SampleLevel(gLinear, uv + float2( 0, -1) * t, 0).rgb;
    up += 2.0 * gSrc1.SampleLevel(gLinear, uv + float2( 0,  1) * t, 0).rgb;
    up += gSrc1.SampleLevel(gLinear, uv + float2(-1, -1) * t, 0).rgb;
    up += gSrc1.SampleLevel(gLinear, uv + float2( 1, -1) * t, 0).rgb;
    up += gSrc1.SampleLevel(gLinear, uv + float2(-1,  1) * t, 0).rgb;
    up += gSrc1.SampleLevel(gLinear, uv + float2( 1,  1) * t, 0).rgb;
    up /= 16.0;

    float3 same = gSrc0.Load(int3(id.xy, 0)).rgb;
    gDst[id.xy] = float4(lerp(same, up, bloomScatter), 1.0);
}

float3 ACES(float3 x)
{
    const float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
    return saturate((x * (a * x + b)) / (x * (c * x + d) + e));
}

// gSrc0 = hdr image, gSrc1 = finished bloom (half size, so it gets stretched by the sampler)
[numthreads(8, 8, 1)]
void CSTonemap(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= resolution.x || id.y >= resolution.y) return;

    float2 uv = (float2(id.xy) + 0.5) / float2(resolution);
    float3 hdr = gSrc0.Load(int3(id.xy, 0)).rgb;
    float3 bloom = gSrc1.SampleLevel(gLinear, uv, 0).rgb;

    hdr = (hdr + bloom * bloomIntensity) * exposure;
    float3 ldr = pow(ACES(hdr), 1.0 / 2.2);      // backbuffer is UNORM, so encode gamma here
    gDst[id.xy] = float4(ldr, 1.0);
}
