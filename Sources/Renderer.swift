import AppKit
import Metal
import QuartzCore

private let shaderSource = """
#include <metal_stdlib>
using namespace metal;
struct Prim { float4 a, b, sh, up, info; };
struct U { float4 view, headC, headF, headL, headU, fur, fur2, eye, pupil, outline, line, inner, acc, p1, p2, p3; };
struct V { float4 pos [[position]]; };
vertex V vs(uint i [[vertex_id]]) { float2 p = float2((i << 1) & 2, i & 2); V o; o.pos = float4(p * 2 - 1, 0, 1); return o; }

static float cross2(float2 a, float2 b) { return a.x * b.y - a.y * b.x; }
// Exact distance to a capsule whose ends have different radii.
static float cone(float2 p, float2 a, float2 b, float ra, float rb) {
    float2 ba = b - a; float l2 = dot(ba, ba), dr = ra - rb;
    if (l2 <= dr * dr + 1e-4) return min(length(p - a) - ra, length(p - b) - rb);
    float l = sqrt(l2); float2 d = ba / l, q = p - a; float2 w = float2(abs(cross2(d, q)), dot(d, q));
    float s = dr / l, c = sqrt(1 - s * s), k = dot(w, float2(-s, c));
    if (k < 0) return length(w) - ra;
    if (k > c * l) return length(w - float2(0, l)) - rb;
    return dot(w, float2(c, s)) - ra;
}
static float smin(float a, float b, float k) { if (k < .01) return min(a, b); float h = max(k - abs(a - b), 0.0) / k; return min(a, b) - h * h * k * .25; }
static float cover(float d, float aa) { return clamp(.5 - d / aa, 0.0, 1.0); }
static float hash(float2 p) { return fract(sin(dot(p, float2(41.3, 289.1))) * 43758.5); }

static float4 shade(float2 at, constant U &u, constant Prim *pr) {
    float s = u.view.x, aa = 1.3 / s;
    float2 p = float2(at.x, u.view.y - at.y) / s;
    int n = int(u.view.z);
    float D = 1e3, best = -1e4, nearest = 1e3, S = 1e3, dh = 1e3, headZ = -1e4, dl = 1e3, legZ = -1e4;
    float dEar = 1e3, dEar2 = 1e3, tEar = 0, tEar2 = 0, contact = 1e3; int win = 0, near = 0; float wt = 0, nt = 0; float3 nrm = float3(0, 0, 1);
    for (int i = 0; i < n; i++) {
        constant Prim &q = pr[i];
        float d = cone(p, q.a.xy, q.b.xy, q.a.w, q.b.w);
        D = smin(D, d, q.up.w);
        float2 ba = q.b.xy - q.a.xy; float t = clamp(dot(p - q.a.xy, ba) / max(dot(ba, ba), 1e-3), 0.0, 1.0);
        float r = mix(q.a.w, q.b.w, t), z = mix(q.a.z, q.b.z, t);
        int part = int(q.info.x);
        if (d < nearest) { nearest = d; near = i; nt = t; }
        if (d < 0) {
            float2 off = p - mix(q.a.xy, q.b.xy, t); float h = sqrt(max(r * r - dot(off, off), 0.0));
            float zz = z + h;
            if (zz > best) { best = zz; win = i; wt = t; nrm = float3(off, h) / r; }
        }
        if (part == 2) { if (d < dh) { dh = d; headZ = z; } }
        if ((part == 4 || part == 6) && d > 0 && d < dl) { dl = d; legZ = z; }
        if (part == 8) { float along = mix(q.info.y, q.info.z, t); if (q.info.w > 0) { if (d < dEar) { dEar = d; tEar = along; } } else if (d < dEar2) { dEar2 = d; tEar2 = along; } }
        // The shadow lies on the ground, so it is as squashed as the ground is.
        float2 gy = float2(1, 2.1); float ds = cone(p * gy, q.sh.xy * gy, q.sh.zw * gy, q.a.w * .85, q.b.w * .85);
        S = smin(S, ds, 6); if (part == 7) contact = min(contact, ds);
    }
    if (best < -9e3) { win = near; wt = nt; }
    constant Prim &w = pr[win];
    int part = int(w.info.x), pat = int(u.p1.x);
    float T = mix(w.info.y, w.info.z, wt), dorsal = dot(nrm, w.up.xyz);
    float3 vF = u.headF.xyz, vL = u.headL.xyz, vU = u.headU.xyz;
    float2 hq = (p - u.headC.xy) / u.headC.w; float hh = 1 - dot(hq, hq);
    float3 hv = float3(hq, sqrt(max(hh, 0.0)));
    float f = dot(hv, vF), l = dot(hv, vL), uu = dot(hv, vU);
    bool isHead = part == 2 || part == 12, chi = u.p3.z == 5;

    float3 col = u.fur.rgb; float m = 0;
    if (part <= 9 || part == 12) {
        if (pat == 1) {
            float wv = .04 * sin(dorsal * 5);
            if (part == 0 || part == 1) { float b = abs(fract((T + (part == 1 ? .1 : 0.0) + wv) * 3.4) - .5) * 2; m = smoothstep(0.0, .12, b - mix(1.02, .60, clamp(dorsal * .75 + .55, 0.0, 1.0))); }
            else if (part == 9) { float b = abs(fract(T * 5.5) - .5) * 2; m = smoothstep(.0, .15, b - .5); }
            else if (part >= 3 && part <= 6) { float b = abs(fract(T * 4 + .2) - .5) * 2; m = smoothstep(.0, .15, b - .72) * step(.2, T); }
            else if (part == 2 && hh > 0) {
                float a = max(0.0, 1 - smoothstep(.35, .95, uu));
                for (int k = -1; k <= 1; k++) { float len = k == 0 ? .30 : .42; m = max(m, (1 - smoothstep(.03, .065, abs(l - k * .2))) * smoothstep(len, len + .08, uu)); }
                if (abs(l) > .72) m = max(m, 1 - smoothstep(.03, .06, min(abs(uu - .02), abs(uu + .24))));
                (void)a;
            }
        } else if (pat == 2 && chi) {                                          // white face, chest, belly, socks and tail tip
            float n1 = .03 * sin(l * 17) + .02 * sin(l * 31 + 2);              // fur edges are never quite straight
            if (part <= 1) {
                float fa = dot(nrm, normalize(w.b.xyz - w.a.xyz + 1e-4)), front = u.headC.x + vF.x * 4;
                if (part == 0) m = smoothstep(.0, .06, -dorsal - .34 + .04 * sin(T * 21)) * smoothstep(-.45, -.25, fa);
                float2 bib = (p - float2(front - vF.x * 5, u.headC.y - u.headC.w * 1.05)) / u.headC.w;      // the chest, under the chin
                float tuft = .035 * abs(sin(bib.x * 15));
                m = max(m, smoothstep(.0, .05, .52 - tuft - length(bib * float2(1.25, .82))) * smoothstep(-.05, .15, vF.z) * (part == 1 ? 1.0 : step(.45, T)));
            }
            if (part == 7) m = 1;
            if (part == 4 || part == 6) m = smoothstep(.76, .84, T);
            if (part == 9) m = smoothstep(.62, .67, T + .02 * sin(dorsal * 9));
            if (part == 2 && f > -.2) {
                float blaze = .105 + .13 * smoothstep(.12, .75, uu) - .24 * smoothstep(.78, 1.02, uu);
                float face = .60 + n1 - length(float2(l * .86, uu + .60));
                m = max(smoothstep(.0, .05, face), smoothstep(.0, .035, blaze + n1 * .4 - abs(l)) * step(-.5, uu));
                float2 br = (float2(abs(l) - .40, uu - .43)) * float2(1, 1.35); br = float2(br.x + br.y * .35, br.y - br.x * .2);
                m = max(m, .9 * smoothstep(.0, .03, .098 - length(br)));       // a pale dot above each eye
            }
            if (part == 12) m = 1;
        } else if (pat == 2) {
            if (part == 0) m = smoothstep(.12, .2, -dorsal - .1);
            if (part == 1) m = smoothstep(.0, .1, -dorsal - .15);
            if (part == 7) m = 1;
            if (part == 4 || part == 6) m = smoothstep(.72, .76, T);
            if (part == 9) m = smoothstep(.74, .76, T);
            if (part == 2 && hh > 0 && f > 0) m = max(smoothstep(.0, .06, .50 - length(float2(l * .95, uu + .52))), smoothstep(0.0, .03, .10 - abs(l) - max(0.0, uu) * .12) * step(uu, .7) * step(-.5, uu) * (u.p3.z == 1 ? 0.0 : 1.0));
            if (part == 12) m = step(dorsal, .25);
        } else if (pat == 3) {
            if (part == 0) m = step(.42, sin(T * 6.5 + 1.2) * .7 + dorsal * .75);
            if (part == 2 && hh > 0) m = step(.0, l * 1.1 + uu * .55 - .28 + .06 * sin(uu * 9));
            if (part == 8) m = w.info.w > 0 ? 1 : 0;
            if (part == 9) m = step(.35, T);
            if (part == 5) m = step(T, .3);
            if (u.p3.z == 4 && part == 8) m = 1;
            if (chi && part == 12) m = step(.0, -l);
        } else if (pat == 4) {
            if (part >= 7 && part <= 9) m = 1;
            if (part == 4 || part == 6) m = smoothstep(.45, 1.0, T);
            if (part == 2 && hh > 0) m = 1 - smoothstep(.45, .95, length(float2(l, uu + .22)) + (f < 0 ? 1.0 : 0.0));
            if (part == 12) m = 1;
        } else if (pat == 5) {
            float2 g = part == 2 ? float2(l, uu) * 2.6 + 7 : float2(T * 4 + part * 3.1, dorsal * 2.1 + 9);
            float2 c = floor(g), o = fract(g) - .5; float r = hash(c);
            m = r > .3 ? 1 - smoothstep(.2, .28, length(o - (r - .5) * .3)) : 0;
            if (part == 2 && f > .3 && uu < .25) m = 0;
            if (part == 7) m = 0;
        } else if (pat >= 6) {                                                 // hero suit
            if (part <= 1 || (part >= 3 && part <= 7)) m = 1;
            if (part == 2 && hh > 0 && f > 0) {
                float se = aa / u.headC.w;
                if (pat == 6) m = cover(max(abs(uu - .03) - .27 + .10 * abs(l) - .05 * smoothstep(.12, .0, abs(l)), abs(l) - .93), se * 1.5);   // eye mask
                else m = 1 - cover(length(float2(l * .92, uu + .62)) - .46, se * 1.5);                       // hood, open around the mouth
            } else if (part == 2 && pat == 7) m = 1;
            if (part == 2 && pat == 6 && hh > 0 && f <= 0) m = 1 - smoothstep(.08, .12, abs(uu - .03));       // the mask's band goes round
            if (part == 8 && pat == 7) m = 1;
        }
        col = mix(col, u.fur2.rgb, clamp(m, 0.0, 1.0));
        if (pat >= 6) {                                                        // boots and belt in the cape's colour
            float ac = part == 7 ? 1.0 : (part == 4 || part == 6) ? smoothstep(.70, .74, T) : part == 0 ? 1 - smoothstep(.055, .075, abs(T - .30)) : 0.0;
            col = mix(col, u.acc.rgb, ac);
        }
        if (u.p3.z == 1 && part == 7 && pat < 6) col = u.inner.rgb;                       // fox socks
        if (u.p3.z == 3 && part == 12) col = u.fur2.rgb;                       // bear muzzle
        if (part == 8 && u.p3.z != 4) {                                        // inside of the ear
            float d = w.info.w > 0 ? dEar : dEar2, low = u.p3.z == 3 ? 1.0 : smoothstep(.12, .5, T);
            if (chi) {                                                         // pink, deeper towards the head, with a pale rim of fur
                float u2 = w.info.w > 0 ? tEar : tEar2, in2 = cover(d + 3.4, aa * 2) * smoothstep(.12, .35, vF.z) * smoothstep(.0, .26, u2);
                float3 pink = mix(u.inner.rgb * float3(.965, .885, .87), mix(u.inner.rgb, float3(1), .16), smoothstep(-9.0, -3.8, d + 3 * u2));
                col = mix(col, pink, in2);
            } else
            col = mix(col, u.inner.rgb, cover(d + 2.9, aa * 2) * smoothstep(.15, .4, vF.z) * low);
        }
    } else if (part == 10) col = u.acc.rgb * mix(.86, 1.0, clamp(nrm.y + .7, 0.0, 1.0));
    else if (part == 11) col = float3(.985, .98, .96) * mix(.9, 1.0, clamp(nrm.y + .8, 0.0, 1.0));
    if (part == 11 && u.p2.z < 5 && u.p3.w == 1) col = float3(.95, .75, .25) * mix(.8, 1.05, clamp(nrm.y + .7, 0.0, 1.0));

    // Gently darker towards the ground, which gives light coats some volume
    col *= mix(float3(.945, .925, .90), float3(1), smoothstep(-3.0, -.6, (p.y - u.headC.y) / u.headC.w));

    if (chi) {
        // Soft shade on the side away from the light, warm like the coat
        if (part <= 7) col *= mix(float3(.90, .845, .79), float3(1), smoothstep(-.62, -.05, dot(part == 2 && hh > 0 ? hv : nrm, float3(-.35, .62, .70))));
        if (part <= 1) col = mix(col, col * float3(.87, .80, .73), .5 * smoothstep(7.0, .0, dh) * step(best, headZ));        // the head's shadow
        if (part == 7) {
            float3 fw = normalize(w.b.xyz - w.a.xyz), up = w.up.xyz, si = cross(up, fw); float fa = dot(nrm, fw), sa = dot(nrm, si), ua = dot(nrm, up), px = aa / w.b.w;
            float toe = cover(abs(abs(sa) - .30) - .055, px) * smoothstep(.45, .6, fa) * smoothstep(.62, .42, ua) * step(-.45, ua);
            col = mix(col, u.line.rgb, toe * .8);
            if (ua < -.25) {                                                   // pads, for when it lies on its back
                float2 g = float2(dot(p - mix(w.a.xy, w.b.xy, .35), normalize(w.b.xy - w.a.xy + 1e-3)), dot(p - mix(w.a.xy, w.b.xy, .35), normalize(float2(w.a.y - w.b.y, w.b.x - w.a.x) + 1e-3)));
                float pad = length(g * float2(1, .8)) - 1.7;
                for (int k = -1; k <= 1; k++) pad = min(pad, length(g - float2(3.6 - abs(float(k)) * .7, float(k) * 2.2)) - .95);
                col = mix(col, u.inner.rgb * float3(.93, .78, .77), cover(pad, aa));
            }
        }
    }

    // Soft crease where the head or a leg overlaps the body
    if (!isHead && part != 8 && part < 10 && headZ > best && dh > 0) col = mix(col, u.line.rgb, cover(abs(dh - .5) - .3, aa) * .85 * smoothstep(.12, .4, vF.z) * smoothstep(-.35, .75, dot(normalize(p - u.headC.xy), normalize(float2(-vF.x, -.45)))));
    if (part < 8 && !isHead && legZ + 2 > best && dl < 2) col = mix(col, u.line.rgb, cover(abs(dl - .4) - .25, aa) * .55);

    // Face
    if (isHead && hh > 0 && f > 0) {
        float es = .245 * u.p2.w, ex = .43;
        float2 e = float2(abs(l) - ex, uu - .03) / es; float fw = max(aa / u.headC.w / es * 1.1 / max(.3, abs(f)), .02);
        if (abs(l) < 1) {
            int mode = int(u.p1.z); float open = u.p1.w;
            if (chi) {                                                         // blush, under the eyes
                float bl = length((float2(abs(l) - .66, uu + .33)) / float2(.23, .15));
                col = mix(col, mix(u.inner.rgb, float3(1, .62, .55), .4), .50 * smoothstep(1.0, .25, bl) * (part == 2 ? 1.0 : .0));
            }
            if (mode == 0 && open < .25) mode = 2;
            if (mode == 0) {
                float2 g = float2(e.x, e.y / mix(.4, 1.0, open)); float r = length(g);
                if (chi) {                                                     // big, wet and dark, with two glints
                    g.x *= 1.06; r = length(g);
                    float3 iris = mix(u.eye.rgb * float3(.72, .66, .62), mix(u.eye.rgb, float3(.80, .50, .30), .35), smoothstep(-.1, -.95, g.y));
                    col = mix(col, u.pupil.rgb, cover(r - 1.0, fw));
                    col = mix(col, iris, cover(r - .90, fw));
                    col = mix(col, u.pupil.rgb, cover(length(g - float2(0, .06)) - u.p3.y * .9, fw * 3));
                    col = mix(col, float3(1), cover(length((g - float2(-.30, .38)) * float2(1, .9)) - .27, fw));
                    col = mix(col, float3(1), .85 * cover(length(g - float2(.30, -.36)) - .12, fw));
                } else {
                col = mix(col, u.eye.rgb, cover(r - 1, fw));
                col = mix(col, u.pupil.rgb, cover(r - u.p3.y, fw));
                float gl = u.p3.y > .8 ? .24 : .15;                              // a glint, on the same side in both eyes
                col = mix(col, float3(1), cover(length(g - float2(-.24, .30)) - gl, fw));
                }
            } else if (mode == 3) {
                float r = length(e), a = atan2(e.y, e.x) / 6.28318 * (l > 0 ? 1 : -1);
                if (chi) { col = mix(col, u.pupil.rgb, cover(r - 1.10, fw)); col = mix(col, float3(1, .985, .96), cover(r - .94, fw)); }
                float sp = abs(fract(r * 2.1 - a - u.view.w * 1.5) - .5) * 2;
                col = mix(col, chi ? u.pupil.rgb : u.eye.rgb, cover(r - (chi ? .94 : 1.05), fw) * smoothstep(.35, .6, sp));
            } else {
                float sg = mode == 1 ? 1 : -1; float2 g = float2(e.x, (e.y * sg + .45));
                float arc = max(abs(length(g) - 1) - .17, -(g.y - .25));
                float3 ec = dot(abs(u.eye.rgb - u.fur.rgb), float3(1)) > .5 && u.p3.y < .8 ? u.eye.rgb : u.pupil.rgb;
                if (dot(abs(ec - u.fur.rgb), float3(1)) < .3) ec = u.eye.rgb;
                col = mix(col, ec, cover(arc, fw));
            }
        }
        float fa = aa / u.headC.w * 1.2;
        if (u.p2.x > .03 && !chi) {                                                     // open mouth
            float k = u.p2.x; float2 g = float2(l, uu + .42);
            float mth = max(length(g / float2(.20, .30 * k)) - 1, (g.y - .12 * k) / .2) * .2;
            col = mix(col, float3(.66, .13, .18), cover(mth, fa));
            col = mix(col, float3(.95, .50, .52), cover(max(mth, (length((g + float2(0, .22 * k)) / float2(.13, .12)) - 1) * .12), fa));
            float tooth = max(abs(abs(l) - .09) - .035 * clamp((g.y + .02) / (.12 * k) , 0.0, 1.0), -g.y - .02);
            col = mix(col, float3(1), cover(max(tooth, mth), fa) * step(.4, k));
        }
        if (u.p2.y >= 0) {                                                      // loading spinner on the forehead
            float2 g = float2(l, uu - .52); float r = length(g), a = atan2(g.x, g.y) / 6.28318;
            float cell = floor(a * 8 + .5), ca = cell / 8 * 6.28318; float2 c = float2(sin(ca), cos(ca)) * .155;
            float on = fract(cell / 8 - u.p2.y);
            float3 sc = dot(u.fur.rgb, float3(.33)) > .5 ? float3(.1) : float3(1);
            col = mix(col, sc, cover(length(g - c) - .036, fa) * mix(.15, 1.0, on * on) * step(r, .3));
        }
    }
    if (chi && isHead && vF.z > -.45 && (vF.z > 0 || part == 12)) {                                        // the end of the muzzle: nose, lip and mouth move as one
        float hr = u.headC.w, turn = max(.42, sqrt(max(0.0, 1 - vF.x * vF.x))), px = aa / hr;
        float2 ax = normalize(float2(vU.y, -vU.x) + 1e-4), ay = normalize(vU.xy + 1e-4);
        float2 c0 = u.headC.xy + (vF.xy * 1.15 - vU.xy * .34) * hr, q = (p - c0) / hr, g = float2(dot(q, ax) / turn, dot(q, ay));
        float vis = smoothstep(-.45, -.35, vF.z), k = u.p2.x;
        float2 mq = g + float2(vF.x * .10, 0);
        // lips: a short line down from the nose and two soft curves
        float lip = max(abs(mq.x) - .016, abs(mq.y + .135) - .05);
        float2 lc = float2(abs(mq.x) - .115, mq.y + .165); float curve = max(abs(length(lc) - .115) - .016, lc.y + .02 + .05 * k);
        float worry = u.headL.w; if (worry > .5) curve = max(abs(length(float2(mq.x, mq.y + .30)) - .10) - .016, -(mq.y + .25));
        if (k > .06) {
            float hgt = .11 + .30 * k; float2 mg = float2(mq.x, mq.y + .185);
            float wide = .20 + .05 * k, mth = max((length(mg / float2(wide, hgt)) - 1) * min(wide, hgt), mg.y - .035 + .5 * mg.x * mg.x * -1.0);
            col = mix(col, u.line.rgb, cover(mth - .022, px) * vis);
            col = mix(col, float3(.55, .16, .17), cover(mth, px) * vis);
            float tng = (length((mg + float2(0, hgt * .80)) / float2(wide * .72, hgt * .55)) - 1) * .1;
            col = mix(col, float3(.96, .56, .55), cover(max(mth + .008, tng), px) * vis);
            col = mix(col, float3(.86, .42, .43), .7 * cover(max(max(abs(mg.x) - .010, mth + .02), tng + .02), px) * vis);
        }
        col = mix(col, u.line.rgb, cover(k > .06 ? lip : min(lip, curve), px) * vis * .95);
        float2 ng = g * float2(turn / max(.66, turn), 1) / float2(.150, .108); ng.x *= 1 + .30 * smoothstep(.2, -1.0, ng.y);      // a rounded triangle
        col = mix(col, float3(.23, .135, .115), cover((length(ng) - 1) * .11, px) * vis);
        col = mix(col, float3(.66, .52, .49), .85 * cover((length((g - float2(-.035, .045)) / float2(.055, .024)) - 1) * .024, px) * vis);
    }
    if (!chi && (u.p2.z > 0 || u.p3.z == 1 || u.p3.z == 4) && isHead && vF.z > -.25) { // nose, sits on the muzzle tip
        float reach = u.p3.z == 1 ? 1.34 : (u.p3.z == 4 ? 1.36 : (u.p3.z == 3 ? 1.12 : .97));
        float2 c = u.headC.xy + (vF.xy * reach - vU.xy * (reach > 1.05 ? .24 : .26)) * u.headC.w;
        float2 g = (p - c) / u.headC.w; float3 nc = reach > 1.05 ? float3(.1, .07, .07) : float3(.93, .50, .55);
        float w2 = (reach > 1.05 ? .15 : .085) * max(.55, abs(vF.z)), h2 = reach > 1.05 ? .11 : .06;
        col = mix(col, nc, cover((length(g / float2(w2, h2)) - 1) * h2, aa / u.headC.w));
    }

    if (chi) {                                                                 // drawn in ink, inside the white edge
        if (part == 8) col = mix(col, u.line.rgb, cover(abs(dh - .3) - .5, aa) * step(best, headZ + 12) * .9 * smoothstep(-.1, .2, dot(normalize(p - u.headC.xy), normalize(vU.xy + 1e-4)) - .1));
        if ((part <= 1 || part == 9) && vF.z > 0) col = mix(col, u.line.rgb, cover(abs(min(dEar, dEar2) - .4) - .5, aa) * .9);       // an ear in front of the tail or the back
        col = mix(col, u.line.rgb, cover(-D - 1.25, aa));
    }
    float inside = cover(D, aa), ow = u.p1.y, rim = cover(D - ow, aa);
    float shadow = u.p3.x * (.85 * smoothstep(9.0, -12.0, S) + .75 * smoothstep(8.0, -5.0, contact));
    float halo = .10 * smoothstep(ow + 3.5, ow, D);                             // keeps the white edge readable on white pages
    float4 c = float4(0, 0, 0, max(shadow, halo));
    c = c * (1 - rim) + float4(u.outline.rgb, 1) * rim;
    c = c * (1 - inside) + float4(col, 1) * inside;
    return c;
}
// Coat markings have hard edges, so pixels where the colour changes are drawn from four samples.
fragment float4 fs(V in [[stage_in]], constant U &u [[buffer(0)]], constant Prim *pr [[buffer(1)]]) {
    float4 c = shade(in.pos.xy, u, pr); float3 e = fwidth(c.rgb);
    if (max(e.x, max(e.y, e.z)) < .06) return c;
    return (shade(in.pos.xy + float2(-.125, -.375), u, pr) + shade(in.pos.xy + float2(.375, -.125), u, pr) + shade(in.pos.xy + float2(-.375, .125), u, pr) + shade(in.pos.xy + float2(.125, .375), u, pr)) * .25;
}
"""

final class Renderer {
    static let shared = Renderer()
    let device: MTLDevice
    private let queue: MTLCommandQueue
    private let pipe: MTLRenderPipelineState

    private init() {
        guard let d = MTLCreateSystemDefaultDevice(), let q = d.makeCommandQueue() else { fatalError("Metal is not available on this Mac") }
        device = d; queue = q
        do {
            let lib = try d.makeLibrary(source: shaderSource, options: nil)
            let pd = MTLRenderPipelineDescriptor()
            pd.vertexFunction = lib.makeFunction(name: "vs"); pd.fragmentFunction = lib.makeFunction(name: "fs")
            pd.colorAttachments[0].pixelFormat = .bgra8Unorm
            pipe = try d.makeRenderPipelineState(descriptor: pd)
        } catch { fatalError("Shader: \(error)") }
    }

    private func encode(_ f: RigFrame, to tex: MTLTexture, scale: Float, offset: V2 = V2()) -> MTLCommandBuffer? {
        guard let cb = queue.makeCommandBuffer() else { return nil }
        let rp = MTLRenderPassDescriptor()
        rp.colorAttachments[0].texture = tex; rp.colorAttachments[0].loadAction = .clear; rp.colorAttachments[0].storeAction = .store
        guard let e = cb.makeRenderCommandEncoder(descriptor: rp) else { return nil }
        var u = f.u, prims = f.prims
        u.view.x = scale; u.view.y = Float(tex.height)
        if offset != V2() {
            for i in prims.indices {
                prims[i].a.x -= offset.x; prims[i].a.y -= offset.y; prims[i].b.x -= offset.x; prims[i].b.y -= offset.y
                prims[i].sh -= SIMD4(offset.x, offset.y, offset.x, offset.y)
            }
            u.headC.x -= offset.x; u.headC.y -= offset.y
        }
        e.setRenderPipelineState(pipe)
        e.setFragmentBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 0)
        let buf = device.makeBuffer(bytes: prims, length: MemoryLayout<Prim>.stride * prims.count, options: .storageModeShared)
        e.setFragmentBuffer(buf, offset: 0, index: 1)
        e.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        e.endEncoding()
        return cb
    }

    func draw(_ f: RigFrame, in layer: CAMetalLayer) {
        guard layer.drawableSize.width > 1, let dr = layer.nextDrawable(),
              let cb = encode(f, to: dr.texture, scale: Float(layer.drawableSize.width) / canvasW) else { return }
        cb.present(dr); cb.commit()
    }

    /// Still picture. `crop` is in canvas units (origin bottom left).
    func image(_ f: RigFrame, crop: CGRect, scale: CGFloat) -> CGImage? {
        let w = Int(crop.width * scale), h = Int(crop.height * scale)
        let td = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: w, height: h, mipmapped: false)
        td.usage = [.renderTarget, .shaderRead]
        td.storageMode = device.hasUnifiedMemory ? .shared : .managed
        guard let tex = device.makeTexture(descriptor: td), let cb = encode(f, to: tex, scale: Float(scale), offset: V2(Float(crop.minX), Float(crop.minY))) else { return nil }
        if td.storageMode == .managed, let b = cb.makeBlitCommandEncoder() { b.synchronize(resource: tex); b.endEncoding() }
        cb.commit(); cb.waitUntilCompleted()
        var data = [UInt8](repeating: 0, count: w * h * 4)
        tex.getBytes(&data, bytesPerRow: w * 4, from: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0)
        guard let p = CGDataProvider(data: Data(data) as CFData) else { return nil }
        return CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: w * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue), provider: p, decode: nil, shouldInterpolate: true, intent: .defaultIntent)
    }
}
