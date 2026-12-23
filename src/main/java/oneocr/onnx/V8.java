package oneocr.onnx;

import j2n.Address;

/** Eight floats. A value without a heap: in the compiled kernels it is one AVX register and never an object. */
record V8(float a, float b, float c, float d, float e, float f, float g, float h) {
    static V8 at(Address p) {
        return new V8(p.getFloat(), p.add(4).getFloat(), p.add(8).getFloat(), p.add(12).getFloat(),
                p.add(16).getFloat(), p.add(20).getFloat(), p.add(24).getFloat(), p.add(28).getFloat());
    }

    static V8 all(float x) {
        return new V8(x, x, x, x, x, x, x, x);
    }

    void to(Address p) {
        p.putFloat(a);
        p.add(4).putFloat(b);
        p.add(8).putFloat(c);
        p.add(12).putFloat(d);
        p.add(16).putFloat(e);
        p.add(20).putFloat(f);
        p.add(24).putFloat(g);
        p.add(28).putFloat(h);
    }

    V8 plus(V8 o) {
        return new V8(a + o.a, b + o.b, c + o.c, d + o.d, e + o.e, f + o.f, g + o.g, h + o.h);
    }

    V8 minus(V8 o) {
        return new V8(a - o.a, b - o.b, c - o.c, d - o.d, e - o.e, f - o.f, g - o.g, h - o.h);
    }

    /** this + o * k, rounded once. */
    V8 plus(V8 o, float k) {
        return new V8(Math.fma(o.a, k, a), Math.fma(o.b, k, b), Math.fma(o.c, k, c), Math.fma(o.d, k, d),
                Math.fma(o.e, k, e), Math.fma(o.f, k, f), Math.fma(o.g, k, g), Math.fma(o.h, k, h));
    }

    V8 times(V8 o) {
        return new V8(a * o.a, b * o.b, c * o.c, d * o.d, e * o.e, f * o.f, g * o.g, h * o.h);
    }

    V8 times(float k) {
        return new V8(a * k, b * k, c * k, d * k, e * k, f * k, g * k, h * k);
    }

    float sum() {
        return a + b + (c + d) + (e + f + (g + h));
    }

    V8 max(V8 o) {
        return new V8(a > o.a ? a : o.a, b > o.b ? b : o.b, c > o.c ? c : o.c, d > o.d ? d : o.d,
                e > o.e ? e : o.e, f > o.f ? f : o.f, g > o.g ? g : o.g, h > o.h ? h : o.h);
    }

    float greatest() {
        float p = a > b ? a : b, q = c > d ? c : d, r = e > f ? e : f, s = g > h ? g : h;
        float t = p > q ? p : q, u = r > s ? r : s;
        return t > u ? t : u;
    }
}
